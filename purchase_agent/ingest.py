"""붙여 넣은 쇼핑앱 푸시 · 쿠폰 문자 → 가격 이벤트(ingest). 「누가 이벤트를 넣는가」에 답하는 입구.

1. 모델(실제 또는 오프라인 대역)이 전용 도구 extract_event 를 한 번 부른다(판매처 · 물건 · 판매가 · 쿠폰 할인 · 종료일 · 품절).
2. 코드가 검증한다(validate_extraction): 알려진 판매처 · 물건(이름이나 별칭이 원문에 있어야 함), 정수 금액,
   금액이 원문에 실제로 있는지(쿠폰은 할인액이나 「판매가 - 할인액」이 원문에 있어야 함), 할인 ≤ 판매가,
   날짜 형식과 원문 속 날짜, 품절이면 원문에 「품절」.
3. 통과하면 price_recorded · coupon_observed 이벤트를 만들고 기존 관문 흐름(runner.replay)으로 처리한다.
   실패하면 「입력 확인 필요」로 보류하고 이유를 남긴다. 모델이 고칠 수 있게 검증 실패를 한 번 돌려준다.
"""

from __future__ import annotations

import re

import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from . import checks
from .config import judgment_checks
from .gate import run_gate
from .world import World, fmt_time, parse_date, parse_time, won

INGEST_HEAD = "푸시 문구 추출:"  # 오프라인 대역 모델이 이 머리말로 추출 과제를 알아본다
HOLD_PREFIX = "입력 확인 필요"
SALE_END_MAX_DAYS = 120  # 세일 · 쿠폰 종료일은 붙여 넣은 시각 뒤 이 날 수 안
MAX_TEXT_CHARS = 1000

SYSTEM = """너는 쇼핑앱 푸시 · 쿠폰 문자 한 건에서 가격 관찰을 뽑아 extract_event 를 한 번 부른다.
- item_id 와 seller 는 과제의 known_items · known_sellers(별칭 포함)에서만 고른다. 없으면 null.
- price: 판매가(쿠폰 · 카드 할인 전). 문구에 적힌 금액을 원 단위 정수로(「43만 4천원」 → 434000). 「정가」 · 취소선 값은 아니다.
- coupon_discount: 쿠폰 할인액. 문구에 할인액 없이 「쿠폰 적용가」만 있으면 판매가 - 적용가. 카드 할인(%)은 넣지 않는다.
- sale_end: 세일 · 쿠폰 종료 날짜(YYYY-MM-DD). 문구에 날짜가 있을 때만. 「오늘만」은 과제의 today.
- 품절 안내면 sold_out=true(금액은 null).
- 금액이 없는 광고 문구면 price · coupon_discount 를 null 로 두고 note 에 그 이유를 쓴다. 숫자를 지어내지 않는다.
- 코드가 원문과 대조해 어긋나면 오류를 돌려준다. 오류를 읽고 고칠 수 있으면 한 번 더 부른다."""


class ExtractedEvent(BaseModel):
    """푸시 · 쿠폰 문자 한 건에서 뽑은 가격 관찰."""

    item_id: str | None = Field(default=None, description="known_items 의 id. 알 수 없으면 null")
    seller: str | None = Field(default=None, description="known_sellers 의 정식 이름(별칭이 아니라). 알 수 없으면 null")
    price: int | None = Field(default=None, description="판매가(원, 정수, 쿠폰 · 카드 할인 전). 문구에 없으면 null")
    coupon_discount: int | None = Field(default=None, description="쿠폰 할인액(원, 정수). 적용가만 있으면 판매가 - 적용가")
    coupon_label: str | None = Field(default=None, description="쿠폰 이름(예: 가나몰 앱 쿠폰)")
    sale_end: str | None = Field(default=None, description="세일 · 쿠폰 종료일 YYYY-MM-DD. 문구에 날짜가 없으면 null")
    sold_out: bool = Field(default=False, description="품절 안내면 true")
    note: str = Field(description="문구를 어떻게 읽었는지 한 문장")


@tool(args_schema=ExtractedEvent)
def extract_event(**kwargs) -> str:
    """붙여 넣은 푸시 · 쿠폰 문자에서 뽑은 가격 관찰을 낸다. 코드가 원문과 대조해 검증한다."""
    return "검증은 코드가 합니다."


def _names(entry: dict, name: str) -> list[str]:
    return [name, *(entry.get("aliases") or [])]


def _mentioned(text: str, names: list[str]) -> bool:
    """이름 · 별칭이 원문에 「따로」 있는지. 앞 글자가 한글 · 영문 · 숫자면 다른 이름의 일부로 본다(「불가나몰」 ≠ 가나몰)."""
    flat = " ".join(text.split())
    return any(n and re.search(r"(?<![가-힣A-Za-z0-9])" + re.escape(n), flat) for n in names)


_DATE_IN_TEXT = re.compile(r"\d{1,2}\s*[/.]\s*\d{1,2}(?!\d)|\d{1,2}\s*월\s*\d{1,2}\s*일")


def known_view(world: World) -> dict:
    return {"known_items": [{"id": k, "name": v["name"], "aliases": v.get("aliases") or []}
                            for k, v in world.items.items()],
            "known_sellers": [{"name": k, "aliases": v.get("aliases") or []} for k, v in world.sellers.items()]}


def task_text(text: str, world: World, at: datetime) -> str:
    payload = {"today": at.date().isoformat(), "at": fmt_time(at), "text": text} | known_view(world)
    return INGEST_HEAD + " 아래 문구에서 가격 관찰을 뽑아 extract_event 를 부르십시오.\n```json\n" + \
        json.dumps(payload, ensure_ascii=False) + "\n```"


def validate_extraction(args: dict, text: str, world: World, at: datetime) -> tuple[list[dict], list[str]]:
    """모델이 낸 extract_event 인자를 원문과 자료로 검증한다. (이벤트 목록, 문제 목록). 문제가 있으면 이벤트는 비운다.

    PTA_JUDGMENT_CHECKS=off(결함본 시험 전용)이면 원문 대조(이름 · 금액 · 날짜가 원문에 있는지, 할인 ≤ 판매가)를 끈다.
    이벤트를 만들 수 있는 형식(알려진 id · 정수 · 날짜 형식)은 늘 본다."""
    strict = judgment_checks()
    problems: list[str] = []
    item_id, seller = args.get("item_id"), args.get("seller")
    if item_id not in world.items:
        problems.append(f"모르는 물건({item_id!r}). 알려진 물건: {', '.join(world.items)}")
    elif strict and not _mentioned(text, _names(world.items[item_id], world.items[item_id]["name"])):
        problems.append(f"원문에 물건 {item_id} 의 이름 · 별칭이 없음")
    if seller not in world.sellers:
        problems.append(f"모르는 판매처({seller!r}). 알려진 판매처: {', '.join(world.sellers)}")
    elif strict and not _mentioned(text, _names(world.sellers[seller], seller)):
        problems.append(f"원문에 판매처 {seller} 의 이름 · 별칭이 없음")

    amounts = set(checks.parse_won_amounts(text))
    price, discount = args.get("price"), args.get("coupon_discount")
    for name, v in (("price", price), ("coupon_discount", discount)):
        if v is not None and (not isinstance(v, int) or isinstance(v, bool) or v <= 0):
            problems.append(f"{name} 는 0보다 큰 정수(원)여야 함(받은 값 {v!r})")
    if args.get("sold_out"):
        if strict and "품절" not in text:
            problems.append("sold_out 인데 원문에 「품절」이 없음")
        if price is not None or discount is not None:
            problems.append("품절 안내에는 금액을 넣지 않음")
    elif price is None and discount is None:
        problems.append("금액 없음: 판매가도 쿠폰 할인도 뽑지 못함(숫자 없는 광고 문구일 수 있음)")
    if problems:
        return [], problems

    if strict and price is not None and price not in amounts:
        problems.append(f"판매가 {won(price)}이 원문에 없음(원문 금액: {', '.join(won(a) for a in sorted(amounts)) or '없음'})")
    if strict and discount is not None:
        base = price
        if base is None and item_id in world.items:
            last = world.latest_prices(item_id).get(seller)
            base = last["price"] if last and last.get("price") is not None else None
        if discount not in amounts and not (price is not None and price - discount in amounts):
            problems.append(f"쿠폰 할인 {won(discount)}이 원문에 없음(할인액이나 「판매가 - 할인액」이 원문에 있어야 함)")
        if base is None:
            problems.append("쿠폰 할인을 견줄 판매가가 없음(원문에도, 최근 가격 기록에도 없음)")
        elif discount > base:
            problems.append(f"쿠폰 할인 {won(discount)}이 판매가 {won(base)}보다 큼")
    sale_end = args.get("sale_end")
    if sale_end is None and strict and _DATE_IN_TEXT.search(text):
        # 원문에 날짜가 있는데 비우면 마감 리마인더 근거를 잃는다(GPT 검증 2회차 지적)
        problems.append("원문에 종료 날짜가 있는데 sale_end 가 비었음(YYYY-MM-DD 로 채울 것)")
    if sale_end is not None:
        try:
            day = parse_date(sale_end)
        except ValueError as e:
            problems.append(f"sale_end — {e}")
        else:
            if day < at.date() or day > at.date() + timedelta(days=SALE_END_MAX_DAYS):
                problems.append(f"sale_end {sale_end} 은 붙여 넣은 날({at.date()})부터 {SALE_END_MAX_DAYS}일 안이어야 함")
            elif strict and not (checks.mentions_date(text, sale_end) or (day == at.date() and "오늘" in text)):
                problems.append(f"sale_end {sale_end} 이 원문에 없음")
    note = args.get("note")
    if not isinstance(note, str) or not note.strip():
        problems.append("note 가 비었음")
    if problems:
        return [], problems

    digest = hashlib.sha1(f"{fmt_time(at)}|{text}".encode("utf-8")).hexdigest()[:8]
    base_id = f"ing-{digest}"
    source = {"kind": "ingest", "text": text}
    events: list[dict] = []
    if args.get("sold_out"):
        events.append({"id": f"{base_id}-p", "at": fmt_time(at), "type": "price_recorded", "item_id": item_id,
                       "seller": seller, "price": None, "status": "sold_out", "source": source})
        return events, []
    if price is not None:
        ev = {"id": f"{base_id}-p", "at": fmt_time(at), "type": "price_recorded", "item_id": item_id,
              "seller": seller, "price": price, "status": "ok", "source": source}
        # 쿠폰이 함께 있으면 종료일은 쿠폰 쪽에 둔다(판매가 세일 종료가 따로 적히지 않은 한)
        if sale_end and discount is None:
            ev["sale_end"] = sale_end
        events.append(ev)
    if discount is not None:
        events.append({"id": f"{base_id}-c", "at": fmt_time(at), "type": "coupon_observed", "item_id": item_id,
                       "seller": seller, "coupon_id": f"{base_id}-coupon", "discount": discount,
                       "label": args.get("coupon_label") or f"{seller} 쿠폰(푸시)", "observed_at": fmt_time(at),
                       "sale_end": sale_end, "source": source})
    return events, []


def build_model(mode: str):
    from .agent import build_model as _build
    return _build(mode)


def extract(text: str, world: World, at: datetime, model_mode: str) -> dict:
    """모델에게 extract_event 를 부르게 하고 코드가 검증한다. 실패를 한 번 돌려주고 다시 받는다."""
    model, model_name = build_model(model_mode)
    bound = model.bind_tools([extract_event])
    messages: list = [SystemMessage(SYSTEM), HumanMessage(task_text(text, world, at))]
    attempts: list[dict] = []
    for _round in range(2):
        reply = bound.invoke(messages)
        messages.append(reply)
        calls = [tc for tc in (getattr(reply, "tool_calls", None) or []) if tc["name"] == "extract_event"]
        if not calls:
            if attempts:  # 검증 실패를 돌려줬는데 고치지 않음: 마지막 검증 사유로 보류
                break
            return {"model": model_name, "events": [], "attempts": attempts,
                    "problems": ["모델이 extract_event 를 부르지 않음: " + _text(reply.content)[:200]]}
        call = calls[0]
        try:
            args = ExtractedEvent(**call["args"]).model_dump()
        except Exception as e:  # noqa: BLE001 — 형식 오류도 검증 실패로 돌려준다
            args, events, problems = call["args"], [], [f"인자 형식 오류: {e}"[:300]]
        else:
            events, problems = validate_extraction(args, text, world, at)
        attempts.append({"args": args, "problems": problems})
        if not problems:
            return {"model": model_name, "events": events, "attempts": attempts, "problems": []}
        for tc in calls:
            messages.append(ToolMessage(content="오류: " + " ".join(problems), tool_call_id=tc["id"],
                                        name="extract_event", status="error"))
    return {"model": model_name, "events": [], "attempts": attempts, "problems": attempts[-1]["problems"]}


def _text(content: Any) -> str:
    if isinstance(content, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content)


def default_at(prior: list[dict]) -> datetime:
    """--at 이 없으면 시나리오 시계의 다음 분(마지막 이벤트 시각 + 1분). 이벤트가 없으면 오늘 09:00."""
    times = []
    for e in prior:
        try:
            times.append(parse_time(e.get("at")))
        except (ValueError, AttributeError):
            continue
    if times:
        return max(times) + timedelta(minutes=1)
    return datetime.combine(datetime.now().date(), datetime.min.time()) + timedelta(hours=9)


def ingest(scenario: Path, text: str, *, at: str | None = None, model_mode: str = "offline", out: Path,
           append: bool = False, log=print) -> dict:
    """문구 → (모델 추출 · 코드 검증) → 이벤트 → 시나리오의 이전 이벤트 뒤에 붙여 관문 흐름으로 처리."""
    from .runner import ACTION_HOLD, replay

    scenario = scenario.resolve()
    events_path = scenario / "events.jsonl"
    prior = [json.loads(x) for x in events_path.read_text(encoding="utf-8").splitlines() if x.strip()] \
        if events_path.is_file() else []
    when = parse_time(at) if at else default_at(prior)
    world = World.load(scenario)
    # 검증에 쓰는 「최근 가격」은 이전 이벤트까지 반영한 값이다(모델을 부르지 않고 관문만 돌림)
    for ev in prior:
        try:
            run_gate(ev, world, "normal")
        except Exception:  # noqa: BLE001 — 깨진 이전 이벤트는 건너뛴다(재생 때 보류로 남음)
            continue
    world.now = max(world.now, when)
    if not isinstance(text, str) or not text.strip():
        result = {"model": None, "events": [], "attempts": [], "problems": ["붙여 넣은 문구가 비었음"]}
    elif len(text) > MAX_TEXT_CHARS:
        result = {"model": None, "events": [], "attempts": [], "problems": [f"문구가 {MAX_TEXT_CHARS}자를 넘음"]}
    else:
        result = extract(text, world, when, model_mode)
    summary = {"text": text, "at": fmt_time(when), "model": result["model"], "attempts": result["attempts"],
               "events": result["events"], "problems": result["problems"]}
    if result["problems"]:
        reason = f"{HOLD_PREFIX}: " + "; ".join(result["problems"])
        rec = {"final_action": ACTION_HOLD, "reason": reason, "ingest": summary, "run_at": datetime.now().isoformat(
            timespec="seconds")}
        trace = out / "trace" / f"ingest-{scenario.name}-{datetime.now():%Y%m%d-%H%M%S-%f}.jsonl"
        trace.parent.mkdir(parents=True, exist_ok=True)
        trace.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
        log(f"[ingest {fmt_time(when)}] 보류 — {reason}")
        return {"verdict": "hold", "reason": reason, "ingest": summary, "records": [], "trace": str(trace)}
    for ev in result["events"]:
        log("이벤트: " + json.dumps(ev, ensure_ascii=False))
    if append:
        with events_path.open("a", encoding="utf-8") as f:
            for ev in result["events"]:
                f.write(json.dumps(ev, ensure_ascii=False) + "\n")
    new_ids = {ev["id"] for ev in result["events"]}
    # 실행 기록의 그 이벤트 줄에 추출 과정을 붙인다: 원문 → 모델이 뽑은 칸 → 코드 검증 → 만든 이벤트
    trail = {"source_text": text, "at": fmt_time(when), "model": result["model"],
             "extracted": result["attempts"][-1]["args"] if result["attempts"] else None,
             "attempts": result["attempts"], "validation": "통과(원문 대조)",
             "events_made": [{k: ev[k] for k in ("id", "type", "item_id", "seller", "price", "discount", "sale_end",
                                                   "status") if k in ev} for ev in result["events"]]}
    res = replay(scenario, out, model_mode=model_mode, events=prior + result["events"],
                 run_label=f"ingest-{scenario.name}", log=lambda s: None,
                 ingest_info={i: trail for i in new_ids})
    records = [r for r in res["records"] if isinstance(r.get("event"), dict) and r["event"].get("id") in new_ids]
    for r in records:
        log(f"[{r['event']['id']} {r['event']['at']} {r['event']['type']}] {r['final_action']} — "
            + (r["outcome"] if r.get("card") else r["reason"]))
    return {"verdict": "ok", "events": result["events"], "ingest": summary, "records": records,
            "trace": res["trace"], "outbox": res["outbox"]}
