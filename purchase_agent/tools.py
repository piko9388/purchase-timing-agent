"""② 판단에 주는 도구: 읽기 6개 · 쓰기 3개(구매 준비 한 장 · 가족 답장 해석 · 문구 선호 기억) · 승인 필요 2개(.ics 등록 · 가족 메시지).

승인 필요 도구는 실제로 보내지 않고 outbox/ 에 파일로만 남긴다. 승인 관문(interrupt_on)은 사용자 본인의 승인이다.
가족의 답은 승인 관문이 아니라 family_reply 이벤트로 들어오고, record_family_decision 으로 해석한다.
도구가 거부할 때는 ToolException 을 던져 실행 기록에 status=error 로 남긴다(사용자가 승인 관문에서 거절한 호출은 rejected).
인자 형식이 틀려도(예: 금액을 문자열로) 예외로 멈추지 않고 오류 문장을 모델에 돌려준다.
"""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import ToolException, tool
from pydantic import BaseModel, Field

from . import checks
from .config import EVIDENCE_STALE_DAYS, LOCAL_TZ, STYLE_MAX_NOTES, USUAL_WINDOW_DAYS, judgment_checks, style_memory
from .gate import GateResult, active_consent, classify_rejection
from .world import World, fmt_time, josa, parse_date, parse_time, won

READ_TOOLS = ("get_user_profile", "get_price_stats", "get_coupon_observations", "get_checkout_options",
              "get_previous_alerts", "get_rejection_history")
APPROVAL_TOOLS = ("register_sale_end_ics", "send_family_message")
CARD_EVENT_TOOLS = READ_TOOLS + ("write_purchase_card", "remember_style") + APPROVAL_TOOLS
FAMILY_EVENT_TOOLS = READ_TOOLS + ("record_family_decision",)
STYLE_PHASE_TOOLS = ("remember_style",)
REJECTED_PREFIX = "User rejected the tool call"
MESSAGE_REWRITES = 1  # 사용자가 가족 메시지를 거절한 뒤 문구를 고쳐 다시 묻는 횟수(같은 이벤트)


@dataclass
class EventContext:
    """이벤트 한 건을 판단하는 동안 도구가 함께 쓰는 자리."""

    world: World
    gate: GateResult
    event: dict
    outbox: Path
    evidence: dict = field(default_factory=dict)
    card: dict | None = None
    written: list[str] = field(default_factory=list)
    family_decision: dict | None = None  # 검증을 통과한 가족 결정(family_reply 이벤트)
    card_view: dict | None = None  # 카드를 다시 그릴 때 쓰는 값(option · stats · need_by)
    # 사용자가 이번 이벤트에서 가족 메시지를 거절(reject) · 직접 고친(edit) 기록. remember_style 의 선행 조건
    message_feedback: list[dict] = field(default_factory=list)
    style_note: dict | None = None  # 이번 이벤트에서 기억한 문구 선호
    calendar: dict | None = None  # 이번 이벤트에서 사용자 승인으로 남긴 캘린더 등록(UID · 종료일 · 파일)
    phase: str = "main"  # main | style(문구 선호 요약 단계: remember_style 만 보임)

    @property
    def is_family_reply(self) -> bool:
        return self.event.get("type") == "family_reply"

    @property
    def allowed_tools(self) -> tuple[str, ...]:
        if self.phase == "style":
            return STYLE_PHASE_TOOLS
        return FAMILY_EVENT_TOOLS if self.is_family_reply else CARD_EVENT_TOOLS

    @property
    def excluded(self) -> set[str]:
        return self.gate.excluded_coupons

    def file_stem(self) -> str:
        return f"{self.event['id']}-{self.gate.item_id}"


def _dump(data) -> str:
    return json.dumps(data, ensure_ascii=False, indent=1, default=str)


class PurchaseCard(BaseModel):
    """구매 준비 한 장. 숫자는 읽기 도구가 준 값을 그대로 옮긴다."""

    item_id: str
    decision: Literal["buy_now", "wait"] = Field(
        description="buy_now: 고른 판매처의 final_price 가 buy_cap 이하 / wait: buy_cap 보다 높음")
    seller: str = Field(description="권하는 판매처. get_checkout_options 의 options[].seller 중 하나")
    final_price: int = Field(description="그 판매처의 final_price 를 그대로(원, 정수)")
    usual_price_90d: int = Field(description="get_price_stats 의 usual_price_90d 를 그대로")
    all_time_low: int = Field(description="get_price_stats 의 all_time_low 를 그대로")
    reason: str = Field(description="판단 이유 2~3문장. 무엇을 기준으로 골랐는지와 근거 수치")
    sale_end: str | None = Field(default=None, description="그 판매처 options[].sale_end 를 그대로(없으면 null)")
    suggested_target: int | None = Field(default=None, description="기다리기일 때 기다릴 목표가(buy_cap 등 도구 값), 없으면 null")
    correction_note: str | None = Field(default=None, description="mode=correction 일 때 필수: 지난 알림과 무엇이 달라졌는지")
    tradeoff_note: str | None = Field(default=None, description=(
        "값과 도착일을 어떻게 저울질했는지 1~2문장. 상한 이하 최저가가 아닌 곳을 고르면 필수(「n원 더 내고 m일 빨리」), "
        "need_by 보다 늦게 도착하는 곳을 고르면 그 도착 예정일(arrive_on)과 늦는다는 사실을 적어야 함. "
        "금액은 도구 값이나 두 도구 값의 차이만"))
    history_note: str | None = Field(default=None, description=(
        "get_previous_alerts 의 previous_alert 나 get_rejection_history 의 rejection · consent 가 있으면 필수, 없으면 null. "
        "지난번 알림 · 가족 답장과 오늘이 어떻게 이어지는지 1~2문장(예: 지난번 가족이 41만 원 이하로 하자고 했고 오늘 그 값에 닿음). "
        "금액은 도구 값이나 두 도구 값의 차이만"))
    family_message: str | None = Field(default=None, description=(
        "지금 사기이고 가족 동의가 아직 없을 때 send_family_message 로 보낼 메시지 초안(카드에 미리보기로 실림). "
        "결제가는 결제가끼리(90일 평소 결제가)만 견주고, 금액은 도구 값이나 그 차이만. 기다리기 · 가족 동의 뒤에는 null"))


class StyleNote(BaseModel):
    """사용자가 가족 메시지 문구에서 바라는 점(한 줄)."""

    note: str = Field(description=(
        "사용자가 가족 메시지를 거절한 사유나 직접 고친 문구와 원래 초안의 차이에서 읽은 문구 선호 한 줄(60자 이하). "
        "예: 「존댓말 빼고 짧게」, 「금액 앞에 판매처 먼저」. 숫자 · 금액 · 이름 · 연락처 · 판단 지시(승인 · 결제 등)는 쓰지 않는다"))


class FamilyDecision(BaseModel):
    """가족 답장(family_reply)의 자유 문장을 읽고 내는 가족 결정."""

    decision: str = Field(description=(
        "agree · reject · conditional · wait_until 중 하나. agree: 그대로 사도 됨 · reject: 지금은 사지 않음(값 부담 · 필요 없음 등) · "
        "conditional: 조건이 맞으면 사도 됨(예: 「40만 원 밑이면 바로 사」 → retarget_price, 「20일 전에 받으면」 → need_by) · "
        "wait_until: 특정 시점 뒤에 다시(예: 「다음 달 보너스 들어오면」)"))
    suppress_until: str | None = Field(default=None, description=(
        "reject · wait_until: 이 날짜 0시 전까지 같은 물건 알림을 멈춘다(필수). conditional: 조건부 동의가 유효한 마지막 다음 날"
        "(없으면 null, 코드가 30일). agree: null. YYYY-MM-DD, 오늘 뒤 1~90일 안"))
    retarget_price: int | None = Field(default=None, description=(
        "reject · wait_until: 억제 중이라도 결제 예상가가 이 값 이하면 다시 알린다. conditional: 동의 조건 금액(이 값 이하면 "
        "가족에게 다시 묻지 않고 사용자에게 결제 안내). 원, 정수. 보낸 메시지의 결제 예상가보다 낮고 90일 판매가 최저(low_90d)의 "
        "70% 이상. agree 이거나 가격 조건이 없으면 null"))
    need_by: str | None = Field(default=None, description=(
        "답장에 받아야 하는 날짜가 있으면 그날(YYYY-MM-DD, 그날까지 도착해야 함). 「20일 전에는」 → 19일. 프로필 need_by 로 "
        "저장되어 이후 판매처 선택에 쓰인다. 없으면 null"))
    note: str = Field(description="답장 문장을 어떻게 읽었는지 한 문장(사람이 보는 기록)")


# ---- 승인 도구 선행 조건 ----
def _verified_card_args(messages: list) -> dict | None:
    """대화 기록에서 검증을 통과한(status 가 error 가 아닌) 마지막 카드 쓰기 호출의 인자."""
    ok_ids = [m.tool_call_id for m in messages
              if isinstance(m, ToolMessage) and m.name == "write_purchase_card" and m.status != "error"]
    if not ok_ids:
        return None
    return _call_args(messages, ok_ids[-1])


def _call_args(messages: list, call_id: str | None) -> dict | None:
    for m in messages:
        if isinstance(m, AIMessage):
            for tc in m.tool_calls:
                if tc["id"] == call_id:
                    return tc["args"]
    return None


def is_user_rejection(m) -> bool:
    """승인 관문에서 사용자가 거절한 도구 결과인지(HITL 이 만든 결과 문장)."""
    return isinstance(m, ToolMessage) and m.status == "error" and str(m.content).startswith(REJECTED_PREFIX)


def approval_problem(ctx: EventContext, name: str, args: dict, messages: list, call_id: str | None) -> str | None:
    """승인 도구를 사람에게 묻기 전에 확인한다. 문제가 있으면 사유(묻지 않고 즉시 거부), 없으면 None.

    대화 기록(이번 도구 단계 이전)만 보고 정하므로, 승인 중단 뒤 재개할 때도 같은 답을 낸다.
    - 캘린더: 사용자가 이번 이벤트에서 거절했으면 다시 묻지 않는다.
    - 가족 메시지: 사용자가 거절한 뒤 문구를 고쳐 한 번(MESSAGE_REWRITES)만 다시 물을 수 있다. 같은 문구는 막는다.
      가족이 이미 동의(또는 조건부 동의)한 물건이면 가족에게 다시 묻지 않는다.
    """
    rejected_before = [m for m in messages if is_user_rejection(m) and m.name == name and m.tool_call_id != call_id]
    if name == "register_sale_end_ics" and rejected_before:
        return f"{name} 는 이번 이벤트에서 사용자가 이미 거절했습니다. 다시 부르지 마십시오."
    if name == "send_family_message":
        if consent := active_consent(ctx.world, ctx.gate.item_id):
            return (f"가족이 이미 {'동의' if consent['decision'] == 'agree' else '조건부 동의'}했습니다"
                    f"({consent['at']}). 가족에게 다시 묻지 않습니다. 카드로 사용자에게만 알리십시오.")
        if len(rejected_before) > MESSAGE_REWRITES:
            return "사용자가 가족 메시지를 이미 두 번 거절했습니다. 다시 부르지 마십시오(보내지 않음으로 끝냅니다)."
        if rejected_before:
            old = [(_call_args(messages, m.tool_call_id) or {}).get("message", "") for m in rejected_before]
            if any(_same_text(o, args.get("message")) for o in old):
                return ("사용자가 거절한 메시지와 같은 문구입니다. 거절 사유가 문구 문제면 고쳐서 한 번만 다시 부르고, "
                        "아니면 다시 부르지 마십시오.")
    card = _verified_card_args(messages)
    if card is None:
        return "검증을 통과한 구매 준비 카드가 아직 없습니다. write_purchase_card 가 성공한 뒤에만 부를 수 있습니다."
    if card.get("decision") != "buy_now":
        return "카드 판단이 기다리기(wait)입니다. 승인 도구는 지금 사기(buy_now)일 때만 부릅니다."
    if problem := _arg_problem(ctx, name, args, card):
        return problem
    proposed = _call_args(messages, call_id)
    # 사람이 고친 문구(edit)는 검사하지 않는다. 모델이 쓴 문구만 금액 · 깨진 글자를 본다.
    if name == "send_family_message" and (proposed is None or proposed == args) and judgment_checks():
        text = args.get("message") or ""
        problems = checks.garbled_problems("message", text) + checks.amount_problems(
            "message", text, card_amounts(ctx))
        if problems:
            return " ".join(problems)
    return None


def _same_text(a: str | None, b: str | None) -> bool:
    return " ".join((a or "").split()) == " ".join((b or "").split())


def card_amounts(ctx: EventContext) -> set[int]:
    world, item_id = ctx.world, ctx.gate.item_id
    options = world.checkout_options(item_id, ctx.excluded)
    return checks.card_reference_amounts(world.price_stats(item_id), options, world.cap(item_id), world.state,
                                         item_id, extra=world.card_offer_amounts())


def _arg_problem(ctx: EventContext, name: str, args: dict, card: dict) -> str | None:
    if name == "send_family_message":
        want = ctx.world.profile.get("family_recipient")
        if not want or args.get("recipient") != want:
            return f"받는 사람은 프로필 family_recipient({want})여야 합니다(받은 값 {args.get('recipient')!r})."
        if not isinstance(args.get("message"), str) or not args["message"].strip():
            return "메시지가 비었습니다."
        return None
    if name == "register_sale_end_ics":
        if args.get("item_id") != ctx.gate.item_id:
            return f"이번 판단 대상은 {ctx.gate.item_id} 입니다(받은 값 {args.get('item_id')!r})."
        if not card.get("sale_end"):
            return "카드에 세일 · 쿠폰 종료일이 없어 .ics 를 만들 수 없습니다."
        try:
            day = parse_date(args.get("sale_end_date"))
        except ValueError as e:
            return str(e)
        if args["sale_end_date"] != card["sale_end"]:
            return f".ics 날짜는 카드의 sale_end({card['sale_end']})와 같아야 합니다(받은 값 {args['sale_end_date']!r})."
        if day < ctx.world.now.date():
            return f"세일 종료일 {day} 은 이미 지났습니다(오늘 {ctx.world.now.date()}). .ics 를 만들지 않습니다."
    return None


# ---- .ics ----
def _ics_escape(text: str) -> str:
    return (text.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,")
            .replace("\r\n", "\\n").replace("\n", "\\n").replace("\r", "\\n"))


def _fold(line: str) -> list[str]:
    """RFC 5545: 한 줄 75 옥텟 이하, 이어지는 줄은 공백 한 칸으로 시작. UTF-8 글자 중간에서 자르지 않는다."""
    out, cur, limit = [], "", 75
    for ch in line:
        if len((cur + ch).encode("utf-8")) > limit:
            out.append(cur)
            cur, limit = " " + ch, 75
        else:
            cur += ch
    out.append(cur)
    return out


def ics_uid(file_stem: str) -> str:
    """세일 종료 캘린더 등록의 UID. 취소 파일이 같은 UID 를 써야 캘린더 앱이 같은 일정을 지운다."""
    return f"{file_stem}-sale-end@purchase-agent.local"


def build_cancel_ics(uid: str, now_local: datetime, day, summary: str) -> str:
    """사용자 취소 때 남기는 지움 파일(METHOD:CANCEL · STATUS:CANCELLED · 같은 UID · SEQUENCE 1)."""
    stamp = now_local.replace(tzinfo=ZoneInfo(LOCAL_TZ)).astimezone(timezone.utc)
    lines = [
        "BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//purchase-agent//KO", "CALSCALE:GREGORIAN", "METHOD:CANCEL",
        "BEGIN:VEVENT",
        f"UID:{uid}",
        "SEQUENCE:1",
        "STATUS:CANCELLED",
        f"DTSTAMP:{stamp:%Y%m%dT%H%M%SZ}",
        f"DTSTART;VALUE=DATE:{day:%Y%m%d}",
        f"DTEND;VALUE=DATE:{day + timedelta(days=1):%Y%m%d}",
        f"SUMMARY:{_ics_escape('취소: ' + summary)}",
        "END:VEVENT", "END:VCALENDAR",
    ]
    return "\r\n".join(part for line in lines for part in _fold(line)) + "\r\n"


def build_ics(uid: str, now_local: datetime, day, summary: str, description: str) -> str:
    stamp = now_local.replace(tzinfo=ZoneInfo(LOCAL_TZ)).astimezone(timezone.utc)
    lines = [
        "BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//purchase-agent//KO", "CALSCALE:GREGORIAN",
        "BEGIN:VEVENT",
        f"UID:{uid}",
        f"DTSTAMP:{stamp:%Y%m%dT%H%M%SZ}",
        f"DTSTART;VALUE=DATE:{day:%Y%m%d}",
        f"DTEND;VALUE=DATE:{day + timedelta(days=1):%Y%m%d}",
        f"SUMMARY:{_ics_escape(summary)}",
        f"DESCRIPTION:{_ics_escape(description)}",
        "BEGIN:VALARM", "ACTION:DISPLAY", f"DESCRIPTION:{_ics_escape(summary)} — 내일 종료",
        "TRIGGER:-P1D", "END:VALARM",
        "END:VEVENT", "END:VCALENDAR",
    ]
    return "\r\n".join(part for line in lines for part in _fold(line)) + "\r\n"


def _mmdd(iso: str) -> str:
    return iso[5:10]


def _card_name(option: dict) -> str | None:
    step = next((st for st in option["steps"] if "카드" in st["step"] and "discount" in st), None)
    return step["step"].split(" ")[0] if step else None


def headline(card: dict, option: dict) -> str:
    """카드 맨 위 한 줄 결론. 예: 「12-14 23:59 전 가나몰에서 A카드로 434,000원」."""
    if card["decision"] != "buy_now":
        target = card.get("suggested_target")
        return (f"기다리기: 지금은 {card['seller']} {won(card['final_price'])}"
                + (f" — {won(target)} 이하가 되면 다시 알립니다" if target else ""))
    when = f"{_mmdd(card['sale_end'])} 23:59 전 " if card.get("sale_end") else "지금 "
    pay = _card_name(option)
    return f"{when}{card['seller']}에서 " + (f"{josa(pay, '으로')} " if pay else "") + won(card["final_price"])


def todo_steps(card: dict, option: dict) -> list[str]:
    """할 일 단계: 쿠폰 받기 → 카드 선택 → 결제(코드가 적용 순서에서 만든다)."""
    out = [f"{card['seller']} 상품 페이지 열기" + (f": {option['url']}" if option.get("url") else "")]
    for st in option["steps"]:
        if st["step"].startswith("쿠폰"):
            out.append(f"쿠폰 받기 — {st['step'].removeprefix('쿠폰: ')}(-{won(st['discount'])})")
        elif "discount" in st:
            out.append(f"결제 카드 선택 — {st['step']}(-{won(st['discount'])})")
    out.append(f"결제 — 최종 {won(card['final_price'])}" + (f", {card['sale_end']} 23:59 전" if card.get("sale_end") else ""))
    return out


def _obs(at: str | None, now: datetime | None) -> str:
    """관찰 시각 표시. EVIDENCE_STALE_DAYS 보다 오래됐으면 「오래됨」을 붙인다."""
    if not at:
        return "관찰 시각 없음"
    text = f"관찰 {at.replace('T', ' ')}"
    if now is not None:
        when = parse_time(at) if "T" in at else datetime.combine(parse_date(at), datetime.min.time())
        if (now - when).total_seconds() / 86400 > EVIDENCE_STALE_DAYS:
            text += " · 오래됨"
    return text


def key_numbers(card: dict, cap: int | None) -> list[str]:
    """카드 맨 위 핵심 숫자 세 개: 결제 예상가 · 상한 대비 · 마감."""
    final = card["final_price"]
    if cap is None:
        vs = "상한 없음"
    elif final <= cap:
        vs = f"상한 대비 {won(cap - final)} 낮음"
    else:
        vs = f"상한 대비 {won(final - cap)} 높음"
    deadline = f"마감 {_mmdd(card['sale_end'])} 23:59" if card.get("sale_end") else "마감 정보 없음"
    return [f"결제 예상가 {won(final)}", vs, deadline]


def render_card(card: dict, option: dict, stats: dict, mode: str, need_by: str | None = None,
                family: dict | None = None, now: datetime | None = None) -> str:
    """구매 준비 한 장. family: 가족 메시지 상태({"status": ..., "text": ...}), 없으면 카드의 초안을 미리보기로.

    카드 규율: 맨 위 핵심 숫자는 세 개(결제 예상가 · 상한 대비 · 마감), 근거 수치마다 관찰 시각(또는 기간 · 설정값),
    EVIDENCE_STALE_DAYS 넘은 관찰은 「오래됨」."""
    title = {"correction": "(정정)", "consented": "(가족 동의 · 결제 안내)"}.get(mode, "")
    verdict = "지금 사기" if card["decision"] == "buy_now" else "기다리기"
    usual = stats["usual_price_90d"]
    usual_card = stats.get("usual_card_price_90d")
    low = stats["all_time_low"]
    lines = [f"# 구매 준비 한 장{title} — {stats['name']}", "", f"**{headline(card, option)}**", "",
             "핵심: " + " · ".join(key_numbers(card, stats.get("buy_cap"))), ""]
    if mode == "consented" and card["decision"] == "buy_now":
        if card.get("consent_note"):
            lines += [f"> {card['consent_note']}", ">"]
        lines += ["> 가족 동의 조건 충족: 가족에게 다시 묻지 않습니다. "
                  + (f"{card['sale_end']} 23:59 전까지 " if card.get("sale_end") else "")
                  + f"{card['seller']}에서 {won(card['final_price'])}에 결제만 하시면 됩니다.", ""]
    lines += [
        f"- 판단: **{verdict}**",
        f"- 권하는 판매처: {card['seller']} (받기까지 {option['delivery_days']}일, 도착 예정 {option.get('arrive_on') or '-'})",
        f"- 판매처 링크(합성 주소): {option.get('url') or '-'}",
    ]
    if need_by and option.get("arrive_on"):
        late = option["arrive_on"] > need_by
        lines.append(f"- 필요한 날짜 {need_by}: " + ("**도착 예정일이 이보다 늦습니다**" if late else "맞춰 받을 수 있습니다"))
    if card["decision"] == "buy_now":
        lines += ["", "## 할 일"] + [f"{i}. {t}" for i, t in enumerate(todo_steps(card, option), 1)]
    lines += ["", "## 적용 순서"]
    for i, st in enumerate(option["steps"], 1):
        if "discount" in st:
            lines.append(f"{i}. {st['step']}: -{won(st['discount'])} → {won(st['after'])}")
        else:
            lines.append(f"{i}. {st['step']}: {won(st['amount'])}")
    period = ""
    if now is not None:
        period = f"기간 {(now - timedelta(days=USUAL_WINDOW_DAYS)).date()}~{now.date()}"
    lines += ["", f"## 근거(관찰 시각, {EVIDENCE_STALE_DAYS}일 넘으면 「오래됨」)",
              f"- {card['seller']} 판매가 {won(option['list_price'])}({_obs(option.get('price_at'), now)})"]
    for st in option["steps"]:
        if st["step"].startswith("쿠폰"):
            lines.append(f"- {st['step']} -{won(st['discount'])}({_obs(st.get('observed_at'), now)})")
    if usual_card:
        lines.append(f"- 90일 평소 결제가(일별 최저 「판매가 - 보유 카드 상시 할인」의 중앙값, 쿠폰 제외) "
                     f"{won(usual_card)} 대비 {(card['final_price'] - usual_card) / usual_card * 100:+.1f}%({period})")
    if usual:
        lines.append(f"- 90일 평소가(일별 최저 판매가의 중앙값, 쿠폰 · 카드 반영 전): {won(usual)}({period})")
    if low:
        lines.append(f"- 역대 최저 판매가(쿠폰 · 카드 반영 전): {won(low)}({_obs(stats['all_time_low_date'], now)})")
    if stats.get("target_price"):
        lines.append(f"- 목표가 {won(stats['target_price'])} 대비 {card['final_price'] - stats['target_price']:+,}원(설정값)")
    if stats.get("budget_max"):
        lines.append(f"- 예산 상한 {won(stats['budget_max'])} 대비 {card['final_price'] - stats['budget_max']:+,}원(설정값)")
    if card.get("sale_end"):
        lines.append(f"- 세일 · 쿠폰 종료(둘 중 이른 날): {card['sale_end']}")
    if card.get("suggested_target"):
        lines.append(f"- 제안 목표가: {won(card['suggested_target'])}(설정값)")
    others = [(s, p) for s, p in sorted((stats.get("current_prices") or {}).items()) if s != card["seller"]]
    if others:
        lines += ["", "## 다른 판매처(관찰 시각)"]
        for s, p in others:
            if p.get("status") == "sold_out" or p.get("price") is None:
                lines.append(f"- {s}: 품절({_obs(p.get('at'), now)})")
            else:
                lines.append(f"- {s} 판매가 {won(p['price'])}({_obs(p.get('at'), now)})")
    lines += ["", "## 이유", card["reason"]]
    if card.get("tradeoff_note"):
        lines += ["", "## 값과 도착일", card["tradeoff_note"]]
    if card.get("history_note"):
        lines += ["", "## 지난 이력", card["history_note"]]
    if card.get("correction_note"):
        lines += ["", "## 정정", card["correction_note"]]
    if card["decision"] == "buy_now":
        lines += ["", "## 가족 메시지"]
        if mode == "consented":
            lines.append("- 보내지 않음: 가족이 이미 동의했습니다(가족에게 다시 묻지 않음).")
        else:
            if card.get("style_applied"):
                lines.append("- 기억한 문구 선호: " + " / ".join(f"「{n}」" for n in card["style_applied"]))
            if family:
                lines.append(f"- 상태: {family['status']}")
                if family.get("text"):
                    lines += ["", "> " + family["text"].replace("\n", "\n> ")]
            elif card.get("family_message"):
                lines += ["- 상태: 미리보기(사용자 승인 전)", "", "> " + card["family_message"].replace("\n", "\n> ")]
            else:
                lines.append("- 초안 없음")
    return "\n".join(lines) + "\n"


_BOLD = re.compile(r"\*\*(.+?)\*\*")
_HTML_STYLE = """
:root { color-scheme: light; --ink: #1b1d21; --muted: #5b6270; --line: #e3e6ea; --accent: #0b5cad; --bg: #ffffff; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink);
  font: 16px/1.6 -apple-system, BlinkMacSystemFont, "Apple SD Gothic Neo", "Malgun Gothic", "Noto Sans KR", sans-serif;
  word-break: keep-all; overflow-wrap: anywhere; }
main { max-width: 34rem; margin: 0 auto; padding: 20px 16px 40px; }
h1 { font-size: 1.15rem; margin: 0 0 12px; }
h2 { font-size: 1rem; margin: 22px 0 6px; padding-top: 10px; border-top: 1px solid var(--line); }
p.head { font-size: 1.2rem; font-weight: 700; margin: 0 0 10px; }
ul.key { list-style: none; padding: 0; margin: 0 0 14px; display: flex; flex-wrap: wrap; gap: 8px; }
ul.key li { border: 1px solid var(--line); border-radius: 8px; padding: 6px 10px; font-weight: 600; }
ul, ol { padding-left: 1.3rem; margin: 6px 0; }
li { margin: 2px 0; }
blockquote { margin: 8px 0; padding: 8px 12px; border-left: 3px solid var(--accent); background: #f4f7fb; }
.stale { color: #a33; }
"""


def _inline(text: str) -> str:
    out = _BOLD.sub(lambda m: f"<strong>{m.group(1)}</strong>", html.escape(text, quote=False))
    return out.replace("오래됨", '<span class="stale">오래됨</span>')


def card_html(md: str) -> str:
    """카드 md(이 모듈이 쓰는 좁은 문법)를 외부 글꼴 · CDN 없는 단일 HTML 파일로 바꾼다. 휴대폰 폭에서 읽히게."""
    lines = md.splitlines()
    title = lines[0].removeprefix("# ") if lines else "구매 준비 한 장"
    body, open_list = [], None

    def close():
        nonlocal open_list
        if open_list:
            body.append(f"</{open_list}>")
            open_list = None

    for line in lines:
        if line.startswith("# "):
            close()
            body.append(f"<h1>{_inline(line[2:])}</h1>")
        elif line.startswith("## "):
            close()
            body.append(f"<h2>{_inline(line[3:])}</h2>")
        elif line.startswith("핵심: "):
            close()
            body.append('<ul class="key">' + "".join(f"<li>{_inline(x)}</li>" for x in line[4:].split(" · ")) + "</ul>")
        elif line.startswith("- "):
            if open_list != "ul":
                close()
                body.append("<ul>")
                open_list = "ul"
            body.append(f"<li>{_inline(line[2:])}</li>")
        elif re.match(r"^\d+\. ", line):
            if open_list != "ol":
                close()
                body.append("<ol>")
                open_list = "ol"
            body.append(f"<li>{_inline(line.split('. ', 1)[1])}</li>")
        elif line.startswith(">"):
            close()
            text = line.lstrip(">").strip()
            if text:
                body.append(f"<blockquote>{_inline(text)}</blockquote>")
        elif line.startswith("**") and line.endswith("**"):
            close()
            body.append(f'<p class="head">{_inline(line[2:-2])}</p>')
        elif line.strip():
            close()
            body.append(f"<p>{_inline(line)}</p>")
        else:
            close()
    close()
    return ("<!doctype html>\n<html lang=\"ko\">\n<head>\n<meta charset=\"utf-8\">\n"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
            f"<title>{html.escape(title)}</title>\n<style>{_HTML_STYLE}</style>\n</head>\n<body>\n<main>\n"
            + "\n".join(body) + "\n</main>\n</body>\n</html>\n")


def write_card_files(outbox: Path, stem: str, card: dict, md: str) -> list[str]:
    """카드 md · json · html 세 파일을 쓴다(같은 내용, html 은 휴대폰 화면 · 캡처용)."""
    outbox.mkdir(parents=True, exist_ok=True)
    paths = {ext: outbox / f"{stem}-card.{ext}" for ext in ("md", "json", "html")}
    paths["md"].write_text(md, encoding="utf-8")
    paths["json"].write_text(_dump(card), encoding="utf-8")
    paths["html"].write_text(card_html(md), encoding="utf-8")
    return [str(paths[k]) for k in ("md", "json", "html")]


def make_tools(ctx: EventContext) -> list:
    world = ctx.world

    def _check_item(item_id: str) -> None:
        if item_id != ctx.gate.item_id:
            raise ToolException(f"오류: 이번 판단 대상은 {ctx.gate.item_id} 입니다(받은 값 {item_id}).")

    @tool
    def get_price_stats(item_id: str) -> str:
        """물건의 가격 근거를 읽는다: 90일 평소가(usual_price_90d) · 평소 결제가(usual_card_price_90d) · 역대 최저(all_time_low) ·
        90일 판매가 최저(low_90d) · 목표가 · 예산 · 지금 사기 상한(buy_cap = min(목표가, 예산)) · 판매처별 현재 판매가.
        카드의 숫자와 후속 조건의 제안 목표가 범위는 이 값을 기준으로 코드가 확인한다."""
        _check_item(item_id)
        data = world.price_stats(item_id)
        ctx.evidence["get_price_stats"] = data
        return _dump(data)

    @tool
    def get_coupon_observations(item_id: str) -> str:
        """쿠폰 관찰을 읽는다: valid(7일 안 · 세일 중이라 결제 예상가에 반영됨)와 excluded(오래됨 · 세일 종료로 뺀 것, 사유 포함)."""
        _check_item(item_id)
        data = world.coupon_view(item_id, ctx.excluded)
        ctx.evidence["get_coupon_observations"] = data
        return _dump(data)

    @tool
    def get_checkout_options(item_id: str) -> str:
        """살 수 있는 판매처 후보를 읽는다. 판매처를 고를 때 쓰는 유일한 목록이다.

        options[] 마다: final_price(판매가 → 쿠폰 → 카드 순서로 코드가 계산한 최종 결제 예상가) · delivery_days ·
        arrive_on(오늘 주문하면 받는 날) · within_cap(final_price ≤ buy_cap) · meets_need_by(need_by 까지 도착하는지,
        need_by 가 없으면 null) · sale_end(세일 · 쿠폰 중 이른 종료일) · steps(적용 순서).
        함께 주는 값: today · buy_cap · need_by(프로필의 필요한 날짜) · dropped_sellers(후보에서 뺀 판매처와 사유)."""
        _check_item(item_id)
        options, dropped = world.candidate_view(item_id, ctx.excluded)
        cap, need_by = world.cap(item_id), world.need_by()
        shown = [dict(o, within_cap=(cap is None or o["final_price"] <= cap),
                      meets_need_by=(None if not need_by or not o.get("arrive_on") else o["arrive_on"] <= need_by))
                 for o in options]
        ctx.evidence["get_checkout_options"] = shown
        ctx.evidence["dropped_sellers"] = dropped
        return _dump({"today": world.today, "buy_cap": cap, "need_by": need_by, "options": shown,
                      "dropped_sellers": dropped})

    @tool
    def get_previous_alerts(item_id: str) -> str:
        """이 물건에 지난번에 보낸 알림(at · decision · seller · final_price · 근거 쿠폰)과 오늘 보낸 알림 열쇠를 읽는다.
        previous_alert 가 있으면 카드에 history_note 를 써야 한다."""
        _check_item(item_id)
        data = {"previous_alert": world.state["alerts"].get(item_id),
                "sent_keys_today": [k for k in world.state["sent_keys"]
                                    if k.startswith(item_id) and k.endswith(world.today)]}
        ctx.evidence["get_previous_alerts"] = data
        return _dump(data)

    @tool
    def get_user_profile() -> str:
        """사용자 프로필을 읽는다: preference(기본 성향, lowest_price 값 우선 / fast_delivery 빨리 받기 우선) ·
        need_by(필요한 날짜, 없으면 없음) · budget_max · cards · allowed_sellers · family_recipient(가족 메시지 받는 사람)."""
        data = dict(world.profile)
        ctx.evidence["get_user_profile"] = data
        return _dump(data)

    @tool
    def get_rejection_history(item_id: str) -> str:
        """가족 답장 기록을 읽는다. rejection: 가족 거절 · 시점 대기(reason 은 가족이 쓴 문장, until 억제 끝,
        suggested_target 제안 목표가, source model: 모델 해석 / fallback: 코드 규칙). consent: 가족 동의 · 조건부 동의
        (agreed_price 동의한 값, condition_price 조건 금액, need_by, valid_until). pending_family: 보냈지만 답을 기다리는 메시지.
        rejection 이나 consent 가 있으면 history_note 를 써야 한다."""
        _check_item(item_id)
        data = {"rejection": world.state["rejections"].get(item_id),
                "consent": world.state["consents"].get(item_id),
                "pending_family": world.state["pending_family"].get(item_id)}
        ctx.evidence["get_rejection_history"] = data
        return _dump(data)

    @tool(args_schema=PurchaseCard)
    def write_purchase_card(**kwargs) -> str:
        """구매 준비 한 장을 outbox 에 쓴다. 이 이벤트에서 한 번 성공하면 된다.

        코드가 확인하고 어긋나면 오류로 돌려준다(오류 문장을 읽고 고쳐 다시 부른다):
        - 판매처는 get_checkout_options 후보, 숫자 · sale_end 는 도구 값 그대로, buy_now 면 final_price ≤ buy_cap, wait 면 그 위.
        - 상한 이하 최저가가 아닌 곳을 고르면 tradeoff_note 필수. need_by 뒤 도착하는 곳이면 tradeoff_note 에 도착 예정일.
        - 지난 알림 · 가족 답장 이력이 있으면 history_note 필수, 없으면 null.
        - reason · note · family_message 속 금액은 도구 값이나 그 차이만. 깨진 글자(U+FFFD) · 제어 문자는 거부.
        맨 위 한 줄 결론 · 할 일 단계 · 판매처 링크는 코드가 적용 순서에서 만든다."""
        card = PurchaseCard(**kwargs).model_dump()
        _check_item(card["item_id"])
        options = {o["seller"]: o for o in world.checkout_options(card["item_id"], ctx.excluded)}
        stats = world.price_stats(card["item_id"])
        cap = world.cap(card["item_id"])
        problems = []
        option = options.get(card["seller"])
        if option is None:
            problems.append(f"판매처 {card['seller']} 는 결제 후보(허용 판매처 · 7일 안 관찰 · 세일 중)가 아닙니다"
                            f"(후보: {', '.join(options) or '없음'}).")
        else:
            if card["final_price"] != option["final_price"]:
                problems.append(f"{card['seller']} 의 최종 결제 예상가는 {option['final_price']} 입니다"
                                f"(받은 값 {card['final_price']}).")
            if card["sale_end"] != option["sale_end"]:
                problems.append(f"{card['seller']} 의 sale_end 는 {option['sale_end']} 입니다(받은 값 {card['sale_end']}).")
            if card["decision"] == "buy_now" and cap is not None and option["final_price"] > cap:
                problems.append(f"지금 사기인데 {card['seller']} 결제 예상가 {option['final_price']} 가 "
                                f"지금 사기 상한 {cap}(min(목표가, 예산)) 보다 높습니다.")
            if card["decision"] == "wait" and (cap is None or option["final_price"] <= cap):
                problems.append(f"기다리기인데 {card['seller']} 결제 예상가 {option['final_price']} 가 "
                                f"지금 사기 상한 {cap} 이하입니다.")
        if card["usual_price_90d"] != stats["usual_price_90d"]:
            problems.append(f"90일 평소가는 {stats['usual_price_90d']} 입니다.")
        if card["all_time_low"] != stats["all_time_low"]:
            problems.append(f"역대 최저는 {stats['all_time_low']} 입니다.")
        if ctx.gate.mode == "correction" and not card.get("correction_note"):
            problems.append("정정 판단이므로 correction_note 를 채워야 합니다.")
        if option is not None and judgment_checks():
            all_options = list(options.values())
            problems += checks.card_judgment_problems(
                card, options=all_options, cap=cap, need_by=world.need_by(),
                has_history=checks.history_exists(world.state, card["item_id"]),
                allowed=checks.card_reference_amounts(stats, all_options, cap, world.state, card["item_id"],
                                                      extra=world.card_offer_amounts()))
        if problems:
            raise ToolException("오류: 카드를 쓰지 않았습니다. " + " ".join(problems))
        card["steps"] = option["steps"]
        card["delivery_days"] = option["delivery_days"]
        card["arrive_on"] = option.get("arrive_on")
        card["need_by"] = world.need_by()
        card["coupons_used"] = option["coupons_used"]
        card["mode"] = ctx.gate.mode
        card["headline"] = headline(card, option)
        card["todo"] = todo_steps(card, option) if card["decision"] == "buy_now" else []
        card["url"] = option.get("url")
        card["key_numbers"] = key_numbers(card, cap)
        card["style_applied"] = [n["note"] for n in world.state.get("user_style", [])] or None
        if ctx.gate.mode == "consented":
            card["consent_note"] = ctx.gate.reasons[0] if ctx.gate.reasons else None
        ctx.card = card
        ctx.card_view = {"option": option, "stats": stats, "need_by": world.need_by()}
        md = render_card(card, option, stats, ctx.gate.mode, world.need_by(), now=world.now)
        files = write_card_files(ctx.outbox, ctx.file_stem(), card, md)
        ctx.written += [f for f in files if f not in ctx.written]
        return f"카드를 썼습니다: {Path(files[0]).name}"

    @tool(args_schema=FamilyDecision)
    def record_family_decision(**kwargs) -> str:
        """가족 답장(family_reply) 이벤트에서만 부른다. 가족이 보낸 자유 문장을 읽고 결정을 기록한다.

        decision: agree(그대로 사도 됨) · reject(지금은 안 삼) · conditional(조건이 맞으면 삼) · wait_until(그 시점 뒤에 다시).
        예: 「좋아, 사」 → agree. 「40만 원 밑이면 바로 사」 → conditional, retarget_price 400000.
        「다음 달 보너스 들어오면」 → wait_until, suppress_until 다음 달 1일. 「지금은 필요 없어」 → reject, 30일 · retarget_price null.
        「이번 달은 안 돼」 → reject, suppress_until 다음 달 1일(그 달 말일 다음 날). 「다음 주 월급 들어오면」 → wait_until,
        다음 주 금요일 다음 날. 「20일 전에는 받아야 해」 → need_by 19일(다른 결정과 함께).
        코드가 결정 종류 · 날짜 형식 · 1~90일 · 제안가 범위를 확인하고, 통과한 결정이 그대로 이후 관문의 정책이 된다.
        부르지 않거나 두 번 모두 검증에 실패하면 코드의 문자열 규칙(classify_rejection)으로 「거절」 처리된다."""
        if not ctx.is_family_reply:
            raise ToolException("오류: record_family_decision 은 가족 답장(family_reply) 이벤트에서만 부릅니다.")
        args = FamilyDecision(**kwargs).model_dump()
        sent = world.state["pending_family"].get(ctx.gate.item_id)
        stats = world.price_stats(ctx.gate.item_id)
        problems, until, need_by = checks.family_decision_problems(
            args, today=world.now.date(), sent_price=(sent or {}).get("final_price"), low_90d=stats["low_90d"],
            checks=judgment_checks())
        if problems:
            raise ToolException("오류: 가족 결정을 받지 않았습니다. " + " ".join(problems))
        reply = ctx.event.get("text", "")
        ctx.family_decision = checks.family_policy(
            args, until, need_by, reply, sent, world.now, budget_like=classify_rejection(reply) == "budget")
        f = ctx.family_decision
        out = f"가족 결정을 기록했습니다: {f['decision_label']}"
        if f.get("until"):
            out += f", {f['until'][:10]} 전까지 재알림 억제"
        if f.get("suggested_target") or f.get("condition_price"):
            out += f", {won(f.get('suggested_target') or f.get('condition_price'))} 이하면 " + (
                "결제 안내" if f["decision"] == "conditional" else "다시 알림")
        if f.get("need_by"):
            out += f", 받아야 하는 날 {f['need_by']}"
        return out + "."

    @tool(args_schema=StyleNote)
    def remember_style(note: str) -> str:
        """사용자가 이번 이벤트에서 가족 메시지를 문구 문제로 거절했거나 직접 고쳤을 때만 부른다.
        거절 사유나 원래 초안과 고친 문구의 차이에서 사용자가 바라는 문구 선호를 한 줄로 남긴다(예: 「존댓말 빼고 짧게」).
        다음 이벤트부터 가족 메시지 초안을 쓸 때 과제(user_style)로 주어진다. 문구 문제가 아닌 거절이면 부르지 않는다.
        코드가 길이 · 금지어(판단 지시) · 숫자 · 연락처 · 주소 패턴을 확인한다."""
        if ctx.is_family_reply:
            raise ToolException("오류: remember_style 은 가족 답장 이벤트에서 쓰지 않습니다.")
        if not ctx.message_feedback:
            raise ToolException("오류: 이번 이벤트에서 사용자가 가족 메시지를 거절하거나 고친 적이 없습니다. "
                                "근거 없는 선호를 남기지 않습니다.")
        if judgment_checks() and (problems := checks.style_note_problems(note)):
            raise ToolException("오류: 문구 선호를 남기지 않았습니다. " + " ".join(problems))
        note = " ".join(note.split())
        entry = {"note": note, "at": fmt_time(world.now), "event_id": ctx.event.get("id"),
                 "source": ctx.message_feedback[-1]["type"]}
        ctx.style_note = entry
        if not style_memory():  # 결함본 시험 전용: 저장하지 않음
            return "문구 선호 기억이 꺼져 있어 저장하지 않았습니다."
        notes = [n for n in world.state.setdefault("user_style", []) if n["note"] != note] + [entry]
        world.state["user_style"] = notes[-STYLE_MAX_NOTES:]
        return f"문구 선호를 기억했습니다: 「{note}」. 다음 가족 메시지 초안부터 반영합니다."

    def _require_card(name: str, args: dict) -> dict:
        """도구 본문의 마지막 확인(사람이 인자를 고친 경우 포함)."""
        if ctx.card is None or ctx.card["decision"] != "buy_now":
            raise ToolException("오류: 지금 사기 카드가 없어 실행하지 않았습니다.")
        if problem := _arg_problem(ctx, name, args, ctx.card):
            raise ToolException("오류: " + problem)
        return ctx.card

    @tool
    def register_sale_end_ics(item_id: str, title: str, sale_end_date: str) -> str:
        """[사용자 승인 필요] 세일 · 쿠폰 종료일을 캘린더 파일(.ics)로 등록한다. 지금 사기 카드에 sale_end 가 있고 오늘 이후일 때만.
        sale_end_date 는 카드의 sale_end 그대로(YYYY-MM-DD). 실제 캘린더에는 넣지 않고 outbox 에 남긴다.
        사용자가 거절하면 등록하지 않음으로만 기록하고 다시 부르지 않는다."""
        card = _require_card("register_sale_end_ics", {"item_id": item_id, "sale_end_date": sale_end_date})
        uid = ics_uid(ctx.file_stem())
        desc = (f"결제 예상가 {won(card['final_price'])} · 판매처 {card['seller']} · "
                f"세일 · 쿠폰 종료 {card['sale_end']}")
        ics = build_ics(uid, world.now, parse_date(sale_end_date), title, desc)
        ctx.outbox.mkdir(parents=True, exist_ok=True)
        path = ctx.outbox / f"{ctx.file_stem()}-sale-end.ics"
        path.write_bytes(ics.encode("utf-8"))
        ctx.written.append(str(path))
        ctx.calendar = {"uid": uid, "sale_end": sale_end_date, "title": title, "file": path.name,
                        "event_id": ctx.event["id"], "at": fmt_time(world.now)}
        return f"등록 파일을 남겼습니다: {path.name}"

    @tool
    def send_family_message(recipient: str, message: str) -> str:
        """[사용자 승인 필요] 가족(recipient 는 프로필 family_recipient 그대로)에게 구매 상의 메시지를 보낸다.
        지금 사기 카드가 성공한 뒤, 가족이 아직 동의하지 않았을 때만 부른다. 실제로 보내지 않고 outbox 에 남긴다.
        승인 · 거절은 사용자 본인이 한다(가족의 답이 아님). 사용자가 거절하면 「보내지 않음」으로 끝난다.
        거절 사유가 문구 문제(말투 · 표현 등)면 문구를 고쳐 한 번만 다시 부를 수 있다(같은 문구는 코드가 막음).
        가족의 답은 나중에 family_reply 이벤트로 들어온다."""
        _require_card("send_family_message", {"recipient": recipient, "message": message})
        ctx.outbox.mkdir(parents=True, exist_ok=True)
        path = ctx.outbox / f"{ctx.file_stem()}-family-message.txt"
        path.write_text(f"받는 사람: {recipient}\n(실제 발송하지 않음 · 승인 기록용 파일)\n\n{message}\n",
                        encoding="utf-8")
        ctx.written.append(str(path))
        return f"메시지 파일을 남겼습니다: {path.name}"

    tools = [get_price_stats, get_coupon_observations, get_checkout_options, get_previous_alerts,
             get_user_profile, get_rejection_history, write_purchase_card, record_family_decision,
             remember_style, register_sale_end_ics, send_family_message]
    for t in tools:
        t.handle_tool_error = True
        t.handle_validation_error = _validation_message
    return tools


def _validation_message(e: Exception) -> str:
    """인자 형식 오류(예: 금액을 「40만 원」 문자열로)도 실행을 멈추지 않고 모델에 고칠 문장으로 돌려준다."""
    return f"오류: 인자 형식이 맞지 않아 실행하지 않았습니다. 금액은 원 단위 정수, 날짜는 YYYY-MM-DD 입니다. 자세히: {e}"[:800]
