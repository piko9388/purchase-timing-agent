"""② 판단에 주는 도구: 읽기 6개 · 쓰기 1개(구매 준비 한 장) · 승인 필요 2개(.ics 등록 · 가족 메시지).

승인 필요 도구는 실제로 보내지 않고 outbox/ 에 파일로만 남긴다.
도구가 거부할 때는 ToolException 을 던져 실행 기록에 status=error 로 남긴다.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import ToolException, tool
from pydantic import BaseModel, Field

from .config import LOCAL_TZ
from .gate import GateResult
from .world import World, parse_date, won

APPROVAL_TOOLS = ("register_sale_end_ics", "send_family_message")
REJECTED_PREFIX = "User rejected the tool call"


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
        description="buy_now: 지금 사기(결제 예상가 ≤ buy_cap) / wait: 기다리기(결제 예상가 > buy_cap)")
    seller: str = Field(description="권하는 판매처(get_checkout_options 의 seller)")
    final_price: int = Field(description="그 판매처의 최종 결제 예상가(get_checkout_options 의 final_price)")
    usual_price_90d: int = Field(description="get_price_stats 의 usual_price_90d")
    all_time_low: int = Field(description="get_price_stats 의 all_time_low")
    reason: str = Field(description="판단 이유 2~3문장. 프로필 선호와 근거 수치를 밝힌다")
    sale_end: str | None = Field(default=None, description="그 판매처 후보의 sale_end(get_checkout_options), 없으면 null")
    suggested_target: int | None = Field(default=None, description="기다리기일 때 제안하는 목표가, 없으면 null")
    correction_note: str | None = Field(default=None, description="정정일 때: 이전 알림과 무엇이 달라졌는지")


# ---- 승인 도구 선행 조건 ----
def _verified_card_args(messages: list) -> dict | None:
    """대화 기록에서 검증을 통과한(status 가 error 가 아닌) 마지막 카드 쓰기 호출의 인자."""
    ok_ids = [m.tool_call_id for m in messages
              if isinstance(m, ToolMessage) and m.name == "write_purchase_card" and m.status != "error"]
    if not ok_ids:
        return None
    for m in messages:
        if isinstance(m, AIMessage):
            for tc in m.tool_calls:
                if tc["id"] == ok_ids[-1]:
                    return tc["args"]
    return None


def approval_problem(ctx: EventContext, name: str, args: dict, messages: list, call_id: str | None) -> str | None:
    """승인 도구를 사람에게 묻기 전에 확인한다. 문제가 있으면 사유(묻지 않고 즉시 거부), 없으면 None.

    대화 기록(이번 도구 단계 이전)만 보고 정하므로, 승인 중단 뒤 재개할 때도 같은 답을 낸다.
    """
    rejected_before = [m for m in messages if isinstance(m, ToolMessage) and m.name == name
                       and m.status == "error" and str(m.content).startswith(REJECTED_PREFIX)
                       and m.tool_call_id != call_id]
    if rejected_before:
        return f"{name} 는 이번 이벤트에서 사람이 이미 거절했습니다. 다시 부르지 마십시오."
    card = _verified_card_args(messages)
    if card is None:
        return "검증을 통과한 구매 준비 카드가 아직 없습니다. write_purchase_card 가 성공한 뒤에만 부를 수 있습니다."
    if card.get("decision") != "buy_now":
        return "카드 판단이 기다리기(wait)입니다. 승인 도구는 지금 사기(buy_now)일 때만 부릅니다."
    return _arg_problem(ctx, name, args, card)


def _arg_problem(ctx: EventContext, name: str, args: dict, card: dict) -> str | None:
    if name == "send_family_message":
        want = ctx.world.profile.get("family_recipient")
        if not want or args.get("recipient") != want:
            return f"받는 사람은 프로필 family_recipient({want})여야 합니다(받은 값 {args.get('recipient')!r})."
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


def _render_card(card: dict, option: dict, stats: dict, mode: str) -> str:
    title = "(정정)" if mode == "correction" else ""
    verdict = "지금 사기" if card["decision"] == "buy_now" else "기다리기"
    usual = stats["usual_price_90d"]
    usual_card = stats.get("usual_card_price_90d")
    low = stats["all_time_low"]
    lines = [
        f"# 구매 준비 한 장{title} — {stats['name']}",
        "",
        f"- 판단: **{verdict}**",
        f"- 권하는 판매처: {card['seller']} (받기까지 {option['delivery_days']}일)",
        f"- 최종 결제 예상가: **{won(card['final_price'])}**",
        "",
        "## 적용 순서",
    ]
    for i, s in enumerate(option["steps"], 1):
        if "discount" in s:
            lines.append(f"{i}. {s['step']}: -{won(s['discount'])} → {won(s['after'])}")
        else:
            lines.append(f"{i}. {s['step']}: {won(s['amount'])}")
    lines += ["", "## 근거"]
    if usual_card:
        lines.append(f"- 90일 평소 결제가(일별 최저 「판매가 - 보유 카드 상시 할인」의 중앙값, 쿠폰 제외) "
                     f"{won(usual_card)} 대비 {(card['final_price'] - usual_card) / usual_card * 100:+.1f}%")
    if usual:
        lines.append(f"- 90일 평소가(일별 최저 판매가의 중앙값, 쿠폰 · 카드 반영 전): {won(usual)}")
    if low:
        lines.append(f"- 역대 최저 판매가(쿠폰 · 카드 반영 전): {won(low)}({stats['all_time_low_date']})")
    if stats.get("target_price"):
        lines.append(f"- 목표가 {won(stats['target_price'])} 대비 {card['final_price'] - stats['target_price']:+,}원")
    if stats.get("budget_max"):
        lines.append(f"- 예산 상한 {won(stats['budget_max'])} 대비 {card['final_price'] - stats['budget_max']:+,}원")
    if card.get("sale_end"):
        lines.append(f"- 세일 · 쿠폰 종료(둘 중 이른 날): {card['sale_end']}")
    if card.get("suggested_target"):
        lines.append(f"- 제안 목표가: {won(card['suggested_target'])}")
    lines += ["", "## 이유", card["reason"]]
    if card.get("correction_note"):
        lines += ["", "## 정정", card["correction_note"]]
    return "\n".join(lines) + "\n"


def make_tools(ctx: EventContext) -> list:
    world = ctx.world

    def _check_item(item_id: str) -> None:
        if item_id != ctx.gate.item_id:
            raise ToolException(f"오류: 이번 판단 대상은 {ctx.gate.item_id} 입니다(받은 값 {item_id}).")

    @tool
    def get_price_stats(item_id: str) -> str:
        """물건의 90일 평소가 · 역대 최저 · 목표가 · 예산 · 지금 사기 상한(buy_cap) · 판매처별 현재가(쿠폰 · 카드 반영 전)를 읽는다."""
        _check_item(item_id)
        data = world.price_stats(item_id)
        ctx.evidence["get_price_stats"] = data
        return _dump(data)

    @tool
    def get_coupon_observations(item_id: str) -> str:
        """7일 안에 관찰한 쿠폰가와, 오래됨 · 세일 종료로 판단에서 뺀 관찰을 읽는다."""
        _check_item(item_id)
        data = world.coupon_view(item_id, ctx.excluded)
        ctx.evidence["get_coupon_observations"] = data
        return _dump(data)

    @tool
    def get_checkout_options(item_id: str) -> str:
        """판매처마다 판매가 → 쿠폰 → 카드 순서로 적용한 최종 결제 예상가 · 배송일 · 세일 종료일과, 후보에서 뺀 판매처를 읽는다."""
        _check_item(item_id)
        options, dropped = world.candidate_view(item_id, ctx.excluded)
        ctx.evidence["get_checkout_options"] = options
        ctx.evidence["dropped_sellers"] = dropped
        return _dump({"buy_cap": world.cap(item_id), "options": options, "dropped_sellers": dropped})

    @tool
    def get_previous_alerts(item_id: str) -> str:
        """이 물건에 지난번에 보낸 알림(가격 · 판매처 · 근거 쿠폰)과 오늘 보낸 알림 열쇠를 읽는다."""
        _check_item(item_id)
        data = {"previous_alert": world.state["alerts"].get(item_id),
                "sent_keys_today": [k for k in world.state["sent_keys"]
                                    if k.startswith(item_id) and k.endswith(world.today)]}
        ctx.evidence["get_previous_alerts"] = data
        return _dump(data)

    @tool
    def get_user_profile() -> str:
        """사용자 프로필(선호 lowest_price/fast_delivery · 예산 상한 · 보유 카드 · 허용 판매처 · 가족 수신인)을 읽는다."""
        data = dict(world.profile)
        ctx.evidence["get_user_profile"] = data
        return _dump(data)

    @tool
    def get_rejection_history(item_id: str) -> str:
        """사용자가 이전에 승인을 거절한 사유와 억제 기간 · 제안 목표가를 읽는다."""
        _check_item(item_id)
        data = {"rejection": world.state["rejections"].get(item_id)}
        ctx.evidence["get_rejection_history"] = data
        return _dump(data)

    @tool(args_schema=PurchaseCard)
    def write_purchase_card(**kwargs) -> str:
        """구매 준비 한 장을 outbox 에 쓴다. 숫자 · 판매처 · 결정이 계산 값과 어긋나면 거부(오류)한다."""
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
        if problems:
            raise ToolException("오류: 카드를 쓰지 않았습니다. " + " ".join(problems))
        card["steps"] = option["steps"]
        card["delivery_days"] = option["delivery_days"]
        card["coupons_used"] = option["coupons_used"]
        card["mode"] = ctx.gate.mode
        ctx.card = card
        ctx.outbox.mkdir(parents=True, exist_ok=True)
        md = ctx.outbox / f"{ctx.file_stem()}-card.md"
        md.write_text(_render_card(card, option, stats, ctx.gate.mode), encoding="utf-8")
        js = ctx.outbox / f"{ctx.file_stem()}-card.json"
        js.write_text(_dump(card), encoding="utf-8")
        ctx.written += [str(md), str(js)]
        return f"카드를 썼습니다: {md.name}"

    def _require_card(name: str, args: dict) -> dict:
        """도구 본문의 마지막 확인(사람이 인자를 고친 경우 포함)."""
        if ctx.card is None or ctx.card["decision"] != "buy_now":
            raise ToolException("오류: 지금 사기 카드가 없어 실행하지 않았습니다.")
        if problem := _arg_problem(ctx, name, args, ctx.card):
            raise ToolException("오류: " + problem)
        return ctx.card

    @tool
    def register_sale_end_ics(item_id: str, title: str, sale_end_date: str) -> str:
        """[사람 승인 필요] 세일 · 쿠폰 종료일(카드의 sale_end)을 캘린더 파일(.ics)로 등록한다. 실제 캘린더에는 넣지 않고 outbox 에 남긴다."""
        card = _require_card("register_sale_end_ics", {"item_id": item_id, "sale_end_date": sale_end_date})
        uid = f"{ctx.file_stem()}-sale-end@purchase-agent.local"
        desc = (f"결제 예상가 {won(card['final_price'])} · 판매처 {card['seller']} · "
                f"세일 · 쿠폰 종료 {card['sale_end']}")
        ics = build_ics(uid, world.now, parse_date(sale_end_date), title, desc)
        ctx.outbox.mkdir(parents=True, exist_ok=True)
        path = ctx.outbox / f"{ctx.file_stem()}-sale-end.ics"
        path.write_bytes(ics.encode("utf-8"))
        ctx.written.append(str(path))
        return f"등록 파일을 남겼습니다: {path.name}"

    @tool
    def send_family_message(recipient: str, message: str) -> str:
        """[사람 승인 필요] 가족(프로필 family_recipient)에게 구매 상의 메시지를 보낸다. 실제로 보내지 않고 outbox 에 남긴다."""
        _require_card("send_family_message", {"recipient": recipient})
        ctx.outbox.mkdir(parents=True, exist_ok=True)
        path = ctx.outbox / f"{ctx.file_stem()}-family-message.txt"
        path.write_text(f"받는 사람: {recipient}\n(실제 발송하지 않음 · 승인 기록용 파일)\n\n{message}\n",
                        encoding="utf-8")
        ctx.written.append(str(path))
        return f"메시지 파일을 남겼습니다: {path.name}"

    tools = [get_price_stats, get_coupon_observations, get_checkout_options, get_previous_alerts,
             get_user_profile, get_rejection_history, write_purchase_card, register_sale_end_ics,
             send_family_message]
    for t in tools:
        t.handle_tool_error = True
    return tools
