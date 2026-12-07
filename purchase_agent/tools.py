"""② 판단에 주는 도구: 읽기 6개 · 쓰기 2개(구매 준비 한 장 · 거절 뒤 후속 조건) · 승인 필요 2개(.ics 등록 · 가족 메시지).

승인 필요 도구는 실제로 보내지 않고 outbox/ 에 파일로만 남긴다.
도구가 거부할 때는 ToolException 을 던져 실행 기록에 status=error 로 남긴다.
인자 형식이 틀려도(예: 금액을 문자열로) 예외로 멈추지 않고 오류 문장을 모델에 돌려준다.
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

from . import checks
from .config import LOCAL_TZ, judgment_checks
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
    family_rejection: str | None = None  # 이번 이벤트에서 사람이 가족 메시지를 거절한 사유(재개 전에 run_agent 가 채움)
    followup: dict | None = None  # 검증을 통과한 모델 제안 후속 조건(억제 정책 모양)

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
        "get_previous_alerts 의 previous_alert 나 get_rejection_history 의 rejection 이 있으면 필수, 없으면 null. "
        "지난번 알림 · 거절과 오늘이 어떻게 이어지는지 1~2문장(예: 지난번 예산 초과로 미루셨고 오늘 그때 정한 제안가에 닿음). "
        "금액은 도구 값이나 두 도구 값의 차이만"))


class FollowupProposal(BaseModel):
    """가족이 구매 메시지를 거절했을 때, 사유 문장을 읽고 내는 후속 조건."""

    reason_category: str = Field(description=(
        "사유 범주 하나: budget(값 · 예산 부담) · not_needed(지금은 필요 없음) · "
        "wait_until(특정 시점 뒤에 다시, 예: 보너스 · 월급 뒤) · deadline(받아야 하는 날짜 조건) · other"))
    suppress_until: str = Field(description=(
        "이 날짜 0시 전까지 같은 물건 알림을 멈춘다. YYYY-MM-DD, 오늘 뒤 1~90일 안"))
    retarget_price: int | None = Field(default=None, description=(
        "억제 중이라도 결제 예상가가 이 값 이하로 내려오면 다시 알린다(원, 정수). 거절된 결제 예상가보다 낮고 "
        "90일 판매가 최저(get_price_stats 의 low_90d)의 70% 이상. 가격 조건이 없으면 null"))
    note: str = Field(description="사유 문장을 어떻게 읽었는지 한 문장(사람이 보는 기록)")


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


def _render_card(card: dict, option: dict, stats: dict, mode: str, need_by: str | None = None) -> str:
    title = "(정정)" if mode == "correction" else ""
    verdict = "지금 사기" if card["decision"] == "buy_now" else "기다리기"
    usual = stats["usual_price_90d"]
    usual_card = stats.get("usual_card_price_90d")
    low = stats["all_time_low"]
    lines = [
        f"# 구매 준비 한 장{title} — {stats['name']}",
        "",
        f"- 판단: **{verdict}**",
        f"- 권하는 판매처: {card['seller']} (받기까지 {option['delivery_days']}일, 도착 예정 {option.get('arrive_on') or '-'})",
        f"- 최종 결제 예상가: **{won(card['final_price'])}**",
    ]
    if need_by and option.get("arrive_on"):
        late = option["arrive_on"] > need_by
        lines.append(f"- 필요한 날짜 {need_by}: " + ("**도착 예정일이 이보다 늦습니다**" if late else "맞춰 받을 수 있습니다"))
    lines += ["", "## 적용 순서"]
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
    if card.get("tradeoff_note"):
        lines += ["", "## 값과 도착일", card["tradeoff_note"]]
    if card.get("history_note"):
        lines += ["", "## 지난 이력", card["history_note"]]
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
        """가족이 이전에 구매 메시지를 거절한 기록을 읽는다: reason(사람이 쓴 사유 문장) · category_label · until(억제 끝) ·
        suggested_target(제안 목표가) · source(model: 모델 제안 / fallback: 코드 규칙). rejection 이 있으면 history_note 를 써야 한다."""
        _check_item(item_id)
        data = {"rejection": world.state["rejections"].get(item_id)}
        ctx.evidence["get_rejection_history"] = data
        return _dump(data)

    @tool(args_schema=PurchaseCard)
    def write_purchase_card(**kwargs) -> str:
        """구매 준비 한 장을 outbox 에 쓴다. 이 이벤트에서 한 번 성공하면 된다.

        코드가 확인하고 어긋나면 오류로 돌려준다(오류 문장을 읽고 고쳐 다시 부른다):
        - 판매처는 get_checkout_options 후보, 숫자 · sale_end 는 도구 값 그대로, buy_now 면 final_price ≤ buy_cap, wait 면 그 위.
        - 상한 이하 최저가가 아닌 곳을 고르면 tradeoff_note 필수. need_by 뒤 도착하는 곳이면 tradeoff_note 에 도착 예정일.
        - 지난 알림 · 거절 이력이 있으면 history_note 필수, 없으면 null. note 속 금액은 도구 값이나 그 차이만."""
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
                allowed=checks.card_reference_amounts(stats, all_options, cap, world.state, card["item_id"]))
        if problems:
            raise ToolException("오류: 카드를 쓰지 않았습니다. " + " ".join(problems))
        card["steps"] = option["steps"]
        card["delivery_days"] = option["delivery_days"]
        card["arrive_on"] = option.get("arrive_on")
        card["need_by"] = world.need_by()
        card["coupons_used"] = option["coupons_used"]
        card["mode"] = ctx.gate.mode
        ctx.card = card
        ctx.outbox.mkdir(parents=True, exist_ok=True)
        md = ctx.outbox / f"{ctx.file_stem()}-card.md"
        md.write_text(_render_card(card, option, stats, ctx.gate.mode, world.need_by()), encoding="utf-8")
        js = ctx.outbox / f"{ctx.file_stem()}-card.json"
        js.write_text(_dump(card), encoding="utf-8")
        ctx.written += [str(md), str(js)]
        return f"카드를 썼습니다: {md.name}"

    @tool(args_schema=FollowupProposal)
    def propose_followup(**kwargs) -> str:
        """가족이 send_family_message 를 거절한 뒤에만 부른다. 거절 사유 문장(도구 결과의 「with reason: ...」)을 읽고
        언제까지 알림을 멈출지(suppress_until), 어떤 값이면 그 전에라도 다시 알릴지(retarget_price)를 제안한다.

        예: 「40만 원 밑이면 바로 사」 → budget, retarget_price 400000. 「다음 달 보너스 들어오면」 → wait_until,
        suppress_until 다음 달 첫날. 「지금은 필요 없어」 → not_needed, 길게 · retarget_price null.
        코드가 범주 · 날짜 형식 · 1~90일 · 제안 목표가 범위를 확인하고, 통과한 제안이 그대로 이후 관문의 억제 정책이 된다.
        부르지 않거나 두 번 모두 검증에 실패하면 코드의 문자열 규칙(classify_rejection)으로 대체된다."""
        if ctx.family_rejection is None:
            raise ToolException("오류: 이번 이벤트에서 가족이 구매 메시지를 거절하지 않았습니다. "
                                "propose_followup 은 send_family_message 가 거절된 뒤에만 부릅니다.")
        if ctx.card is None:
            raise ToolException("오류: 검증을 통과한 카드가 없어 거절된 결제 예상가를 알 수 없습니다.")
        args = FollowupProposal(**kwargs).model_dump()
        stats = world.price_stats(ctx.gate.item_id)
        problems, until = checks.followup_problems(
            args, today=world.now.date(), rejected_price=ctx.card["final_price"], low_90d=stats["low_90d"],
            checks=judgment_checks())
        if problems:
            raise ToolException("오류: 후속 조건을 받지 않았습니다. " + " ".join(problems))
        ctx.followup = checks.followup_policy(args, until, ctx.family_rejection, ctx.card["final_price"], world.now)
        f = ctx.followup
        return (f"후속 조건을 기록했습니다: {f['category_label']}, {f['until']} 전까지 재알림 억제"
                + (f", 그 전이라도 {won(f['suggested_target'])} 이하면 다시 알림" if f["suggested_target"] else "") + ".")

    def _require_card(name: str, args: dict) -> dict:
        """도구 본문의 마지막 확인(사람이 인자를 고친 경우 포함)."""
        if ctx.card is None or ctx.card["decision"] != "buy_now":
            raise ToolException("오류: 지금 사기 카드가 없어 실행하지 않았습니다.")
        if problem := _arg_problem(ctx, name, args, ctx.card):
            raise ToolException("오류: " + problem)
        return ctx.card

    @tool
    def register_sale_end_ics(item_id: str, title: str, sale_end_date: str) -> str:
        """[사람 승인 필요] 세일 · 쿠폰 종료일을 캘린더 파일(.ics)로 등록한다. 지금 사기 카드에 sale_end 가 있고 오늘 이후일 때만.
        sale_end_date 는 카드의 sale_end 그대로(YYYY-MM-DD). 실제 캘린더에는 넣지 않고 outbox 에 남긴다.
        거절돼도 기록만 하고 후속 조건은 만들지 않는다."""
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
        """[사람 승인 필요] 가족(recipient 는 프로필 family_recipient 그대로)에게 구매 상의 메시지를 보낸다.
        지금 사기 카드가 성공한 뒤에만 부른다. 실제로 보내지 않고 outbox 에 남긴다.
        사람이 거절하면 결과에 「with reason: 사유」가 오고, 그때는 다시 부르지 말고 propose_followup 을 부른다."""
        _require_card("send_family_message", {"recipient": recipient})
        ctx.outbox.mkdir(parents=True, exist_ok=True)
        path = ctx.outbox / f"{ctx.file_stem()}-family-message.txt"
        path.write_text(f"받는 사람: {recipient}\n(실제 발송하지 않음 · 승인 기록용 파일)\n\n{message}\n",
                        encoding="utf-8")
        ctx.written.append(str(path))
        return f"메시지 파일을 남겼습니다: {path.name}"

    tools = [get_price_stats, get_coupon_observations, get_checkout_options, get_previous_alerts,
             get_user_profile, get_rejection_history, write_purchase_card, propose_followup,
             register_sale_end_ics, send_family_message]
    for t in tools:
        t.handle_tool_error = True
        t.handle_validation_error = _validation_message
    return tools


def _validation_message(e: Exception) -> str:
    """인자 형식 오류(예: 금액을 「40만 원」 문자열로)도 실행을 멈추지 않고 모델에 고칠 문장으로 돌려준다."""
    return f"오류: 인자 형식이 맞지 않아 실행하지 않았습니다. 금액은 원 단위 정수, 날짜는 YYYY-MM-DD 입니다. 자세히: {e}"[:800]
