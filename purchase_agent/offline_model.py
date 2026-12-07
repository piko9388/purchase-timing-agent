"""API 키 없이 돌리는 오프라인 대역 모델.

LangChain 채팅 모델 인터페이스(BaseChatModel)를 따르고, 대화 기록을 보고 다음 도구 호출을
정해진 규칙으로 만든다. 목적은 Deep Agents 의 도구 호출 · 승인 중단 · 재개 · 검증 · 대체 경로를
키 없이 재현 가능하게 시험하는 것이다. 모델이 맡는 세 판단도 아래처럼 단순 규칙으로 흉내만 낸다.
이 규칙이 실제 LLM 의 판단 품질을 보여 주지는 않는다.

- 판매처: need_by 가 있으면 상한 이하이면서 제때 도착하는 후보 안에서, 그다음 선호(lowest_price 결제 예상가 최저 ·
  fast_delivery 도착 최단)로 고른다. 최저가가 아니거나 늦게 도착하면 tradeoff_note 를 도구 값으로 쓴다.
- 이력: 지난 알림 · 거절 기록이 있으면 history_note 를 도구 값으로 쓴다.
- 거절 해석: 사유 문장에서 금액(「41만 원」)과 날짜 표현(「다음 달」 · 「20일 전」)을 뽑고, 나머지는
  gate.classify_rejection 의 문자열 규칙으로 범주를 정한다.
"""

from __future__ import annotations

import json
import re
from datetime import date, timedelta
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from .checks import FOLLOWUP_CATEGORIES, parse_won_amounts
from .gate import classify_rejection

READ_TOOLS = ("get_user_profile", "get_price_stats", "get_coupon_observations", "get_checkout_options",
              "get_previous_alerts", "get_rejection_history")
REJECTED_PREFIX = "User rejected the tool call"

_JSON_BLOCK = re.compile(r"```json\s*(\{.*?\})\s*```", re.S)
_REASON = re.compile(r"with reason:\s*(.*)\Z", re.S)
_DAY_BEFORE = re.compile(r"(\d{1,2})\s*일\s*(?:전|까지|안)")


def _won(n: int | None) -> str:
    return "-" if n is None else f"{n:,}원"


def _task(messages: list[BaseMessage]) -> tuple[dict, list[BaseMessage]]:
    """과제(JSON 블록이 든 첫 사람 메시지)와 그 뒤의 대화. 재촉 메시지는 JSON 이 없어 과제로 치지 않는다."""
    for i, m in enumerate(messages):
        if isinstance(m, HumanMessage):
            match = _JSON_BLOCK.search(str(m.content))
            if match:
                return json.loads(match.group(1)), messages[i + 1:]
    return {}, messages


def _pick(options: list[dict], pref: str) -> dict:
    if pref == "fast_delivery":
        return min(options, key=lambda o: (o["delivery_days"], o["final_price"]))
    return min(options, key=lambda o: (o["final_price"], o["delivery_days"]))


def _tradeoff_note(chosen: dict, within: list[dict], need_by: str | None) -> str | None:
    cheapest = min(within, key=lambda o: (o["final_price"], o["delivery_days"]))
    parts = []
    if chosen["final_price"] > cheapest["final_price"]:
        days = cheapest["delivery_days"] - chosen["delivery_days"]
        parts.append(f"상한 이하 최저가인 {cheapest['seller']}({_won(cheapest['final_price'])}, {cheapest['arrive_on']} 도착)보다 "
                     f"{_won(chosen['final_price'] - cheapest['final_price'])} 더 내고 "
                     + (f"{days}일 빨리 받습니다({chosen['arrive_on']} 도착)." if days > 0
                        else f"{chosen['arrive_on']}에 받습니다."))
    if need_by:
        if chosen["arrive_on"] > need_by:
            parts.append(f"도착 예정 {chosen['arrive_on']}은 필요한 날짜 {need_by}보다 늦습니다. 상한 이하에서 제때 받을 곳이 없습니다.")
        else:
            parts.append(f"필요한 날짜 {need_by} 전({chosen['arrive_on']})에 받습니다.")
    return " ".join(parts) or None


def _history_note(prev: dict | None, rej: dict | None, final: int) -> str | None:
    parts = []
    if rej:
        target = rej.get("suggested_target")
        s = f"지난번 가족이 「{rej.get('reason')}」라며 미루셨습니다"
        if target:
            s += f"(그때 정한 제안가 {_won(target)})"
            s += (f". 오늘 {_won(final)}이라 그 제안가에 닿았습니다." if final <= target
                  else f". 오늘 {_won(final)}로 아직 그 제안가보다 {_won(final - target)} 높습니다.")
        else:
            s += "."
        parts.append(s)
    if prev:
        shown = prev.get("final_price", prev.get("best"))
        s = f"지난 알림({str(prev.get('at'))[:10]}): {prev.get('seller')} {_won(shown)}"
        if shown and shown != final:
            s += f". 오늘은 그보다 {_won(abs(final - shown))} {'낮습니다' if final < shown else '높습니다'}."
        else:
            s += "."
        parts.append(s)
    return " ".join(parts) or None


def judge(task: dict, reads: dict[str, Any]) -> dict:
    """읽기 도구 결과로 카드 인자를 만든다."""
    profile = reads["get_user_profile"]
    stats = reads["get_price_stats"]
    checkout = reads["get_checkout_options"]
    options = checkout["options"]
    cap = checkout.get("buy_cap")
    need_by = checkout.get("need_by")
    pref = profile.get("preference", "lowest_price")
    within = [o for o in options if cap is None or o["final_price"] <= cap]
    tradeoff = None
    if within:
        on_time = [o for o in within if not need_by or o["arrive_on"] <= need_by]
        chosen = _pick(on_time or within, pref)
        tradeoff = _tradeoff_note(chosen, within, need_by)
    else:
        chosen = _pick(options, pref)
    label = "빨리 받기" if pref == "fast_delivery" else "최저가 우선"
    why = (f"기본 성향 「{label}」에서 출발해 상한 이하 후보를 저울질했습니다. 권하는 곳: {chosen['seller']}"
           f"({_won(chosen['final_price'])}, {chosen['delivery_days']}일).")
    final = chosen["final_price"]
    buy = cap is None or final <= cap
    usual = stats["usual_price_90d"]
    usual_card = stats.get("usual_card_price_90d")
    if buy:
        why += f" 지금 사기 상한(min(목표가, 예산)) {_won(cap)} 이하"
        if usual_card:
            why += f"이고 90일 평소 결제가 {_won(usual_card)}보다 {_won(usual_card - final)} 낮아"
        why += " 지금 사기를 권합니다."
    else:
        why += f" 지금 사기 상한(min(목표가, 예산)) {_won(cap)}보다 {_won(final - cap)} 높아 기다리기를 권합니다."
    card = {
        "item_id": task["item_id"],
        "decision": "buy_now" if buy else "wait",
        "seller": chosen["seller"],
        "final_price": final,
        "usual_price_90d": usual,
        "all_time_low": stats["all_time_low"],
        "reason": why,
        "sale_end": chosen.get("sale_end"),
        "suggested_target": None if buy else cap,
        "correction_note": None,
        "tradeoff_note": tradeoff if buy else None,
        "history_note": _history_note(reads["get_previous_alerts"].get("previous_alert"),
                                      reads["get_rejection_history"].get("rejection"), final),
    }
    if task.get("mode") == "correction":
        prev = task.get("previous_alert") or {}
        problems = "; ".join(task.get("basis_problems") or [])
        shown = prev.get("final_price", prev.get("best"))
        card["correction_note"] = (
            f"지난 알림({prev.get('at')}, {prev.get('seller')} {_won(shown)})의 근거가 깨졌습니다: {problems}. "
            f"지금 자료로 다시 계산하면 {chosen['seller']} {_won(final)}입니다."
        )
    return card


# ---- 거절 사유 해석(단순 규칙) ----
DEFAULT_DAYS = {"budget": 14, "not_needed": 30, "other": 7}


def _next_month_first(today: date) -> date:
    return (today.replace(day=1) + timedelta(days=32)).replace(day=1)


def interpret_rejection(reason: str, today: date, rejected_price: int) -> dict:
    """사유 문장 → propose_followup 인자. 금액 · 날짜 표현만 뽑는 단순 해석이다."""
    amounts = [a for a in parse_won_amounts(reason) if 0 < a < rejected_price]
    base = classify_rejection(reason)
    day_before = _DAY_BEFORE.search(reason)
    if day_before and "받" in reason:
        day = int(day_before.group(1))
        need = today.replace(day=day) if day >= today.day else _next_month_first(today).replace(day=day)
        return {"reason_category": "deadline", "suppress_until": (today + timedelta(days=1)).isoformat(),
                "retarget_price": amounts[0] if amounts else None,
                "note": f"{need.month}월 {need.day}일 전에 받아야 한다는 조건으로 읽었습니다. 하루 뒤 더 빠른 곳을 다시 봅니다."}
    if "다음 달" in reason or "다음달" in reason:
        until = _next_month_first(today)
        return {"reason_category": "wait_until", "suppress_until": until.isoformat(),
                "retarget_price": amounts[0] if amounts else None,
                "note": f"다음 달({until.isoformat()})부터 다시 보자는 뜻으로 읽었습니다"
                        + (f". 그 전이라도 {_won(amounts[0])} 이하면 알립니다." if amounts else ".")}
    category = "budget" if amounts else base
    target = amounts[0] if amounts else None
    if target is None and category == "budget":
        target = (int(rejected_price * 0.95) // 10000) * 10000 or None
    return {"reason_category": category,
            "suppress_until": (today + timedelta(days=DEFAULT_DAYS.get(category, 7))).isoformat(),
            "retarget_price": target if category in ("budget", "other") else None,
            "note": f"사유를 「{FOLLOWUP_CATEGORIES.get(category, category)}」 범주로 읽었습니다"
                    + (f". {_won(target)} 이하면 다시 알립니다." if target else ".")}


def _rejection_reason(m: ToolMessage) -> str | None:
    text = str(m.content)
    if m.status != "error" or not text.startswith(REJECTED_PREFIX):
        return None
    match = _REASON.search(text)
    return match.group(1).strip() if match else ""


LAST_BOUND_TOOLS: list[str] = []  # 마지막으로 모델에 제시된 도구 이름(시험이 읽는다)


class OfflinePolicyModel(BaseChatModel):
    """정해진 규칙으로 도구 호출 메시지를 돌려주는 가짜 채팅 모델."""

    @property
    def _llm_type(self) -> str:
        return "offline-policy"

    def bind_tools(self, tools, **kwargs):  # 판단에는 쓰지 않고, 시험용으로 받은 이름만 남긴다
        LAST_BOUND_TOOLS[:] = [getattr(t, "name", None) or (t.get("name") if isinstance(t, dict) else str(t))
                               for t in tools]
        return self

    def followup_args(self, reason: str, task: dict, card: dict, reads: dict) -> dict:
        """시험이 바꿔 끼울 수 있게 한 겹 둔다."""
        today = date.fromisoformat(task.get("today") or str(task["event"]["at"])[:10])
        return interpret_rejection(reason, today, card["final_price"])

    def _next(self, messages: list[BaseMessage]) -> AIMessage:
        task, tail = _task(messages)
        item = task.get("item_id")
        calls_made = [tc for m in tail if isinstance(m, AIMessage) for tc in m.tool_calls]
        results = {m.name: m for m in tail if isinstance(m, ToolMessage)}
        n = len(calls_made)

        if not any(tc["name"] in READ_TOOLS for tc in calls_made):
            return AIMessage(content="", tool_calls=[
                {"name": name, "args": {} if name == "get_user_profile" else {"item_id": item},
                 "id": f"call-{n + i}"} for i, name in enumerate(READ_TOOLS)])

        reads = {name: json.loads(results[name].content) for name in READ_TOOLS}
        write_calls = [tc for tc in calls_made if tc["name"] == "write_purchase_card"]
        write_result = results.get("write_purchase_card")
        if not write_calls or (str(write_result.content).startswith("오류") and len(write_calls) < 2):
            card = judge(task, reads)
            return AIMessage(content="", tool_calls=[{"name": "write_purchase_card", "args": card, "id": f"call-{n}"}])
        if str(write_result.content).startswith("오류"):
            return AIMessage(content=f"카드를 쓰지 못했습니다: {write_result.content}")

        card = write_calls[-1]["args"]
        asked = {tc["name"] for tc in calls_made}
        if card["decision"] == "buy_now" and not asked & {"register_sale_end_ics", "send_family_message"}:
            name = reads["get_price_stats"]["name"]
            today = str(task.get("today") or (task.get("event") or {}).get("at", ""))[:10]
            calls = []
            if card.get("sale_end") and card["sale_end"] >= today:
                calls.append({"name": "register_sale_end_ics", "id": f"call-{n}", "args": {
                    "item_id": item, "title": f"{name} 세일 종료({card['seller']})",
                    "sale_end_date": card["sale_end"]}})
            until = f" {card['sale_end']}까지래요." if card.get("sale_end") else ""
            calls.append({"name": "send_family_message", "id": f"call-{n + 1}", "args": {
                "recipient": reads["get_user_profile"].get("family_recipient", "가족"),
                "message": f"{name}, {card['seller']}에서 {_won(card['final_price'])}에 사려고 해요"
                           f"(90일 평소가 {_won(card['usual_price_90d'])}).{until} 괜찮을까요?"}})
            return AIMessage(content="", tool_calls=calls)

        # 가족이 거절했으면 사유 문장을 읽고 후속 조건을 제안한다(검증 실패 시 한 번 더)
        family = results.get("send_family_message")
        reason = _rejection_reason(family) if family is not None else None
        tries = [tc for tc in calls_made if tc["name"] == "propose_followup"]
        done = results.get("propose_followup") is not None and results["propose_followup"].status != "error"
        if reason is not None and not done and len(tries) < 2:
            args = self.followup_args(reason, task, card, reads)
            return AIMessage(content="", tool_calls=[{"name": "propose_followup", "args": args, "id": f"call-{n}"}])

        outcome = []
        for tname in ("register_sale_end_ics", "send_family_message", "propose_followup"):
            if tname in results:
                m = results[tname]
                outcome.append(f"{tname}: {'거절 · 오류' if m.status == 'error' else '완료'}")
        verdict = "지금 사기" if card["decision"] == "buy_now" else "기다리기"
        return AIMessage(content=f"판단: {verdict} · {card['seller']} {_won(card['final_price'])}. "
                                 + (" / ".join(outcome) if outcome else "승인 행동 없음"))

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._next(messages))])
