"""API 키 없이 돌리는 오프라인 대역 모델.

LangChain 채팅 모델 인터페이스(BaseChatModel)를 따르고, 대화 기록을 보고 다음 도구 호출을
정해진 규칙으로 만든다. 실제 LLM 의 판단을 흉내 내는 것이 목적이 아니라, Deep Agents 의
도구 호출 · 승인 중단 · 재개 경로를 키 없이 재현 가능하게 시험하려는 것이다.
판단 규칙: 선호가 lowest_price 면 결제 예상가 최저, fast_delivery 면 상한(buy_cap = min(목표가, 예산)) 이하
후보 중 배송이 가장 빠른 곳. 지금 사기는 고른 판매처의 결제 예상가가 상한 이하일 때.
"""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

READ_TOOLS = ("get_user_profile", "get_price_stats", "get_coupon_observations", "get_checkout_options",
              "get_previous_alerts", "get_rejection_history")

_JSON_BLOCK = re.compile(r"```json\s*(\{.*?\})\s*```", re.S)


def _won(n: int | None) -> str:
    return "-" if n is None else f"{n:,}원"


def _task(messages: list[BaseMessage]) -> tuple[dict, list[BaseMessage]]:
    idx = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
    match = _JSON_BLOCK.search(str(messages[idx].content))
    return (json.loads(match.group(1)) if match else {}), messages[idx + 1:]


def judge(task: dict, reads: dict[str, Any]) -> dict:
    """읽기 도구 결과로 카드 인자를 만든다."""
    profile = reads["get_user_profile"]
    stats = reads["get_price_stats"]
    checkout = reads["get_checkout_options"]
    options = checkout["options"]
    target = checkout.get("buy_cap")
    pref = profile.get("preference", "lowest_price")
    if pref == "fast_delivery":
        within = [o for o in options if target is None or o["final_price"] <= target]
        chosen = min(within or options, key=lambda o: (o["delivery_days"], o["final_price"]))
        why = (f"선호가 「빨리 받기」여서 상한 이하 후보 중 가장 빨리 받는 곳을 골랐습니다: "
               f"{chosen['seller']}, {chosen['delivery_days']}일, {_won(chosen['final_price'])}.")
    else:
        chosen = min(options, key=lambda o: (o["final_price"], o["delivery_days"]))
        why = (f"선호가 「최저가 우선」이어서 결제 예상가가 가장 낮은 곳을 골랐습니다: "
               f"{chosen['seller']}, {_won(chosen['final_price'])}, {chosen['delivery_days']}일.")
    final = chosen["final_price"]
    buy = target is None or final <= target
    usual = stats["usual_price_90d"]
    usual_card = stats.get("usual_card_price_90d")
    if buy:
        why += f" 지금 사기 상한(min(목표가, 예산)) {_won(target)} 이하"
        if usual_card:
            why += f"이고 90일 평소 결제가 {_won(usual_card)}보다 {_won(usual_card - final)} 낮아"
        why += " 지금 사기를 권합니다."
    else:
        why += f" 지금 사기 상한(min(목표가, 예산)) {_won(target)}보다 {_won(final - target)} 높아 기다리기를 권합니다."
    card = {
        "item_id": task["item_id"],
        "decision": "buy_now" if buy else "wait",
        "seller": chosen["seller"],
        "final_price": final,
        "usual_price_90d": usual,
        "all_time_low": stats["all_time_low"],
        "reason": why,
        "sale_end": chosen.get("sale_end"),
        "suggested_target": None if buy else target,
        "correction_note": None,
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
            today = str((task.get("event") or {}).get("at", ""))[:10]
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

        outcome = []
        for tname in ("register_sale_end_ics", "send_family_message"):
            if tname in results:
                m = results[tname]
                outcome.append(f"{tname}: {'거절됨' if m.status == 'error' else '완료'}")
        verdict = "지금 사기" if card["decision"] == "buy_now" else "기다리기"
        return AIMessage(content=f"판단: {verdict} · {card['seller']} {_won(card['final_price'])}. "
                                 + (" / ".join(outcome) if outcome else "승인 행동 없음"))

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._next(messages))])
