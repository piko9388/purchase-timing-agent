"""API 키 없이 돌리는 오프라인 대역 모델.

LangChain 채팅 모델 인터페이스(BaseChatModel)를 따르고, 대화 기록을 보고 다음 도구 호출을
정해진 규칙으로 만든다. 목적은 Deep Agents 의 도구 호출 · 승인 중단 · 재개 · 검증 · 대체 경로를
키 없이 재현 가능하게 시험하는 것이다. 모델이 맡는 세 판단도 아래처럼 단순 규칙으로 흉내만 낸다.
이 규칙이 실제 LLM 의 판단 품질을 보여 주지는 않는다.

- 판매처: need_by 가 있으면 상한 이하이면서 제때 도착하는 후보 안에서, 그다음 선호(lowest_price 결제 예상가 최저 ·
  fast_delivery 도착 최단)로 고른다. 최저가가 아니거나 늦게 도착하면 tradeoff_note 를 도구 값으로 쓴다.
- 이력: 지난 알림 · 가족 답장 기록이 있으면 history_note 를 도구 값으로 쓴다.
- 가족 메시지 초안: 결제 예상가를 90일 평소 결제가(결제가끼리)와 견준다.
- 사용자가 가족 메시지를 문구 문제(말투 · 표현 등)로 거절하면 한 번만 고쳐 다시 묻는다.
- 가족 답장 해석: 답장 문장에서 금액(「41만 원」) · 날짜 표현(「이번 달」 · 「다음 달」 · 「다음 주 월급」 · 「20일 전」) ·
  허락 표현(「좋아」 · 「바로 사」)을 뽑고, 나머지는 gate.classify_rejection 의 문자열 규칙으로 거절 범주를 정한다.
"""

from __future__ import annotations

import json
import re
from datetime import date, timedelta
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from .checks import FOLLOWUP_CATEGORIES, default_budget_target, parse_won_amounts
from .gate import classify_rejection

READ_TOOLS = ("get_user_profile", "get_price_stats", "get_coupon_observations", "get_checkout_options",
              "get_previous_alerts", "get_rejection_history")
REJECTED_PREFIX = "User rejected the tool call"

_JSON_BLOCK = re.compile(r"```json\s*(\{.*?\})\s*```", re.S)
_REASON = re.compile(r"with reason:\s*(.*)\Z", re.S)
_DAY_BEFORE = re.compile(r"(\d{1,2})\s*일\s*(전|까지|안)")
_DAY_AFTER = re.compile(r"(?:(\d{1,2})\s*월\s*)?(\d{1,2})\s*일\s*(?:이후|뒤|부터)")
WORDING_WORDS = ("말투", "문구", "표현", "어색", "딱딱", "길어", "다시 써")
AGREE_WORDS = ("좋아", "사도 돼", "사도 되", "괜찮아", "그래", "오케이", "그걸로 사", "사자")
CONDITION_WORDS = ("이면", "밑이면", "이하면", "아래면", "까지만", "바로 사", "받으면")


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


def _history_note(prev: dict | None, rej: dict | None, final: int, consent: dict | None = None) -> str | None:
    parts = []
    if consent:
        label = "동의하셨습니다" if consent.get("decision") == "agree" else "조건부로 동의하셨습니다"
        s = f"지난번 가족이 「{consent.get('reason')}」라며 {label}"
        base = consent.get("last_notified_price") or consent.get("condition_price")
        if base and base != final:
            s += f". 오늘은 그 값({_won(base)})보다 {_won(abs(base - final))} {'낮습니다' if final < base else '높습니다'}."
        else:
            s += "."
        parts.append(s)
    if rej:
        target = rej.get("suggested_target")
        s = f"지난번 가족이 「{rej.get('reason')}」라며 미루셨습니다"
        if target:
            s += f"(그때 정한 제안가 {_won(target)})"
            s += (f". 오늘 {_won(final)}이라 그 제안가에 닿았습니다." if final <= target
                  else f". 오늘 {_won(final)}으로 아직 그 제안가보다 {_won(final - target)} 높습니다.")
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
    message = None
    if buy and task.get("mode") != "consented":
        name = stats["name"]
        until = f" {chosen['sale_end']}까지래요." if chosen.get("sale_end") else ""
        compare = (f"(90일 평소 결제가 {_won(usual_card)}보다 {_won(usual_card - final)} 낮아요)"
                   if usual_card and usual_card > final else "")
        message = f"{name}, {chosen['seller']}에서 {_won(final)}에 사려고 해요{compare}.{until} 괜찮을까요?"
    card = {
        "item_id": task["item_id"],
        "family_message": message,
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
                                      reads["get_rejection_history"].get("rejection"), final,
                                      reads["get_rejection_history"].get("consent")),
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


# ---- 가족 답장 해석(단순 규칙) ----
DEFAULT_DAYS = {"budget": 14, "not_needed": 30, "other": 7}


def _next_month_first(today: date) -> date:
    return (today.replace(day=1) + timedelta(days=32)).replace(day=1)


def _next_week_saturday(today: date) -> date:
    """「다음 주 월급」: 다음 주 금요일 다음 날."""
    monday = today + timedelta(days=7 - today.weekday())
    return monday + timedelta(days=5)


def _day_in_month(today: date, day: int, month: int | None = None) -> date:
    if month:
        year = today.year + (1 if month < today.month else 0)
        return date(year, month, day)
    return today.replace(day=day) if day >= today.day else _next_month_first(today).replace(day=day)


def interpret_reply(text: str, today: date, sent_price: int) -> dict:
    """가족 답장 문장 → record_family_decision 인자. 금액 · 날짜 · 허락 표현만 뽑는 단순 해석이다."""
    amounts = [a for a in parse_won_amounts(text) if 0 < a < sent_price]
    need_by = None
    if (m := _DAY_BEFORE.search(text)) and "받" in text:
        day = _day_in_month(today, int(m.group(1)))
        need_by = (day - timedelta(days=1)) if m.group(2) == "전" else day
    nb = need_by.isoformat() if need_by else None
    waiting = any(w in text for w in ("다음 달", "다음달", "보너스", "월급", "이번 달", "이번달", "이후", "부터"))
    refusing = classify_rejection(text) in ("budget", "not_needed") or any(w in text for w in ("안 돼", "안돼", "말자"))
    agreeing = any(w in text for w in AGREE_WORDS)
    conditional = any(w in text for w in CONDITION_WORDS)

    if not waiting and not refusing and (amounts or need_by) and (agreeing or conditional or need_by):
        cond = []
        if amounts:
            cond.append(f"{_won(amounts[0])} 이하")
        if nb:
            cond.append(f"{nb} 까지 도착")
        return {"decision": "conditional", "suppress_until": None, "retarget_price": amounts[0] if amounts else None,
                "need_by": nb, "note": f"{' · '.join(cond)}이면 사도 된다는 조건부 동의로 읽었습니다."}
    if agreeing and not waiting and not refusing and not amounts:
        return {"decision": "agree", "suppress_until": None, "retarget_price": None, "need_by": nb,
                "note": "그대로 사도 된다는 동의로 읽었습니다."}
    target = amounts[0] if amounts else None
    after = _DAY_AFTER.search(text)
    if "다음 주" in text and "월급" in text:
        until, decision, why = _next_week_saturday(today), "wait_until", "다음 주 월급 뒤(다음 주 금요일 다음 날)"
    elif "다음 달" in text or "다음달" in text:
        until, decision, why = _next_month_first(today), "wait_until", "다음 달"
    elif "이번 달" in text or "이번달" in text:
        until, decision, why = _next_month_first(today), "reject", "이번 달은 안 된다(그 달 말일 다음 날까지)"
    elif after:
        until = _day_in_month(today, int(after.group(2)), int(after.group(1)) if after.group(1) else None)
        decision, why = "wait_until", f"{until.isoformat()} 이후"
    else:
        category = "budget" if amounts else classify_rejection(text)
        until = today + timedelta(days=DEFAULT_DAYS.get(category, 7))
        decision, why = "reject", f"「{FOLLOWUP_CATEGORIES.get(category, category)}」 거절"
        if category == "budget" and target is None:
            target = default_budget_target(sent_price)
    return {"decision": decision, "suppress_until": until.isoformat(), "retarget_price": target, "need_by": nb,
            "note": f"{why}로 읽었습니다" + (f". 그 전이라도 {_won(target)} 이하면 다시 알립니다." if target else ".")}


def rewrite_message(message: str) -> str:
    """사용자가 문구 문제로 거절한 가족 메시지를 한 번 고쳐 쓴다(대역 모델: 짧고 부드럽게)."""
    head = message.split("(")[0].split(".")[0].strip()
    return f"{head}. 어때요?"


def _user_rejection_reason(m: ToolMessage) -> str | None:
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

    def decision_args(self, text: str, task: dict, reads: dict) -> dict:
        """시험이 바꿔 끼울 수 있게 한 겹 둔다."""
        today = date.fromisoformat(task.get("today") or str(task["event"]["at"])[:10])
        sent = task.get("sent_message") or {}
        return interpret_reply(text, today, sent.get("final_price") or 10 ** 9)

    def _family_reply(self, task: dict, tail: list, calls_made: list, n: int) -> AIMessage:
        item = task.get("item_id")
        if not calls_made:
            return AIMessage(content="", tool_calls=[
                {"name": name, "args": {"item_id": item}, "id": f"call-{n + i}"}
                for i, name in enumerate(("get_price_stats", "get_rejection_history"))])
        results = [m for m in tail if isinstance(m, ToolMessage) and m.name == "record_family_decision"]
        reads = {m.name: m for m in tail if isinstance(m, ToolMessage)}
        if (not results or results[-1].status == "error") and len(results) < 2:
            args = self.decision_args(task.get("family_reply") or "", task, reads)
            return AIMessage(content="", tool_calls=[{"name": "record_family_decision", "args": args, "id": f"call-{n}"}])
        last = results[-1]
        return AIMessage(content=("가족 답장을 기록했습니다: " if last.status != "error" else "가족 답장을 기록하지 못했습니다: ")
                         + str(last.content))

    def _next(self, messages: list[BaseMessage]) -> AIMessage:
        task, tail = _task(messages)
        item = task.get("item_id")
        calls_made = [tc for m in tail if isinstance(m, AIMessage) for tc in m.tool_calls]
        n = len(calls_made)
        if "family_reply" in task:
            return self._family_reply(task, tail, calls_made, n)
        results = {m.name: m for m in tail if isinstance(m, ToolMessage)}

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
        consented = task.get("mode") == "consented"
        if card["decision"] == "buy_now" and not asked & {"register_sale_end_ics", "send_family_message"}:
            name = reads["get_price_stats"]["name"]
            today = str(task.get("today") or (task.get("event") or {}).get("at", ""))[:10]
            calls = []
            if card.get("sale_end") and card["sale_end"] >= today:
                calls.append({"name": "register_sale_end_ics", "id": f"call-{n}", "args": {
                    "item_id": item, "title": f"{name} 세일 종료({card['seller']})",
                    "sale_end_date": card["sale_end"]}})
            if not consented:
                calls.append({"name": "send_family_message", "id": f"call-{n + 1}", "args": {
                    "recipient": reads["get_user_profile"].get("family_recipient", "가족"),
                    "message": card.get("family_message") or f"{name}, {card['seller']}에서 {_won(card['final_price'])}에 "
                                                              f"사려고 해요. 괜찮을까요?"}})
            if calls:
                return AIMessage(content="", tool_calls=calls)

        # 사용자가 가족 메시지를 문구 문제로 거절했으면 한 번만 고쳐 다시 묻는다
        sends = [m for m in tail if isinstance(m, ToolMessage) and m.name == "send_family_message"]
        send_calls = [tc for tc in calls_made if tc["name"] == "send_family_message"]
        if len(sends) == 1 and len(send_calls) == 1:
            why = _user_rejection_reason(sends[0])
            if why is not None and any(w in why for w in WORDING_WORDS):
                return AIMessage(content="", tool_calls=[{"name": "send_family_message", "id": f"call-{n}", "args": {
                    "recipient": send_calls[0]["args"]["recipient"],
                    "message": rewrite_message(send_calls[0]["args"]["message"])}}])

        outcome = []
        for tname in ("register_sale_end_ics", "send_family_message"):
            if tname in results:
                m = results[tname]
                state = ("사용자 거절 · 보내지 않음" if _user_rejection_reason(m) is not None
                         else "오류" if m.status == "error" else "완료")
                outcome.append(f"{tname}: {state}")
        verdict = "지금 사기" if card["decision"] == "buy_now" else "기다리기"
        return AIMessage(content=f"판단: {verdict} · {card['seller']} {_won(card['final_price'])}. "
                                 + (" / ".join(outcome) if outcome else "승인 행동 없음"))

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._next(messages))])
