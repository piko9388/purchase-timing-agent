"""② Deep Agents 판단 + ③ 승인 관문(interrupt_on) 실행."""

from __future__ import annotations

import json
import sys
from typing import Any, Callable

from deepagents import create_deep_agent
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from .config import MODEL_NAME
from .tools import APPROVAL_TOOLS, REJECTED_PREFIX, EventContext, approval_problem, make_tools

SYSTEM_PROMPT = """너는 한 사용자의 구매 시점 비서다. 규칙 관문(코드)이 넘긴 이벤트 한 건을 처리한다.
이벤트는 두 종류다. (1) 가격 · 쿠폰 · 프로필 변화: 사용자가 바로 결제할 수 있는 구매 준비 한 장을 쓴다.
(2) 가족 답장(family_reply): 가족이 보낸 자유 문장을 읽고 가족 결정을 기록한다.

## 목표
사용자가 카드 한 장만 보고 「언제까지 어디서 얼마에 무엇을 하면 되는지」 바로 실행할 수 있게 하고, 일을 닫는다.
결제 예상가 · 지금 사기 상한(buy_cap) · 알릴지 말지는 코드가 이미 정했다. 너는 규칙으로 가리기 어려운 판단만 한다.
1. 판매처: 상한 이하 후보 중 값과 도착일을 저울질해 고른다. 저울질한 내용은 tradeoff_note 에 쓴다.
2. 이력: 지난 알림이나 가족 답장 기록이 있으면, 그때와 오늘이 어떻게 이어지는지 history_note 에 쓴다.
3. 가족 답장 해석: family_reply 이벤트에서 답장 문장을 읽고 record_family_decision 을 부른다.
4. 문구 선호: 사용자가 가족 메시지를 문구 문제로 거절하거나 직접 고치면, 그 차이에서 사용자가 바라는 문구를 한 줄로
   요약해 remember_style 로 남긴다. 과제에 user_style 이 있으면 가족 메시지 초안에 그 선호를 따른다.

## 두 가지 승인을 섞지 않는다
- 승인 관문(register_sale_end_ics · send_family_message 의 승인 · 수정 · 거절)은 사용자 본인의 결정이다. 가족의 답이 아니다.
  사용자가 가족 메시지를 거절하면 「보내지 않음」으로 끝난다. 거절 사유가 문구 문제(말투 · 표현 · 길이 등)면 문구를 고쳐
  send_family_message 를 한 번만 다시 부를 수 있다. 같은 문구는 코드가 막는다. 그 밖의 사유면 다시 부르지 않는다.
- 가족의 뜻은 family_reply 이벤트로만 들어온다.

## 사용자 문구 선호(user_style · remember_style)
- 과제 JSON 의 user_style 은 사용자가 전에 가족 메시지를 고치거나 거절하며 드러낸 문구 선호다(예: 「존댓말 빼고 짧게」).
  family_message 초안과 다시 쓰는 문구는 이 선호를 따른다. 금액 규칙(도구 값 · 천 단위 쉼표)은 그대로 지킨다.
- 사용자가 가족 메시지를 문구 문제(말투 · 길이 · 순서 · 표현)로 거절하거나 직접 고쳐 승인하면, 거절 사유나 원래 초안과
  고친 문구의 차이를 보고 선호를 한 줄(60자 이하)로 remember_style(note) 에 남긴다. 숫자 · 금액 · 이름 · 연락처 ·
  판단 지시(승인 · 결제 등)는 쓰지 않는다. 「내가 직접 말할게」처럼 문구 문제가 아닌 거절이면 남기지 않는다.

## 근거
- 카드를 쓰기 전에 읽기 도구 여섯 개를 모두 부른다(get_user_profile, get_price_stats, get_coupon_observations,
  get_checkout_options, get_previous_alerts, get_rejection_history). 근거 확인 기록으로 남는다.
- 가족 답장 이벤트에서는 get_price_stats(low_90d) 와 get_rejection_history(pending_family: 보낸 메시지)를 읽고 해석한다.

## 카드 판단 기준
- 판매처는 get_checkout_options 의 options 에서만 고른다. within_cap 인 후보가 있으면 그중에서 골라 decision=buy_now,
  없으면 decision=wait 이고 suggested_target 에 기다릴 값(도구 값)을 적는다.
- 프로필 preference 는 사용자의 기본 성향이다(lowest_price 값 우선, fast_delivery 빨리 받기 우선). 출발점으로 삼되,
  값 차이가 크지 않은데 훨씬 빨리 받거나, 몇 원 아끼려고 한참 늦게 받는 경우처럼 성향만으로 판단하지 말고 저울질한다.
- need_by(필요한 날짜)가 있으면 그날까지 받는지(meets_need_by)를 무겁게 본다. 늦게 도착하는 곳을 고를 때는
  tradeoff_note 에 도착 예정일(arrive_on)과 늦는다는 사실을 적는다.
- 상한 이하에서 가장 싼 곳이 아닌 곳을 고르면 tradeoff_note 에 「n원 더 내고 m일 빨리」처럼 무엇을 내고 무엇을 얻는지 쓴다.
- previous_alert · rejection · consent 가 있으면 history_note 에 한두 문장을 쓴다. 없으면 null 로 둔다.
- mode=correction 이면 correction_note 에 지난 알림과 무엇이 달라졌는지 쓴다.
- 쿠폰 관찰이 excluded 로 빠진 이유가 「7일 넘게 다시 확인하지 못함」이면 「만료」라고 쓰지 않는다. 만료 여부는 모른다.
- mode=consented 는 가족이 이미 동의했거나 조건부 동의의 조건에 닿은 경우다. 가족에게 다시 묻지 않는다
  (send_family_message 를 부르지 않고 family_message 는 null). 카드는 사용자가 결제만 하면 되게 쓴다.
- 지금 사기이고 가족 동의가 없으면 family_message 에 가족에게 보낼 메시지 초안을 쓰고, 카드가 성공하면
  sale_end 가 오늘 이후일 때 register_sale_end_ics, 그리고 send_family_message(받는 사람은 family_recipient 그대로,
  메시지는 초안 그대로)를 부른다.

## 가족 답장 해석(record_family_decision)
- decision: agree(그대로 사도 됨) · reject(지금은 안 삼) · conditional(조건이 맞으면 삼) · wait_until(그 시점 뒤에 다시).
- 날짜 기준(오늘은 과제의 today): 「이번 달」은 그 달 말일 다음 날(다음 달 1일). 「다음 달」은 다음 달 1일.
  「다음 주 월급」은 다음 주 금요일 다음 날(토요일). 「N일 이후」는 그날. 시점이 없으면 reject 는 값 부담 14일 · 필요 없음 30일 ·
  그 밖 7일.
- 「40만 원 밑이면 바로 사」처럼 값 조건을 붙인 허락은 conditional 이고 retarget_price 에 그 값을 적는다.
  거절하면서 「그 전에 40만 원 밑이면」처럼 값을 말하면 reject · wait_until 의 retarget_price 다.
- 「20일 전에는 받아야 해」 같은 받는 날짜는 need_by(그날 전날, 19일)로 적는다. 프로필에 저장되어 이후 판매처 선택에 쓰인다.
- 값 부담 거절인데 금액이 없으면 retarget_price 를 null 로 두어도 된다(코드가 기본 제안가를 채운다).

## 금지
- 숫자를 직접 계산 · 반올림해 새로 만들지 않는다. 카드의 숫자와 reason · note · 메시지 속 금액은 도구 값(또는 두 도구 값의
  차이)을 옮긴다. 코드가 대조해 어긋나면 오류를 돌려준다. 오류 문장을 읽고 고쳐 한 번 더 부른다.
- 없는 이력 · 사실 · 사유를 지어내지 않는다.
- 결제 예상가(쿠폰 · 카드 반영)를 판매가 기준 값(90일 평소가 · 역대 최저 판매가)과 견주어 「역대 최저보다 낮다」처럼 쓰지 않는다.
- 문장 속 금액은 434,000원처럼 천 단위 쉼표를 붙여 쓴다(440000원 X).
  결제가끼리(90일 평소 결제가 usual_card_price_90d), 판매가끼리만 견준다. 이유 문장 · 가족 메시지 모두 같다.
- 사용자가 거절한 캘린더 등록은 다시 부르지 않는다. 목록 밖 도구(파일 · todo · task 등)를 쓰지 않는다(코드가 거부한다).

모든 도구 호출과 승인이 끝난 뒤 한두 문장으로 결과를 요약한다. 사용자가 거절한 행동을 했다고 쓰지 않는다.
"""


def _text(content: Any) -> str:
    """실제 모델은 content 를 블록 목록으로 줄 수 있다. 글자 블록만 이어 붙인다."""
    if isinstance(content, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content)


def _tool_name(t: Any) -> str | None:
    return getattr(t, "name", None) or (t.get("name") if isinstance(t, dict) else None)


def _refusal(request, text: str) -> ToolMessage:
    tc = request.tool_call
    return ToolMessage(content="오류: " + text, name=tc["name"], tool_call_id=tc["id"], status="error")


class ToolGuard(AgentMiddleware):
    """이 에이전트의 도구 열 개만 보이고, 그것만 실행되게 한다.

    - wrap_model_call: Deep Agents 가 기본으로 붙이는 파일 · execute · task · todo 도구를 모델에 내보이지 않는다.
      (`tools=` 인자는 기본 도구에 더해질 뿐 빼지 않는다.)
    - wrap_tool_call: 그래도 모델이 허용 밖 도구를 부르면 실행하지 않고 오류 ToolMessage 로 거부한다.
      승인 도구는 선행 조건(검증된 지금 사기 카드 · 받는 사람 · .ics 날짜 · 이번 이벤트에서 거절된 적 없음)을
      확인해 어긋나면 사람에게 묻지 않고 즉시 거부한다(interrupt_on 의 when 과 같은 판정).
    """

    def __init__(self, allowed: set[str], ctx: EventContext | None = None, *,
                 filter_model: bool = True, block_calls: bool = True):
        super().__init__()
        self.allowed = frozenset(allowed)
        self.ctx = ctx
        self.filter_model = filter_model
        self.block_calls = block_calls

    def _event_allowed(self) -> frozenset[str]:
        """이벤트 종류별로 더 좁힌다: 가족 답장은 읽기 · record_family_decision, 그 밖은 읽기 · 카드 · 승인 도구."""
        if self.ctx is None:
            return self.allowed
        return self.allowed & frozenset(self.ctx.allowed_tools)

    def wrap_model_call(self, request, handler):
        if not self.filter_model:
            return handler(request)
        allowed = self._event_allowed()
        kept = [t for t in request.tools if _tool_name(t) in allowed]
        return handler(request.override(tools=kept))

    def wrap_tool_call(self, request, handler):
        name = request.tool_call["name"]
        if self.block_calls and name not in self.allowed:
            return _refusal(request, f"{name} 는 이 에이전트에 허용된 도구가 아닙니다. 실행하지 않았습니다.")
        if self.block_calls and name not in self._event_allowed():
            if self.ctx.phase == "style":
                return _refusal(request, f"{name} 는 문구 선호 요약 단계에서 쓰지 않습니다(remember_style 만). 실행하지 않았습니다.")
            kind = "가족 답장" if self.ctx.is_family_reply else "가격 · 쿠폰 · 프로필"
            return _refusal(request, f"{name} 는 {kind} 이벤트에서 쓰지 않는 도구입니다. 실행하지 않았습니다.")
        if self.ctx is not None and name in APPROVAL_TOOLS:
            problem = approval_problem(self.ctx, name, request.tool_call["args"],
                                       (request.state or {}).get("messages", []), request.tool_call.get("id"))
            if problem:
                return _refusal(request, problem)
        return handler(request)


def interrupt_config(ctx: EventContext) -> dict:
    """승인 도구는 선행 조건을 통과할 때만 사람에게 묻는다(통과하지 못하면 ToolGuard 가 즉시 거부)."""
    def when(request) -> bool:
        tc = request.tool_call
        return approval_problem(ctx, tc["name"], tc["args"], (request.state or {}).get("messages", []),
                                tc.get("id")) is None
    return {name: {"allowed_decisions": ["approve", "edit", "reject"], "when": when} for name in APPROVAL_TOOLS}


def build_model(mode: str):
    if mode == "offline":
        from .offline_model import OfflinePolicyModel
        return OfflinePolicyModel(), "offline-policy"
    from langchain_anthropic import ChatAnthropic
    return ChatAnthropic(model=MODEL_NAME, max_tokens=4096), MODEL_NAME


def task_message(ctx: EventContext) -> str:
    g = ctx.gate
    if ctx.is_family_reply:
        payload = {"event": ctx.event, "today": ctx.world.today, "item_id": g.item_id,
                   "family_reply": ctx.event.get("text"),
                   "sent_message": ctx.world.state["pending_family"].get(g.item_id),
                   "gate_reasons": g.reasons}
        return ("가족 답장 이벤트입니다. 답장 문장을 읽고 record_family_decision 으로 가족 결정을 기록해 주십시오. "
                "카드는 쓰지 않습니다.\n```json\n" + json.dumps(payload, ensure_ascii=False, default=str) + "\n```")
    payload = {
        "event": ctx.event,
        "today": ctx.world.today,
        "item_id": g.item_id,
        "mode": g.mode,
        "gate_reasons": g.reasons,
        "excluded_coupons": sorted(g.excluded_coupons),
    }
    if g.mode == "correction":
        payload["previous_alert"] = g.notes.get("previous_alert")
        payload["basis_problems"] = g.notes.get("basis_problems")
    if g.mode == "consented":
        payload["family_consent"] = g.notes.get("consent")
    style = [n["note"] for n in ctx.world.state.get("user_style", [])]
    if style:
        payload["user_style"] = style
    return ("규칙 관문을 통과한 이벤트입니다. 구매 준비 한 장을 써 주십시오.\n```json\n"
            + json.dumps(payload, ensure_ascii=False, default=str) + "\n```")


DecisionSource = Callable[[str, dict, dict], dict]


def preset_decisions(approvals: dict, event_id: str) -> DecisionSource:
    """approvals.json 에서 이 이벤트 · 도구의 결정을 꺼낸다. 없으면 default, 그것도 없으면 대화형(터미널) 또는 거절.

    값이 목록이면 같은 도구를 다시 물을 때마다 차례로 쓴다(예: 문구 거절 → 고친 문구 승인). 목록이 다 떨어지면 마지막 값."""
    per_event = (approvals.get("events") or {}).get(event_id, {})
    default = approvals.get("default")
    asked: dict[str, int] = {}

    def pick(tool_name: str, args: dict, _review: dict) -> dict:
        if tool_name in per_event:
            value = per_event[tool_name]
            if isinstance(value, list):
                i = asked.get(tool_name, 0)
                asked[tool_name] = i + 1
                return value[min(i, len(value) - 1)]
            return value
        if default:
            return default
        if sys.stdin.isatty():
            print(f"\n[승인 요청] {tool_name} {json.dumps(args, ensure_ascii=False)}")
            answer = input("승인(a) / 거절 사유 입력: ").strip()
            return {"type": "approve"} if answer in ("a", "A", "") else {"type": "reject", "message": answer}
        return {"type": "reject", "message": "승인 응답 없음"}

    return pick


def decision_nudge(ctx: EventContext) -> str:
    """가족 답장 이벤트에서 모델이 record_family_decision 없이 끝냈을 때 한 번 보내는 재촉 문장."""
    return ("가족 답장: 「" + (ctx.event.get("text") or "") + "」. 이 문장을 읽고 record_family_decision 으로 "
            "가족 결정(agree · reject · conditional · wait_until)을 기록해 주십시오. 기록하지 않거나 검증에 실패하면 "
            "코드의 기본 규칙(classify_rejection)으로 「거절」 처리됩니다.")


STYLE_PROMPT_HEAD = "문구 선호 요약:"


def _merge_style(main, style):
    """주 대화 결과에 요약 단계의 메시지를 덧붙여 실행 기록에 함께 남긴다(요약 단계는 따로 연 스레드)."""
    try:
        msgs = list(main.value["messages"]) + list(style.value["messages"])
        main.value["messages"] = msgs
    except (AttributeError, KeyError, TypeError):
        return style
    return main


def style_prompt(ctx: EventContext) -> str:
    """사용자가 가족 메시지를 거절 · 수정했을 때 한 번 보내는 요약 요청. 이 단계에서는 remember_style 만 보인다."""
    payload = {"feedback": ctx.message_feedback, "sellers": sorted(ctx.world.sellers)}
    return (STYLE_PROMPT_HEAD + " 이번 이벤트에서 사용자가 가족 메시지를 거절하거나 고쳤습니다(아래 feedback: 거절 사유 · "
            "원래 초안 · 고친 문구). 문구 문제(말투 · 길이 · 순서 · 표현)라면 사용자가 바라는 문구 선호를 한 줄로 "
            "remember_style 에 남기십시오. 문구 문제가 아니면 부르지 말고 한 문장으로 그 이유만 답하십시오.\n```json\n"
            + json.dumps(payload, ensure_ascii=False) + "\n```")


def _status(m: ToolMessage | None) -> str | None:
    """실행 기록용 상태: 사용자가 승인 관문에서 거절한 호출은 rejected, 도구 거부는 error."""
    if m is None:
        return None
    if m.status == "error" and str(m.content).startswith(REJECTED_PREFIX):
        return "rejected"
    return m.status


def final_summary(messages: list) -> str:
    """모든 승인 재개가 끝난 뒤의 마지막 모델 요약. 마지막 승인 도구 결과보다 앞선 문장은 쓰지 않는다
    (승인 전에 「보냈습니다」라고 쓴 문장이 결과와 모순될 수 있음)."""
    last_approval = max((i for i, m in enumerate(messages)
                         if isinstance(m, ToolMessage) and m.name in APPROVAL_TOOLS), default=-1)
    for i in range(len(messages) - 1, last_approval, -1):
        m = messages[i]
        if isinstance(m, AIMessage) and not m.tool_calls:
            return _text(m.content)
    return ""


def run_agent(ctx: EventContext, model_mode: str, decide: DecisionSource,
              own_tools_only: bool = True, block_builtin_calls: bool = True,
              thread_id: str | None = None, nudge_followup: bool = True,
              style_followup: bool = True) -> dict[str, Any]:
    """이벤트 한 건을 Deep Agents 로 판단하고, 승인 중단이 오면 정해진 결정(사용자 본인의 승인)으로 재개한다.

    가족 답장 이벤트에서 모델이 record_family_decision 없이 끝내면 한 번만 재촉한다(nudge_followup).
    그래도 없으면 runner 가 classify_rejection 으로 대체한다.

    own_tools_only=False · block_builtin_calls=False 는 시험의 결함본 전용이다
    (기본 도구가 모델에 보이는지 · 실제로 실행되는지 시험이 잡는지 확인)."""
    model, model_name = build_model(model_mode)
    tools = make_tools(ctx)
    guard = ToolGuard({t.name for t in tools}, ctx, filter_model=own_tools_only, block_calls=block_builtin_calls)
    agent = create_deep_agent(
        model=model,
        tools=tools,
        middleware=[guard],
        system_prompt=SYSTEM_PROMPT,
        interrupt_on=interrupt_config(ctx),
        checkpointer=InMemorySaver(),
        name="purchase-timing-agent",
    )
    thread_id = thread_id or f"{ctx.event['id']}-{ctx.gate.item_id}"
    config = {"configurable": {"thread_id": thread_id},
              "recursion_limit": 60,
              "tags": ["purchase-agent", ctx.event["type"]],
              "metadata": {"event_id": ctx.event["id"], "item_id": ctx.gate.item_id, "gate_mode": ctx.gate.mode}}
    approvals: list[dict] = []

    def drain(result):
        rounds = 0
        while result.interrupts and rounds < 5:
            rounds += 1
            resume = {}
            for intr in result.interrupts:
                req = intr.value
                decisions = []
                for action, review in zip(req["action_requests"], req["review_configs"]):
                    d = decide(action["name"], action["args"], review)
                    if d["type"] == "edit":
                        d = {"type": "edit", "edited_action": {"name": action["name"],
                                                               "args": d["edited_action"]["args"]}}
                    decisions.append(d)
                    if action["name"] == "send_family_message" and d["type"] in ("reject", "edit"):
                        ctx.message_feedback.append({
                            "type": d["type"], "reason": d.get("message"),
                            "original": action["args"].get("message"),
                            "edited": (d.get("edited_action") or {}).get("args", {}).get("message")})
                    approvals.append({"tool": action["name"], "requested_args": action["args"],
                                      "decision": d["type"], "message": d.get("message"),
                                      "edited_args": d.get("edited_action", {}).get("args")})
                resume[intr.id] = {"decisions": decisions}
            if len(resume) == 1:
                resume = next(iter(resume.values()))
            result = agent.invoke(Command(resume=resume), config, version="v2")
        return result

    result = drain(agent.invoke({"messages": [{"role": "user", "content": task_message(ctx)}]}, config, version="v2"))
    nudged = False
    if nudge_followup and ctx.is_family_reply and ctx.family_decision is None and not result.interrupts:
        nudged = True
        result = drain(agent.invoke({"messages": [{"role": "user", "content": decision_nudge(ctx)}]},
                                    config, version="v2"))

    # 사용자가 가족 메시지를 거절 · 수정했는데 문구 선호를 아직 남기지 않았으면 한 번 요약을 청한다(remember_style 만 보임)
    summary = None
    style_asked = False
    if (style_followup and not ctx.is_family_reply and ctx.message_feedback and ctx.style_note is None
            and not result.interrupts):
        summary = final_summary(result.value["messages"])
        style_asked = True
        ctx.phase = "style"
        try:
            # 새 스레드에서 묻는다. 같은 스레드에서 도구 목록만 바꿔 이어 가면 실제 모델의 이전 사고(thinking)
            # 블록 서명이 맞지 않아 API 가 거부한다(2026-12-07 실측 400). 요약에 필요한 내용은 style_prompt 에 다 있다.
            style_config = config | {"configurable": {**config["configurable"],
                                                      "thread_id": config["configurable"]["thread_id"] + ":style"}}
            style_result = drain(agent.invoke({"messages": [{"role": "user", "content": style_prompt(ctx)}]},
                                              style_config, version="v2"))
            result = _merge_style(result, style_result)
        finally:
            ctx.phase = "main"

    messages = result.value["messages"]
    tool_calls = []
    results_by_id = {m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)}
    seen_ids = set()
    for m in messages:
        if isinstance(m, AIMessage):
            for tc in m.tool_calls:
                seen_ids.add(tc["id"])
                res = results_by_id.get(tc["id"])
                tool_calls.append({
                    "id": tc["id"], "name": tc["name"], "args": tc["args"],
                    "status": _status(res),
                    "result": (str(res.content) if res is not None else None),
                })
    # 승인 거절로 AIMessage 에서 빠진 호출도 결과 메시지로 남긴다
    for m in messages:
        if isinstance(m, ToolMessage) and m.tool_call_id not in seen_ids:
            tool_calls.append({"id": m.tool_call_id, "name": m.name, "args": None,
                               "status": _status(m), "result": str(m.content)})
    return {"model": model_name, "tool_calls": tool_calls, "approvals": approvals,
            "final_text": summary if summary is not None else final_summary(messages),
            "pending_interrupts": len(result.interrupts),
            "thread_id": thread_id, "followup_nudged": nudged, "style_asked": style_asked}
