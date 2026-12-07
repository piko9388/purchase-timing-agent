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
from .tools import APPROVAL_TOOLS, EventContext, approval_problem, make_tools

SYSTEM_PROMPT = """너는 한 사용자의 구매 시점 비서다. 규칙 관문(코드)이 「알릴 만하다」고 넘긴 가격 · 쿠폰 · 프로필 변화 한 건을 받아,
사용자가 바로 결정할 수 있는 구매 준비 한 장을 쓴다.

## 목표
사용자가 카드 한 장만 보고 「지금 살지 기다릴지, 어디서 얼마에 살지」를 정할 수 있게 한다.
결제 예상가 · 지금 사기 상한(buy_cap) · 알릴지 말지는 코드가 이미 정했다. 너는 규칙으로 가리기 어려운 세 가지를 판단한다.
1. 판매처: 상한 이하 후보 중 값과 도착일을 저울질해 고른다. 저울질한 내용은 tradeoff_note 에 쓴다.
2. 이력: 지난 알림이나 가족 거절 기록이 있으면, 그때와 오늘이 어떻게 이어지는지 history_note 에 쓴다.
3. 거절 해석: 가족이 구매 메시지를 거절하면 그 사유 문장을 읽고 propose_followup 으로 후속 조건을 제안한다.

## 근거
- 카드를 쓰기 전에 읽기 도구 여섯 개를 모두 부른다(get_user_profile, get_price_stats, get_coupon_observations,
  get_checkout_options, get_previous_alerts, get_rejection_history). 근거 확인 기록으로 남는다.

## 판단 기준
- 판매처는 get_checkout_options 의 options 에서만 고른다. within_cap 인 후보가 있으면 그중에서 골라 decision=buy_now,
  없으면 decision=wait 이고 suggested_target 에 기다릴 값(도구 값)을 적는다.
- 프로필 preference 는 사용자의 기본 성향이다(lowest_price 값 우선, fast_delivery 빨리 받기 우선). 출발점으로 삼되,
  값 차이가 크지 않은데 훨씬 빨리 받거나, 몇 원 아끼려고 한참 늦게 받는 경우처럼 성향만으로 판단하지 말고 저울질한다.
- need_by(필요한 날짜)가 있으면 그날까지 받는지(meets_need_by)를 무겁게 본다. 늦게 도착하는 곳을 고를 때는
  tradeoff_note 에 도착 예정일(arrive_on)과 늦는다는 사실을 적는다.
- 상한 이하에서 가장 싼 곳이 아닌 곳을 고르면 tradeoff_note 에 「n원 더 내고 m일 빨리」처럼 무엇을 내고 무엇을 얻는지 쓴다.
- previous_alert 나 rejection 이 있으면 history_note 에 한두 문장을 쓴다. 지난번 거절 사유 · 그때 정한 제안가와
  오늘 값의 관계처럼 사용자가 기억할 만한 연결을 쓴다. 이력이 없으면 null 로 둔다.
- mode=correction 이면 correction_note 에 지난 알림과 무엇이 달라졌는지 쓴다.
- 지금 사기 카드가 성공하면 사람에게 묻는다: sale_end 가 오늘 이후면 register_sale_end_ics, 그리고 send_family_message
  (받는 사람은 family_recipient 그대로). 승인 · 수정 · 거절은 사람이 한다.
- send_family_message 가 거절되면 결과의 「with reason: ...」 사유 문장을 읽고 propose_followup 을 부른다.
  가격 조건(「40만 원 밑이면」)은 retarget_price, 시점 조건(「다음 달 보너스 들어오면」)은 suppress_until,
  필요 없다는 말은 retarget_price=null 처럼 문장이 말하는 조건을 그대로 옮긴다. 오늘 날짜는 과제의 today 다.
  문장에 시점이 없으면 기본 억제 기간을 쓴다: budget 14일 · not_needed 30일 · 그 밖 7일.
  budget 인데 금액이 없으면 retarget_price 를 null 로 두어도 된다(코드가 기본 제안가를 채운다).

## 금지
- 숫자를 직접 계산 · 반올림해 새로 만들지 않는다. 카드의 숫자와 note 속 금액은 도구 값(또는 두 도구 값의 차이)을 옮긴다.
  코드가 대조해 어긋나면 오류를 돌려준다. 오류 문장을 읽고 고쳐 한 번 더 부른다.
- 없는 이력 · 사실 · 사유를 지어내지 않는다.
- 결제 예상가(쿠폰 · 카드 반영)를 판매가 기준 값(90일 평소가 · 역대 최저 판매가)과 견주어 「역대 최저보다 낮다」처럼 쓰지 않는다.
  결제가끼리(90일 평소 결제가 usual_card_price_90d), 판매가끼리만 견준다. 이유 문장 · 가족 메시지 모두 같다.
- 거절된 승인 도구를 다시 부르지 않는다. 목록 밖 도구(파일 · todo · task 등)를 쓰지 않는다(코드가 거부한다).

마지막에 한두 문장으로 결과를 요약한다.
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

    def wrap_model_call(self, request, handler):
        if not self.filter_model:
            return handler(request)
        kept = [t for t in request.tools if _tool_name(t) in self.allowed]
        return handler(request.override(tools=kept))

    def wrap_tool_call(self, request, handler):
        name = request.tool_call["name"]
        if self.block_calls and name not in self.allowed:
            return _refusal(request, f"{name} 는 이 에이전트에 허용된 도구가 아닙니다. 실행하지 않았습니다.")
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
    return ("규칙 관문을 통과한 이벤트입니다. 구매 준비 한 장을 써 주십시오.\n```json\n"
            + json.dumps(payload, ensure_ascii=False, default=str) + "\n```")


DecisionSource = Callable[[str, dict, dict], dict]


def preset_decisions(approvals: dict, event_id: str) -> DecisionSource:
    """approvals.json 에서 이 이벤트 · 도구의 결정을 꺼낸다. 없으면 default, 그것도 없으면 대화형(터미널) 또는 거절."""
    per_event = (approvals.get("events") or {}).get(event_id, {})
    default = approvals.get("default")

    def pick(tool_name: str, args: dict, _review: dict) -> dict:
        if tool_name in per_event:
            return per_event[tool_name]
        if default:
            return default
        if sys.stdin.isatty():
            print(f"\n[승인 요청] {tool_name} {json.dumps(args, ensure_ascii=False)}")
            answer = input("승인(a) / 거절 사유 입력: ").strip()
            return {"type": "approve"} if answer in ("a", "A", "") else {"type": "reject", "message": answer}
        return {"type": "reject", "message": "승인 응답 없음"}

    return pick


def followup_nudge(ctx: EventContext) -> str:
    """거절 뒤 모델이 propose_followup 없이 끝냈을 때 한 번 보내는 재촉 문장."""
    return ("가족이 구매 메시지를 거절했습니다. 사유: 「" + (ctx.family_rejection or "") + "」. "
            "이 사유 문장을 읽고 propose_followup 으로 후속 조건을 제안해 주십시오. 승인 도구는 다시 부르지 마십시오. "
            "제안하지 않거나 검증에 실패하면 코드의 기본 규칙(classify_rejection)으로 대체됩니다.")


def run_agent(ctx: EventContext, model_mode: str, decide: DecisionSource,
              own_tools_only: bool = True, block_builtin_calls: bool = True,
              thread_id: str | None = None, nudge_followup: bool = True) -> dict[str, Any]:
    """이벤트 한 건을 Deep Agents 로 판단하고, 승인 중단이 오면 정해진 결정으로 재개한다.

    가족 메시지가 거절되면 재개 전에 ctx.family_rejection 에 사유를 넣어 propose_followup 을 열고,
    모델이 제안 없이 끝내면 한 번만 재촉한다(nudge_followup). 그래도 없으면 runner 가 classify_rejection 으로 대체한다.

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
                    if d["type"] == "reject" and action["name"] == "send_family_message":
                        ctx.family_rejection = d.get("message") or "사유 없음"
                    decisions.append(d)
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
    if nudge_followup and ctx.family_rejection is not None and ctx.followup is None and not result.interrupts:
        nudged = True
        result = drain(agent.invoke({"messages": [{"role": "user", "content": followup_nudge(ctx)}]},
                                    config, version="v2"))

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
                    "status": getattr(res, "status", None),
                    "result": (str(res.content) if res is not None else None),
                })
    # 승인 거절로 AIMessage 에서 빠진 호출도 결과 메시지로 남긴다
    for m in messages:
        if isinstance(m, ToolMessage) and m.tool_call_id not in seen_ids:
            tool_calls.append({"id": m.tool_call_id, "name": m.name, "args": None,
                               "status": m.status, "result": str(m.content)})
    final_text = next((_text(m.content) for m in reversed(messages)
                       if isinstance(m, AIMessage) and not m.tool_calls), "")
    return {"model": model_name, "tool_calls": tool_calls, "approvals": approvals,
            "final_text": final_text, "pending_interrupts": len(result.interrupts),
            "thread_id": thread_id, "followup_nudged": nudged}
