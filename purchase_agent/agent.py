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

SYSTEM_PROMPT = """너는 사용자의 구매 시점 비서다. 규칙 관문을 통과한 가격 · 쿠폰 · 프로필 변화 한 건을 받아 「지금 살까 / 기다릴까」 구매 준비 한 장을 쓴다.

순서:
1. 읽기 도구를 모두 부른다: get_user_profile, get_price_stats, get_coupon_observations, get_checkout_options, get_previous_alerts, get_rejection_history.
2. 판매처는 get_checkout_options 의 options 중에서 고른다. 프로필 preference 가 lowest_price 면 final_price 가 가장 낮은 곳, fast_delivery 면 buy_cap 이하 후보 중 delivery_days 가 가장 짧은 곳(없으면 전체에서 가장 빠른 곳).
3. buy_cap 은 min(목표가, 예산 상한)이다. 고른 곳의 final_price 가 buy_cap 이하면 decision=buy_now, 아니면 wait.
4. write_purchase_card 를 한 번 부른다. 숫자(final_price · usual_price_90d · all_time_low)와 sale_end 는 도구 값을 그대로 옮기고 직접 계산하지 않는다. 오류가 오면 값을 고쳐 한 번 더 부른다.
5. 판단 모드가 correction 이면 correction_note 에 지난 알림과 무엇이 달라졌는지 쓴다.
6. 카드가 성공하고 decision=buy_now 일 때만 승인 필요 도구를 부른다: sale_end 가 있고 오늘 이후면 register_sale_end_ics(sale_end_date 는 카드의 sale_end), 그리고 send_family_message(받는 사람은 프로필 family_recipient). 두 도구는 사람이 승인 · 수정 · 거절한다. 거절되면 다시 부르지 않는다(다시 부르면 코드가 거부한다).
7. 이 목록 밖의 도구는 쓰지 않는다(코드가 거부한다).
8. 마지막에 한두 문장으로 결과를 요약한다.
"""


def _tool_name(t: Any) -> str | None:
    return getattr(t, "name", None) or (t.get("name") if isinstance(t, dict) else None)


def _refusal(request, text: str) -> ToolMessage:
    tc = request.tool_call
    return ToolMessage(content="오류: " + text, name=tc["name"], tool_call_id=tc["id"], status="error")


class ToolGuard(AgentMiddleware):
    """이 에이전트의 도구 아홉 개만 보이고, 그것만 실행되게 한다.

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
    return ChatAnthropic(model=MODEL_NAME, temperature=0, max_tokens=4096), MODEL_NAME


def task_message(ctx: EventContext) -> str:
    g = ctx.gate
    payload = {
        "event": ctx.event,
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


def run_agent(ctx: EventContext, model_mode: str, decide: DecisionSource,
              own_tools_only: bool = True, block_builtin_calls: bool = True,
              thread_id: str | None = None) -> dict[str, Any]:
    """이벤트 한 건을 Deep Agents 로 판단하고, 승인 중단이 오면 정해진 결정으로 재개한다.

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
    result = agent.invoke({"messages": [{"role": "user", "content": task_message(ctx)}]}, config, version="v2")
    approvals: list[dict] = []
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
                approvals.append({"tool": action["name"], "requested_args": action["args"],
                                  "decision": d["type"], "message": d.get("message"),
                                  "edited_args": d.get("edited_action", {}).get("args")})
            resume[intr.id] = {"decisions": decisions}
        if len(resume) == 1:
            resume = next(iter(resume.values()))
        result = agent.invoke(Command(resume=resume), config, version="v2")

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
    final_text = next((str(m.content) for m in reversed(messages)
                       if isinstance(m, AIMessage) and not m.tool_calls), "")
    return {"model": model_name, "tool_calls": tool_calls, "approvals": approvals,
            "final_text": final_text, "pending_interrupts": len(result.interrupts),
            "thread_id": thread_id}
