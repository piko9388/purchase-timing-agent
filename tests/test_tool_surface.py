"""모델에 제시되는 도구가 이 에이전트의 도구 열 개 중 그 이벤트에 맞는 것뿐인지 확인한다.

가격 · 쿠폰 · 프로필 이벤트: 읽기 6 · 카드 쓰기 · 문구 선호 기억 · 승인 2(10개). 가족 답장 이벤트: 읽기 6 ·
record_family_decision(7개). 4단계에서 remember_style 이 더해져 도구가 열한 개가 됐다.

Deep Agents 는 파일 · execute · task 같은 기본 도구를 늘 붙인다. ToolGuard 미들웨어가 그것을
거르는지 보고, 거르지 않는 결함본에서는 이 검사가 실제로 기본 도구를 잡아내는지도 함께 본다.
"""

from __future__ import annotations

import functools

from purchase_agent import agent as agent_mod
from purchase_agent import config, runner
from purchase_agent.offline_model import LAST_BOUND_TOOLS
from purchase_agent.tools import APPROVAL_TOOLS

READ_TOOLS = {"get_user_profile", "get_price_stats", "get_coupon_observations", "get_checkout_options",
              "get_previous_alerts", "get_rejection_history"}
OWN = READ_TOOLS | {"write_purchase_card", "record_family_decision", "remember_style"} | set(APPROVAL_TOOLS)
CARD_EVENT = OWN - {"record_family_decision"}
FAMILY_EVENT = READ_TOOLS | {"record_family_decision"}
BUILTIN_SAMPLE = {"ls", "read_file", "write_file", "edit_file", "task"}
SCENARIO = config.REPO_ROOT / "examples" / "01_action"


def _bound_after_replay(tmp_path, scenario=SCENARIO, upto=None):
    LAST_BOUND_TOOLS.clear()
    if upto is None:
        runner.replay(scenario, tmp_path, gate_mode="normal", model_mode="offline", log=lambda s: None)
        return set(LAST_BOUND_TOOLS)
    seen = []
    real = agent_mod.build_model

    def spy(mode):
        m, name = real(mode)
        orig = m.bind_tools

        def bind(tools, **kw):
            out = orig(tools, **kw)
            seen.append(set(LAST_BOUND_TOOLS))
            return out
        object.__setattr__(m, "bind_tools", bind)
        return m, name
    agent_mod.build_model, saved = spy, real
    try:
        runner.replay(scenario, tmp_path, gate_mode="normal", model_mode="offline", log=lambda s: None)
    finally:
        agent_mod.build_model = saved
    return seen


def test_only_own_tools_offered(tmp_path):
    bound = _bound_after_replay(tmp_path)
    assert bound, "모델에 제시된 도구를 재지 못함(0건)"
    assert len(OWN) == 11
    assert bound == CARD_EVENT, f"남은 것 {sorted(bound - CARD_EVENT)} · 빠진 것 {sorted(CARD_EVENT - bound)}"


def test_family_reply_event_offers_only_decision_tools(tmp_path):
    """가족 답장 이벤트(10 의 e2)에서는 카드 · 승인 도구가 보이지 않고 record_family_decision 이 보인다."""
    seen = _bound_after_replay(tmp_path, config.REPO_ROOT / "examples" / "10_conditional_consent", upto=True)
    assert FAMILY_EVENT in seen, seen
    assert CARD_EVENT in seen, seen


def test_defective_variant_leaks_builtins(tmp_path, monkeypatch):
    """결함본(미들웨어 끔)에서는 기본 도구가 보여야 한다. 안 보이면 위 시험이 무엇도 재지 못하는 것이다."""
    monkeypatch.setattr(runner, "run_agent", functools.partial(agent_mod.run_agent, own_tools_only=False))
    bound = _bound_after_replay(tmp_path)
    assert BUILTIN_SAMPLE <= bound, f"결함본에서 기본 도구가 안 보임: {sorted(bound)}"
