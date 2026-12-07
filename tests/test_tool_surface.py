"""모델에 제시되는 도구가 이 에이전트의 도구 열 개뿐인지 확인한다.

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
OWN = READ_TOOLS | {"write_purchase_card", "propose_followup"} | set(APPROVAL_TOOLS)
BUILTIN_SAMPLE = {"ls", "read_file", "write_file", "edit_file", "task"}
SCENARIO = config.REPO_ROOT / "examples" / "01_action"


def _bound_after_replay(tmp_path):
    LAST_BOUND_TOOLS.clear()
    runner.replay(SCENARIO, tmp_path, gate_mode="normal", model_mode="offline", log=lambda s: None)
    return set(LAST_BOUND_TOOLS)


def test_only_own_tools_offered(tmp_path):
    bound = _bound_after_replay(tmp_path)
    assert bound, "모델에 제시된 도구를 재지 못함(0건)"
    assert len(OWN) == 10
    assert bound == OWN, f"남은 것 {sorted(bound - OWN)} · 빠진 것 {sorted(OWN - bound)}"


def test_defective_variant_leaks_builtins(tmp_path, monkeypatch):
    """결함본(미들웨어 끔)에서는 기본 도구가 보여야 한다. 안 보이면 위 시험이 무엇도 재지 못하는 것이다."""
    monkeypatch.setattr(runner, "run_agent", functools.partial(agent_mod.run_agent, own_tools_only=False))
    bound = _bound_after_replay(tmp_path)
    assert BUILTIN_SAMPLE <= bound, f"결함본에서 기본 도구가 안 보임: {sorted(bound)}"
