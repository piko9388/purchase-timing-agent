"""쓰기 도구가 읽기 도구 값과 다른 숫자를 막는지 본다(결함본: 틀린 결제가 · 정상본: 맞는 결제가)."""

from __future__ import annotations

from purchase_agent import config
from purchase_agent.gate import run_gate
from purchase_agent.tools import EventContext, make_tools
from purchase_agent.world import World, load_events


def _ctx(tmp_path):
    scenario = config.REPO_ROOT / "examples" / "01_action"
    world = World.load(scenario)
    event = load_events(scenario)[0]
    gate = run_gate(event, world, "normal")[0]
    ctx = EventContext(world=world, gate=gate, event=event, outbox=tmp_path)
    return ctx, {t.name: t for t in make_tools(ctx)}


def _args(**over):
    base = dict(item_id="tab-x", decision="buy_now", seller="가나몰", final_price=434000,
                usual_price_90d=488000, all_time_low=452000, reason="시험", sale_end="2026-12-14")
    return base | over


def test_wrong_final_price_rejected(tmp_path):
    ctx, tools = _ctx(tmp_path)
    out = tools["write_purchase_card"].invoke(_args(final_price=424000))
    assert out.startswith("오류") and ctx.card is None
    assert not list(tmp_path.iterdir())


def test_correct_card_written(tmp_path):
    ctx, tools = _ctx(tmp_path)
    out = tools["write_purchase_card"].invoke(_args())
    assert not out.startswith("오류"), out
    assert ctx.card["final_price"] == 434000
