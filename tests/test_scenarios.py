"""시나리오 재생 시험: examples/*/expected.json 의 기대 행동과 실제 실행 기록을 대조한다."""

from __future__ import annotations

from pathlib import Path

import pytest

from purchase_agent import config
from purchase_agent.world import load_events

from .scenario_check import check_inventory, check_scenario, run as _run, scenario_dirs

EXAMPLES = config.REPO_ROOT / "examples"
SCENARIOS = scenario_dirs(EXAMPLES)


def test_inventory_not_empty():
    """대조 대상이 0 이면 실패: 시나리오 6개 이상, 시나리오마다 기대값이 이벤트 수만큼."""
    actions = check_inventory(SCENARIOS, 6)
    assert {"행동", "침묵", "보류", "승인 거절", "정정"} <= actions


def test_empty_events_file_fails(tmp_path):
    (tmp_path / "events.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        load_events(tmp_path)


@pytest.mark.parametrize("scenario", SCENARIOS, ids=[s.name for s in SCENARIOS])
def test_scenario(scenario, tmp_path):
    check_scenario(scenario, tmp_path)


def test_personalization_changes_seller(tmp_path):
    recs = {r["event"]["id"]: r for r in _run(EXAMPLES / "07_personalize", tmp_path)["records"]}
    before, after = recs["e1"]["card"], recs["e3"]["card"]
    assert recs["e3"]["evidence"]["get_user_profile"]["preference"] == "fast_delivery"
    assert before["seller"] == "가나몰" and after["seller"] == "다라마켓"
    assert after["delivery_days"] < before["delivery_days"]


def test_rejection_reason_changes_followup(tmp_path):
    budget = _run(EXAMPLES / "04_reject_budget", tmp_path / "a")["records"]
    later = _run(EXAMPLES / "05_reject_not_needed", tmp_path / "b")["records"]
    assert budget[0]["state_after"]["rejection"]["suppress_days"] == 14
    assert later[0]["state_after"]["rejection"]["suppress_days"] == 30
    # 같은 가격(e3)에서 「예산 초과」는 제안 목표가 도달로 다시 알리고, 「지금은 필요 없음」은 침묵
    assert budget[2]["final_action"] == "행동"
    assert later[2]["final_action"] == "침묵"


def test_outbox_files_and_no_real_send(tmp_path):
    res = _run(EXAMPLES / "01_action", tmp_path)
    outbox = Path(res["outbox"])
    assert outbox.is_relative_to(tmp_path)
    names = sorted(p.name for p in outbox.iterdir())
    assert names == ["e1-tab-x-card.json", "e1-tab-x-card.md", "e1-tab-x-family-message.txt", "e1-tab-x-sale-end.ics"]
    assert "실제 발송하지 않음" in (outbox / "e1-tab-x-family-message.txt").read_text(encoding="utf-8")
    assert "DTSTART;VALUE=DATE:20261214" in (outbox / "e1-tab-x-sale-end.ics").read_text(encoding="utf-8")
    card = (outbox / "e1-tab-x-card.md").read_text(encoding="utf-8")
    for needle in ("적용 순서", "쿠폰", "A카드", "434,000원", "90일 평소가"):
        assert needle in card


def test_rejected_tool_leaves_no_file(tmp_path):
    res = _run(EXAMPLES / "04_reject_budget", tmp_path)
    names = {p.name for p in Path(res["outbox"]).iterdir()}
    assert "e1-tab-x-family-message.txt" not in names
    assert "e1-tab-x-rejection.md" in names


def test_edit_decision_uses_human_text(tmp_path):
    res = _run(EXAMPLES / "07_personalize", tmp_path)
    text = (Path(res["outbox"]) / "e3-tab-x-family-message.txt").read_text(encoding="utf-8")
    assert "내일 받을 수 있는 다라마켓" in text
