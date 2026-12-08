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
    """대조 대상이 0 이면 실패: 시나리오 14개 이상(4단계: 11 · 12, 제출 보강: 13 · 14 추가), 모든 이벤트에 기대값."""
    actions = check_inventory(SCENARIOS, 14)
    assert {"행동", "침묵", "보류", "승인 거절", "정정", "가족 답장", "결제 안내", "구매 기록", "마감 리마인더",
            "취소 기록"} <= actions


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


def test_family_reply_changes_followup(tmp_path):
    """같은 알림에 가족 답장만 다르다: 「이번 달은 41만 원 이하로」는 다음 달 1일까지 · 제안가 410,000원,
    「지금은 필요 없음」은 30일 · 제안가 없음(대역 모델의 해석, 손으로 정한 값)."""
    budget = _run(EXAMPLES / "04_reject_budget", tmp_path / "a")["records"]
    later = _run(EXAMPLES / "05_reject_not_needed", tmp_path / "b")["records"]
    a, b = budget[1]["state_after"]["rejection"], later[1]["state_after"]["rejection"]
    assert (a["until"], a["suggested_target"]) == ("2027-01-01T00:00", 410000)
    assert (b["suppress_days"], b["suggested_target"]) == (30, None)
    # 같은 가격(e4)에서 「예산 초과」는 제안 목표가 도달로 다시 알리고, 「지금은 필요 없음」은 침묵
    assert budget[3]["final_action"] == "행동"
    assert later[3]["final_action"] == "침묵"


def test_outbox_files_and_no_real_send(tmp_path):
    res = _run(EXAMPLES / "01_action", tmp_path)
    outbox = Path(res["outbox"])
    assert outbox.is_relative_to(tmp_path)
    names = sorted(p.name for p in outbox.iterdir())
    # 4단계: 카드 HTML 판(e1-tab-x-card.html)이 md · json 과 함께 생김
    assert names == ["e1-tab-x-card.html", "e1-tab-x-card.json", "e1-tab-x-card.md", "e1-tab-x-family-message.txt",
                     "e1-tab-x-sale-end.ics"]
    assert "실제 발송하지 않음" in (outbox / "e1-tab-x-family-message.txt").read_text(encoding="utf-8")
    assert "DTSTART;VALUE=DATE:20261214" in (outbox / "e1-tab-x-sale-end.ics").read_text(encoding="utf-8")
    card = (outbox / "e1-tab-x-card.md").read_text(encoding="utf-8")
    for needle in ("적용 순서", "쿠폰", "A카드", "434,000원", "90일 평소가"):
        assert needle in card


def test_card_is_one_actionable_page(tmp_path):
    """결과 카드 맨 위 한 줄 결론 · 할 일 단계(쿠폰 → 카드 → 결제) · 판매처 링크 · 가족 메시지 상태.
    기대 문장은 01 의 값(12-14 종료 · 가나몰 · A카드 · 434,000원)에서 손으로 적었다."""
    res = _run(EXAMPLES / "01_action", tmp_path)
    md = (Path(res["outbox"]) / "e1-tab-x-card.md").read_text(encoding="utf-8")
    lines = md.splitlines()
    assert lines[2] == "**12-14 23:59 전 가나몰에서 A카드로 434,000원**"
    todo = md.split("## 할 일")[1].split("##")[0]
    assert todo.index("쿠폰 받기") < todo.index("결제 카드 선택") < todo.index("결제 — 최종 434,000원")
    assert "https://ganamall.example/p/tab-x" in md
    assert "## 가족 메시지" in md and "보냄(사용자 승인)" in md and "434,000원에 사려고 해요" in md


def test_offline_family_message_compares_paid_prices(tmp_path):
    """대역 모델의 가족 메시지는 결제가(434,000원)를 90일 평소 결제가(465,000원)와 견준다. 판매가 평소가(488,000원) 아님."""
    res = _run(EXAMPLES / "01_action", tmp_path)
    text = (Path(res["outbox"]) / "e1-tab-x-family-message.txt").read_text(encoding="utf-8")
    assert "90일 평소 결제가 465,000원" in text and "488,000" not in text


def test_user_rejection_leaves_no_file_and_no_suppression(tmp_path):
    """사용자가 승인 관문에서 가족 메시지를 거절하면 보내지 않음으로만 기록하고 구매 억제를 만들지 않는다."""
    res = _run(config.REPO_ROOT / "tests" / "cases" / "Y1_user_reject_no_suppression", tmp_path)
    rec = res["records"][0]
    names = {p.name for p in Path(res["outbox"]).iterdir()}
    assert "e1-tab-x-family-message.txt" not in names
    assert rec["state_after"]["rejection"] is None and rec["state_after"]["pending_family"] is None
    assert "보내지 않음" in rec["card"]["family_status"]


def test_edit_decision_uses_human_text(tmp_path):
    res = _run(EXAMPLES / "07_personalize", tmp_path)
    text = (Path(res["outbox"]) / "e3-tab-x-family-message.txt").read_text(encoding="utf-8")
    assert "내일 받을 수 있는 다라마켓" in text
