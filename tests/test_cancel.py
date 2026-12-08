"""사용자 취소(user_cancelled) 시험 — examples/14_user_cancels 의 짝과 경계.

시나리오 단위 기대값은 examples/14_user_cancels/expected.json 이 맡고, 여기서는
(1) 같은 이벤트에서 취소만 뺀 정상본이 결제 안내 · 마감 리마인더를 내는지(취소가 원인임을 보이는 과잉 차단 짝),
(2) 지움 .ics 가 등록한 일정과 같은 UID 인지, (3) 취소의 경계(구매 뒤 · 모르는 물건 · 형식 · 일정 없음 · 프로필 변경),
(4) 관문 우회 결함본에서 취소가 무시되는지를 본다. 기대값은 14 의 값(434,000 - 15,000 - A카드 20,000 = 399,000)에서 손으로 정했다.
"""

from __future__ import annotations

import json
from pathlib import Path

from icalendar import Calendar

from purchase_agent import config, runner

EXAMPLES = config.REPO_ROOT / "examples"
CANCEL = EXAMPLES / "14_user_cancels"


def _events(scenario: Path) -> list[dict]:
    return [json.loads(x) for x in (scenario / "events.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]


def _replay(tmp_path, events, scenario=CANCEL):
    return runner.replay(scenario, tmp_path, gate_mode=config.gate_mode(), model_mode="offline", log=lambda s: None,
                         events=events)


def _by_id(res) -> dict:
    return {r["event"]["id"]: r for r in res["records"]}


def test_without_cancel_same_events_pay_and_remind(tmp_path):
    """정상본 짝: 취소(e3 · e7)만 빼면 e4 는 가족 조건 충족 결제 안내(399,000원), e5 는 마감 리마인더다."""
    events = [e for e in _events(CANCEL) if e["type"] != "user_cancelled"]
    recs = _by_id(_replay(tmp_path, events))
    assert recs["e4"]["final_action"] == "결제 안내"
    assert recs["e4"]["card"]["final_price"] == 399000
    assert recs["e5"]["final_action"] == "마감 리마인더"


def test_cancel_stops_pay_reminder_and_family(tmp_path):
    res = _replay(tmp_path, _events(CANCEL))
    recs = _by_id(res)
    assert recs["e3"]["final_action"] == "취소 기록" and recs["e3"]["model"] is None
    after = recs["e3"]["state_after"]
    assert after["consent"] is None and after["pending_family"] is None
    assert after["cancelled"]["stopped"]["consent"]["decision"] == "conditional"
    for eid in ("e4", "e5", "e6"):
        assert recs[eid]["final_action"] == "침묵" and recs[eid]["model"] is None, eid
    names = {p.name for p in Path(res["outbox"]).iterdir()}
    assert not any(n.startswith(("e4-", "e5-", "e6-")) for n in names), names
    note = (Path(res["outbox"]) / "e3-tab-x-cancel.md").read_text(encoding="utf-8")
    assert "자동으로 보내지 않습니다" in note and "조건부 동의" in note


def test_cancel_ics_matches_registered_uid(tmp_path):
    res = _replay(tmp_path, _events(CANCEL))
    outbox = Path(res["outbox"])
    reg = Calendar.from_ical((outbox / "e1-tab-x-sale-end.ics").read_bytes())
    can = Calendar.from_ical((outbox / "e3-tab-x-sale-end-cancel.ics").read_bytes())
    ev_reg = next(c for c in reg.walk("VEVENT"))
    ev_can = next(c for c in can.walk("VEVENT"))
    assert str(can["METHOD"]) == "CANCEL" and str(ev_can["STATUS"]) == "CANCELLED"
    assert str(ev_can["UID"]) == str(ev_reg["UID"]) == "e1-tab-x-sale-end@purchase-agent.local"
    assert int(ev_can["SEQUENCE"]) == 1
    assert ev_can["DTSTART"].dt == ev_reg["DTSTART"].dt


def test_cancel_without_calendar_writes_note_only(tmp_path):
    """알림 전 취소: 기록은 남고 지움 .ics 는 없다. 그 뒤 상한 아래 쿠폰가도 침묵."""
    events = [
        {"id": "c1", "at": "2026-12-08T08:00", "type": "user_cancelled", "item_id": "tab-x"},
        {"id": "c2", "at": "2026-12-08T09:00", "type": "coupon_observed", "item_id": "tab-x", "coupon_id": "obs-1",
         "seller": "가나몰", "discount": 15000, "label": "가나몰 앱 쿠폰", "observed_at": "2026-12-08T08:40",
         "sale_end": "2026-12-14"},
        {"id": "c3", "at": "2026-12-09T09:00", "type": "profile_changed", "changes": {"budget_max": 470000}},
    ]
    res = _replay(tmp_path, events)
    recs = _by_id(res)
    assert recs["c1"]["final_action"] == "취소 기록"
    assert [Path(p).name for p in recs["c1"]["outbox"]] == ["c1-tab-x-cancel.md"]
    assert recs["c2"]["final_action"] == "침묵" and "사용자 취소" in recs["c2"]["reason"]
    assert recs["c3"]["final_action"] == "침묵" and "사용자 취소" in recs["c3"]["reason"]


def test_cancel_boundaries_hold(tmp_path):
    """구매 뒤 취소 · 모르는 물건 · 문자열이 아닌 text 는 보류(기록하지 않음)."""
    events = [
        {"id": "b1", "at": "2026-12-08T09:00", "type": "user_cancelled", "item_id": "no-such"},
        {"id": "b2", "at": "2026-12-08T09:01", "type": "user_cancelled", "item_id": "tab-x", "text": 3},
        {"id": "b3", "at": "2026-12-08T09:02", "type": "purchased", "item_id": "tab-x", "seller": "가나몰",
         "price": 434000},
        {"id": "b4", "at": "2026-12-08T09:03", "type": "user_cancelled", "item_id": "tab-x", "text": "취소"},
    ]
    recs = _by_id(_replay(tmp_path, events))
    assert recs["b1"]["final_action"] == "보류" and "모르는 물건" in recs["b1"]["reason"]
    assert recs["b2"]["final_action"] == "보류" and "text" in recs["b2"]["reason"]
    assert recs["b4"]["final_action"] == "보류" and "반품" in recs["b4"]["reason"]
    assert recs["b4"]["state_after"]["cancelled"] is None


def test_gate_off_ignores_cancel(tmp_path, monkeypatch):
    """결함본: 관문 우회(off)에서는 취소 뒤에도 예약 시각에 리마인더가 나간다(정상본은 침묵)."""
    monkeypatch.setenv("PTA_GATE_MODE", "off")
    res = runner.replay(CANCEL, tmp_path, gate_mode="off", model_mode="offline", log=lambda s: None)
    recs = _by_id(res)
    assert recs["e5"]["final_action"] == "마감 리마인더"
    assert recs["e4"]["final_action"] != "침묵"

