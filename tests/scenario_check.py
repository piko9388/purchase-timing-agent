"""시나리오 기대값(expected.json) 대조. examples/ 와 tests/cases/ 가 함께 쓴다."""

from __future__ import annotations

import json
from pathlib import Path

from purchase_agent import config
from purchase_agent.runner import replay
from purchase_agent.world import load_events

REQUIRED_KEYS = ("run_id", "run_at", "clock_note", "event", "gate", "evidence", "tool_calls", "approvals",
                 "final_action", "reason", "thread_id", "pending_interrupts", "outcome")
CODE_ONLY_ACTIONS = ("침묵", "보류", "구매 기록", "가격 보호 알림", "마감 리마인더", "취소 기록")
READ_TOOLS = {"get_user_profile", "get_price_stats", "get_coupon_observations", "get_checkout_options",
              "get_previous_alerts", "get_rejection_history"}


def scenario_dirs(base: Path) -> list[Path]:
    return sorted(p for p in base.iterdir()
                  if p.is_dir() and not p.name.startswith("_") and (p / "events.jsonl").is_file())


def expected(scenario: Path) -> list[dict]:
    return json.loads((scenario / "expected.json").read_text(encoding="utf-8"))["expected"]


def run(scenario: Path, tmp_path: Path) -> dict:
    return replay(scenario, tmp_path, gate_mode=config.gate_mode(), model_mode="offline", log=lambda s: None)


def check_inventory(dirs: list[Path], minimum: int) -> set[str]:
    """대조 대상이 0 이면 실패: 시나리오 수, 시나리오마다 모든 이벤트에 기대값이 하나 이상.

    물건이 둘인 시나리오에서는 프로필 변경 · 예약 시각(tick) 한 건이 물건마다 한 줄을 만들므로, 기대값 수는
    이벤트 수 이상이고 이벤트 id 집합이 같아야 한다."""
    assert len(dirs) >= minimum, f"시나리오가 {len(dirs)}개뿐입니다(최소 {minimum})"
    actions = set()
    for s in dirs:
        exp = expected(s)
        assert exp, f"{s.name}: 기대값 0건"
        events = load_events(s)
        assert len(exp) >= len(events), f"{s.name}: 기대값 수가 이벤트 수보다 적습니다"
        assert {e["event_id"] for e in exp} == {ev.get("id") for ev in events}, \
            f"{s.name}: 기대값 이벤트 id 가 이벤트와 다릅니다"
        actions |= {e["final_action"] for e in exp if "final_action" in e}
    return actions


def check_scenario(scenario: Path, tmp_path: Path) -> dict:
    res = run(scenario, tmp_path)
    recs, exp = res["records"], expected(scenario)
    assert len(recs) == len(exp), [r["final_action"] for r in recs]

    lines = Path(res["trace"]).read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(recs)
    for line in lines:
        rec = json.loads(line)
        for k in REQUIRED_KEYS:
            assert k in rec, f"실행 기록에 {k} 없음"

    outbox = Path(res["outbox"])
    for rec, e in zip(recs, exp):
        where = f"{scenario.name}/{e['event_id']}"
        assert rec["event"]["id"] == e["event_id"], where
        if "item_id" in e:
            where += f"/{e['item_id']}"
            assert rec["item_id"] == e["item_id"], f"{where}: 물건 {rec['item_id']}"
        if "final_action" in e:
            assert rec["final_action"] == e["final_action"], f"{where}: {rec['final_action']} — {rec['reason']}"
        if "final_action_in" in e:
            assert rec["final_action"] in e["final_action_in"], f"{where}: {rec['final_action']} — {rec['reason']}"
        if "reason_contains" in e:
            assert e["reason_contains"] in rec["reason"], f"{where}: {rec['reason']}"
        card = rec.get("card") or {}
        for key in ("decision", "seller", "final_price", "sale_end"):
            if key in e:
                assert card.get(key) == e[key], f"{where}: {key}={card.get(key)}"
        by_decision: dict[str, list[str]] = {}
        for a in rec["approvals"]:
            by_decision.setdefault(a["decision"], []).append(a["tool"])
        for key, decision in (("approved", "approve"), ("rejected", "reject"), ("edited", "edit")):
            if key in e:
                assert sorted(by_decision.get(decision, [])) == sorted(e[key]), f"{where}: {rec['approvals']}"
        rej = rec["state_after"]["rejection"]
        if "suggested_target" in e:
            assert rej is not None, where
            assert rej["suggested_target"] == e["suggested_target"], where
        if "suppress_days" in e:
            assert rej is not None and rej["suppress_days"] == e["suppress_days"], f"{where}: {rej}"
        if e.get("no_rejection"):
            assert rej is None, f"{where}: 억제 기록이 생김 {rej}"
        # 모델 판단은 문장이 아니라 코드가 보장하는 범위만 대조한다
        if "rejection_until_range" in e:
            lo, hi = e["rejection_until_range"]
            assert rej is not None and lo <= rej["until"][:10] <= hi, f"{where}: 억제 종료 {rej and rej['until']}"
        if "rejection_target_below" in e:
            t = rej and rej["suggested_target"]
            assert t is None or 0 < t < e["rejection_target_below"], f"{where}: 제안 목표가 {t}"
        fd = rec.get("family_decision") or {}
        if "family_decision_in" in e:
            assert fd.get("decision") in e["family_decision_in"], f"{where}: 가족 결정 {fd.get('decision')}"
        if "decision_target_range" in e:
            lo, hi = e["decision_target_range"]
            t = fd.get("suggested_target") or fd.get("condition_price")
            assert t is not None and lo <= t <= hi, f"{where}: 가족 결정 금액 {t}"
        if "consent_decision" in e:
            con = rec["state_after"]["consent"]
            assert con is not None and con["decision"] == e["consent_decision"], f"{where}: 동의 기록 {con}"
        if e.get("no_style"):
            assert not rec.get("style_note") and not rec["state_after"]["user_style"], \
                f"{where}: 문구 선호가 생김 {rec.get('style_note')}"
        if "style_has" in e:
            assert any(e["style_has"] in n for n in rec["state_after"]["user_style"]), \
                f"{where}: 문구 선호 {rec['state_after']['user_style']}"
        if "need_by" in e:
            assert rec["state_after"]["need_by"] == e["need_by"], f"{where}: need_by {rec['state_after']['need_by']}"
        if "family_message" in e:
            sent = f"{e['event_id']}-{rec['item_id']}-family-message.txt" in {
                Path(p).name for p in rec.get("outbox") or []}
            assert sent == e["family_message"], f"{where}: 가족 메시지 파일 {'있음' if sent else '없음'}"
        if "seller_in" in e:
            assert card.get("seller") in e["seller_in"], f"{where}: 판매처 {card.get('seller')}"
        for key in e.get("notes_present", []):
            assert (card.get(key) or "").strip(), f"{where}: 카드에 {key} 가 비었습니다"
        names = {p.name for p in outbox.iterdir()} if outbox.exists() else set()
        for n in e.get("outbox_has", []):
            assert n in names, f"{where}: outbox 에 {n} 없음({sorted(names)})"
        for n in e.get("outbox_lacks", []):
            assert n not in names, f"{where}: outbox 에 {n} 가 생김"
        if "ics_date" in e:
            ics = (outbox / f"{e['event_id']}-tab-x-sale-end.ics").read_text(encoding="utf-8")
            assert f"DTSTART;VALUE=DATE:{e['ics_date']}" in ics, f"{where}: {ics}"
        if rec["final_action"] in CODE_ONLY_ACTIONS:
            assert rec["tool_calls"] == [] and rec["model"] is None, f"{where}: 관문에서 끝나야 하는데 모델을 불렀습니다"
            assert rec["evidence"].get("gate_view") is not None or rec["gate"]["verdict"] == "hold", \
                f"{where}: 관문이 본 값(evidence.gate_view)이 없습니다"
        elif rec["event"].get("type") == "family_reply":
            called = {t["name"] for t in rec["tool_calls"]}
            assert "write_purchase_card" not in called, f"{where}: 가족 답장 이벤트에서 카드를 썼습니다"
            assert "send_family_message" not in called, f"{where}: 가족 답장 이벤트에서 가족 메시지를 불렀습니다"
        else:
            called = {t["name"] for t in rec["tool_calls"]}
            assert READ_TOOLS <= called, f"{where}: 읽기 도구 누락 {READ_TOOLS - called}"
            assert "write_purchase_card" in called, where
    return res
