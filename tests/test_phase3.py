"""3단계 개선 시험: 승인 관문과 가족 답장 분리 · 일 닫기(A), 실행 가능한 카드(B), 확인된 결함(C), 실행 기록(D).

시나리오 단위 시험은 tests/cases/Y*_ · examples/04 · 05 · 07 · 08 · 10 이 맡고, 여기서는 단위 · 통제 시험을 본다.
이번 수정 전 코드에서 각 시험이 따로 실패하는지 보려고, 새 이름은 시험 안에서 불러온다.
기대값은 지시의 기대 행동과 예제 값에서 손으로 정했다(코드 출력을 옮기지 않음).
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from langchain_core.messages import AIMessage, ToolMessage

from purchase_agent import agent as agent_mod
from purchase_agent import config, runner
from purchase_agent.gate import run_gate
from purchase_agent.offline_model import OfflinePolicyModel
from purchase_agent.world import World, load_events

EXAMPLES = config.REPO_ROOT / "examples"
CASES = config.REPO_ROOT / "tests" / "cases"
PKG = config.REPO_ROOT / "purchase_agent"


def _replay(tmp_path, scenario, **kw):
    return runner.replay(scenario, tmp_path, model_mode="offline", log=lambda s: None, **kw)


# ---- A. 가족 동의 뒤에는 가족에게 다시 묻지 않는다(코드가 막음) ----
class _AlwaysAsk(OfflinePolicyModel):
    """가족 동의 뒤 결제 안내 판단에서도 send_family_message 를 부른다(결함 모델)."""

    def _next(self, messages):
        msg = super()._next(messages)
        sent = any(isinstance(m, ToolMessage) and m.name == "send_family_message" for m in messages)
        if not msg.tool_calls and not sent and "write_purchase_card" in {m.name for m in messages
                                                                          if isinstance(m, ToolMessage)}:
            return AIMessage(content="", tool_calls=[{"name": "send_family_message", "id": "ask-again", "args": {
                "recipient": "가족(배우자)", "message": "다시 물어봐요"}}])
        return msg


def test_consented_item_never_asks_family_again(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_mod, "build_model", lambda mode: (_AlwaysAsk(), "always-ask"))
    recs = _replay(tmp_path, EXAMPLES / "10_conditional_consent")["records"]
    pay = next(r for r in recs if r["event"]["id"] == "e4")
    assert pay["final_action"] == "결제 안내"
    ask = next(t for t in pay["tool_calls"] if t["id"] == "ask-again")
    assert ask["status"] == "error" and "다시 묻지 않습니다" in ask["result"]
    assert all(a["tool"] != "send_family_message" for a in pay["approvals"])


def test_family_reply_cannot_write_card(tmp_path, monkeypatch):
    """가족 답장 이벤트에서 카드 · 승인 도구를 부르면 실행하지 않는다."""
    class _CardInReply(OfflinePolicyModel):
        def _family_reply(self, task, tail, calls_made, n):
            if not calls_made:
                return AIMessage(content="", tool_calls=[{"name": "send_family_message", "id": "x", "args": {
                    "recipient": "가족(배우자)", "message": "답장 이벤트에서 보냄"}}])
            return super()._family_reply(task, tail, calls_made[1:], n)

    monkeypatch.setattr(agent_mod, "build_model", lambda mode: (_CardInReply(), "card-in-reply"))
    recs = _replay(tmp_path, EXAMPLES / "10_conditional_consent")["records"]
    reply = recs[1]
    x = next(t for t in reply["tool_calls"] if t["id"] == "x")
    assert x["status"] == "error" and "쓰지 않는 도구" in x["result"] and reply["approvals"] == []


def test_need_by_from_family_persists_in_state(tmp_path):
    """가족 답장의 받는 날짜는 상태(profile_overrides)에 남아 다음 재생에서도 프로필 need_by 가 된다."""
    res = _replay(tmp_path, CASES / "Y6_need_by_from_family")
    state = json.loads(Path(res["state"]).read_text(encoding="utf-8"))
    assert state["profile_overrides"]["need_by"] == "2026-12-10"
    sc = tmp_path / "sc"
    sc.mkdir()
    (sc / "state.json").write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    (sc / "events.jsonl").write_text("{}\n", encoding="utf-8")
    assert World.load(sc).need_by() == "2026-12-10"


# ---- B. 카드 ----
def test_send_message_amounts_checked(tmp_path, monkeypatch):
    """모델이 쓴 가족 메시지 속 금액이 도구 값이 아니면 사용자에게 묻지 않고 거부한다(정상본: 01 은 승인으로 보냄)."""
    class _BadAmount(OfflinePolicyModel):
        def _next(self, messages):
            msg = super()._next(messages)
            for tc in msg.tool_calls:
                if tc["name"] == "send_family_message":
                    tc["args"] = dict(tc["args"], message="123,456원에 사려고 해요")
            return msg

    monkeypatch.setattr(agent_mod, "build_model", lambda mode: (_BadAmount(), "bad-amount"))
    rec = _replay(tmp_path / "bad", EXAMPLES / "01_action")["records"][0]
    send = [t for t in rec["tool_calls"] if t["name"] == "send_family_message"]
    assert send and send[0]["status"] == "error" and "123,456원" in send[0]["result"]
    assert all(a["tool"] != "send_family_message" for a in rec["approvals"])
    monkeypatch.undo()
    good = _replay(tmp_path / "good", EXAMPLES / "01_action")["records"][0]
    assert [a["decision"] for a in good["approvals"] if a["tool"] == "send_family_message"] == ["approve"]


def test_human_edited_message_not_amount_checked(tmp_path):
    """사람이 고친 문구(07 e3, 「438,000원이에요」)는 그대로 보낸다. 사람 문장은 금액 대조 대상이 아니다."""
    recs = _replay(tmp_path, EXAMPLES / "07_personalize")["records"]
    e3 = recs[2]
    assert [a["decision"] for a in e3["approvals"] if a["tool"] == "send_family_message"] == ["edit"]
    assert e3["state_after"]["pending_family"]["message"].startswith("내일 받을 수 있는 다라마켓")


# ---- C. 확인된 결함 ----
def test_latest_coupon_observation_wins():
    """(C.1) 같은 판매처 · 같은 coupon_id 를 두 번 관찰하면 최신 관찰(할인 10,000원)을 쓴다. 최대 할인(15,000원) 아님."""
    world = World.load(EXAMPLES / "01_action")
    for ev in load_events(CASES / "Y7_coupon_discount_shrinks"):
        run_gate(ev, world, "normal")
    gana = next(o for o in world.checkout_options("tab-x", world.stale_obs_keys()) if o["seller"] == "가나몰")
    assert gana["final_price"] == 439000
    view = world.coupon_view("tab-x", world.stale_obs_keys())
    assert [c["discount"] for c in view["valid"]] == [10000]
    assert "더 최근 관찰" in view["excluded"][0]["excluded_reason"]


def test_profile_change_rejudges_items_without_alerts(tmp_path):
    """(C.2) 프로필 변경은 알림 기록이 있는 물건만이 아니라 모든 물건을 다시 판단한다."""
    world = World.load(EXAMPLES / "01_action")
    world.items["tab-y"] = {"id": "tab-y", "name": "시험 물건 Y", "target": 440000, "reference_price": 520000}
    run_gate(load_events(EXAMPLES / "01_action")[0], world, "normal")
    world.state["alerts"]["tab-x"] = {"at": "2026-12-08T09:00", "decision": "buy_now", "seller": "가나몰",
                                      "final_price": 434000, "pref_final": 434000, "basis_coupons": []}
    ev = {"id": "p1", "at": "2026-12-08T10:00", "type": "profile_changed", "changes": {"budget_max": 430000}}
    results = run_gate(ev, world, "normal")
    assert sorted(r.item_id for r in results) == ["tab-x", "tab-y"]


def test_no_wrong_particle_after_won():
    """(C.5) won() 은 「원」으로 끝나므로 바로 뒤에 「로 · 를 · 가 · 와 · 는」을 붙이면 조사 오류다(원으로 · 원을 · 원이 …)."""
    bad = []
    for path in sorted(PKG.glob("*.py")):
        for no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"won\([^{}]*\)\}(로|를|가|와|는)", line):
                bad.append(f"{path.name}:{no}: {line.strip()}")
    assert not bad, "\n".join(bad)


def test_particle_in_output(tmp_path):
    """(C.5) 실제 출력: D 사례 정정 사유는 「464,000원으로 지금 사기 상한」."""
    from purchase_agent.world import won_josa
    assert won_josa(449000, "으로") == "449,000원으로" and won_josa(434000, "을") == "434,000원을"
    rec = _replay(tmp_path, CASES / "D_price_rise_after_buy")["records"][1]
    assert "464,000원으로 지금 사기 상한" in rec["reason"] and "원로" not in rec["reason"]


def test_stale_coupon_wording(tmp_path):
    """(C.6) 7일 지나 뺀 쿠폰은 「만료」가 아니라 「7일 넘게 다시 확인하지 못함」. 관문 사유와 프롬프트 둘 다."""
    recs = _replay(tmp_path, EXAMPLES / "06_correction")["records"]
    assert "7일 넘게 다시 확인하지 못함" in recs[0]["reason"]
    assert all("만료" not in r["reason"] for r in recs)
    assert "7일 넘게 다시 확인하지 못함" in agent_mod.SYSTEM_PROMPT


def test_realert_threshold_constants_in_config():
    """(C.4) 다시 알림 문턱 상수는 config 에 있다. 02 e4(434,000 → 430,000원)는 넘고, 09 e4(435,000 → 433,000원) ·
    02 e5(430,000 → 428,000원)는 넘지 않는다."""
    from purchase_agent.gate import realert_threshold
    assert hasattr(config, "REALERT_MIN_DROP_RATIO") and hasattr(config, "REALERT_MIN_DROP_WON")
    assert 434000 - 430000 >= realert_threshold(434000)
    assert 435000 - 433000 < realert_threshold(435000)
    assert 430000 - 428000 < realert_threshold(430000)


# ---- D. 실행 기록 ----
def test_user_rejected_call_status_is_rejected(tmp_path):
    """(D.1) 승인 관문에서 사용자가 거절한 도구 호출은 status=rejected(도구 거부 error 와 구분)."""
    rec = _replay(tmp_path, CASES / "Y1_user_reject_no_suppression")["records"][0]
    send = [t for t in rec["tool_calls"] if t["name"] == "send_family_message"]
    assert [t["status"] for t in send] == ["rejected"]


def test_summary_is_after_last_approval():
    """(D.2) 요약은 모든 승인 재개가 끝난 뒤의 마지막 모델 문장. 승인 전에 쓴 문장은 쓰지 않는다."""
    from purchase_agent.agent import final_summary
    before = AIMessage(content="가족에게 메시지를 보냈습니다.", tool_calls=[
        {"name": "send_family_message", "id": "s1", "args": {}}])
    early_text = AIMessage(content="가족에게 메시지를 보냈습니다.")
    rejected = ToolMessage(content="User rejected the tool call for `send_family_message` with reason: 아니",
                           name="send_family_message", tool_call_id="s1", status="error")
    after = AIMessage(content="사용자가 거절해 메시지를 보내지 않았습니다.")
    assert final_summary([early_text, before, rejected]) == ""
    assert final_summary([early_text, before, rejected, after]) == "사용자가 거절해 메시지를 보내지 않았습니다."


def test_trace_outcome_clock_and_gate_view(tmp_path):
    """(D.2 · D.3 · D.4) 코드가 만든 outcome 한 줄, 합성 시계 안내, 침묵 줄의 관문이 본 값."""
    res = _replay(tmp_path, CASES / "Y1_user_reject_no_suppression")
    recs = [json.loads(x) for x in Path(res["trace"]).read_text(encoding="utf-8").splitlines()]
    assert "send_family_message=reject" in recs[0]["outcome"] and "승인 거절" in recs[0]["outcome"]
    assert all("합성 시계" in r["clock_note"] for r in recs)
    silent = _replay(tmp_path / "b", EXAMPLES / "02_silent")["records"][1]
    view = silent["evidence"]["gate_view"]
    assert view["buy_cap"] == 440000 and view["preferred"]["final_price"] == 434000
    assert view["previous_alert"]["final_price"] == 434000


def test_readme_fence_and_first_run_offline():
    """(D.5) README 첫 코드 펜스(흐름)는 표 앞에서 닫히고, 첫 실행 예시는 --model offline 을 명시한다."""
    text = (config.REPO_ROOT / "README.md").read_text(encoding="utf-8")
    first = text.index("```")
    close = text.index("```", first + 3)
    assert "| 일 |" not in text[first:close] and "| 파일 |" not in text[first:close]
    run_block = text[text.index("## 설치와 실행"):]
    assert "run examples/01_action --model offline" in run_block.split("```")[1]
    assert "jq" in text and "family_reply" in text


def test_real_eval_meta_has_commit_prompt_and_time():
    """(D.6) real_eval 요약에 커밋 해시 · 프롬프트 해시 · 실행 시각이 들어간다(모델을 부르지 않는 함수만 시험)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("real_eval", config.REPO_ROOT / "scripts" / "real_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    meta = mod.run_meta()
    assert re.fullmatch(r"[0-9a-f]{7,40}(\+dirty)?|unknown", meta["commit"])
    assert re.fullmatch(r"[0-9a-f]{64}", meta["prompt_sha256"])
    datetime.fromisoformat(meta["run_at"])


def test_reject_phrases_scoring():
    """(D.6) 거절 문장 표는 결정 · 억제 종료일 범위 · 제안가 · need_by 를 사람이 정한 범위로 채점한다(결함 행은 틀림)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("reject_phrases", config.REPO_ROOT / "scripts" / "reject_phrases.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    want = mod.want(["reject", "wait_until"], ["2027-01-01", "2027-01-01"], [400000, 410000], mod.NONE)
    good = {"decision": "reject", "until": "2027-01-01", "target": 410000, "need_by": None}
    assert all(mod.score(good, want).values())
    for bad in ({"until": "2026-12-22"}, {"target": None}, {"decision": "agree"}, {"need_by": "2026-12-19"}):
        assert not all(mod.score(good | bad, want).values()), bad
    assert len(mod.PHRASES) >= 12 and all(len(p) == 3 for p in mod.PHRASES)
