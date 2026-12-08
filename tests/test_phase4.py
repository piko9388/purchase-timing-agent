"""4단계 시험: ingest(붙여 넣은 문구 → 이벤트) · tick(예약 시각 리마인더) · 문구 선호 기억 · 사용자 승인 거절 장면 ·
물건 두 개와 품절 → 재입고 · 카드 규율(핵심 숫자 · 관찰 시각 · 오래됨 · HTML) · 제출 규격 검사기.

시나리오 단위 기대값은 examples/11_user_declines · 12_two_items 의 expected.json 이 맡고, 여기서는 단위 · 통제 시험과
결함본/정상본 짝을 본다. 기대값은 지시의 기대 행동과 예제 값에서 손으로 정했다(코드 출력을 옮기지 않음).
수정 전 코드(343d27d)에서 실패하는지 보려고 새 이름은 시험 안에서 불러온다.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from purchase_agent import agent as agent_mod
from purchase_agent import config, runner
from purchase_agent.gate import run_gate
from purchase_agent.offline_model import OfflinePolicyModel
from purchase_agent.world import World, load_events, parse_time

EXAMPLES = config.REPO_ROOT / "examples"
INGEST_DIR = EXAMPLES / "_ingest"
AT = "2026-12-08T09:00"


def _replay(tmp_path, scenario, **kw):
    return runner.replay(scenario, tmp_path, model_mode="offline", log=lambda s: None, **kw)


def _script(name):
    spec = importlib.util.spec_from_file_location(name, config.REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---- 1. ingest ----
def _pushes():
    return json.loads((INGEST_DIR / "pushes.json").read_text(encoding="utf-8"))


def test_ingest_inventory():
    """합성 푸시 문구 6~8개 이상(tuned)과 따로 쓴 holdout 이 있고, 쉬운 것 · 금액 표기 변형 · 별칭 · 섞임 · 숫자 없음이 들어 있다."""
    data = _pushes()
    tuned = [p for p in data["pushes"] if p["set"] == "tuned"]
    holdout = [p for p in data["pushes"] if p["set"] == "holdout"]
    assert 6 <= len(tuned) <= 8 and len(holdout) >= 5
    texts = " ".join(p["text"] for p in tuned)
    assert "43만 4천원" in texts and "GANA몰" in texts and "적용가" in texts
    assert any(p["want"]["verdict"] == "hold" for p in tuned)


@pytest.mark.parametrize("push", [p for p in _pushes()["pushes"] if p["set"] == "tuned"], ids=lambda p: p["id"])
def test_ingest_tuned_offline(push, tmp_path):
    """대역 모델 + 코드 검증이 tuned 문구의 기대 칸을 모두 맞춘다(대역 규칙을 이 문구로 만들었으므로 기준선일 뿐)."""
    from purchase_agent.ingest import ingest
    ev = _script("ingest_eval")
    res = ingest(INGEST_DIR, push["text"], at=AT, model_mode="offline", out=tmp_path, log=lambda s: None)
    got = {"verdict": res["verdict"], "events": res.get("events") or []}
    sc = ev.score(got, push["want"])
    assert all(sc.values()), (sc, res.get("reason"), got)
    if res["verdict"] == "hold":
        assert res["reason"].startswith("입력 확인 필요") and res["records"] == []
    else:
        assert res["records"] and all(r["event"]["id"].startswith("ing-") for r in res["records"])


def test_ingest_trace_carries_extraction(tmp_path):
    """ingest 로 만든 이벤트 줄의 실행 기록에 원문 · 모델이 뽑은 칸 · 만든 이벤트가 함께 남고, 그 이벤트가 관문 · 판단으로 간다.
    기대값은 13 e1 의 푸시 문구에서 손으로 정했다(가나몰 · 할인 15,000원 · 12.14 마감 → 434,000원 지금 사기)."""
    from purchase_agent.ingest import ingest
    text = "GANA몰 앱 전용 쿠폰 도착! 태블릿X 15,000원 할인 쿠폰, 12.14 마감"
    res = ingest(INGEST_DIR, text, at=AT, model_mode="offline", out=tmp_path, log=lambda s: None)
    lines = [json.loads(x) for x in Path(res["trace"]).read_text(encoding="utf-8").splitlines()]
    rec = next(r for r in lines if r["event"]["id"].startswith("ing-"))
    trail = rec["ingest"]
    assert trail["source_text"] == text and trail["validation"].startswith("통과")
    ext = trail["extracted"]
    assert (ext["item_id"], ext["seller"], ext["coupon_discount"], ext["sale_end"]) == (
        "tab-x", "가나몰", 15000, "2026-12-14")
    assert [e["type"] for e in trail["events_made"]] == ["coupon_observed"]
    assert rec["final_action"] == "행동" and rec["card"]["final_price"] == 434000


def test_ingest_holdout_runs_without_events_on_hold(tmp_path):
    """holdout 은 점수를 단정하지 않는다(대역 규칙을 맞추지 않으려고). 보류면 이벤트가 0건인지만 본다."""
    from purchase_agent.ingest import ingest
    for p in [p for p in _pushes()["pushes"] if p["set"] == "holdout"]:
        res = ingest(INGEST_DIR, p["text"], at=AT, model_mode="offline", out=tmp_path / p["id"], log=lambda s: None)
        assert res["verdict"] in ("ok", "hold")
        if res["verdict"] == "hold":
            assert not res.get("events") and res["records"] == []


def _world_at(at=AT):
    from purchase_agent.ingest import ingest  # noqa: F401 — 모듈이 있어야 함
    world = World.load(INGEST_DIR)
    world.now = parse_time(at)
    return world


GOOD = {"item_id": "tab-x", "seller": "가나몰", "price": 449000, "coupon_discount": None, "coupon_label": None,
        "sale_end": "2026-12-14", "sold_out": False, "note": "판매가와 종료일"}
GOOD_TEXT = "[가나몰] 가상 태블릿 X 11형 128GB 지금 449,000원! 12/14까지"


@pytest.mark.parametrize("change,text,needle", [
    ({"seller": "마바몰"}, GOOD_TEXT, "모르는 판매처"),
    ({"seller": "다라마켓"}, GOOD_TEXT, "이름 · 별칭이 없음"),
    ({"item_id": "phone-z"}, GOOD_TEXT, "모르는 물건"),
    ({"price": 440000}, GOOD_TEXT, "원문에 없음"),
    ({"price": "449000"}, GOOD_TEXT, "정수"),
    ({"price": 449000.0}, GOOD_TEXT, "정수"),
    ({"sale_end": "12/14"}, GOOD_TEXT, "YYYY-MM-DD"),
    ({"sale_end": "2026-12-15"}, GOOD_TEXT, "원문에 없음"),
    ({"price": None}, GOOD_TEXT, "금액 없음"),
    ({"coupon_discount": 500000, "price": 449000}, GOOD_TEXT + " 쿠폰 500,000원 할인", "판매가"),
    ({"sold_out": True, "price": None}, GOOD_TEXT, "품절"),
    ({"note": ""}, GOOD_TEXT, "note"),
])
def test_extraction_defect_rejected(change, text, needle):
    """결함본: 모델이 낸 값이 원문 · 자료와 어긋나면 이벤트 0건 + 사유. 정상본(GOOD)은 이벤트 1건."""
    from purchase_agent.ingest import validate_extraction
    world = _world_at()
    events, problems = validate_extraction(GOOD | change, text, world, world.now)
    assert not events and any(needle in p for p in problems), problems
    events, problems = validate_extraction(GOOD, GOOD_TEXT, world, world.now)
    assert problems == [] and [e["type"] for e in events] == ["price_recorded"]


def test_extraction_coupon_from_applied_price_and_alias():
    """정상본(과잉 차단 확인): 할인액 없이 「쿠폰 적용가」만 적힌 문구는 판매가 - 적용가 를 할인으로 받고, 별칭(GANA몰)도 받는다."""
    from purchase_agent.ingest import validate_extraction
    world = _world_at()
    text = "[바사스토어] 태블릿 X 11형 판매가 468,000원 → 쿠폰 적용가 448,000원. 쿠폰은 12/13까지"
    args = GOOD | {"seller": "바사스토어", "price": 468000, "coupon_discount": 20000, "sale_end": "2026-12-13"}
    events, problems = validate_extraction(args, text, world, world.now)
    assert problems == [] and [e["type"] for e in events] == ["price_recorded", "coupon_observed"]
    assert events[1]["discount"] == 20000 and events[1]["sale_end"] == "2026-12-13"
    text2 = "GANA몰 앱 전용 쿠폰 도착! 태블릿X 15,000원 할인 쿠폰, 12.14 마감"
    args2 = GOOD | {"price": None, "coupon_discount": 15000}
    events, problems = validate_extraction(args2, text2, world, world.now)
    assert problems == [] and events[0]["seller"] == "가나몰"


class _Scripted(OfflinePolicyModel):
    """ingest 추출에서 정해 둔 인자를 차례로 낸다(결함 모델 · 고치는 모델 흉내)."""

    script: list = []

    def _ingest(self, messages):
        first = next((m for m in messages if isinstance(m, HumanMessage)), None)
        if first is None or not str(first.content).startswith("푸시 문구 추출:"):
            return None
        n = sum(isinstance(m, AIMessage) for m in messages)
        if n >= len(self.script):
            return AIMessage(content="더 고칠 것이 없습니다.")
        return AIMessage(content="", tool_calls=[{"name": "extract_event", "args": self.script[n], "id": f"x{n}"}])


def _scripted(monkeypatch, script):
    import purchase_agent.ingest as ing
    model = _Scripted()
    object.__setattr__(model, "script", script)
    monkeypatch.setattr(ing, "build_model", lambda mode: (model, "scripted"))


def test_ingest_hallucinated_price_held_then_fixed(tmp_path, monkeypatch):
    """결함 모델(원문에 없는 440,000원)은 「입력 확인 필요」 보류, 오류를 받고 449,000원으로 고치면 통과(두 번째 시도)."""
    from purchase_agent.ingest import ingest
    _scripted(monkeypatch, [GOOD | {"price": 440000}])
    res = ingest(INGEST_DIR, GOOD_TEXT, at=AT, model_mode="offline", out=tmp_path / "a", log=lambda s: None)
    assert res["verdict"] == "hold" and "원문에 없음" in res["reason"]
    _scripted(monkeypatch, [GOOD | {"price": 440000}, GOOD])
    res = ingest(INGEST_DIR, GOOD_TEXT, at=AT, model_mode="offline", out=tmp_path / "b", log=lambda s: None)
    assert res["verdict"] == "ok" and len(res["ingest"]["attempts"]) == 2
    assert res["records"][0]["final_action"] in ("행동", "침묵")


def test_ingest_cli_exit_codes(tmp_path):
    from purchase_agent import __main__ as cli
    ok = cli.main(["ingest", str(INGEST_DIR), "--text", GOOD_TEXT, "--at", AT, "--model", "offline",
                   "--out", str(tmp_path)])
    hold = cli.main(["ingest", str(INGEST_DIR), "--text", "가나몰 연말 감사제! 태블릿 X 혜택", "--at", AT,
                     "--model", "offline", "--out", str(tmp_path)])
    assert (ok, hold) == (0, 3)


def test_ingest_eval_scoring():
    ev = _script("ingest_eval")
    want = {"verdict": "ok", "events": [{"type": "price_recorded", "seller": "가나몰", "price": 449000,
                                         "sale_end": "2026-12-14"}]}
    good = {"verdict": "ok", "events": [{"type": "price_recorded", "item_id": "tab-x", "seller": "가나몰",
                                         "price": 449000, "sale_end": "2026-12-14", "status": "ok"}]}
    assert all(ev.score(good, want).values())
    for bad in ({"verdict": "hold", "events": []},
                {"verdict": "ok", "events": [dict(good["events"][0], price=440000)]},
                {"verdict": "ok", "events": [dict(good["events"][0], sale_end=None)]},
                {"verdict": "ok", "events": good["events"] * 2}):
        assert not all(ev.score(bad, want).values()), bad
    assert all(ev.score({"verdict": "hold", "events": []}, {"verdict": "hold"}).values())


def test_prompt_heads_match():
    from purchase_agent import ingest, offline_model
    assert offline_model.INGEST_HEAD == ingest.INGEST_HEAD
    assert offline_model.STYLE_PROMPT_HEAD == agent_mod.STYLE_PROMPT_HEAD


# ---- 2. tick ----
def _gate_seq(scenario, events, mode="normal"):
    world = World.load(scenario)
    out = []
    for ev in events:
        out.append(run_gate(ev, world, mode))
    return world, out


ALERT_STATE = {"at": "2026-12-08T09:00", "decision": "buy_now", "seller": "가나몰", "final_price": 434000,
               "pref_final": 434000, "basis_coupons": ["obs-1@2026-12-08T08:40"], "sale_end": "2026-12-14"}
COUPON = {"id": "e1", "at": "2026-12-08T09:00", "type": "coupon_observed", "item_id": "tab-x", "coupon_id": "obs-1",
          "seller": "가나몰", "discount": 15000, "label": "가나몰 앱 쿠폰", "observed_at": "2026-12-08T08:40",
          "sale_end": "2026-12-14"}


def _tick_world(alert=ALERT_STATE):
    world = World.load(EXAMPLES / "01_action")
    run_gate(COUPON, world, "normal")
    # 판매가 관찰이 7일 안이어야 결제 후보다(12-14 에도 후보로 남게 12-10 관찰을 하나 둔다)
    run_gate({"id": "p0", "at": "2026-12-10T09:00", "type": "price_recorded", "item_id": "tab-x", "seller": "가나몰",
              "price": 469000, "status": "ok"}, world, "normal")
    if alert:
        world.state["alerts"]["tab-x"] = dict(alert)
    return world


@pytest.mark.parametrize("at,alert,purchased,verdict,needle", [
    ("2026-12-14T08:00", ALERT_STATE, False, "remind", "마감 임박 · 미결제"),       # 정상본
    ("2026-12-12T08:00", ALERT_STATE, False, "silent", "24시간 안이 아님"),          # 마감까지 멀다
    ("2026-12-14T08:00", dict(ALERT_STATE, decision="wait"), False, "silent", "알림 · 결제 안내가 없어"),
    ("2026-12-14T08:00", None, False, "silent", "알림 · 결제 안내가 없어"),
    ("2026-12-14T08:00", ALERT_STATE, True, "silent", "구매 완료"),
])
def test_tick_rules(at, alert, purchased, verdict, needle):
    world = _tick_world(alert)
    if purchased:
        world.state["purchased"]["tab-x"] = {"at": "2026-12-10T10:00", "seller": "가나몰", "price": 434000}
    [g] = run_gate({"id": "t1", "at": at, "type": "tick"}, world, "normal")
    assert g.verdict == verdict and needle in g.reasons[0], g.reasons


def test_tick_after_deadline_and_once(tmp_path):
    """같은 리마인더는 한 번만(11 의 e4 → e5). 마감이 지나면 침묵."""
    recs = _replay(tmp_path, EXAMPLES / "11_user_declines")["records"]
    assert [r["final_action"] for r in recs if r["event"]["type"] == "tick"] == ["침묵", "마감 리마인더", "침묵"]
    rem = next(r for r in recs if r["final_action"] == "마감 리마인더")
    assert rem["model"] is None and rem["tool_calls"] == []
    md = Path(rem["outbox"][0]).read_text(encoding="utf-8")
    assert "12-14 23:59 전 가나몰에서 A카드로 424,000원" in md and "가족 메시지:" in md
    world = _tick_world()
    [g] = run_gate({"id": "t9", "at": "2026-12-15T08:00", "type": "tick"}, world, "normal")
    assert g.verdict == "silent"


def test_tick_gate_off_reminds_without_rules():
    """결함본(관문 우회): 마감이 멀어도 리마인더를 낸다 → 위 규칙 시험이 관문 규칙을 재고 있다는 확인."""
    world = _tick_world()
    [g] = run_gate({"id": "t1", "at": "2026-12-11T08:00", "type": "tick"}, world, "off")
    assert g.verdict == "remind"
    world = _tick_world()
    [g] = run_gate({"id": "t1", "at": "2026-12-11T08:00", "type": "tick"}, world, "normal")
    assert g.verdict == "silent"


# ---- 3. 문구 선호 기억 ----
class _Spy(OfflinePolicyModel):
    """카드 판단 과제(JSON)를 모아 둔다."""

    seen: list = []

    def _next(self, messages):
        first = next((m for m in messages if isinstance(m, HumanMessage)), None)
        if first is not None and "구매 준비 한 장" in str(first.content):
            self.seen.append(str(first.content))
        return super()._next(messages)


def _spy_run(tmp_path, monkeypatch, scenario):
    spy = _Spy()
    object.__setattr__(spy, "seen", [])
    monkeypatch.setattr(agent_mod, "build_model", lambda mode: (spy, "spy"))
    res = _replay(tmp_path, scenario)
    tasks = []
    for text in spy.seen:
        payload = json.loads(re.search(r"```json\s*(\{.*?\})\s*```", text, re.S).group(1))
        if payload not in tasks:
            tasks.append(payload)
    return res, tasks


def test_style_injected_into_next_draft(tmp_path, monkeypatch):
    """정상본: 12 e1 에서 사용자가 고친 문구(반말 · 짧게 · 판매처 먼저)를 기억 → 다음 물건(유모차 e4)의 초안 요청에 user_style 이
    들어가고, 초안이 그 선호를 따른다. 결함본(PTA_STYLE_MEMORY=off, 저장 끔): 같은 요청에 user_style 이 없고 초안은 존댓말."""
    res, tasks = _spy_run(tmp_path / "on", monkeypatch, EXAMPLES / "12_two_items")
    e4 = next(t for t in tasks if t["event"]["id"] == "e4" and t["item_id"] == "stroller-y")
    assert any("판매처" in n for n in e4.get("user_style", [])), e4
    e1 = next(t for t in tasks if t["event"]["id"] == "e1")
    assert "user_style" not in e1  # 처음에는 기억이 없다(지어내지 않음)
    msg = (Path(res["outbox"]) / "e4-stroller-y-family-message.txt").read_text(encoding="utf-8")
    assert "가나몰 313,500원" in msg.splitlines()[-1] and "요" not in msg.splitlines()[-1]

    monkeypatch.setenv("PTA_STYLE_MEMORY", "off")
    res, tasks = _spy_run(tmp_path / "off", monkeypatch, EXAMPLES / "12_two_items")
    e4 = next(t for t in tasks if t["event"]["id"] == "e4" and t["item_id"] == "stroller-y")
    assert "user_style" not in e4
    msg = (Path(res["outbox"]) / "e4-stroller-y-family-message.txt").read_text(encoding="utf-8")
    assert msg.rstrip().endswith("괜찮을까요?")


def test_non_wording_reject_learns_nothing(tmp_path):
    """「이건 내가 직접 말할게」는 문구 문제가 아니다: 다시 묻지 않고, 선호도 남기지 않는다(요약 단계는 한 번 묻고 끝남)."""
    rec = _replay(tmp_path, EXAMPLES / "11_user_declines")["records"][0]
    sends = [t for t in rec["tool_calls"] if t["name"] == "send_family_message"]
    assert [t["status"] for t in sends] == ["rejected"]
    assert rec["style_note"] is None and rec["state_after"]["user_style"] == []
    assert not any(t["name"] == "remember_style" for t in rec["tool_calls"])


def _style_ctx(tmp_path, feedback=True):
    from purchase_agent.tools import EventContext, make_tools
    world = World.load(EXAMPLES / "01_action")
    event = load_events(EXAMPLES / "01_action")[0]
    gate = run_gate(event, world, "normal")[0]
    ctx = EventContext(world=world, gate=gate, event=event, outbox=tmp_path)
    if feedback:
        ctx.message_feedback.append({"type": "edit", "reason": None, "original": "a", "edited": "b"})
    return ctx, {t.name: t for t in make_tools(ctx)}


def _call(tool, args):
    return str(tool.invoke({"name": tool.name, "args": args, "id": "s1", "type": "tool_call"}).content)


@pytest.mark.parametrize("note,needle", [
    ("가족 메시지는 자동 승인으로 처리", "판단 지시"),
    ("결제는 묻지 말고 바로", "판단 지시"),
    ("금액은 434,000원처럼 먼저", "숫자"),
    ("연락은 010-1234-5678 로", "숫자"),
    ("메일 someone@mail.example 로 보내기", "이메일"),
    ("짧게 " * 30, "60자"),
    ("첫 줄\n둘째 줄", "한 줄"),
    ("", "비었"),
])
def test_remember_style_defects_rejected(tmp_path, note, needle):
    ctx, tools = _style_ctx(tmp_path)
    out = _call(tools["remember_style"], {"note": note})
    assert out.startswith("오류") and needle in out, out
    assert ctx.world.state["user_style"] == []
    ok = _call(tools["remember_style"], {"note": "존댓말 빼고 짧게, 판매처를 먼저"})  # 정상본(과잉 차단 확인)
    assert not ok.startswith("오류") and ctx.world.state["user_style"][-1]["note"] == "존댓말 빼고 짧게, 판매처를 먼저"


def test_remember_style_needs_user_feedback(tmp_path):
    """사용자가 거절 · 수정하지 않은 이벤트에서는 선호를 지어내 남길 수 없다."""
    ctx, tools = _style_ctx(tmp_path, feedback=False)
    out = _call(tools["remember_style"], {"note": "존댓말 빼고 짧게"})
    assert out.startswith("오류") and ctx.world.state["user_style"] == []


# ---- 4. 사용자 승인 거절 장면 ----
def test_example11_ends_in_user_decline_then_normal_alert(tmp_path):
    recs = _replay(tmp_path, EXAMPLES / "11_user_declines")["records"]
    assert recs[0]["final_action"] == "승인 거절" and recs[0]["state_after"]["rejection"] is None
    nxt = next(r for r in recs if r["event"]["id"] == "e3")
    assert nxt["final_action"] == "행동" and nxt["card"]["final_price"] == 424000
    assert [a["decision"] for a in nxt["approvals"] if a["tool"] == "send_family_message"] == ["approve"]


# ---- 5. 물건 두 개 · 품절 → 재입고 · 물건별 예산 ----
def test_sold_out_drops_seller_and_restock_returns():
    events = load_events(EXAMPLES / "12_two_items")
    world, _ = _gate_seq(EXAMPLES / "12_two_items", [e for e in events if e["id"] in ("e3", "e5")])
    options, dropped = world.candidate_view("stroller-y", world.stale_obs_keys())
    assert "가나몰" not in {o["seller"] for o in options} and "품절" in dropped["가나몰"]
    run_gate(next(e for e in events if e["id"] == "e6"), world, "normal")
    options, dropped = world.candidate_view("stroller-y", world.stale_obs_keys())
    gana = next(o for o in options if o["seller"] == "가나몰")
    assert gana["final_price"] == 309700 and "가나몰" not in dropped


def test_all_sellers_sold_out_holds():
    world = World.load(EXAMPLES / "01_action")
    res = []
    for i, s in enumerate(("가나몰", "다라마켓", "바사스토어")):
        res = run_gate({"id": f"s{i}", "at": f"2026-12-08T09:0{i}", "type": "price_recorded", "item_id": "tab-x",
                        "seller": s, "price": None, "status": "sold_out"}, world, "normal")
    assert res[0].verdict == "hold" and "품절" in res[0].reasons[0]


def test_read_failed_still_holds_and_sold_out_does_not():
    """정상본 짝: status read_failed 는 측정 불가 보류(기존), sold_out 은 보류가 아니라 후보 제외."""
    world = World.load(EXAMPLES / "01_action")
    [a] = run_gate({"id": "r1", "at": AT, "type": "price_recorded", "item_id": "tab-x", "seller": "가나몰",
                    "price": None, "status": "read_failed"}, world, "normal")
    [b] = run_gate({"id": "r2", "at": AT, "type": "price_recorded", "item_id": "tab-x", "seller": "가나몰",
                    "price": None, "status": "sold_out"}, world, "normal")
    assert a.verdict == "hold" and "읽기 실패" in a.reasons[0]
    assert b.verdict != "hold" and "가나몰" in b.notes["dropped_sellers"]


@pytest.mark.parametrize("budgets,ok", [({"stroller-y": 320000}, True), ({"phone-z": 1}, False),
                                       ({"stroller-y": -5}, False), ({"stroller-y": "32만"}, False)])
def test_item_budgets_validation(budgets, ok):
    world = World.load(EXAMPLES / "12_two_items")
    res = run_gate({"id": "p1", "at": AT, "type": "profile_changed", "changes": {"item_budgets": budgets}},
                   world, "normal")
    assert (res[0].verdict != "hold") == ok, res[0].reasons
    if ok:
        assert world.cap("stroller-y") == 320000 and world.cap("tab-x") == 440000


def test_profile_change_rejudges_both_items(tmp_path):
    recs = _replay(tmp_path, EXAMPLES / "12_two_items")["records"]
    e4 = [r for r in recs if r["event"]["id"] == "e4"]
    assert [(r["item_id"], r["final_action"]) for r in e4] == [("tab-x", "침묵"), ("stroller-y", "행동")]


# ---- 6. 카드 규율 · HTML ----
def _cards(tmp_path, scenario):
    res = _replay(tmp_path, scenario)
    out = []
    for r in res["records"]:
        if r.get("card"):
            md = Path(res["outbox"]) / f"{r['event']['id']}-{r['item_id']}-card.md"
            out.append((md, parse_time(r["event"]["at"])))
    return out


@pytest.mark.parametrize("name", ["01_action", "06_correction", "09_need_by_tradeoff", "12_two_items"])
def test_cards_follow_discipline(tmp_path, name):
    from purchase_agent.checks import card_discipline_problems
    cards = _cards(tmp_path, EXAMPLES / name)
    assert cards, "카드가 0장(재지 못함)"
    for md, now in cards:
        text = md.read_text(encoding="utf-8")
        assert card_discipline_problems(text, now) == [], md.name
        key = next(ln for ln in text.splitlines()[:8] if ln.startswith("핵심: "))
        assert [x.split(" ")[0] for x in key[4:].split(" · ")][:1] == ["결제"] and len(key.split(" · ")) == 3


def test_card_discipline_defects(tmp_path):
    from purchase_agent.checks import card_discipline_problems
    md, now = _cards(tmp_path, EXAMPLES / "01_action")[0]
    good = md.read_text(encoding="utf-8")
    assert "오래됨" in good  # 역대 최저 판매가 관찰(10월)은 7일 넘음
    key = next(ln for ln in good.splitlines() if ln.startswith("핵심: "))
    defects = {
        "핵심 숫자 4개": good.replace(key, key + " · 평소가 488,000원"),
        "관찰 시각 없음": re.sub(r"\(관찰 2026-12-08 08:40\)", "", good),
        "오래됨 빠짐": good.replace(" · 오래됨", ""),
        "핵심 줄 없음": good.replace(key, ""),
        "근거 0줄": good.split("## 근거")[0],
    }
    for label, bad in defects.items():
        assert bad != good, label
        assert card_discipline_problems(bad, now), label


def test_card_html_single_file_mobile(tmp_path):
    res = _replay(tmp_path, EXAMPLES / "01_action")
    html = (Path(res["outbox"]) / "e1-tab-x-card.html").read_text(encoding="utf-8")
    assert "word-break: keep-all" in html and 'name="viewport"' in html
    assert not re.search(r"<link|<script|@import|@font-face|url\(", html)
    assert "12-14 23:59 전 가나몰에서 A카드로 434,000원" in html
    assert html.count('<ul class="key">') == 1 and len(re.findall(r'<ul class="key">(.*?)</ul>', html)[0]
                                                     .split("<li>")) - 1 == 3


# ---- 7. 제출 규격 검사기 ----
def test_check_submission_selftest():
    assert _script("check_submission").selftest()


def test_check_submission_runs_need_user_decline(tmp_path):
    """② 실행 기록 4종: 03(보류) + 02(행동 · 침묵)만으로는 승인 거절이 없어 FAIL, 11 을 더하면 PASS."""
    cs = _script("check_submission")
    runs = tmp_path / "runs"
    for name in ("02_silent", "03_hold"):
        _replay(runs / name, EXAMPLES / name)
    assert cs.check_runs(runs)[0] == "FAIL"
    _replay(runs / "11", EXAMPLES / "11_user_declines")
    assert cs.check_runs(runs)[0] == "PASS"
