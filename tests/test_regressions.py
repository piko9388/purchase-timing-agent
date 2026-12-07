"""1단계 수리 회귀 시험: 심사관이 재현한 결함 시나리오(tests/cases/)와 도구 · 통제 단위 시험.

기대값은 수리 지시의 기대 행동에서 손으로 정했다(코드 출력을 옮기지 않음).
"""

from __future__ import annotations

import csv
import json
from datetime import date, datetime
from pathlib import Path

import pytest
from icalendar import Calendar
from langchain_core.messages import AIMessage, ToolMessage

from purchase_agent import __main__ as cli
from purchase_agent import agent as agent_mod
from purchase_agent import config, runner
from purchase_agent.gate import classify_rejection, rejection_policy, run_gate
from purchase_agent.offline_model import READ_TOOLS, OfflinePolicyModel, _task, judge
from purchase_agent.tools import EventContext, build_ics, make_tools
from purchase_agent.world import World, load_events

from .scenario_check import check_inventory, check_scenario, run as _run, scenario_dirs

CASES_DIR = Path(__file__).resolve().parent / "cases"
CASES = scenario_dirs(CASES_DIR)
EXAMPLES = config.REPO_ROOT / "examples"


# ---- 결함 시나리오 재생 ----
def test_cases_inventory():
    actions = check_inventory(CASES, 30)
    assert {"행동", "침묵", "보류", "승인 거절", "정정", "가족 답장", "결제 안내", "구매 기록", "가격 보호 알림"} <= actions


@pytest.mark.parametrize("scenario", CASES, ids=[s.name for s in CASES])
def test_case(scenario, tmp_path):
    check_scenario(scenario, tmp_path)


# ---- (14) 거절 사유 분류 ----
@pytest.mark.parametrize("reason,category,days", [
    ("예산 초과", "budget", 14),
    ("예산초과", "budget", 14),
    ("너무 비싸요", "budget", 14),
    ("지금은 필요 없음", "not_needed", 30),
    ("지금 필요 없어요", "not_needed", 30),
    ("예산 초과는 아니고 지금은 필요 없음", "not_needed", 30),
    ("안 비싸요, 그냥 필요 없어요", "not_needed", 30),
    ("비싸지 않은데 지금은 필요 없어", "not_needed", 30),
    ("색이 별로예요", "other", 7),
    ("", "other", 7),
])
def test_rejection_classifier(reason, category, days):
    assert classify_rejection(reason) == category
    assert rejection_policy(reason, 434000, datetime(2026, 12, 8, 9))["suppress_days"] == days


def test_rejection_target_never_zero():
    assert rejection_policy("예산 초과", 9000, datetime(2026, 12, 8, 9))["suggested_target"] is None
    assert rejection_policy("예산 초과", 434000, datetime(2026, 12, 8, 9))["suggested_target"] == 410000


# ---- (15) 카드 쓰기 검증 ----
def _ctx(tmp_path, scenario="01_action"):
    sc = EXAMPLES / scenario
    world = World.load(sc)
    event = load_events(sc)[0]
    gate = run_gate(event, world, "normal")[0]
    ctx = EventContext(world=world, gate=gate, event=event, outbox=tmp_path)
    return ctx, {t.name: t for t in make_tools(ctx)}


def _call(tool, args, cid="c1"):
    return tool.invoke({"name": tool.name, "args": args, "id": cid, "type": "tool_call"})


CARD = dict(item_id="tab-x", decision="buy_now", seller="가나몰", final_price=434000,
            usual_price_90d=488000, all_time_low=452000, reason="시험", sale_end="2026-12-14")


def test_card_buy_now_above_cap_rejected(tmp_path):
    ctx, tools = _ctx(tmp_path)
    msg = _call(tools["write_purchase_card"], CARD | dict(seller="바사스토어", final_price=490000, sale_end=None))
    assert msg.status == "error" and "상한" in msg.content and ctx.card is None


def test_card_wait_below_cap_rejected(tmp_path):
    ctx, tools = _ctx(tmp_path)
    msg = _call(tools["write_purchase_card"], CARD | dict(decision="wait"))
    assert msg.status == "error" and "기다리기" in msg.content and ctx.card is None


def test_card_disallowed_seller_rejected(tmp_path):
    ctx, tools = _ctx(tmp_path)
    ctx.world.profile["allowed_sellers"] = ["다라마켓", "바사스토어"]
    msg = _call(tools["write_purchase_card"], CARD)
    assert msg.status == "error" and "결제 후보" in msg.content and ctx.card is None


def test_card_wait_above_cap_and_correct_buy_accepted(tmp_path):
    ctx, tools = _ctx(tmp_path)
    # 기다리기 카드도 가장 싼 곳이 아닌 판매처를 고르면 이유가 있어야 한다(2026-12-07 실제 모델 06 사례)
    bad_wait = _call(tools["write_purchase_card"], CARD | dict(decision="wait", seller="바사스토어",
                                                               final_price=490000, sale_end=None), "c0")
    assert bad_wait.status == "error" and "tradeoff_note" in bad_wait.content, bad_wait.content
    ok_wait = _call(tools["write_purchase_card"], CARD | dict(decision="wait", seller="바사스토어",
                                                              final_price=490000, sale_end=None,
                                                              tradeoff_note="가나몰보다 비싸지만 바사스토어를 지켜봅니다."))
    assert ok_wait.status == "success", ok_wait.content
    ok_buy = _call(tools["write_purchase_card"], CARD, "c2")
    assert ok_buy.status == "success", ok_buy.content
    assert ctx.card["final_price"] == 434000


# ---- (16 · 17 · 18) 승인 도구 선행 조건 · 거절 뒤 재호출 · 기본 도구 실행 차단 ----
def _with_model(monkeypatch, cls):
    monkeypatch.setattr(agent_mod, "build_model", lambda mode: (cls(), cls.__name__))


def _calls(rec, name):
    return [t for t in rec["tool_calls"] if t["name"] == name]


class _SendFirst(OfflinePolicyModel):
    """카드 없이 가족 메시지부터 부른다."""

    def _next(self, messages):
        _task_, tail = _task(messages)
        if not tail:
            return AIMessage(content="", tool_calls=[{"name": "send_family_message", "id": "s0", "args": {
                "recipient": "가족(배우자)", "message": "카드 없이 보냄"}}])
        return super()._next(messages)


def test_approval_tool_needs_verified_card(tmp_path, monkeypatch):
    _with_model(monkeypatch, _SendFirst)
    res = runner.replay(EXAMPLES / "01_action", tmp_path, model_mode="offline", log=lambda s: None)
    rec = res["records"][0]
    first = _calls(rec, "send_family_message")[0]  # 첫 호출이 카드 없이 부른 s0
    assert first["status"] == "error" and "카드" in first["result"]
    # 카드 없이 부른 호출은 사람에게 묻지 않고 파일도 남기지 않는다
    assert all(a["requested_args"].get("message") != "카드 없이 보냄" for a in rec["approvals"]), rec["approvals"]
    assert "e1-tab-x-family-message.txt" not in {p.name for p in Path(res["outbox"]).iterdir()}


class _WrongArgs(OfflinePolicyModel):
    """카드는 맞게 쓰고, 승인 도구는 받는 사람 · 날짜를 틀리게 부른다."""

    def _next(self, messages):
        task, tail = _task(messages)
        msg = super()._next(messages)
        names = [tc["name"] for tc in msg.tool_calls]
        if "send_family_message" in names:
            calls = [{"name": "register_sale_end_ics", "id": "w1",
                      "args": {"item_id": task["item_id"], "title": "세일 종료", "sale_end_date": "2026-12-20"}},
                     {"name": "send_family_message", "id": "w2",
                      "args": {"recipient": "아무나@example.com", "message": "x"}}]
            return AIMessage(content="", tool_calls=calls)
        return msg


def test_approval_tool_args_checked(tmp_path, monkeypatch):
    _with_model(monkeypatch, _WrongArgs)
    res = runner.replay(EXAMPLES / "01_action", tmp_path, model_mode="offline", log=lambda s: None)
    rec = res["records"][0]
    assert rec["approvals"] == [], "선행 조건이 틀린 호출은 사람에게 묻지 않아야 함"
    ics, msg = _calls(rec, "register_sale_end_ics")[0], _calls(rec, "send_family_message")[0]
    assert ics["status"] == "error" and "sale_end" in ics["result"]
    assert msg["status"] == "error" and "family_recipient" in msg["result"]
    names = {p.name for p in Path(res["outbox"]).iterdir()}
    assert "e1-tab-x-sale-end.ics" not in names and "e1-tab-x-family-message.txt" not in names


class _RetrySame(OfflinePolicyModel):
    """사용자가 거절한 가족 메시지를 같은 문구로 다시 부르고, 거절된 캘린더 등록도 다시 부른다."""

    def _next(self, messages):
        _task_, tail = _task(messages)
        rejected = [m for m in tail if isinstance(m, ToolMessage) and m.status == "error"
                    and m.name in ("send_family_message", "register_sale_end_ics")]
        if len(rejected) == 2 and not any(tc["id"].startswith("again") for m in tail if isinstance(m, AIMessage)
                                          for tc in m.tool_calls):
            sent = next(tc for m in tail if isinstance(m, AIMessage) for tc in m.tool_calls
                        if tc["name"] == "send_family_message")
            ics = next(tc for m in tail if isinstance(m, AIMessage) for tc in m.tool_calls
                       if tc["name"] == "register_sale_end_ics")
            return AIMessage(content="", tool_calls=[
                {"name": "send_family_message", "id": "again-msg", "args": dict(sent["args"])},
                {"name": "register_sale_end_ics", "id": "again-ics", "args": dict(ics["args"])}])
        return super()._next(messages)


def test_rejected_same_text_and_calendar_refused_without_new_interrupt(tmp_path, monkeypatch):
    """(3단계 A.1) 사용자가 거절한 같은 문구 · 거절한 캘린더 등록은 다시 묻지 않고 즉시 거부한다."""
    _with_model(monkeypatch, _RetrySame)
    appr = tmp_path / "appr.json"
    appr.write_text(json.dumps({"default": {"type": "reject", "message": "말투가 이상해"}}, ensure_ascii=False),
                    encoding="utf-8")
    res = runner.replay(EXAMPLES / "01_action", tmp_path, model_mode="offline", approvals_path=appr,
                        log=lambda s: None)
    rec = res["records"][0]
    assert [a["tool"] for a in rec["approvals"]].count("send_family_message") == 1
    assert [a["tool"] for a in rec["approvals"]].count("register_sale_end_ics") == 1
    again = {t["id"]: t for t in rec["tool_calls"] if t["id"].startswith("again")}
    assert again["again-msg"]["status"] == "error" and "같은 문구" in again["again-msg"]["result"]
    assert again["again-ics"]["status"] == "error" and "이미 거절" in again["again-ics"]["result"]
    assert rec["pending_interrupts"] == 0
    assert "e1-tab-x-family-message.txt" not in {p.name for p in Path(res["outbox"]).iterdir()}


class _RewriteForever(OfflinePolicyModel):
    """사용자가 거절할 때마다 문구를 바꿔 다시 부른다(세 번째부터는 코드가 막아야 함)."""

    def _next(self, messages):
        _task_, tail = _task(messages)
        sends = [m for m in tail if isinstance(m, ToolMessage) and m.name == "send_family_message"]
        if sends and sends[-1].status == "error" and len(sends) < 3:
            return AIMessage(content="", tool_calls=[{"name": "send_family_message", "id": f"rw{len(sends)}",
                                                      "args": {"recipient": "가족(배우자)",
                                                               "message": f"고친 문구 {len(sends)}"}}])
        return super()._next(messages)


def test_message_rewrite_only_once(tmp_path, monkeypatch):
    """(3단계 A.1) 문구를 고쳐 다시 묻는 것은 같은 이벤트에서 한 번까지. 두 번 거절된 뒤 세 번째는 묻지 않는다."""
    _with_model(monkeypatch, _RewriteForever)
    appr = tmp_path / "appr.json"
    appr.write_text(json.dumps({"default": {"type": "approve"}, "events": {"e1": {"send_family_message": [
        {"type": "reject", "message": "말투가 이상해"}, {"type": "reject", "message": "아직도 이상해"}]}}},
        ensure_ascii=False), encoding="utf-8")
    rec = runner.replay(EXAMPLES / "01_action", tmp_path, model_mode="offline", approvals_path=appr,
                        log=lambda s: None)["records"][0]
    asked = [a for a in rec["approvals"] if a["tool"] == "send_family_message"]
    assert [a["decision"] for a in asked] == ["reject", "reject"]
    third = next(t for t in rec["tool_calls"] if t["id"] == "rw2")
    assert third["status"] == "error" and "두 번" in third["result"]
    assert rec["final_action"] == "승인 거절" and rec["state_after"]["rejection"] is None


class _Builtin(OfflinePolicyModel):
    """허용 밖 기본 도구(write_file · write_todos)를 먼저 부른다."""

    def _next(self, messages):
        _task_, tail = _task(messages)
        if not tail:
            return AIMessage(content="", tool_calls=[
                {"name": "write_file", "id": "x1", "args": {"file_path": "/hack.txt", "content": "hi"}},
                {"name": "write_todos", "id": "x2", "args": {"todos": [{"content": "a", "status": "pending"}]}}])
        return super()._next(messages)


def _builtin_statuses(tmp_path, monkeypatch, **kw):
    _with_model(monkeypatch, _Builtin)
    if kw:
        import functools
        monkeypatch.setattr(runner, "run_agent", functools.partial(agent_mod.run_agent, **kw))
    rec = runner.replay(EXAMPLES / "01_action", tmp_path, model_mode="offline", log=lambda s: None)["records"][0]
    return {t["name"]: t for t in rec["tool_calls"] if t["name"] in ("write_file", "write_todos")}, rec


def test_builtin_tool_calls_refused(tmp_path, monkeypatch):
    calls, rec = _builtin_statuses(tmp_path, monkeypatch)
    assert set(calls) == {"write_file", "write_todos"}
    for t in calls.values():
        assert t["status"] == "error" and "허용된 도구가 아닙니다" in t["result"], t
    assert rec["final_action"] == "행동"


def test_builtin_defective_variant_executes(tmp_path, monkeypatch):
    """결함본(실행 차단 끔)에서는 write_file 이 실제로 실행돼야 한다. 아니면 위 시험이 아무것도 재지 못한다."""
    calls, _ = _builtin_statuses(tmp_path, monkeypatch, block_builtin_calls=False)
    assert calls["write_file"]["status"] != "error", calls["write_file"]


# ---- (19 · 20) .ics ----
def test_ics_parses_and_has_required_fields(tmp_path):
    res = _run(EXAMPLES / "01_action", tmp_path)
    raw = (Path(res["outbox"]) / "e1-tab-x-sale-end.ics").read_bytes()
    assert all(len(line) <= 75 for line in raw.split(b"\r\n"))
    text = raw.decode("utf-8")
    assert "DTSTAMP:20261208T000000Z" in text  # 현지(서울) 2026-12-08 09:00 = UTC 00:00
    cal = Calendar.from_ical(raw)
    ev = cal.walk("VEVENT")[0]
    assert ev.decoded("DTSTART") == date(2026, 12, 14)
    desc = str(ev.get("DESCRIPTION"))
    assert "434,000원" in desc and "가나몰" in desc
    alarms = ev.walk("VALARM")
    assert alarms and str(alarms[0].get("TRIGGER").to_ical(), "utf-8") == "-P1D"


def test_ics_escapes_text():
    title = "세일 종료, 가나몰; 마감\n둘째 줄 \\ 끝"
    raw = build_ics("u@x", datetime(2026, 12, 8, 9), date(2026, 12, 14), title, "설명, 둘째; 셋째")
    ev = Calendar.from_ical(raw.encode("utf-8")).walk("VEVENT")[0]
    assert str(ev.get("SUMMARY")) == title
    assert str(ev.get("DESCRIPTION")) == "설명, 둘째; 셋째"


@pytest.mark.parametrize("day,needle", [("12월 14일", "YYYY-MM-DD"), ("2026-12-20", "sale_end")])
def test_ics_tool_rejects_bad_date(tmp_path, day, needle):
    ctx, tools = _ctx(tmp_path)
    assert _call(tools["write_purchase_card"], CARD).status == "success"
    msg = _call(tools["register_sale_end_ics"], {"item_id": "tab-x", "title": "t", "sale_end_date": day}, "c2")
    assert msg.status == "error" and needle in msg.content
    assert not (tmp_path / "e1-tab-x-sale-end.ics").exists()


def test_ics_tool_rejects_past_date(tmp_path):
    ctx, tools = _ctx(tmp_path)
    assert _call(tools["write_purchase_card"], CARD).status == "success"
    ctx.world.now = datetime(2026, 12, 20, 9)
    msg = _call(tools["register_sale_end_ics"], {"item_id": "tab-x", "title": "t", "sale_end_date": "2026-12-14"}, "c2")
    assert msg.status == "error" and "지났습니다" in msg.content
    assert not (tmp_path / "e1-tab-x-sale-end.ics").exists()


# ---- (21) 90일 평소가 비교 기준 ----
def test_usual_card_price_same_basis(tmp_path):
    """손으로 계산한 3일 이력: 판매가 일별 최저 중앙값 98,000원, 카드 반영 일별 최저 중앙값 95,000원."""
    sc = tmp_path / "sc"
    sc.mkdir()
    (sc / "items.json").write_text(json.dumps({"items": [{"id": "it", "name": "시험 물건", "target": 90000,
                                                          "reference_price": 100000}]}), encoding="utf-8")
    (sc / "market.json").write_text(json.dumps({"sellers": {
        "가": {"delivery_days": 2, "card_offers": [{"card": "A카드", "percent": 5, "max_won": 20000}]},
        "나": {"delivery_days": 1, "card_offers": [{"card": "Z카드", "percent": 10, "max_won": 20000}]}}},
        ensure_ascii=False), encoding="utf-8")
    (sc / "profile.json").write_text(json.dumps({"preference": "lowest_price", "cards": ["A카드"]}), encoding="utf-8")
    rows = [("2026-12-01", "가", 100000), ("2026-12-01", "나", 98000),
            ("2026-12-02", "가", 110000), ("2026-12-02", "나", 100000),
            ("2026-12-03", "가", 90000), ("2026-12-03", "나", 99000)]
    with (sc / "history.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "item_id", "seller", "price"])
        for d, s, p in rows:
            w.writerow([d, "it", s, p])
    world = World.load(sc)
    world.now = datetime(2026, 12, 4, 9)
    stats = world.price_stats("it")
    assert stats["usual_price_90d"] == 98000
    assert stats["usual_card_price_90d"] == 95000


def test_card_compares_with_card_basis(tmp_path):
    res = _run(EXAMPLES / "01_action", tmp_path)
    rec = res["records"][0]
    usual_card = rec["evidence"]["get_price_stats"]["usual_card_price_90d"]
    md = (Path(res["outbox"]) / "e1-tab-x-card.md").read_text(encoding="utf-8")
    assert f"90일 평소 결제가(일별 최저 「판매가 - 보유 카드 상시 할인」의 중앙값, 쿠폰 제외) {usual_card:,}원 대비" in md
    assert "90일 평소가(일별 최저 판매가의 중앙값, 쿠폰 · 카드 반영 전)" in md


# ---- (22) 실행 기록 ----
def test_trace_fields_and_full_results(tmp_path):
    res = _run(EXAMPLES / "02_silent", tmp_path)
    recs = [json.loads(line) for line in Path(res["trace"]).read_text(encoding="utf-8").splitlines()]
    for r in recs:
        assert r["run_at"] and "pending_interrupts" in r and "thread_id" in r
    judged = recs[0]
    assert judged["thread_id"] and judged["run_id"] in judged["thread_id"]
    assert judged["pending_interrupts"] == 0
    long = [t for t in judged["tool_calls"] if t["result"] and len(t["result"]) > 600]
    assert long, "600자 넘는 도구 결과가 없어 절단 여부를 재지 못함"
    for t in long:
        if t["name"].startswith("get_"):
            json.loads(t["result"])  # 잘렸으면 JSON 으로 읽히지 않는다


# ---- (23) 관문 우회는 CLI 에 없음 ----
def test_cli_has_no_gate_option():
    with pytest.raises(SystemExit):
        cli.main(["run", str(EXAMPLES / "01_action"), "--gate", "off"])


# ---- (13) 판단 중 예외도 그 이벤트만 보류 ----
def test_exception_in_one_event_does_not_stop_replay(tmp_path, monkeypatch):
    real = agent_mod.run_agent
    calls = {"n": 0}

    def flaky(*a, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("시험용 예외")
        return real(*a, **kw)

    monkeypatch.setattr(runner, "run_agent", flaky)
    recs = runner.replay(EXAMPLES / "02_silent", tmp_path, model_mode="offline", log=lambda s: None)["records"]
    assert len(recs) == 5
    assert recs[0]["final_action"] == "보류" and "시험용 예외" in recs[0]["reason"]
    # e1 알림이 나가지 않았으므로 e2(가격 그대로)는 아직 알리지 못한 매수 신호로 다시 판단
    assert recs[1]["final_action"] == "행동"


# ---- (8) used_ok 는 프로필에서 뺐다 ----
def test_profile_has_no_unused_used_ok():
    profile = json.loads((EXAMPLES / "_common" / "profile.json").read_text(encoding="utf-8"))
    assert "used_ok" not in profile and profile["budget_max"] == 450000


def test_trace_has_no_absolute_home_path(tmp_path):
    """실행 기록은 제출물이다. 이 맥의 홈 경로(사용자 이름)가 남으면 안 된다."""
    from pathlib import Path as _P
    from purchase_agent import config as _c
    from purchase_agent.runner import replay as _replay
    res = _replay(_c.REPO_ROOT / "examples" / "04_reject_budget", tmp_path, model_mode="offline", log=lambda s: None)
    text = _P(res["trace"]).read_text(encoding="utf-8")
    assert str(_P.home()) not in text and str(tmp_path) not in text
    assert "<out>/outbox/" in text


def test_zero_padded_dates_count_as_mentions():
    """「12/09까지」처럼 앞에 0 을 붙인 날짜도 원문 속 날짜로 인정한다(실제 모델 ingest s1 에서 맞게 뽑은 날짜를 검증이 거부한 사례)."""
    from purchase_agent.checks import mentions_date
    for text in ("12/09까지", "12.09 마감", "12월 09일 종료", "12/9까지"):
        assert mentions_date(text, "2026-12-09"), text
    assert not mentions_date("12/19까지", "2026-12-09")


def test_ingest_name_must_stand_alone_and_dates_not_dropped():
    """GPT 최종 검증 2회차: 「불가나몰」을 가나몰로 받지 않고, 원문에 날짜가 있는데 sale_end 를 비우면 거부한다."""
    from datetime import datetime as _dt
    from purchase_agent import config as _c
    from purchase_agent.ingest import validate_extraction
    from purchase_agent.world import World
    world = World.load(_c.REPO_ROOT / "examples" / "01_action")
    at = _dt(2026, 12, 8, 9)
    base = {"kind": "price_recorded", "type": "price_recorded", "item_id": "tab-x", "price": 449000,
            "status": "ok", "note": "시험"}
    _ev, bad = validate_extraction(base | {"seller": "가나몰", "sale_end": None}, "불가나몰 태블릿X 449,000원", world, at)
    assert any("가나몰" in p for p in bad), bad
    _ev, bad = validate_extraction(base | {"seller": "가나몰", "sale_end": None}, "[가나몰] 태블릿X 449,000원, 12/14까지", world, at)
    assert any("sale_end" in p for p in bad), bad
    ev, ok = validate_extraction(base | {"seller": "가나몰", "sale_end": "2026-12-14"}, "[가나몰] 태블릿X 449,000원, 12/14까지", world, at)
    assert not ok and ev, ok
