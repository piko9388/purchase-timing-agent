"""모델에 맡긴 판단(가족 답장 해석 · 값과 도착일 절충 · 이력 문장 · 카드 문장)의 코드 검증 시험.

결함본(범위 밖 · 근거 없는 값)은 거부되고 정상본(경계 안의 값)은 통과하는지 짝으로 본다(과잉 차단 확인).
검증을 끈 결함본(PTA_JUDGMENT_CHECKS=off)에서는 결함 값이 통과해야 한다. 아니면 이 시험이 검증을 재지 못하는 것이다.
기대값은 허용 범위(1~90일, 보낸 값 미만, 90일 판매가 최저 452,000원의 70% = 316,400원 이상)에서 손으로 정했다.
"""

from __future__ import annotations

from datetime import date

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from purchase_agent import agent as agent_mod
from purchase_agent import config, runner
from purchase_agent.checks import parse_won_amounts
from purchase_agent.gate import run_gate
from purchase_agent.offline_model import OfflinePolicyModel, _task, interpret_reply
from purchase_agent.tools import EventContext, make_tools
from purchase_agent.world import World, load_events

EXAMPLES = config.REPO_ROOT / "examples"


def _call(tool, args, cid="c1"):
    return tool.invoke({"name": tool.name, "args": args, "id": cid, "type": "tool_call"})


def _ctx_at(tmp_path, scenario: str, upto: int):
    """시나리오의 앞 upto 개 이벤트를 관문에 넣은 뒤, 마지막 이벤트를 판단하는 자리."""
    sc = EXAMPLES / scenario
    world = World.load(sc)
    events = load_events(sc)[:upto]
    gate = None
    for ev in events:
        gate = run_gate(ev, world, "normal")[0]
    ctx = EventContext(world=world, gate=gate, event=events[-1], outbox=tmp_path)
    return ctx, {t.name: t for t in make_tools(ctx)}


@pytest.fixture
def checks_on():
    """검증이 켜진 정상본을 기대하는 시험. 환경 변수를 덮지 않는다:
    PTA_JUDGMENT_CHECKS=off uv run pytest -q 로 돌리면 이 시험들이 실패해야 한다(결함본 확인)."""


@pytest.fixture
def checks_off(monkeypatch):
    monkeypatch.setenv("PTA_JUDGMENT_CHECKS", "off")


# ---- 1. 가족 결정(record_family_decision) ----
SENT = {"event_id": "e1", "at": "2026-12-08T09:00", "seller": "가나몰", "final_price": 434000,
        "sale_end": "2026-12-14", "message": "가나몰에서 434,000원에 사려고 해요"}
GOOD_DECISION = dict(decision="reject", suppress_until="2026-12-22", retarget_price=410000, need_by=None,
                     note="41만 원 이하로 읽음")


def _reply_ctx(tmp_path, text="가족 예산 초과"):
    """01 의 알림을 보낸 뒤(2026-12-08 09:00, 434,000원) 가족 답장이 들어온 자리."""
    sc = EXAMPLES / "01_action"
    world = World.load(sc)
    run_gate(load_events(sc)[0], world, "normal")
    world.state["pending_family"]["tab-x"] = dict(SENT)
    event = {"id": "r1", "at": "2026-12-08T20:00", "type": "family_reply", "item_id": "tab-x", "text": text}
    gate = run_gate(event, world, "normal")[0]
    assert gate.verdict == "pass", gate.reasons
    ctx = EventContext(world=world, gate=gate, event=event, outbox=tmp_path)
    return ctx, {t.name: t for t in make_tools(ctx)}


# (결함 값, 같은 칸의 경계 안 정상 값)
DECISION_PAIRS = {
    "억제 0일": ({"suppress_until": "2026-12-08"}, {"suppress_until": "2026-12-09"}),
    "억제 91일": ({"suppress_until": "2027-03-09"}, {"suppress_until": "2027-03-08"}),
    "제안가가 보낸 값과 같음": ({"retarget_price": 434000}, {"retarget_price": 433000}),
    "제안가 0원": ({"retarget_price": 0}, {"retarget_price": None}),
    "제안가가 90일 최저의 70% 미만": ({"retarget_price": 316399}, {"retarget_price": 316400}),
    "목록 밖 결정": ({"decision": "maybe"}, {"decision": "wait_until"}),
    "빈 note": ({"note": " "}, {"note": "다음 달 보너스 뒤로 읽음"}),
    "거절인데 억제일 없음": ({"suppress_until": None}, {"suppress_until": "2026-12-22"}),
    "조건 없는 조건부 동의": ({"decision": "conditional", "suppress_until": None, "retarget_price": None},
                       {"decision": "conditional", "suppress_until": None, "retarget_price": 400000}),
    "동의에 제안가": ({"decision": "agree", "suppress_until": None, "retarget_price": 400000},
                ({"decision": "agree", "suppress_until": None, "retarget_price": None})),
    "need_by 가 어제": ({"need_by": "2026-12-07"}, {"need_by": "2026-12-08"}),
    "note 에 깨진 글자": ({"note": "41만 원 이하�"}, {"note": "41만 원 이하로 읽음"}),
}


@pytest.mark.parametrize("case", DECISION_PAIRS)
def test_decision_defect_rejected_and_good_accepted(tmp_path, checks_on, case):
    bad, good = DECISION_PAIRS[case]
    ctx, tools = _reply_ctx(tmp_path)
    msg = _call(tools["record_family_decision"], GOOD_DECISION | bad)
    assert msg.status == "error" and "가족 결정을 받지 않았습니다" in msg.content, msg.content
    assert ctx.family_decision is None
    ok = _call(tools["record_family_decision"], GOOD_DECISION | good, "c2")
    assert ok.status == "success", ok.content
    assert ctx.family_decision["source"] == "model"


# 억제일 없는 거절은 형식 문제라(억제 종료 시각 없이는 정책을 만들 수 없음) 검증을 꺼도 거부된다
FORMAT_ONLY = ("거절인데 억제일 없음",)


@pytest.mark.parametrize("case", [c for c in DECISION_PAIRS if c not in FORMAT_ONLY])
def test_decision_defect_slips_through_when_checks_off(tmp_path, checks_off, case):
    """결함본: 검증을 끄면 결함 값이 정책이 된다. 위 시험이 잡는 것은 검증이라는 뜻이다."""
    ctx, tools = _reply_ctx(tmp_path)
    msg = _call(tools["record_family_decision"], GOOD_DECISION | DECISION_PAIRS[case][0])
    assert msg.status == "success", msg.content
    assert ctx.family_decision is not None


def test_decision_date_format(tmp_path, checks_on):
    ctx, tools = _reply_ctx(tmp_path)
    bad = _call(tools["record_family_decision"], GOOD_DECISION | {"suppress_until": "12월 25일"})
    assert bad.status == "error" and "YYYY-MM-DD" in bad.content
    ok = _call(tools["record_family_decision"], GOOD_DECISION | {"suppress_until": "2026-12-25T09:00"}, "c2")
    assert ok.status == "success", ok.content
    assert ctx.family_decision["until"] == "2026-12-25T00:00" and ctx.family_decision["suppress_days"] == 17


def test_decision_string_price_is_tool_error_not_crash(tmp_path, checks_on):
    ctx, tools = _reply_ctx(tmp_path)
    msg = _call(tools["record_family_decision"], GOOD_DECISION | {"retarget_price": "40만 원"})
    assert msg.status == "error" and "원 단위 정수" in msg.content
    assert ctx.family_decision is None


def test_decision_only_in_family_reply_event(tmp_path, checks_on):
    ctx, tools = _ctx_at(tmp_path, "01_action", 1)
    msg = _call(tools["record_family_decision"], GOOD_DECISION)
    assert msg.status == "error" and "family_reply" in msg.content and ctx.family_decision is None


def test_budget_reject_without_target_gets_code_default(tmp_path, checks_on):
    """값 부담 거절인데 모델이 제안가를 비우면 코드가 기본 제안가(보낸 값 434,000원의 95% → 410,000원)를 채운다.
    값 부담이 아닌 문장(「지금은 필요 없음」)은 채우지 않는다."""
    ctx, tools = _reply_ctx(tmp_path, "너무 비싸요")
    assert _call(tools["record_family_decision"], GOOD_DECISION | {"retarget_price": None}).status == "success"
    assert ctx.family_decision["suggested_target"] == 410000 and ctx.family_decision["target_filled_by_code"]
    ctx2, tools2 = _reply_ctx(tmp_path / "b", "지금은 필요 없음")
    assert _call(tools2["record_family_decision"], GOOD_DECISION | {"retarget_price": None}).status == "success"
    assert ctx2.family_decision["suggested_target"] is None


# ---- 2 · 3. 카드: 값과 도착일 절충 · 이력 문장 · 이유 · 가족 메시지 초안 ----
# 09_need_by_tradeoff e3(2026-12-09): need_by 2026-12-10, 상한 440,000원.
# 가나몰 434,000원 · 12-13 도착(늦음, 최저가), 다라마켓 435,000원 · 12-10 도착, 바사스토어 490,000원(상한 위)
CARD_09 = dict(item_id="tab-x", decision="buy_now", final_price=435000, usual_price_90d=488000,
               all_time_low=452000, reason="시험", sale_end=None, seller="다라마켓")
GANA = dict(seller="가나몰", final_price=434000, sale_end="2026-12-14")
PREV_ALERT = {"at": "2026-12-07T10:00", "decision": "buy_now", "seller": "다라마켓", "final_price": 440000}
TRADE = {"tradeoff_note": "1,000원 더 내고 3일 빨리 받습니다."}

CARD_PAIRS = {
    "최저가 아닌 곳인데 tradeoff_note 없음": ({}, TRADE, False),
    "need_by 뒤 도착인데 늦는다는 말 없음": (
        GANA | {"tradeoff_note": "가장 쌉니다."},
        GANA | {"tradeoff_note": "가장 싸지만 12월 13일 도착이라 필요한 날짜보다 늦습니다."}, False),
    "이력이 있는데 history_note 없음": (
        TRADE, TRADE | {"history_note": "어제 알린 다라마켓 440,000원보다 5,000원 낮습니다."}, True),
    "history_note 속 금액이 도구 값이 아님": (
        TRADE | {"history_note": "지난번 123,456원이었습니다."},
        TRADE | {"history_note": "지난번은 44만 원이었습니다."}, True),
    "이력이 없는데 history_note 를 지어냄": (
        TRADE | {"history_note": "지난번에 미루셨습니다."}, TRADE | {"history_note": None}, False),
    "reason 속 금액이 도구 값이 아님": (
        TRADE | {"reason": "123,456원 아낍니다."}, TRADE | {"reason": "가나몰보다 1,000원 더 내고 제때 받습니다."}, False),
    "reason 에 깨진 글자": (
        TRADE | {"reason": "제때 받�습니다."}, TRADE | {"reason": "제때 받습니다."}, False),
    "가족 메시지 초안 속 금액이 도구 값이 아님": (
        TRADE | {"family_message": "다라마켓에서 999,000원에 살게요"},
        TRADE | {"family_message": "다라마켓에서 435,000원에 살게요"}, False),
    "가족 메시지 초안에 제어 문자": (
        TRADE | {"family_message": "괜찮을까요?\x07"}, TRADE | {"family_message": "괜찮을까요?"}, False),
}


def _card_ctx(tmp_path, with_history: bool):
    ctx, tools = _ctx_at(tmp_path, "09_need_by_tradeoff", 3)
    if with_history:
        ctx.world.state["alerts"]["tab-x"] = dict(PREV_ALERT)
    else:
        ctx.world.state["alerts"].pop("tab-x", None)
    return ctx, tools


@pytest.mark.parametrize("case", CARD_PAIRS)
def test_card_judgment_defect_rejected_and_good_accepted(tmp_path, checks_on, case):
    bad, good, history = CARD_PAIRS[case]
    ctx, tools = _card_ctx(tmp_path, history)
    msg = _call(tools["write_purchase_card"], CARD_09 | bad)
    assert msg.status == "error" and "카드를 쓰지 않았습니다" in msg.content, msg.content
    assert ctx.card is None
    ok = _call(tools["write_purchase_card"], CARD_09 | good, "c2")
    assert ok.status == "success", ok.content


@pytest.mark.parametrize("case", CARD_PAIRS)
def test_card_judgment_defect_slips_through_when_checks_off(tmp_path, checks_off, case):
    bad, _good, history = CARD_PAIRS[case]
    ctx, tools = _card_ctx(tmp_path, history)
    msg = _call(tools["write_purchase_card"], CARD_09 | bad)
    assert msg.status == "success", msg.content


def test_card_seller_above_cap_rejected_even_with_note(tmp_path, checks_on):
    """상한 위 판매처는 note 가 있어도 지금 사기로 쓸 수 없다(판단 검증과 별개로 늘 켜져 있는 숫자 검증)."""
    ctx, tools = _card_ctx(tmp_path, False)
    msg = _call(tools["write_purchase_card"], CARD_09 | {"seller": "바사스토어", "final_price": 490000,
                                                         "tradeoff_note": "가장 믿을 만한 곳"})
    assert msg.status == "error" and "상한" in msg.content and ctx.card is None


def test_card_renders_need_by_fact(tmp_path, checks_on):
    ctx, tools = _card_ctx(tmp_path, False)
    ok = _call(tools["write_purchase_card"], CARD_09 | GANA | {"tradeoff_note": "12월 13일 도착이라 늦습니다."})
    assert ok.status == "success", ok.content
    md = (tmp_path / "e3-tab-x-card.md").read_text(encoding="utf-8")
    assert "필요한 날짜 2026-12-10: **도착 예정일이 이보다 늦습니다**" in md
    assert "## 값과 도착일" in md


# ---- 대체 경로: 미호출 · 검증 실패 · 재촉 ----
def _with_model(monkeypatch, cls):
    monkeypatch.setattr(agent_mod, "build_model", lambda mode: (cls(), cls.__name__))


class _NeverDecision(OfflinePolicyModel):
    """가족 답장에서 record_family_decision 을 부르지 않는다(재촉을 받아도)."""

    def _next(self, messages):
        msg = super()._next(messages)
        if any(tc["name"] == "record_family_decision" for tc in msg.tool_calls):
            return AIMessage(content="알겠습니다.")
        return msg


class _OnlyAfterNudge(OfflinePolicyModel):
    """첫 번째 끝맺음에서는 부르지 않고, 재촉 메시지를 받은 뒤에야 부른다."""

    def _next(self, messages):
        msg = super()._next(messages)
        nudged = any(isinstance(m, HumanMessage) and "record_family_decision" in str(m.content)
                     and "```json" not in str(m.content) for m in messages)
        if any(tc["name"] == "record_family_decision" for tc in msg.tool_calls) and not nudged:
            return AIMessage(content="알겠습니다.")
        return msg


class _OutOfRange(OfflinePolicyModel):
    """두 번 모두 범위 밖(1년 뒤) 억제일을 낸다."""

    def decision_args(self, text, task, reads):
        return {"decision": "wait_until", "suppress_until": "2027-12-31", "retarget_price": None,
                "need_by": None, "note": "내년 말까지"}


_BAD_THEN_GOOD_CALLS: list = []


class _BadThenGood(OfflinePolicyModel):
    """첫 해석은 날짜 형식이 틀리고, 오류를 읽고 고쳐 낸다."""

    def decision_args(self, text, task, reads):
        good = super().decision_args(text, task, reads)
        _BAD_THEN_GOOD_CALLS.append(1)
        return (good | {"suppress_until": "1월 1일"}) if len(_BAD_THEN_GOOD_CALLS) == 1 else good


def _replay(tmp_path, scenario="08_free_text_reject"):
    return runner.replay(EXAMPLES / scenario, tmp_path, model_mode="offline", log=lambda s: None)["records"]


def test_model_decision_drives_gate(tmp_path, checks_on):
    recs = _replay(tmp_path)
    rej = recs[1]["state_after"]["rejection"]
    assert recs[1]["followup"]["source"] == "model" and rej["source"] == "model"
    assert rej["until"] == "2027-01-01T00:00" and rej["suggested_target"] == 400000  # 대역 모델의 해석
    assert recs[2]["final_action"] == "침묵" and "모델 해석" in recs[2]["reason"]
    assert recs[3]["final_action"] == "행동" and recs[3]["card"]["final_price"] == 395000


def test_no_decision_falls_back_to_rules(tmp_path, monkeypatch, checks_on):
    _with_model(monkeypatch, _NeverDecision)
    recs = _replay(tmp_path)
    f = recs[1]["followup"]
    assert f["source"] == "fallback" and f["nudged"] and f["attempts"] == 0
    assert "대체됨" in recs[1]["reason"] and "부르지 않음" in recs[1]["reason"]
    rej = recs[1]["state_after"]["rejection"]
    assert rej["source"] == "fallback" and rej["decision"] == "reject" and rej["suppress_days"] == 7
    # 코드 규칙은 「40만 원 밑이면」을 읽지 못해 목표가가 없고, 395,000원(e4)에서도 침묵한다
    assert recs[3]["final_action"] == "침묵"


def test_fallback_never_reads_agreement(tmp_path, monkeypatch, checks_on):
    """대체 경로는 동의로 읽지 않는다: 「좋아, 사도 돼」도 모델 해석이 없으면 거절(기타 7일)로 남고 동의 기록이 없다."""
    _with_model(monkeypatch, _NeverDecision)
    recs = _replay(tmp_path, "07_personalize")
    rec = recs[3]
    assert rec["followup"]["source"] == "fallback" and rec["state_after"]["consent"] is None


def test_nudge_recovers_missing_decision(tmp_path, monkeypatch, checks_on):
    _with_model(monkeypatch, _OnlyAfterNudge)
    recs = _replay(tmp_path)
    f = recs[1]["followup"]
    assert f["source"] == "model" and f["nudged"] and f["attempts"] == 1
    assert recs[1]["pending_interrupts"] == 0
    assert recs[3]["final_action"] == "행동"


def test_invalid_decision_falls_back(tmp_path, monkeypatch, checks_on):
    _with_model(monkeypatch, _OutOfRange)
    recs = _replay(tmp_path)
    f = recs[1]["followup"]
    assert f["source"] == "fallback" and f["attempts"] >= 2 and len(f["errors"]) == f["attempts"]
    assert "검증에 실패" in recs[1]["reason"] and "1~90일" in recs[1]["reason"]
    assert recs[1]["state_after"]["rejection"]["suppress_days"] == 7


def test_bad_date_then_fixed(tmp_path, monkeypatch, checks_on):
    _BAD_THEN_GOOD_CALLS.clear()
    _with_model(monkeypatch, _BadThenGood)
    recs = _replay(tmp_path)
    f = recs[1]["followup"]
    assert f["source"] == "model" and f["attempts"] == 2 and "YYYY-MM-DD" in f["errors"][0]


def test_decision_tool_refused_in_card_event(tmp_path, monkeypatch, checks_on):
    """가격 이벤트에서 record_family_decision 을 부르면 실행하지 않는다(가족 답장 이벤트 전용)."""
    class _Early(OfflinePolicyModel):
        def _next(self, messages):
            _t, tail = _task(messages)
            if not tail:
                return AIMessage(content="", tool_calls=[{"name": "record_family_decision", "id": "p0",
                                                          "args": GOOD_DECISION}])
            return super()._next(messages)

    _with_model(monkeypatch, _Early)
    rec = runner.replay(EXAMPLES / "01_action", tmp_path, model_mode="offline", log=lambda s: None)["records"][0]
    early = next(t for t in rec["tool_calls"] if t["id"] == "p0")
    assert early["status"] == "error" and "쓰지 않는 도구" in early["result"]
    assert rec["final_action"] == "행동" and rec["state_after"]["rejection"] is None


# ---- 대역 모델의 단순 해석(실제 LLM 판단을 대신하지 않음) ----
@pytest.mark.parametrize("text,amounts", [
    ("41만 원 이하로", [410000]), ("410,000원", [410000]), ("4만 3천원 더", [43000]),
    ("43.8만 원", [438000]), ("3일 빨리, 5% 할인", []),
])
def test_parse_won_amounts(text, amounts):
    assert parse_won_amounts(text) == amounts


# 오늘 2026-12-08(화), 보낸 값 434,000원. 기대값은 문장 뜻과 3단계 지시의 날짜 기준에서 손으로 정했다.
@pytest.mark.parametrize("text,decision,until,target,need_by", [
    ("40만 원 밑이면 바로 사", "conditional", None, 400000, None),
    ("좋아, 사도 돼", "agree", None, None, None),
    ("다음 달 보너스 들어오면", "wait_until", "2027-01-01", None, None),
    ("다음 주 월급 들어오면 살게", "wait_until", "2026-12-19", None, None),
    ("가족 예산 초과(이번 달은 41만 원 이하로)", "reject", "2027-01-01", 410000, None),
    ("아이 생일 선물이라 20일 전엔 받아야 해", "conditional", None, None, "2026-12-19"),
    ("지금은 필요 없음", "reject", "2027-01-07", None, None),
    ("너무 비싸요", "reject", "2026-12-22", 410000, None),
])
def test_offline_interpretation(text, decision, until, target, need_by):
    got = interpret_reply(text, date(2026, 12, 8), 434000)
    assert (got["decision"], got["suppress_until"], got["retarget_price"], got["need_by"]) == (
        decision, until, target, need_by)


def test_offline_picks_on_time_seller(tmp_path, checks_on):
    """대역 모델 규칙: need_by 에 맞는 상한 이하 후보를 먼저 본다(실제 LLM 의 선택은 expected.json 이 범위로만 본다)."""
    recs = _replay(tmp_path, "09_need_by_tradeoff")
    card = recs[2]["card"]
    assert card["seller"] == "다라마켓" and card["arrive_on"] <= "2026-12-10"
    assert "1,000원" in card["tradeoff_note"] and card["history_note"]
