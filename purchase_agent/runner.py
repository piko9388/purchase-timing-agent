"""이벤트 재생: events.jsonl → ① 규칙 관문 → ② 판단 → ③ 승인 → ④ outbox · trace."""

from __future__ import annotations

import json
import traceback
from datetime import datetime
from pathlib import Path
from typing import Callable

from . import agent as agent_mod
from .agent import preset_decisions
from .checks import FAMILY_DECISIONS
from .config import CLOCK_NOTE
from .gate import GateResult, decision_key, rejection_policy, run_gate
from .tools import EventContext, build_cancel_ics, headline, render_card, write_card_files
from .world import World, fmt_time, load_events, parse_date, won

ACTION_ACT, ACTION_SILENT, ACTION_HOLD, ACTION_REJECTED, ACTION_CORRECTED = (
    "행동", "침묵", "보류", "승인 거절", "정정")
ACTION_FAMILY, ACTION_PAY, ACTION_PURCHASED, ACTION_PROTECT = "가족 답장", "결제 안내", "구매 기록", "가격 보호 알림"
ACTION_REMIND, ACTION_CANCELLED = "마감 리마인더", "취소 기록"


def _portable(line: str, out: Path) -> str:
    """실행 기록은 제출물이 되므로 이 맥의 절대 경로(사용자 이름 포함)를 남기지 않는다.

    출력 폴더는 <out>, 저장소는 <repo>, 홈 폴더는 ~ 로 바꾼다(json 문자열 안이라 경로 구분자는 그대로)."""
    for real, alias in ((str(out.resolve()), "<out>"), (str(out), "<out>"),
                        (str(Path(__file__).resolve().parents[1]), "<repo>"), (str(Path.home()), "~")):
        line = line.replace(real, alias)
    return line


def _jsonable(obj):
    return json.loads(json.dumps(obj, ensure_ascii=False, default=lambda o: sorted(o) if isinstance(o, set) else str(o)))


def run_agent(*args, **kwargs):
    """시험이 바꿔 끼울 수 있게 한 겹 둔다."""
    return agent_mod.run_agent(*args, **kwargs)


def replay(scenario: Path, out: Path, *, gate_mode: str = "normal", model_mode: str = "offline",
           approvals_path: Path | None = None, log: Callable[[str], None] = print,
           events: list[dict] | None = None, run_label: str | None = None,
           ingest_info: dict[str, dict] | None = None) -> dict:
    """events 를 주면 시나리오의 events.jsonl 대신 그것을 재생한다(ingest 가 붙여 넣은 이벤트를 이어 붙일 때).

    ingest_info 는 {이벤트 id: 추출 요약}. 그 이벤트 줄에 `ingest`(원문 · 모델 · 모델이 뽑은 칸 · 시도 수)를 붙인다."""
    scenario = scenario.resolve()
    world = World.load(scenario)
    events = load_events(scenario) if events is None else events
    if approvals_path:
        world.approvals = json.loads(Path(approvals_path).read_text(encoding="utf-8"))

    started = datetime.now()
    stamp = started.strftime("%Y%m%d-%H%M%S-%f")
    run_id = f"{run_label or scenario.name}-{stamp}" + ("" if gate_mode == "normal" else f"-gate-{gate_mode}")
    outbox = out / "outbox" / run_id
    trace_path = out / "trace" / f"{run_id}.jsonl"
    state_path = out / "state" / f"{run_id}.json"
    trace_path.parent.mkdir(parents=True, exist_ok=True)

    records = []
    with trace_path.open("w", encoding="utf-8") as trace:
        for seq, event in enumerate(events, 1):
            try:
                gates = run_gate(event, world, gate_mode)
            except Exception as e:  # 이벤트 하나의 예외로 재생을 멈추지 않는다
                gates = [GateResult("hold", event.get("item_id") if isinstance(event, dict) else None,
                                    [f"처리 중 예외(관문): {type(e).__name__}: {e}"],
                                    notes={"traceback": traceback.format_exc(limit=3)})]
            for g in gates:
                rec = {
                    "run_id": run_id, "run_at": started.isoformat(timespec="seconds"),
                    "clock_note": CLOCK_NOTE,
                    "scenario": scenario.name, "seq": seq,
                    "event": event, "item_id": g.item_id,
                    "gate": g.as_dict(gate_mode),
                    "evidence": {}, "tool_calls": [], "approvals": [],
                    "model": None, "card": None, "outbox": [],
                    "thread_id": None, "pending_interrupts": 0, "followup": None, "family_decision": None,
                }
                if ingest_info and isinstance(event, dict) and event.get("id") in ingest_info:
                    rec["ingest"] = ingest_info[event["id"]]
                if g.verdict in ("hold", "silent", "record", "notice", "remind", "cancel"):
                    action = {"hold": ACTION_HOLD, "silent": ACTION_SILENT, "record": ACTION_PURCHASED,
                              "notice": ACTION_PROTECT, "remind": ACTION_REMIND,
                              "cancel": ACTION_CANCELLED}[g.verdict]
                    rec |= {"final_action": action, "reason": "; ".join(g.reasons),
                            "evidence": {"gate_view": gate_view(g)}}
                    if g.verdict == "notice":
                        rec["outbox"] = [_write_notice(outbox, event, g)]
                    if g.verdict == "remind":
                        rec["outbox"] = [_write_reminder(world, outbox, event, g)]
                    if g.verdict == "cancel":
                        rec["outbox"] = _write_cancel(world, outbox, event, g)
                else:
                    try:
                        rec |= _judge(world, g, event, outbox, model_mode, f"{run_id}:{event['id']}:{g.item_id}")
                    except Exception as e:
                        rec |= {"final_action": ACTION_HOLD,
                                "reason": f"처리 중 예외(판단): {type(e).__name__}: {e}",
                                "error": traceback.format_exc(limit=3)}
                rec["state_after"] = {
                    "alert": world.state["alerts"].get(g.item_id),
                    "rejection": world.state["rejections"].get(g.item_id),
                    "consent": world.state["consents"].get(g.item_id),
                    "pending_family": world.state["pending_family"].get(g.item_id),
                    "purchased": world.state["purchased"].get(g.item_id),
                    "cancelled": world.state["cancelled"].get(g.item_id),
                    "need_by": world.need_by(),
                    "user_style": [n["note"] for n in world.state.get("user_style", [])],
                }
                rec["outcome"] = outcome_line(rec)
                rec = _jsonable(rec)
                trace.write(_portable(json.dumps(rec, ensure_ascii=False), out) + "\n")
                records.append(rec)
                log(_line(rec))

    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(world.state, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"run_id": run_id, "records": records, "trace": str(trace_path),
            "outbox": str(outbox), "state": str(state_path)}


def gate_view(g: GateResult) -> dict:
    """침묵 · 보류 · 기록 줄에 남기는 관문이 본 값(모델 호출 없음). 짧게."""
    n = g.notes or {}
    prev = n.get("previous_alert") or {}
    view = {
        "preferred": n.get("preferred"),
        "buy_cap": n.get("buy_cap"),
        "previous_alert": ({k: prev.get(k) for k in ("at", "decision", "seller", "final_price", "pref_final")}
                           if prev else None),
        "suppression": n.get("suppression"),
        "consent": n.get("consent"),
        "purchased": n.get("purchased"),
        "cancelled": n.get("cancelled"),
        "pending_family": n.get("pending_family"),
        "reminder": ({k: (n["reminder"].get(k)) for k in ("sale_end", "hours_left", "key")}
                     if n.get("reminder") else None),
    }
    return {k: v for k, v in view.items() if v is not None}


def _write_notice(outbox: Path, event: dict, g: GateResult) -> str:
    outbox.mkdir(parents=True, exist_ok=True)
    path = outbox / f"{event['id']}-{g.item_id}-price-protection.txt"
    path.write_text(g.reasons[0] + "\n", encoding="utf-8")
    return str(path)


def _write_reminder(world: World, outbox: Path, event: dict, g: GateResult) -> str:
    """「마감 임박 · 미결제」 리마인더 한 장(코드가 쓴다, 모델 호출 없음, 가족 메시지 없음). 같은 리마인더는 한 번만."""
    r = g.notes["reminder"]
    alert, opt = r["alert"], r.get("option")
    item = world.items[g.item_id]
    if opt:
        top = headline({"decision": "buy_now", "seller": opt["seller"], "final_price": opt["final_price"],
                        "sale_end": opt.get("sale_end")}, opt)
    else:
        top = f"{alert.get('seller')} {won(alert.get('final_price'))}"
    pending = r.get("pending_family")
    family = (f"답을 기다리는 중({pending['at']} 보냄)" if pending
              else "가족 동의 · 결제 안내 뒤" if alert.get("mode") == "consented" else "보낸 메시지 없음 또는 답 받음")
    hours = r.get("hours_left")
    lines = [f"# 마감 임박 · 미결제 — {item['name']}", "", f"**{top}**", "",
             f"- 남은 시간: 약 {hours:.0f}시간(마감 {r['sale_end']} 23:59)" if hours is not None else "- 남은 시간: 모름",
             f"- 지난 알림: {alert.get('at')} 「지금 사기」 {alert.get('seller')} {won(alert.get('final_price'))}",
             "- 구매 기록: 없음(샀으면 구매 기록을 넣어 주십시오. 이 물건 알림을 멈춥니다)",
             f"- 가족 메시지: {family}"]
    if opt and opt.get("url"):
        lines.append(f"- 판매처 링크(합성 주소): {opt['url']}")
    outbox.mkdir(parents=True, exist_ok=True)
    path = outbox / f"{event['id']}-{g.item_id}-reminder.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    world.state["reminders"].append({"key": r["key"], "at": fmt_time(world.now), "event_id": event["id"]})
    return str(path)


def _write_cancel(world: World, outbox: Path, event: dict, g: GateResult) -> list[str]:
    """사용자 취소 기록(코드가 쓴다, 모델 호출 없음). 캘린더 등록이 있었으면 같은 UID 의 지움 .ics 를 함께 남긴다.
    가족에게 보낸 메시지 · 가족 동의가 있었으면 그 사실만 적고, 가족에게 자동으로 보내지 않는다(밖으로 나가는 행동은 승인 뒤)."""
    c = g.notes["cancelled"]
    stopped = c.get("stopped") or {}
    alert, consent, pending, cal = (stopped.get(k) for k in ("alert", "consent", "pending_family", "calendar"))
    item = world.items[g.item_id]
    lines = [f"# 사용자 취소 — {item['name']}", "",
             f"- 취소: {c['at']}" + (f" 「{c['text']}」" if c.get("text") else ""),
             "- 지난 「지금 사기」 알림: " + (f"{alert.get('at')} {alert.get('seller')} {won(alert.get('final_price'))}"
                                         if alert else "없음"),
             "- 가족 동의: " + (f"{consent.get('decision_label', consent.get('decision'))} — 닫음(결제 안내를 내지 않음)"
                             if consent else "없음"),
             "- 답을 기다리던 가족 메시지: " + (f"{pending['at']} 보냄 — 닫음" if pending else "없음")]
    if consent or pending:
        lines.append("- 가족에게 알리기: 취소 사실은 자동으로 보내지 않습니다. 필요하면 직접 알려 주십시오")
    outbox.mkdir(parents=True, exist_ok=True)
    written = []
    if cal:
        ics = outbox / f"{event['id']}-{g.item_id}-sale-end-cancel.ics"
        ics.write_bytes(build_cancel_ics(cal["uid"], world.now, parse_date(cal["sale_end"]),
                                         cal.get("title") or item["name"]).encode("utf-8"))
        lines.append(f"- 캘린더: {cal['file']} 일정을 지우는 파일 {ics.name}(같은 UID, METHOD:CANCEL)")
        written.append(str(ics))
        world.state["calendars"].pop(g.item_id, None)
    else:
        lines.append("- 캘린더: 등록한 일정 없음")
    lines.append("- 이후: 이 물건의 가격 · 쿠폰 · 프로필 변경 · 가족 답장 · 예약 시각은 침묵합니다(결제 안내 · 리마인더 없음)")
    path = outbox / f"{event['id']}-{g.item_id}-cancel.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return [str(path)] + written


def outcome_line(rec: dict) -> str:
    """코드가 만든 결과 한 줄(모델 요약과 따로): 최종 행동 · 승인 결과 · 보낸 파일."""
    parts = [rec["final_action"]]
    card = rec.get("card")
    if card:
        verdict = "지금 사기" if card["decision"] == "buy_now" else "기다리기"
        parts.append(f"{verdict} {card['seller']} {won(card['final_price'])}")
    fd = rec.get("family_decision")
    if fd:
        parts.append(f"가족 결정 {fd.get('decision_label', fd.get('decision'))}({fd.get('source')})")
    if rec.get("approvals"):
        parts.append("사용자 승인: " + ", ".join(f"{a['tool']}={a['decision']}" for a in rec["approvals"]))
    if rec.get("style_note"):
        parts.append(f"문구 선호 기억 「{rec['style_note']['note']}」")
    files = [Path(p).name for p in rec.get("outbox") or []]
    parts.append("파일: " + (", ".join(files) if files else "없음"))
    return " · ".join(parts)


def _judge(world: World, g, event: dict, outbox: Path, model_mode: str, thread_id: str) -> dict:
    ctx = EventContext(world=world, gate=g, event=event, outbox=outbox)
    res = run_agent(ctx, model_mode, preset_decisions(world.approvals, event["id"]), thread_id=thread_id)
    base = {"evidence": ctx.evidence, "tool_calls": res["tool_calls"], "approvals": res["approvals"],
            "model": res["model"], "agent_summary": res["final_text"],
            "thread_id": res.get("thread_id", thread_id), "pending_interrupts": res.get("pending_interrupts", 0),
            "followup": None, "style_note": ctx.style_note, "message_feedback": ctx.message_feedback or None}
    if ctx.is_family_reply:
        return base | _family_reply(ctx, res, world, outbox)
    card = ctx.card
    if card is None:
        return base | {"final_action": ACTION_HOLD, "reason": "판단 결과 카드 없음: " + res["final_text"],
                       "outbox": ctx.written}

    item_id = g.item_id
    state = world.state
    options = world.checkout_options(item_id, g.excluded_coupons)
    pref = world.preferred_option(item_id, options)
    key = g.alert_key if g.kind == "profile" else decision_key(item_id, card["decision"], world.today)
    state["alerts"][item_id] = {
        "at": fmt_time(world.now),
        "decision": card["decision"],
        "seller": card["seller"],
        "final_price": card["final_price"],
        "sale_end": card.get("sale_end"),
        "best": min(o["final_price"] for o in options),
        "pref_seller": pref["seller"],
        "pref_final": pref["final_price"],
        "pref_delivery": pref["delivery_days"],
        "basis_coupons": sorted(card["coupons_used"]),
        "key": key,
        "mode": g.mode,
    }
    if key and key not in state["sent_keys"]:
        state["sent_keys"].append(key)

    reasons = list(g.reasons) + [card["reason"]]
    if card.get("correction_note"):
        reasons.append(card["correction_note"])

    action = {"correction": ACTION_CORRECTED, "consented": ACTION_PAY}.get(g.mode, ACTION_ACT)
    if g.mode == "consented" and (consent := state["consents"].get(item_id)) and card["decision"] == "buy_now":
        consent["last_notified_price"] = min(card["final_price"], pref["final_price"])
        consent["last_notified_at"] = fmt_time(world.now)

    calendar = [a for a in res["approvals"] if a["tool"] == "register_sale_end_ics"]
    if ctx.calendar:
        state["calendars"][item_id] = ctx.calendar
    if calendar and calendar[-1]["decision"] == "reject":
        why = calendar[-1].get("message") or "사유 없음"
        reasons.append(f"캘린더 등록을 사용자가 거절(「{why}」): 등록하지 않음으로만 기록")

    family = [a for a in res["approvals"] if a["tool"] == "send_family_message"]
    family_status = None
    if family:
        last = family[-1]
        rejected = [a for a in family if a["decision"] == "reject"]
        if last["decision"] in ("approve", "edit"):
            text = (last.get("edited_args") or last["requested_args"]).get("message")
            label = "보냄(사용자 승인)" if last["decision"] == "approve" else "보냄(사용자가 문구를 고쳐 승인)"
            if rejected:
                label += f" — 처음 문구는 사용자가 거절(「{rejected[0].get('message') or '사유 없음'}」)해 고쳐 다시 물음"
            family_status = {"status": label + ". 가족 답장을 기다립니다", "text": text}
            state["pending_family"][item_id] = {
                "event_id": event["id"], "at": fmt_time(world.now), "seller": card["seller"],
                "final_price": card["final_price"], "sale_end": card.get("sale_end"), "message": text}
            # 가족에게 새로 물었으므로 지난 가족 거절 기록은 끝낸다(새 답장이 새 정책이 된다)
            if g.mode == "normal":
                state["rejections"].pop(item_id, None)
            reasons.append("가족 메시지를 사용자 승인으로 보냄(outbox 파일), 가족 답장을 기다림")
        else:
            whys = "」, 「".join(a.get("message") or "사유 없음" for a in rejected)
            family_status = {"status": f"보내지 않음(사용자가 거절: 「{whys}」)", "text": None}
            reasons.append(f"가족 메시지를 사용자가 거절(「{whys}」): 보내지 않음으로만 기록, 재알림 억제 없음")
            if g.mode == "normal":
                action = ACTION_REJECTED
    if ctx.card_view and family_status:
        v = ctx.card_view
        card["family_status"] = family_status["status"]
        write_card_files(outbox, ctx.file_stem(), card, render_card(
            card, v["option"], v["stats"], g.mode, v["need_by"], family=family_status, now=world.now))

    return base | {"final_action": action, "decision": card["decision"], "card": card,
                   "reason": " / ".join(reasons), "outbox": ctx.written}


def _family_reply(ctx: EventContext, res: dict, world: World, outbox: Path) -> dict:
    """가족 답장: 검증을 통과한 모델 해석(record_family_decision)을 쓰고, 없으면 classify_rejection 으로 「거절」 대체."""
    item_id = ctx.gate.item_id
    state = world.state
    reply = ctx.event.get("text", "")
    sent = state["pending_family"].get(item_id)
    attempts = [t for t in res["tool_calls"] if t["name"] == "record_family_decision"]
    errors = [t["result"] for t in attempts if t["status"] == "error"]
    info = {"attempts": len(attempts), "errors": errors, "nudged": res.get("followup_nudged", False)}
    if ctx.family_decision is not None:
        policy = ctx.family_decision
        info |= {"source": "model", "label": "모델 해석 · 코드 검증 통과"}
    else:
        if attempts:
            why = "record_family_decision 이 검증에 실패함: " + (errors[-1] if errors else "결과 없음")
        else:
            why = "모델이 record_family_decision 을 부르지 않음" + ("(재촉 뒤에도)" if info["nudged"] else "")
        price = (sent or {}).get("final_price") or 0
        policy = rejection_policy(reply, price, world.now) | {
            "fallback_reason": why, "decision_label": FAMILY_DECISIONS["reject"], "sent_message": sent, "need_by": None}
        info |= {"source": "fallback", "label": f"대체됨(classify_rejection) — {why}", "fallback_reason": why}

    decision = policy["decision"]
    if decision in ("reject", "wait_until"):
        state["rejections"][item_id] = policy
        state["consents"].pop(item_id, None)
    else:
        state["consents"][item_id] = policy
        state["rejections"].pop(item_id, None)
    state["pending_family"].pop(item_id, None)
    if policy.get("need_by"):
        current = world.profile.get("need_by")
        if not current or policy["need_by"] < current:
            world.profile["need_by"] = policy["need_by"]
            state["profile_overrides"]["need_by"] = policy["need_by"]

    lines = [f"# 가족 답장 기록 — {item_id}", "",
             f"- 가족 답장: 「{reply}」",
             f"- 답한 메시지: " + (f"{sent['at']} {sent['seller']} {won(sent['final_price'])}" if sent else "없음"),
             f"- 해석: {policy.get('decision_label')} ({info['label']})"]
    if policy.get("note"):
        lines.append(f"- 모델이 읽은 뜻: {policy['note']}")
    nxt = next_step(world, item_id, policy, sent)
    lines.append(f"- 다음 할 일: {nxt}")
    note = outbox / f"{ctx.file_stem()}-family-decision.md"
    outbox.mkdir(parents=True, exist_ok=True)
    note.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ctx.written.append(str(note))
    reason = f"가족 답장 「{reply}」 → {policy.get('decision_label')}({info['label']}). {nxt}"
    return {"final_action": ACTION_FAMILY, "followup": info, "family_decision": policy,
            "reason": reason, "outbox": ctx.written}


def next_step(world: World, item_id: str, policy: dict, sent: dict | None) -> str:
    """가족 결정 뒤 사용자가 할 일 한 줄(코드가 만든다)."""
    d = policy["decision"]
    if d in ("reject", "wait_until"):
        s = f"{policy['until'][:10]} 전까지 이 물건 알림을 멈춥니다"
        if policy.get("suggested_target"):
            s += f". 그 전이라도 {won(policy['suggested_target'])} 이하가 되면 다시 알립니다"
        return s + (f". 받아야 하는 날 {policy['need_by']} 를 프로필에 저장했습니다" if policy.get("need_by") else "") + "."
    options = world.checkout_options(item_id, world.stale_obs_keys())
    need = f" 받아야 하는 날 {policy['need_by']} 를 프로필에 저장했습니다." if policy.get("need_by") else ""
    if d == "agree":
        opt = next((o for o in options if sent and o["seller"] == sent["seller"]), None)
        if opt:
            until = f"{opt['sale_end']} 23:59 전 " if opt.get("sale_end") else ""
            return (f"가족 동의 · 결제 대기: {until}{opt['seller']}에서 {won(opt['final_price'])}에 결제만 하시면 됩니다. "
                    f"더 싼 값이 오면 사용자에게만 알립니다(가족에게 다시 묻지 않음).{need}")
        return f"가족 동의 · 결제 대기: 동의한 판매처가 지금 결제 후보에 없습니다. 다음 가격 이벤트에서 다시 봅니다.{need}"
    cond = [f"{won(policy['condition_price'])} 이하"] if policy.get("condition_price") else []
    if policy.get("need_by"):
        cond.append(f"{policy['need_by']} 까지 도착")
    return (f"가족 조건부 동의: {' · '.join(cond)} 조건에 닿으면 가족에게 다시 묻지 않고 결제 안내를 드립니다"
            f"({policy['valid_until'][:10]} 전까지 유효).{need}")


def _line(rec: dict) -> str:
    ev = rec["event"]
    head = (f"[{ev.get('id')} {ev.get('at')} {ev.get('type')}] {rec['final_action']}" if isinstance(ev, dict)
            else f"[?] {rec['final_action']}")
    return head + " — " + (rec.get("outcome") if rec.get("card") or rec.get("family_decision") else rec["reason"])
