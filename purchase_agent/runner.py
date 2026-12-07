"""이벤트 재생: events.jsonl → ① 규칙 관문 → ② 판단 → ③ 승인 → ④ outbox · trace."""

from __future__ import annotations

import json
import traceback
from datetime import datetime
from pathlib import Path
from typing import Callable

from . import agent as agent_mod
from .agent import preset_decisions
from .gate import GateResult, decision_key, rejection_policy, run_gate
from .tools import EventContext
from .world import World, fmt_time, load_events, won

ACTION_ACT, ACTION_SILENT, ACTION_HOLD, ACTION_REJECTED, ACTION_CORRECTED = (
    "행동", "침묵", "보류", "승인 거절", "정정")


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
           approvals_path: Path | None = None, log: Callable[[str], None] = print) -> dict:
    scenario = scenario.resolve()
    world = World.load(scenario)
    events = load_events(scenario)
    if approvals_path:
        world.approvals = json.loads(Path(approvals_path).read_text(encoding="utf-8"))

    started = datetime.now()
    stamp = started.strftime("%Y%m%d-%H%M%S-%f")
    run_id = f"{scenario.name}-{stamp}" + ("" if gate_mode == "normal" else f"-gate-{gate_mode}")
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
                    "scenario": scenario.name, "seq": seq,
                    "event": event, "item_id": g.item_id,
                    "gate": g.as_dict(gate_mode),
                    "evidence": {}, "tool_calls": [], "approvals": [],
                    "model": None, "card": None, "outbox": [],
                    "thread_id": None, "pending_interrupts": 0, "followup": None,
                }
                if g.verdict == "hold":
                    rec |= {"final_action": ACTION_HOLD, "reason": "; ".join(g.reasons)}
                elif g.verdict == "silent":
                    rec |= {"final_action": ACTION_SILENT, "reason": "; ".join(g.reasons)}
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
                }
                rec = _jsonable(rec)
                trace.write(_portable(json.dumps(rec, ensure_ascii=False), out) + "\n")
                records.append(rec)
                log(_line(rec))

    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(world.state, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"run_id": run_id, "records": records, "trace": str(trace_path),
            "outbox": str(outbox), "state": str(state_path)}


def _judge(world: World, g, event: dict, outbox: Path, model_mode: str, thread_id: str) -> dict:
    ctx = EventContext(world=world, gate=g, event=event, outbox=outbox)
    res = run_agent(ctx, model_mode, preset_decisions(world.approvals, event["id"]), thread_id=thread_id)
    base = {"evidence": ctx.evidence, "tool_calls": res["tool_calls"], "approvals": res["approvals"],
            "model": res["model"], "agent_summary": res["final_text"],
            "thread_id": res.get("thread_id", thread_id), "pending_interrupts": res.get("pending_interrupts", 0),
            "followup": None}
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

    rejected = [a for a in res["approvals"] if a["decision"] == "reject"]
    family = [a for a in res["approvals"] if a["tool"] == "send_family_message"]
    family_rejected = [a for a in family if a["decision"] == "reject"]
    calendar_rejected = [a for a in rejected if a["tool"] == "register_sale_end_ics"]
    action = ACTION_CORRECTED if g.mode == "correction" else ACTION_ACT
    if calendar_rejected:
        why = calendar_rejected[0].get("message") or "사유 없음"
        reasons.append(f"캘린더 등록 거절(「{why}」): 기록만 하고 재알림은 억제하지 않음")
    if family_rejected:
        # 구매 의사(가족 메시지) 거절만 재알림 억제 정책을 만든다
        why = family_rejected[0].get("message") or "사유 없음"
        policy, followup = _followup(ctx, res, why, card["final_price"], world)
        base["followup"] = followup
        state["rejections"][item_id] = policy
        note = outbox / f"{ctx.file_stem()}-rejection.md"
        outbox.mkdir(parents=True, exist_ok=True)
        lines = [f"# 승인 거절 기록 — {item_id}", "",
                 f"- 거절한 행동: {', '.join(a['tool'] for a in rejected)}",
                 f"- 사유: {why} (분류: {policy['category_label']})",
                 f"- 후속 조건을 정한 곳: {followup['label']}",
                 f"- 재알림 억제: {policy['suppress_days']}일({policy['until']} 전까지)"]
        if policy.get("note"):
            lines.append(f"- 모델이 읽은 사유: {policy['note']}")
        if policy["suggested_target"]:
            lines.append(f"- 제안 목표가: {won(policy['suggested_target'])} — 억제 중이라도 이 값 이하가 되면 다시 알립니다")
        else:
            lines.append("- 목표가 제안 없음 — 억제 기간이 끝날 때까지 알리지 않습니다")
        note.write_text("\n".join(lines) + "\n", encoding="utf-8")
        ctx.written.append(str(note))
        reasons.append(f"거절 사유 「{why}」({policy['category_label']}, {followup['label']}): "
                       f"{policy['suppress_days']}일 억제({policy['until']} 전까지)"
                       + (f", 제안 목표가 {won(policy['suggested_target'])}" if policy["suggested_target"] else ""))
        action = ACTION_CORRECTED if g.mode == "correction" else ACTION_REJECTED
    elif family and g.mode == "normal":
        # 사람이 구매 메시지를 승인(또는 고쳐서 승인)하면 이전 억제 기록은 끝낸다. 정정은 억제 기록을 지우지 않는다.
        state["rejections"].pop(item_id, None)

    return base | {"final_action": action, "decision": card["decision"], "card": card,
                   "reason": " / ".join(reasons), "outbox": ctx.written}


def _followup(ctx: EventContext, res: dict, why: str, rejected_price: int, world: World) -> tuple[dict, dict]:
    """가족 거절 뒤 억제 정책: 검증을 통과한 모델 제안(propose_followup)을 쓰고, 없으면 classify_rejection 으로 대체한다."""
    attempts = [t for t in res["tool_calls"] if t["name"] == "propose_followup"]
    errors = [t["result"] for t in attempts if t["status"] == "error"]
    info = {"attempts": len(attempts), "errors": errors, "nudged": res.get("followup_nudged", False)}
    if ctx.followup is not None:
        return ctx.followup, info | {"source": "model", "label": "모델 제안 · 코드 검증 통과"}
    if attempts:
        why_fallback = "propose_followup 이 검증에 실패함: " + (errors[-1] if errors else "결과 없음")
    else:
        why_fallback = "모델이 propose_followup 을 부르지 않음" + ("(재촉 뒤에도)" if info["nudged"] else "")
    policy = rejection_policy(why, rejected_price, world.now) | {"fallback_reason": why_fallback}
    return policy, info | {"source": "fallback", "label": f"대체됨(classify_rejection) — {why_fallback}",
                           "fallback_reason": why_fallback}


def _line(rec: dict) -> str:
    ev = rec["event"]
    head = (f"[{ev.get('id')} {ev.get('at')} {ev.get('type')}] {rec['final_action']}" if isinstance(ev, dict)
            else f"[?] {rec['final_action']}")
    card = rec.get("card")
    if card:
        verdict = "지금 사기" if card["decision"] == "buy_now" else "기다리기"
        extra = f" — {verdict}: {card['seller']} {won(card['final_price'])}"
        if rec["approvals"]:
            extra += " · 승인: " + ", ".join(f"{a['tool']}={a['decision']}" for a in rec["approvals"])
        return head + extra
    return head + f" — {rec['reason']}"
