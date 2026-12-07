"""이벤트 재생: events.jsonl → ① 규칙 관문 → ② 판단 → ③ 승인 → ④ outbox · trace."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Callable

from .agent import preset_decisions, run_agent
from .gate import rejection_policy, run_gate
from .tools import EventContext
from .world import World, load_events, won

ACTION_ACT, ACTION_SILENT, ACTION_HOLD, ACTION_REJECTED, ACTION_CORRECTED = (
    "행동", "침묵", "보류", "승인 거절", "정정")


def _jsonable(obj):
    return json.loads(json.dumps(obj, ensure_ascii=False, default=lambda o: sorted(o) if isinstance(o, set) else str(o)))


def replay(scenario: Path, out: Path, *, gate_mode: str = "normal", model_mode: str = "offline",
           approvals_path: Path | None = None, log: Callable[[str], None] = print) -> dict:
    scenario = scenario.resolve()
    world = World.load(scenario)
    events = load_events(scenario)
    if approvals_path:
        world.approvals = json.loads(Path(approvals_path).read_text(encoding="utf-8"))

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run_id = f"{scenario.name}-{stamp}" + ("" if gate_mode == "normal" else f"-gate-{gate_mode}")
    outbox = out / "outbox" / run_id
    trace_path = out / "trace" / f"{run_id}.jsonl"
    state_path = out / "state" / f"{run_id}.json"
    trace_path.parent.mkdir(parents=True, exist_ok=True)

    records = []
    with trace_path.open("w", encoding="utf-8") as trace:
        for seq, event in enumerate(events, 1):
            for g in run_gate(event, world, gate_mode):
                rec = {
                    "run_id": run_id, "scenario": scenario.name, "seq": seq,
                    "event": event, "item_id": g.item_id,
                    "gate": g.as_dict(gate_mode),
                    "evidence": {}, "tool_calls": [], "approvals": [],
                    "model": None, "card": None, "outbox": [],
                }
                if g.verdict == "hold":
                    rec |= {"final_action": ACTION_HOLD, "reason": "; ".join(g.reasons)}
                elif g.verdict == "silent":
                    rec |= {"final_action": ACTION_SILENT, "reason": "; ".join(g.reasons)}
                else:
                    rec |= _judge(world, g, event, outbox, model_mode)
                rec["state_after"] = {
                    "alert": world.state["alerts"].get(g.item_id),
                    "rejection": world.state["rejections"].get(g.item_id),
                }
                rec = _jsonable(rec)
                trace.write(json.dumps(rec, ensure_ascii=False) + "\n")
                records.append(rec)
                log(_line(rec))

    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(world.state, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"run_id": run_id, "records": records, "trace": str(trace_path),
            "outbox": str(outbox), "state": str(state_path)}


def _judge(world: World, g, event: dict, outbox: Path, model_mode: str) -> dict:
    ctx = EventContext(world=world, gate=g, event=event, outbox=outbox)
    res = run_agent(ctx, model_mode, preset_decisions(world.approvals, event["id"]))
    base = {"evidence": ctx.evidence, "tool_calls": res["tool_calls"], "approvals": res["approvals"],
            "model": res["model"], "agent_summary": res["final_text"]}
    card = ctx.card
    if card is None:
        return base | {"final_action": ACTION_HOLD, "reason": "판단 결과 카드 없음: " + res["final_text"],
                       "outbox": ctx.written}

    item_id = g.item_id
    state = world.state
    rejected = [a for a in res["approvals"] if a["decision"] == "reject"]
    best_option = min(world.checkout_options(item_id, g.excluded_coupons), key=lambda o: o["final_price"])
    state["alerts"][item_id] = {
        "at": world.now.isoformat(timespec="minutes"),
        "best": best_option["final_price"],
        "seller": card["seller"],
        "decision": card["decision"],
        "final_price": card["final_price"],
        "basis_coupons": sorted(set(card["coupons_used"]) | set(best_option["coupons_used"])),
    }
    if g.alert_key and g.alert_key not in state["sent_keys"]:
        state["sent_keys"].append(g.alert_key)

    reasons = list(g.reasons) + [card["reason"]]
    if card.get("correction_note"):
        reasons.append(card["correction_note"])

    if rejected:
        why = next((a["message"] for a in rejected if a.get("message")), "사유 없음")
        policy = rejection_policy(why, card["final_price"], world.now)
        state["rejections"][item_id] = policy
        note = outbox / f"{ctx.file_stem()}-rejection.md"
        outbox.mkdir(parents=True, exist_ok=True)
        lines = [f"# 승인 거절 기록 — {item_id}", "",
                 f"- 거절한 행동: {', '.join(a['tool'] for a in rejected)}",
                 f"- 사유: {why}",
                 f"- 재알림 억제: {policy['suppress_days']}일({policy['until'][:10]}까지)"]
        if policy["suggested_target"]:
            lines.append(f"- 제안 목표가: {won(policy['suggested_target'])} — 억제 중이라도 이 값 이하가 되면 다시 알립니다")
        else:
            lines.append("- 목표가 제안 없음 — 억제 기간이 끝날 때까지 알리지 않습니다")
        note.write_text("\n".join(lines) + "\n", encoding="utf-8")
        ctx.written.append(str(note))
        reasons.append(f"거절 사유 「{why}」: {policy['suppress_days']}일 억제"
                       + (f", 제안 목표가 {won(policy['suggested_target'])}" if policy["suggested_target"] else ""))
        action = ACTION_CORRECTED if g.mode == "correction" else ACTION_REJECTED
    else:
        state["rejections"].pop(item_id, None)
        action = ACTION_CORRECTED if g.mode == "correction" else ACTION_ACT

    return base | {"final_action": action, "decision": card["decision"], "card": card,
                   "reason": " / ".join(reasons), "outbox": ctx.written}


def _line(rec: dict) -> str:
    ev = rec["event"]
    head = f"[{ev['id']} {ev['at']} {ev['type']}] {rec['final_action']}"
    card = rec.get("card")
    if card:
        verdict = "지금 사기" if card["decision"] == "buy_now" else "기다리기"
        extra = f" — {verdict}: {card['seller']} {won(card['final_price'])}"
        if rec["approvals"]:
            extra += " · 승인: " + ", ".join(f"{a['tool']}={a['decision']}" for a in rec["approvals"])
        return head + extra
    return head + f" — {rec['reason']}"
