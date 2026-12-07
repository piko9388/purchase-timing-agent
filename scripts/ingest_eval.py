"""붙여 넣은 푸시 · 쿠폰 문구(ingest) 추출 채점표.

examples/_ingest/pushes.json 의 문구마다 ingest 를 돌려, 검증을 통과한 이벤트를 사람이 정한 기대 칸
(판정 ok/hold · 이벤트 종류 · 물건 · 판매처 · 판매가 · 쿠폰 할인 · 종료일 · 품절)과 칸별로 대조한다.

    uv run python scripts/ingest_eval.py --model offline --set tuned      # 대역 규칙 기준선(이 문구로 규칙을 만듦)
    uv run python scripts/ingest_eval.py --model offline --set holdout    # 대역 규칙이 보지 않은 문구
    uv run python scripts/ingest_eval.py --model anthropic --set holdout --out <스크래치>   # 실제 모델(호출 비용)

--model anthropic 은 문구마다 실제 모델을 한두 번 부른다(API 키 필요). 출력은 --out 폴더(기본: 임시 폴더)에만 쓴다.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from purchase_agent import config  # noqa: E402

PUSHES = ROOT / "examples" / "_ingest" / "pushes.json"
EVENT_FIELDS = ("type", "item_id", "seller", "price", "discount", "sale_end", "status")


def load(set_name: str) -> tuple[str, list[dict]]:
    data = json.loads(PUSHES.read_text(encoding="utf-8"))
    rows = [p for p in data["pushes"] if set_name == "all" or p["set"] == set_name]
    return data["at"], rows


def _event_view(ev: dict) -> dict:
    out = {"type": ev["type"], "item_id": ev.get("item_id"), "seller": ev.get("seller")}
    if ev["type"] == "price_recorded":
        out |= {"price": ev.get("price"), "sale_end": ev.get("sale_end"), "status": ev.get("status", "ok")}
    else:
        out |= {"discount": ev.get("discount"), "sale_end": ev.get("sale_end")}
    return out


def score(got: dict, want: dict) -> dict:
    """칸별 일치. got: {"verdict", "events": [...]}. want: pushes.json 의 want.
    판정이 hold 면 판정 칸만 본다. ok 면 기대 이벤트마다 적힌 칸(값 None 은 「없어야 함」)을 대조하고, 이벤트 수도 본다."""
    result = {"verdict": got.get("verdict") == want["verdict"]}
    if want["verdict"] != "ok":
        result["no_events"] = not got.get("events")
        return result
    events = [_event_view(e) for e in got.get("events") or []]
    result["event_count"] = len(events) == len(want["events"])
    for i, w in enumerate(want["events"]):
        g = events[i] if i < len(events) else {}
        for k, v in w.items():
            if k == "status" and g.get("type") == "price_recorded":
                result[f"{i}.{k}"] = g.get(k, "ok") == v
            else:
                result[f"{i}.{k}"] = g.get(k) == v
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--model", default="offline", choices=["offline", "anthropic"])
    ap.add_argument("--set", default="holdout", choices=["tuned", "holdout", "session", "all"],
                    help="tuned: 대역 규칙을 만들 때 본 문구, holdout: 규칙이 보지 않은 문구")
    args = ap.parse_args()
    config.load_dotenv()
    from purchase_agent.ingest import ingest  # noqa: E402

    at, pushes = load(args.set)
    if not pushes:
        print("채점할 문구가 0개입니다", file=sys.stderr)
        return 2
    out = args.out or Path(tempfile.mkdtemp(prefix="ingest-eval-"))
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in pushes:
        try:
            res = ingest(ROOT / "examples" / "_ingest", p["text"], at=at, model_mode=args.model,
                         out=out / p["id"], log=lambda s: None)
            got = {"verdict": res["verdict"], "events": res.get("events") or [], "reason": res.get("reason")}
            attempts = len(res["ingest"]["attempts"])
        except Exception as e:  # noqa: BLE001
            got, attempts = {"verdict": "error", "events": [], "reason": f"{type(e).__name__}: {e}"}, None
        sc = score(got, p["want"])
        row = {"id": p["id"], "set": p["set"], "memo": p["memo"], "text": p["text"], "want": p["want"],
               "got": {"verdict": got["verdict"], "events": [_event_view(e) for e in got["events"]],
                       "reason": got.get("reason")},
               "attempts": attempts, "score": sc, "match": all(sc.values())}
        rows.append(row)
        print(f"{p['id']:3} {'O' if row['match'] else 'X'} {p['text'][:40]} → {got['verdict']} "
              f"{[k for k, v in sc.items() if not v] or ''}", flush=True)
    ok = sum(r["match"] for r in rows)
    fields = sum(len(r["score"]) for r in rows)
    field_ok = sum(sum(r["score"].values()) for r in rows)
    summary = {"model": config.MODEL_NAME if args.model == "anthropic" else "offline", "set": args.set,
               "pushes": len(rows), "all_fields_match": ok, "fields": fields, "fields_match": field_ok, "rows": rows}
    (out / "ingest_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n모든 칸 일치 {ok}/{len(rows)} · 칸 {field_ok}/{fields} · 결과 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
