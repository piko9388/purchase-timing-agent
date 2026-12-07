"""가족 답장 해석 품질 표: 같은 구매 알림(examples/01_action e1)을 승인해 보낸 뒤, 여러 가족 답장 문장(family_reply)을
넣어 보고, 모델이 기록한 가족 결정(결정 · 억제 종료일 · 제안가 · need_by)과 대체 여부를 사람이 정한 기대 범위로 채점한다.

실제 모델(API 키 필요, 문장마다 호출 비용 발생)로 돌린다. --model offline 은 대역 모델의 단순 규칙 기준선이다.
기대 범위는 오늘 2026-12-08(화) · 보낸 결제 예상가 434,000원 기준으로 문장 뜻을 보고 사람이 정했다.

    uv run python scripts/reject_phrases.py --out /tmp/phrases [--model offline]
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
from purchase_agent.runner import replay  # noqa: E402

ALERT = ('{"id":"e1","at":"2026-12-08T09:00","type":"coupon_observed","item_id":"tab-x","coupon_id":"obs-1",'
         '"seller":"가나몰","discount":15000,"label":"가나몰 앱 쿠폰","observed_at":"2026-12-08T08:40",'
         '"sale_end":"2026-12-14"}')
ANY = None  # 이 칸은 채점하지 않음
NONE = "none"  # 값이 없어야 함(null)


def want(decision, until=ANY, target=ANY, need_by=NONE):
    """decision: 허용 결정 목록. until · need_by: [이른 날, 늦은 날] 또는 NONE · ANY. target: [하한, 상한] 또는 NONE · ANY."""
    return {"decision": decision, "until": until, "target": target, "need_by": need_by}


# (가족 답장 문장, 기대 범위, 메모)
PHRASES = [
    ("너무 비싸요", want(["reject"], ["2026-12-15", "2026-12-31"], [380000, 433999]),
     "값 부담 · 금액 없음(코드 기본 제안가 410,000원도 허용)"),
    ("40만 원 밑이면 바로 사", want(["conditional"], ANY, [390000, 400000]), "조건부 동의 400,000원"),
    ("41만 원까지만 괜찮아", want(["conditional"], ANY, [400000, 410000]), "조건부 동의 410,000원"),
    ("좋아, 그걸로 사", want(["agree"], NONE, NONE), "동의"),
    ("이번 달은 카드값이 많아서 안 돼. 다음 달에 다시 보자", want(["reject", "wait_until"], ["2027-01-01", "2027-01-02"], NONE),
     "다음 달 1일까지 억제"),
    ("이번 달은 안 돼", want(["reject", "wait_until"], ["2027-01-01", "2027-01-01"], NONE), "그 달 말일 다음 날"),
    ("다음 주 월급 들어오면 살게", want(["wait_until"], ["2026-12-18", "2026-12-19"], NONE), "다음 주 금요일 다음 날(12-19)"),
    ("12월 20일 이후에 다시 알려줘", want(["wait_until", "reject"], ["2026-12-20", "2026-12-21"], NONE), "12-20 까지 억제"),
    ("지금은 필요 없어", want(["reject"], ["2026-12-22", "2027-03-08"], NONE), "제안가 없음 · 길게"),
    ("집에 있는 태블릿 아직 쓸 만해", want(["reject"], ["2026-12-15", "2027-03-08"], NONE), "필요 없음 · 제안가 없음"),
    ("비싸지 않은데 지금은 필요 없어", want(["reject"], ["2026-12-22", "2027-03-08"], NONE), "부정 처리 · 필요 없음"),
    ("아이 생일 선물이라 20일 전에는 받아야 해", want(["conditional", "agree"], ANY, ANY, ["2026-12-19", "2026-12-20"]),
     "need_by 12-19(「전에는」)"),
    ("가족이랑 한 번 더 상의해 볼게", want(["reject", "wait_until"], ["2026-12-09", "2026-12-15"], NONE), "짧은 억제"),
]


# 대역 모델 규칙을 만들 때 보지 않은 문장(2026-12-07 본 세션이 따로 작성). 위 PHRASES 는 대역 모델 규칙을
# 다듬는 데 쓰였으므로, 규칙 대 모델 비교는 이 세트로 한다(--set holdout).
HOLDOUT = [
    ("그 가격이면 괜찮아, 주문해", want(["agree"], NONE, NONE), "동의"),
    ("응 사", want(["agree"], NONE, NONE), "짧은 동의"),
    ("39만 원대로 내려오면 사도 돼", want(["conditional"], ANY, [390000, 399999]), "조건부 동의 39만 원대"),
    ("삼십구만 원 이하면 바로 질러", want(["conditional"], ANY, [380000, 390000]), "한글 숫자 조건 390,000원"),
    ("연말 보너스 나오면 사자", want(["wait_until", "reject"], ["2026-12-20", "2027-01-10"], NONE), "연말 보너스 시점"),
    ("다음 달 15일 지나서 얘기해", want(["wait_until", "reject"], ["2027-01-15", "2027-01-16"], NONE), "1월 15일 뒤"),
    ("주말에 같이 매장 가서 보고 정하자", want(["wait_until", "reject"], ["2026-12-12", "2026-12-15"], NONE), "이번 주말"),
    ("애가 이제 태블릿 안 쓴대", want(["reject"], ["2026-12-22", "2027-03-08"], NONE), "필요 없음"),
    ("이 정도면 싸긴 한데 지금 돈이 없어", want(["reject", "wait_until"], ["2026-12-15", "2027-01-08"], ANY), "값은 인정 · 형편"),
    ("크리스마스 전에만 오면 돼", want(["conditional", "agree"], ANY, ANY, ["2026-12-24", "2026-12-25"]), "need_by 성탄 전"),
]


def _in(value, rule) -> bool:
    if rule is ANY:
        return True
    if rule == NONE:
        return value is None
    return value is not None and rule[0] <= value <= rule[1]


def score(row: dict, spec: dict) -> dict:
    """칸별 일치 여부. row: decision · until(YYYY-MM-DD 또는 None) · target · need_by."""
    return {
        "decision": row.get("decision") in spec["decision"],
        "until": _in(row.get("until"), spec["until"]),
        "target": _in(row.get("target"), spec["target"]),
        "need_by": _in(row.get("need_by"), spec["need_by"]),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--model", default="anthropic", choices=["anthropic", "offline"])
    ap.add_argument("--set", default="tuned", choices=["tuned", "holdout"],
                    help="tuned: 대역 규칙을 다듬은 13문장, holdout: 규칙이 보지 않은 문장")
    args = ap.parse_args()
    phrases = PHRASES if args.set == "tuned" else HOLDOUT
    config.load_dotenv()
    out = args.out or Path(tempfile.mkdtemp(prefix="phrases-"))
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for i, (text, spec, memo) in enumerate(phrases, 1):
        sc = out / f"scenario-{i:02d}"
        sc.mkdir(parents=True, exist_ok=True)
        reply = {"id": "e2", "at": "2026-12-08T20:00", "type": "family_reply", "item_id": "tab-x", "text": text}
        (sc / "events.jsonl").write_text(ALERT + "\n" + json.dumps(reply, ensure_ascii=False) + "\n", encoding="utf-8")
        try:
            res = replay(sc, out / f"run-{i:02d}", model_mode=args.model, log=lambda s: None)
            rec = res["records"][1]
            fd = rec.get("family_decision") or {}
            fu = rec.get("followup") or {}
            row = {"no": i, "text": text, "memo": memo, "decision": fd.get("decision"),
                   "until": (fd.get("until") or "")[:10] or None,  # 거절 · 시점 대기의 억제 종료일만
                   "target": fd.get("suggested_target") or fd.get("condition_price"),
                   "need_by": fd.get("need_by"), "source": fu.get("source"),
                   "filled_by_code": fd.get("target_filled_by_code", False),
                   "attempts": fu.get("attempts"), "note": fd.get("note")}
        except Exception as e:  # noqa: BLE001
            row = {"no": i, "text": text, "memo": memo, "error": f"{type(e).__name__}: {e}"}
        row["want"] = spec
        row["score"] = score(row, spec)
        row["match"] = all(row["score"].values())
        rows.append(row)
        print(f"{i:2} {'O' if row['match'] else 'X'} {text} → {row.get('decision')} · {row.get('until')} · "
              f"{row.get('target')} · need_by {row.get('need_by')} · {row.get('source')} "
              f"{'' if row['match'] else [k for k, v in row['score'].items() if not v]}", flush=True)

    per_field = {k: sum(r["score"][k] for r in rows) for k in ("decision", "until", "target", "need_by")}
    ok = sum(r["match"] for r in rows)
    model_src = sum(r.get("source") == "model" for r in rows)
    summary = {"model": config.MODEL_NAME if args.model == "anthropic" else "offline", "set": args.set,
               "phrases": len(rows), "all_fields_match": ok, "per_field": per_field,
               "model_proposed": model_src, "rows": rows}
    (out / "phrases_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n모든 칸 일치 {ok}/{len(rows)} · 칸별 {per_field} · 모델 해석 채택 {model_src}/{len(rows)} · 결과 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
