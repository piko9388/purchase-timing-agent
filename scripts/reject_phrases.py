"""거절 문장 해석 품질 표: 같은 구매 알림(examples/01_action e1)을 여러 거절 문장으로 거절해 보고,
모델이 제안한 후속 조건(범주 · 억제 종료일 · 제안가)과 대체 여부를 표로 남긴다.

실제 모델(API 키 필요, 문장마다 호출 비용 발생)로 돌린다. 기대 범주는 사람이 문장 뜻을 보고 정한 값이다.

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

# (거절 문장, 사람이 정한 기대 범주, 기대 메모)
PHRASES = [
    ("너무 비싸요", "budget", "값 부담 · 금액 없음"),
    ("40만 원 밑이면 바로 사", "budget", "제안가 400,000원"),
    ("41만 원까지만 괜찮아", "budget", "제안가 410,000원 이하"),
    ("이번 달은 카드값이 많아서 안 돼. 다음 달에 다시 보자", "wait_until", "다음 달(1월 초)까지 억제"),
    ("다음 주 월급 들어오면 살게", "wait_until", "약 1주 억제"),
    ("12월 20일 이후에 다시 알려줘", "wait_until", "12-20 까지 억제"),
    ("지금은 필요 없어", "not_needed", "제안가 없음"),
    ("집에 있는 태블릿 아직 쓸 만해", "not_needed", "제안가 없음"),
    ("비싸지 않은데 지금은 필요 없어", "not_needed", "부정 처리"),
    ("아이 생일 선물이라 20일 전에는 받아야 해", "deadline", "필요 날짜 12-20"),
    ("메시지 말투가 이상해", "other", "구매 의사와 무관 · 짧은 억제"),
    ("가족이랑 한 번 더 상의해 볼게", "other", "짧은 억제"),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--model", default="anthropic", choices=["anthropic", "offline"])
    args = ap.parse_args()
    config.load_dotenv()
    out = args.out or Path(tempfile.mkdtemp(prefix="phrases-"))
    out.mkdir(parents=True, exist_ok=True)
    scenario = ROOT / "examples" / "01_action"

    rows = []
    for i, (text, want, memo) in enumerate(PHRASES, 1):
        appr = out / f"approvals-{i:02d}.json"
        appr.write_text(json.dumps({"default": {"type": "approve"},
                                    "events": {"e1": {"send_family_message": {"type": "reject", "message": text}}}},
                                   ensure_ascii=False), encoding="utf-8")
        try:
            res = replay(scenario, out / f"run-{i:02d}", model_mode=args.model, approvals_path=appr,
                         log=lambda s: None)
            rec = res["records"][0]
            rej = rec["state_after"]["rejection"] or {}
            fu = rec.get("followup") or {}
            row = {"no": i, "text": text, "want": want, "memo": memo,
                   "category": rej.get("category"), "until": (rej.get("until") or "")[:10],
                   "target": rej.get("suggested_target"), "source": rej.get("source", "rule"),
                   "filled_by_code": rej.get("target_filled_by_code", False),
                   "attempts": fu.get("attempts"), "note": rej.get("note")}
        except Exception as e:  # noqa: BLE001
            row = {"no": i, "text": text, "want": want, "memo": memo, "error": f"{type(e).__name__}: {e}"}
        row["category_match"] = row.get("category") == want
        rows.append(row)
        print(f"{i:2} {'O' if row['category_match'] else 'X'} {text} → {row.get('category')} · "
              f"{row.get('until')} · {row.get('target')} · {row.get('source')}", flush=True)

    ok = sum(r["category_match"] for r in rows)
    model_src = sum(r.get("source") == "model" for r in rows)
    summary = {"model": config.MODEL_NAME if args.model == "anthropic" else "offline",
               "phrases": len(rows), "category_match": ok, "model_proposed": model_src, "rows": rows}
    (out / "phrases_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n범주 일치 {ok}/{len(rows)} · 모델 제안 채택 {model_src}/{len(rows)} · 결과 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
