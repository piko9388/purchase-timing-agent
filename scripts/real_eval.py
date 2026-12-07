"""실제 모델로 시나리오를 재생해 기대값(expected.json)과 대조한다.

pytest 는 오프라인 대역 모델로 돌고, 이 스크립트는 같은 대조를 실제 모델 경로로 돌린다.
API 키가 필요하고 호출 비용이 든다. 출력은 --out 폴더(기본: 임시 폴더)에만 쓴다.

    uv run python scripts/real_eval.py --out /tmp/real-eval            # examples/ 전부
    uv run python scripts/real_eval.py --cases                         # tests/cases/ 까지
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from purchase_agent import config  # noqa: E402
from purchase_agent.runner import replay  # noqa: E402
from tests import scenario_check as sc  # noqa: E402


def run_meta() -> dict:
    """실행 요약에 남길 재현 정보: 커밋 해시(작업 트리가 바뀌었으면 +dirty) · 시스템 프롬프트 해시 · 실행 시각."""
    from purchase_agent.agent import SYSTEM_PROMPT
    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short=12", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True).stdout.strip()
        commit += "+dirty" if dirty else ""
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    return {"commit": commit,
            "prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
            "run_at": datetime.now().isoformat(timespec="seconds"),
            "model": config.MODEL_NAME}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--cases", action="store_true", help="tests/cases/ 회귀 사례도 함께 돌림")
    ap.add_argument("--only", nargs="*", default=None, help="시나리오 이름 일부")
    args = ap.parse_args()
    config.load_dotenv()

    out = args.out or Path(tempfile.mkdtemp(prefix="real-eval-"))
    out.mkdir(parents=True, exist_ok=True)
    dirs = sc.scenario_dirs(ROOT / "examples")
    if args.cases:
        dirs += sc.scenario_dirs(ROOT / "tests" / "cases")
    if args.only:
        dirs = [d for d in dirs if any(k in d.name for k in args.only)]
    if not dirs:
        print("대조할 시나리오가 0개입니다", file=sys.stderr)
        return 2

    sc.run = lambda scenario, tmp: replay(scenario, tmp, gate_mode=config.gate_mode(),
                                          model_mode="anthropic", log=lambda s: None)
    rows, ev_total, ev_match, gate_only = [], 0, 0, 0
    for d in dirs:
        t0 = time.time()
        tmp = out / d.name
        tmp.mkdir(parents=True, exist_ok=True)
        status, detail = "일치", ""
        try:
            sc.check_scenario(d, tmp)
        except AssertionError as e:
            status, detail = "불일치", str(e)[:300]
        except Exception as e:  # noqa: BLE001
            status, detail = "오류", f"{type(e).__name__}: {e}"[:300]
        # 이벤트 단위 최종 행동 일치 수(첫 불일치에서 멈추지 않도록 기록을 다시 읽음)
        exp = sc.expected(d)
        traces = sorted((tmp / "trace").glob("*.jsonl")) if (tmp / "trace").exists() else []
        recs = [json.loads(x) for x in traces[-1].read_text(encoding="utf-8").splitlines()] if traces else []
        gate_only += sum(1 for r in recs if r.get("model") is None)
        for e, r in zip(exp, recs):
            ev_total += 1
            allowed = e["final_action_in"] if "final_action_in" in e else [e.get("final_action")]
            ev_match += int(r["final_action"] in allowed)
        ev_total += max(0, len(exp) - len(recs))
        rows.append({"scenario": d.name, "status": status, "detail": detail,
                     "events": len(exp), "seconds": round(time.time() - t0, 1)})
        print(f"{status:4} {d.name} ({rows[-1]['seconds']}s) {detail}", flush=True)

    ok = sum(r["status"] == "일치" for r in rows)
    summary = run_meta() | {"scenarios": len(rows), "scenario_match": ok,
                            "events": ev_total, "event_action_match": ev_match, "trace_lines_without_model": gate_only, "rows": rows}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n시나리오 {ok}/{len(rows)} 일치 · 이벤트 최종 행동 {ev_match}/{ev_total} 일치 · 결과 {out}")
    return 0 if ok == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
