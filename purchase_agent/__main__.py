"""명령줄: uv run python -m purchase_agent run examples/01_action"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="purchase_agent")
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="시나리오 폴더의 events.jsonl 을 재생한다")
    run.add_argument("scenario", type=Path)
    run.add_argument("--out", help="산출물 상위 폴더(기본: 저장소, 환경 변수 PTA_OUT_DIR)")
    run.add_argument("--approvals", type=Path, help="승인 응답 파일(기본: 시나리오의 approvals.json)")
    run.add_argument("--gate", choices=config.GATE_MODES, help="관문 모드(기본 normal, 환경 변수 PTA_GATE_MODE)")
    run.add_argument("--model", choices=("auto", "offline", "anthropic"),
                     help="auto: ANTHROPIC_API_KEY 가 있으면 실제 모델(기본, 환경 변수 PTA_MODEL)")
    args = parser.parse_args(argv)

    config.load_dotenv()
    langsmith = config.configure_langsmith()
    model_mode = config.model_mode(args.model)
    gate_mode = config.gate_mode(args.gate)
    out = config.out_dir(args.out)

    from .runner import replay  # 무거운 import 는 설정 뒤에

    if not (args.scenario / "events.jsonl").is_file():
        print(f"시나리오 폴더에 events.jsonl 이 없습니다: {args.scenario}", file=sys.stderr)
        return 2
    model_label = config.MODEL_NAME if model_mode == "anthropic" else "오프라인 대역 모델"
    print(f"시나리오 {args.scenario.name} · 모델 {model_label} · 관문 {gate_mode} · LangSmith {'켬' if langsmith else '끔'}")
    res = replay(args.scenario, out, gate_mode=gate_mode, model_mode=model_mode, approvals_path=args.approvals)
    counts: dict[str, int] = {}
    for r in res["records"]:
        counts[r["final_action"]] = counts.get(r["final_action"], 0) + 1
    print("결과: " + " · ".join(f"{k} {v}건" for k, v in counts.items()))
    print(f"실행 기록: {res['trace']}")
    print(f"결과 카드: {res['outbox']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
