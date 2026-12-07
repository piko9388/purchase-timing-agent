"""명령줄: uv run python -m purchase_agent run examples/01_action --model offline
        uv run python -m purchase_agent ingest examples/_ingest --text "<푸시 문구>" --model offline"""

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
    run.add_argument("--model", choices=("auto", "offline", "anthropic"),
                     help="auto: ANTHROPIC_API_KEY 가 있으면 실제 모델(기본, 환경 변수 PTA_MODEL)")
    ing = sub.add_parser("ingest", help="붙여 넣은 쇼핑앱 푸시 · 쿠폰 문자에서 이벤트를 뽑아 관문 흐름으로 처리한다")
    ing.add_argument("scenario", type=Path, help="자료(물건 · 판매처 · 프로필)와 이전 이벤트를 읽을 시나리오 폴더")
    ing.add_argument("--text", required=True, help="푸시 · 쿠폰 문자 원문")
    ing.add_argument("--at", help="붙여 넣은 시각 YYYY-MM-DDTHH:MM(기본: 시나리오 마지막 이벤트 + 1분)")
    ing.add_argument("--out", help="산출물 상위 폴더(기본: 저장소, 환경 변수 PTA_OUT_DIR)")
    ing.add_argument("--append", action="store_true", help="검증을 통과한 이벤트를 시나리오 events.jsonl 끝에 붙임")
    ing.add_argument("--model", choices=("auto", "offline", "anthropic"),
                     help="auto: ANTHROPIC_API_KEY 가 있으면 실제 모델(기본, 환경 변수 PTA_MODEL)")
    args = parser.parse_args(argv)

    config.load_dotenv()
    langsmith = config.configure_langsmith()
    model_mode = config.model_mode(args.model)
    gate_mode = config.gate_mode()
    out = config.out_dir(args.out)

    if args.cmd == "ingest":
        from .ingest import ingest  # 무거운 import 는 설정 뒤에
        model_label = config.MODEL_NAME if model_mode == "anthropic" else "오프라인 대역 모델"
        print(f"붙여 넣은 문구 · 모델 {model_label} · LangSmith {'켬' if langsmith else '끔'}")
        res = ingest(args.scenario, args.text, at=args.at, model_mode=model_mode, out=out, append=args.append)
        print(f"실행 기록: {res['trace']}")
        return 0 if res["verdict"] == "ok" else 3

    from .runner import replay  # 무거운 import 는 설정 뒤에

    if not (args.scenario / "events.jsonl").is_file():
        print(f"시나리오 폴더에 events.jsonl 이 없습니다: {args.scenario}", file=sys.stderr)
        return 2
    model_label = config.MODEL_NAME if model_mode == "anthropic" else "오프라인 대역 모델"
    gate_note = "" if gate_mode == "normal" else f" · 관문 시험 모드 {gate_mode}(PTA_GATE_MODE)"
    print(f"시나리오 {args.scenario.name} · 모델 {model_label}{gate_note} · LangSmith {'켬' if langsmith else '끔'}")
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
