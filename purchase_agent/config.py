"""설정 한곳: 모델 이름 · 출력 폴더 · 관문 모드 · 환경 변수 읽기."""

from __future__ import annotations

import os
from pathlib import Path

# 실제 모델 이름은 이 상수 하나로 바꾼다.
MODEL_NAME = "claude-sonnet-5-5"

REPO_ROOT = Path(__file__).resolve().parents[1]

# 규칙 · 시험에서 쓰는 수치
LOW_RATIO, HIGH_RATIO = 0.30, 3.0  # 기준가 대비 이 범위를 벗어나면 측정 불가
STALE_DAYS = 7  # 이보다 오래된 쿠폰가 관찰은 「오래됨」
USUAL_WINDOW_DAYS = 90

GATE_MODES = ("normal", "off", "block_all")


def load_dotenv(path: Path | None = None) -> None:
    """저장소의 .env 가 있으면 값을 환경 변수로 올린다. 값은 출력하지 않는다.

    이미 설정된 환경 변수는 덮지 않는다.
    """
    path = path or REPO_ROOT / ".env"
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def configure_langsmith() -> bool:
    """LangSmith 는 키와 LANGSMITH_TRACING=true 가 함께 있을 때만 켠다."""
    on = bool(os.environ.get("LANGSMITH_API_KEY")) and os.environ.get(
        "LANGSMITH_TRACING", ""
    ).lower() in ("1", "true", "yes")
    if not on:
        os.environ["LANGSMITH_TRACING"] = "false"
    return on


def out_dir(cli_value: str | None = None) -> Path:
    """실행 산출물(outbox · trace · state) 상위 폴더. 시험은 PTA_OUT_DIR 로 저장소 밖을 쓴다."""
    value = cli_value or os.environ.get("PTA_OUT_DIR")
    return Path(value).resolve() if value else REPO_ROOT


def gate_mode(cli_value: str | None = None) -> str:
    """normal: 정상 관문. off: 관문 우회(결함본 시험). block_all: 전부 막음(과잉 차단 결함본 시험)."""
    mode = cli_value or os.environ.get("PTA_GATE_MODE", "normal")
    if mode not in GATE_MODES:
        raise ValueError(f"관문 모드는 {GATE_MODES} 중 하나여야 합니다: {mode}")
    return mode


def model_mode(cli_value: str | None = None) -> str:
    """auto: ANTHROPIC_API_KEY 가 있으면 실제 모델, 없으면 오프라인 대역 모델."""
    mode = cli_value or os.environ.get("PTA_MODEL", "auto")
    if mode == "auto":
        return "anthropic" if os.environ.get("ANTHROPIC_API_KEY") else "offline"
    if mode not in ("offline", "anthropic"):
        raise ValueError(f"모델 모드는 auto · offline · anthropic 중 하나여야 합니다: {mode}")
    return mode
