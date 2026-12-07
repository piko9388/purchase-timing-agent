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
PRICE_STALE_DAYS = 7  # 판매가 관찰이 이보다 오래된 판매처는 결제 후보에서 뺀다
ALERT_TTL_DAYS = 14  # 「이미 알린 최저가」 기록은 이 기간이 지나면 만료
USUAL_WINDOW_DAYS = 90
TIME_FORMAT = "YYYY-MM-DDTHH:MM"  # 이벤트 시각 · 관찰 시각의 유일한 형식(현지 시각, 시간대 표기 없음)
LOCAL_TZ = "Asia/Seoul"  # 현지 시각의 시간대(.ics DTSTAMP 를 UTC 로 바꿀 때만 쓴다)

GATE_MODES = ("normal", "off", "block_all")

# 모델이 해석한 가족 결정(record_family_decision)의 허용 범위
FOLLOWUP_MIN_DAYS, FOLLOWUP_MAX_DAYS = 1, 90  # 억제 기간
RETARGET_FLOOR_RATIO = 0.70  # 제안 목표가 하한 = 90일 판매가 최저 × 이 비율
NOTE_MAX_CHARS = 300  # 모델이 쓰는 note 한 칸의 최대 글자 수
REASON_MAX_CHARS = 600  # 카드 reason · 가족 메시지 한 칸의 최대 글자 수

# 다시 알림 문턱: 지난 「지금 사기」 알림(같은 날 포함)보다 이만큼 낮아야 다시 알린다.
# 둘 중 하나만 넘어도 된다(직전 알린 값의 비율 · 원 단위).
REALERT_MIN_DROP_RATIO = 0.01
REALERT_MIN_DROP_WON = 3000

# 가족 답장(family_reply)
CONSENT_VALID_DAYS = 30  # 동의 · 조건부 동의에 기한이 없을 때 유효 기간
NEED_BY_MAX_DAYS = 180  # 가족이 정한 받아야 하는 날짜(need_by)는 오늘 뒤 이 날 수 안
PRICE_PROTECTION_DAYS = 7  # 구매 뒤 이 기간 안에 더 싼 값이 오면 한 줄 알림(가격 보호 · 차액 확인)
REMINDER_WINDOW_HOURS = 24  # 예약 시각(tick)에 세일 · 쿠폰 마감이 이 시간 안이면 「마감 임박 · 미결제」 리마인더
EVIDENCE_STALE_DAYS = 7  # 카드 근거 수치의 관찰이 이보다 오래되면 「오래됨」 표시

# 사용자 문구 선호(remember_style)
STYLE_NOTE_MAX_CHARS = 60  # 한 줄 요약 최대 글자 수
STYLE_MAX_NOTES = 3  # 상태에 남기는 최근 선호 수

CLOCK_NOTE = "이벤트 시각(at)은 재생용 합성 시계입니다. 실행 시각(run_at)과 다릅니다."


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


def gate_mode() -> str:
    """normal: 정상 관문. off: 관문 우회(결함본 시험). block_all: 전부 막음(과잉 차단 결함본 시험).

    시험 전용이라 명령줄 옵션은 없고 환경 변수 PTA_GATE_MODE 로만 바꾼다.
    """
    mode = os.environ.get("PTA_GATE_MODE", "normal")
    if mode not in GATE_MODES:
        raise ValueError(f"관문 모드는 {GATE_MODES} 중 하나여야 합니다: {mode}")
    return mode


def judgment_checks() -> bool:
    """모델 판단 세 가지(후속 조건 · 값과 배송일 절충 · 이력 문장)의 코드 검증을 켤지.

    시험의 결함본 전용: PTA_JUDGMENT_CHECKS=off 이면 검증을 끈다(검증 시험이 실패해야 함).
    """
    value = os.environ.get("PTA_JUDGMENT_CHECKS", "on")
    if value not in ("on", "off"):
        raise ValueError(f"PTA_JUDGMENT_CHECKS 는 on · off 중 하나여야 합니다: {value}")
    return value == "on"


def style_memory() -> bool:
    """사용자 문구 선호 기억(remember_style 저장 · 프롬프트 주입)을 켤지.

    시험의 결함본 전용: PTA_STYLE_MEMORY=off 이면 저장하지 않는다(다음 초안 요청에 선호가 빠져야 함).
    """
    value = os.environ.get("PTA_STYLE_MEMORY", "on")
    if value not in ("on", "off"):
        raise ValueError(f"PTA_STYLE_MEMORY 는 on · off 중 하나여야 합니다: {value}")
    return value == "on"


def model_mode(cli_value: str | None = None) -> str:
    """auto: ANTHROPIC_API_KEY 가 있으면 실제 모델, 없으면 오프라인 대역 모델."""
    mode = cli_value or os.environ.get("PTA_MODEL", "auto")
    if mode == "auto":
        return "anthropic" if os.environ.get("ANTHROPIC_API_KEY") else "offline"
    if mode not in ("offline", "anthropic"):
        raise ValueError(f"모델 모드는 auto · offline · anthropic 중 하나여야 합니다: {mode}")
    return mode
