"""시험 공통: 출력은 저장소 밖 임시 폴더로, 모델은 오프라인 대역, LangSmith 끔.

끝에서 저장소 안 outbox/ · trace/ · state/ 가 시험 전과 같은지 해시로 확인한다.
관문 모드는 PTA_GATE_MODE 로 바꾼다(결함본 시험: off · block_all).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
GUARDED = ("outbox", "trace", "state")


def _snapshot() -> dict[str, str]:
    out = {}
    for name in GUARDED:
        base = REPO / name
        if base.exists():
            for p in sorted(base.rglob("*")):
                if p.is_file():
                    out[str(p.relative_to(REPO))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


@pytest.fixture(scope="session", autouse=True)
def isolated_env(tmp_path_factory):
    before = _snapshot()
    saved = {k: os.environ.get(k) for k in ("PTA_OUT_DIR", "PTA_MODEL", "ANTHROPIC_API_KEY", "LANGSMITH_TRACING")}
    os.environ["PTA_OUT_DIR"] = str(tmp_path_factory.mktemp("pta_out"))
    os.environ["PTA_MODEL"] = "offline"
    os.environ.pop("ANTHROPIC_API_KEY", None)
    os.environ["LANGSMITH_TRACING"] = "false"
    yield
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    assert _snapshot() == before, "시험이 저장소 안 outbox/ · trace/ · state/ 를 바꿨습니다"
