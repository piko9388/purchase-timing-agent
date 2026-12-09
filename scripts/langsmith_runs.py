"""실제 모델 실행을 LangSmith 추적 하나로 묶고, 검사를 통과한 추적만 공개 링크로 연다.

    # 1) 실행: 시나리오(또는 붙여 넣은 문구 ingest)마다 LangSmith 최상위 추적 하나. 실행 기록 · outbox 를 --out 에 남긴다.
    uv run python scripts/langsmith_runs.py run --out runs/2026-12-09-sonnet-5-5 \
        --scenario 01_action --scenario 14_user_cancels \
        --ingest "GANA몰 앱 전용 쿠폰 도착! 태블릿X 15,000원 할인 쿠폰, 12.14 마감@2026-12-08T09:00"
    # 2) 공개: 추적 안의 모든 실행(입력 · 출력 · 메타데이터)에서 비밀값 · 이메일 · 개인 경로를 찾고, 0건일 때만 share_run.
    uv run python scripts/langsmith_runs.py share --out runs/2026-12-09-sonnet-5-5

API 키(ANTHROPIC_API_KEY)와 LANGSMITH_API_KEY · LANGSMITH_TRACING=true 가 필요하다. 키 값은 출력하지 않는다.
실행 결과는 <out>/<이름>/trace.jsonl · outbox/ 와 <out>/langsmith_runs.json(추적 id), 공개 결과는 <out>/langsmith_links.md.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from purchase_agent import config  # noqa: E402

PROJECT = "purchase-timing-agent"
PUBLIC_API = "https://api.smith.langchain.com/api/v1/public/{token}/run"


def _mask_tracebacks() -> None:
    """승인 대기(GraphInterrupt)는 추적에 「오류」로 남고, 그 호출 경로에 홈 경로가 들어간다.
    올리기 전에 홈 경로를 ~ 로 바꾼다. 공개 전 검사(scan_trace)는 그대로 둔다."""
    from langchain_core.tracers.core import _TracerCore

    home = str(Path.home())
    orig = _TracerCore._get_stacktrace

    def masked(error: BaseException) -> str:
        return orig(error).replace(home, "~")

    _TracerCore._get_stacktrace = staticmethod(masked)


def _tracing_on() -> bool:
    config.load_dotenv()
    os.environ.setdefault("LANGSMITH_PROJECT", PROJECT)
    return config.configure_langsmith()


def _settle(job_out: Path, dest: Path) -> None:
    """replay 출력(<tmp>/trace/<run>.jsonl · outbox/<run>/)을 runs 폴더 모양(<이름>/trace.jsonl · outbox/)으로 옮긴다."""
    dest.mkdir(parents=True, exist_ok=True)
    traces = sorted((job_out / "trace").glob("*.jsonl"))
    assert len(traces) == 1, f"실행 기록이 {len(traces)}개: {job_out}"
    shutil.copy(traces[0], dest / "trace.jsonl")
    boxes = [p for p in (job_out / "outbox").glob("*") if p.is_dir()] if (job_out / "outbox").exists() else []
    if boxes:
        shutil.copytree(boxes[0], dest / "outbox", dirs_exist_ok=True)


def cmd_run(args) -> int:
    tracing = _tracing_on()
    if tracing:
        _mask_tracebacks()
    if not tracing and not args.allow_no_langsmith:
        print("LangSmith 가 꺼져 있습니다(LANGSMITH_API_KEY · LANGSMITH_TRACING=true 필요). "
              "추적 없이 돌리려면 --allow-no-langsmith", file=sys.stderr)
        return 2
    from langchain_core.tracers.langchain import wait_for_all_tracers
    from langsmith import trace, tracing_context

    from purchase_agent.ingest import ingest
    from purchase_agent.runner import replay
    from purchase_agent.world import load_events

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    index_path = out / "langsmith_runs.json"
    index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.is_file() else {"runs": []}
    jobs = [("scenario", s) for s in args.scenario] + [("ingest", s) for s in args.ingest]
    for kind, spec in jobs:
        tmp = Path(tempfile.mkdtemp(prefix="ls-run-"))
        if kind == "scenario":
            scenario = ROOT / "examples" / spec
            name = spec
            inputs = {"scenario": spec, "model": config.MODEL_NAME, "events": load_events(scenario)}
        else:
            text, _, at = spec.rpartition("@")
            name = f"ingest_{at.replace(':', '').replace('-', '')}"
            inputs = {"pasted_text": text, "at": at, "model": config.MODEL_NAME}
        t0 = time.time()
        with tracing_context(enabled=tracing), trace(name=f"purchase-agent {name}", run_type="chain",
                                                     inputs=inputs, project_name=PROJECT) as rt:
            if kind == "scenario":
                res = replay(scenario, tmp, model_mode=args.model, log=lambda s: None)
            else:
                res = ingest(ROOT / "examples" / "_ingest", text, at=at, model_mode=args.model, out=tmp,
                             log=lambda s: None)
            recs = res.get("records") or []
            rt.end(outputs={"final_actions": [r["final_action"] for r in recs],
                            "outcomes": [r.get("outcome") for r in recs]})
            run_id = str(rt.id) if tracing else None
        _settle(tmp, out / name)
        shutil.rmtree(tmp, ignore_errors=True)
        index["runs"] = [r for r in index["runs"] if r["name"] != name] + [{
            "name": name, "kind": kind, "run_id": run_id, "project": PROJECT if tracing else None,
            "run_at": datetime.now().isoformat(timespec="seconds"), "seconds": round(time.time() - t0, 1),
            "final_actions": [r["final_action"] for r in recs]}]
        index_path.write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{name}: {' · '.join(r['final_action'] for r in recs)} ({round(time.time() - t0)}s)", flush=True)
    wait_for_all_tracers()
    return 0


# ---- 공개 전 검사 ----
def _personal_patterns() -> list[tuple[str, re.Pattern]]:
    home = Path.home()
    pats = [("홈 경로", re.compile(re.escape(str(home)))), ("사용자 이름", re.compile(re.escape(home.name), re.I)),
            ("macOS 사용자 경로", re.compile("/" + "Users" + r"/[^/\s\"']+")), ("임시 폴더 경로", re.compile(r"/private/(?:tmp|var)/"))]
    for key in ("ANTHROPIC_API_KEY", "LANGSMITH_API_KEY"):
        v = os.environ.get(key)
        if v and len(v) >= 12:
            pats.append((f"{key} 값", re.compile(re.escape(v))))
    return pats


def scan_trace(client, run_id: str) -> tuple[int, list[str]]:
    """추적 안의 모든 실행을 JSON 으로 풀어 비밀값 · 이메일 · 개인 경로를 찾는다. (본 실행 수, 걸린 것)."""
    from check_submission import scan_text  # 저장소 검사기와 같은 비밀값 · 이메일 규칙

    runs = list(client.list_runs(trace_id=run_id, project_name=PROJECT))
    pats = _personal_patterns()
    hits = []
    for r in runs:
        blob = json.dumps({"name": r.name, "inputs": r.inputs, "outputs": r.outputs, "extra": r.extra,
                           "serialized": getattr(r, "serialized", None), "error": r.error, "tags": r.tags},
                          ensure_ascii=False, default=str)
        hits += [f"{r.name}: {h}" for h in scan_text(blob)]
        hits += [f"{r.name}: {label}" for label, p in pats if p.search(blob)]
    return len(runs), hits


def _public_status(url: str) -> int:
    token = url.rstrip("/").split("/public/")[1].split("/")[0]
    req = urllib.request.Request(PUBLIC_API.format(token=token), headers={"User-Agent": "trace-check"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:  # 인증 머리 없이
            return resp.status
    except urllib.error.HTTPError as e:
        return e.code


def cmd_share(args) -> int:
    if not _tracing_on():
        print("LangSmith 가 꺼져 있습니다", file=sys.stderr)
        return 2
    sys.path.insert(0, str(ROOT / "scripts"))
    from langsmith import Client

    out = args.out.resolve()
    index = json.loads((out / "langsmith_runs.json").read_text(encoding="utf-8"))
    index["runs"] = [r for r in index["runs"] if r.get("run_id")]
    if not index["runs"]:
        print("공개할 추적이 0개입니다", file=sys.stderr)
        return 2
    client = Client()
    rows, ok = [], True
    for r in index["runs"]:
        n, hits = scan_trace(client, r["run_id"])
        if n == 0:
            rows.append((r, None, "측정 불가: 추적 안 실행 0개(아직 올라가지 않음?)", None))
            ok = False
            continue
        if hits:
            rows.append((r, None, f"공개 안 함: {len(hits)}건 — " + "; ".join(sorted(set(hits))[:5]), n))
            ok = False
            continue
        url = client.share_run(r["run_id"])
        rows.append((r, url, f"공개 API 무인증 HTTP {_public_status(url)}", n))
    lines = ["# LangSmith 공개 추적 링크", "",
             f"- 프로젝트: `{PROJECT}` · 모델: `{config.MODEL_NAME}` · 만든 날: {datetime.now():%Y-%m-%d}",
             "- 시나리오(또는 붙여 넣은 문구) 하나가 최상위 추적 하나입니다. 그 아래에 이벤트마다 Deep Agents 호출 · 도구 호출 · "
             "승인 재개가 이어집니다. 관문에서 끝난 이벤트(침묵 · 보류 · 기록)는 모델을 부르지 않아 추적에 모델 호출이 없습니다.",
             "- 공개 전에 추적 안 모든 실행의 입력 · 출력 · 메타데이터에서 비밀값 · 이메일 · 홈 경로 · 사용자 이름을 찾아 "
             "0건인 것만 공개했습니다(`scripts/langsmith_runs.py share`). 자료는 모두 합성입니다.",
             "- 「무인증 HTTP」는 로그인 없이 공개 API(`/api/v1/public/<token>/run`)를 부른 응답 코드입니다.", "",
             "| 이름 | 최종 행동 | 공개 링크 | 검사한 실행 수 | 확인 |", "|---|---|---|---|---|"]
    for r, url, note, n in rows:
        lines.append(f"| `{r['name']}` | {' · '.join(r['final_actions'])} | {url or '-'} | {n if n is not None else '-'} "
                     f"| {note} |")
    (out / "langsmith_links.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for r, url, note, n in rows:
        print(f"{r['name']}: {url or '-'} · {note}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--scenario", action="append", default=[], help="examples/ 아래 시나리오 이름")
    run.add_argument("--ingest", action="append", default=[], help="붙여 넣은 문구@YYYY-MM-DDTHH:MM")
    run.add_argument("--model", choices=("anthropic", "offline"), default="anthropic", help="offline 은 점검용")
    run.add_argument("--allow-no-langsmith", action="store_true", help="LangSmith 키가 없어도 실행(추적 id 없음)")
    share = sub.add_parser("share")
    share.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    return cmd_run(args) if args.cmd == "run" else cmd_share(args)


if __name__ == "__main__":
    raise SystemExit(main())
