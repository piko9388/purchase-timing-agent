"""제출 규격 검사기. 못 잰 항목은 「측정 불가」로 FAIL 이다(못 쟀다를 문제없다로 접지 않는다).

검사 항목
 ① 영상 길이 ≤ 180초: ffprobe → MP4 mvhd 상자 직접 읽기 → mdls 순서로 잰다. 못 재면 FAIL.
 ② 실행 기록(runs 폴더의 *.jsonl)에 최종 행동 「행동」 · 「침묵」 · 「보류」 · 「승인 거절」이 각각 1줄 이상.
 ③ README 에 실행 방법(「설치와 실행」 절 또는 `python -m purchase_agent run`)과 `--model offline`.
 ④ 저장소 추적 파일(추적 예정인 새 파일 포함, .gitignore 제외)에 비밀값 · 개인 경로 패턴 0건:
    Anthropic 키 접두어, 이메일(예약 도메인 .example · .local · .test · .invalid · example.com 제외), 맥 홈 · 임시 경로.
 ⑤ 설명서(md 또는 pdf)에 자리표시자 `{{` 와 「[사용자 결정]」 0건. pdf 글자는 pdftotext → macOS PDFKit 순서로 읽는다.

    uv run python scripts/check_submission.py --doc 설명서.md --video 데모.mp4 --runs runs
    uv run python scripts/check_submission.py --doc 설명서.md --skip-video --runs runs   # 영상은 검사 안 함(SKIP 으로 표시)
    uv run python scripts/check_submission.py --selftest                                # 결함본 · 정상본 짝 자가 시험
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_VIDEO_SECONDS = 180
REQUIRED_ACTIONS = ("행동", "침묵", "보류", "승인 거절")
# 이 파일 자신이 걸리지 않게 패턴은 조각으로 이어 붙인다.
SECRET_PATTERNS = [
    ("Anthropic 키", re.compile("sk" + "-ant" + r"-[A-Za-z0-9_\-]{6,}")),
    ("맥 홈 경로", re.compile("/" + "Users" + r"/[^/\s\"']+")),
    ("임시 경로", re.compile("/" + "private" + r"/(?:tmp|var)/")),
]
EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@([A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)+)")
RESERVED_MAIL_DOMAINS = (".example", ".local", ".test", ".invalid", ".localhost")
RESERVED_MAIL_EXACT = ("example.com", "example.org", "example.net")
PLACEHOLDERS = ("{{", "[사용자 결정]")


class Unmeasurable(Exception):
    """잴 수 없음(→ FAIL)."""


# ---- ① 영상 ----
def _ffprobe(path: Path) -> float | None:
    exe = shutil.which("ffprobe")
    if not exe:
        return None
    out = subprocess.run([exe, "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
                         capture_output=True, text=True)
    try:
        return float(json.loads(out.stdout)["format"]["duration"])
    except (ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None


def _mvhd(path: Path) -> float | None:
    """MP4/MOV 의 moov/mvhd 상자에서 길이(초)를 읽는다."""
    try:
        data = path.read_bytes()
    except OSError:
        return None

    def boxes(buf: bytes, start: int, end: int):
        i = start
        while i + 8 <= end:
            size, kind = struct.unpack(">I4s", buf[i:i + 8])
            header = 8
            if size == 1:
                if i + 16 > end:
                    return
                size = struct.unpack(">Q", buf[i + 8:i + 16])[0]
                header = 16
            elif size == 0:
                size = end - i
            if size < header or i + size > end:
                return
            yield kind, i + header, i + size
            i += size

    for kind, s, e in boxes(data, 0, len(data)):
        if kind != b"moov":
            continue
        for k2, s2, e2 in boxes(data, s, e):
            if k2 != b"mvhd" or e2 - s2 < 20:
                continue
            version = data[s2]
            if version == 1:
                timescale, duration = struct.unpack(">IQ", data[s2 + 20:s2 + 32])
            else:
                timescale, duration = struct.unpack(">II", data[s2 + 12:s2 + 20])
            return duration / timescale if timescale else None
    return None


def _mdls(path: Path) -> float | None:
    exe = shutil.which("mdls")
    if not exe:
        return None
    out = subprocess.run([exe, "-raw", "-name", "kMDItemDurationSeconds", str(path)], capture_output=True, text=True)
    try:
        return float(out.stdout.strip())
    except ValueError:
        return None


def video_seconds(path: Path) -> tuple[float, str]:
    if not path.is_file():
        raise Unmeasurable(f"영상 파일이 없음: {path.name}")
    for name, fn in (("ffprobe", _ffprobe), ("mvhd", _mvhd), ("mdls", _mdls)):
        value = fn(path)
        if value is not None and value > 0:
            return value, name
    raise Unmeasurable(f"영상 길이를 잴 수 없음(ffprobe · mvhd · mdls 모두 실패): {path.name}")


def check_video(path: Path | None, skip: bool) -> tuple[str, str]:
    if path is None:
        if skip:
            return "SKIP", "영상 검사를 하지 않음(--skip-video). 제출 전 영상으로 다시 돌려야 함"
        return "FAIL", "측정 불가: 영상 경로가 없음(--video 또는 --skip-video)"
    try:
        sec, how = video_seconds(path)
    except Unmeasurable as e:
        return "FAIL", f"측정 불가: {e}"
    ok = sec <= MAX_VIDEO_SECONDS
    return ("PASS" if ok else "FAIL"), f"영상 {sec:.1f}초({how}) — 기준 {MAX_VIDEO_SECONDS}초 이하"


# ---- ② 실행 기록 ----
def check_runs(runs: Path) -> tuple[str, str]:
    files = sorted(runs.rglob("*.jsonl")) if runs.is_dir() else []
    if not files:
        return "FAIL", f"측정 불가: 실행 기록(*.jsonl)이 0개({runs.name})"
    counts = {a: 0 for a in REQUIRED_ACTIONS}
    lines = 0
    for f in files:
        for raw in f.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            try:
                action = json.loads(raw).get("final_action")
            except json.JSONDecodeError:
                continue
            lines += 1
            if action in counts:
                counts[action] += 1
    if lines == 0:
        return "FAIL", "측정 불가: 읽은 실행 기록 줄이 0개"
    missing = [a for a, n in counts.items() if n == 0]
    detail = f"기록 {len(files)}개 파일 · {lines}줄 · " + " · ".join(f"{a} {n}" for a, n in counts.items())
    return ("FAIL", detail + f" — 없음: {', '.join(missing)}") if missing else ("PASS", detail)


# ---- ③ README ----
def check_readme(readme: Path) -> tuple[str, str]:
    if not readme.is_file():
        return "FAIL", "측정 불가: README.md 가 없음"
    text = readme.read_text(encoding="utf-8")
    how = "## 설치와 실행" in text or "python -m purchase_agent run" in text
    offline = "--model offline" in text
    problems = ([] if how else ["실행 방법 없음"]) + ([] if offline else ["--model offline 없음"])
    return ("FAIL", "; ".join(problems)) if problems else ("PASS", "실행 방법 · --model offline 있음")


# ---- ④ 비밀값 · 개인 경로 ----
def repo_files(repo: Path) -> list[Path]:
    out = subprocess.run(["git", "-C", str(repo), "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                         capture_output=True)
    if out.returncode != 0:
        raise Unmeasurable("git ls-files 실패(저장소가 아님?)")
    return [repo / p for p in out.stdout.decode("utf-8").split("\0") if p and (repo / p).is_file()]


def _mail_ok(domain: str) -> bool:
    d = domain.lower().rstrip(".")
    return d in RESERVED_MAIL_EXACT or d.endswith(RESERVED_MAIL_DOMAINS)


def scan_text(text: str) -> list[str]:
    hits = [label for label, pat in SECRET_PATTERNS if pat.search(text)]
    hits += [f"이메일({m.group(0)[:3]}…@{m.group(1)})" for m in EMAIL.finditer(text) if not _mail_ok(m.group(1))]
    return hits


def check_secrets(repo: Path) -> tuple[str, str]:
    try:
        files = repo_files(repo)
    except Unmeasurable as e:
        return "FAIL", f"측정 불가: {e}"
    if not files:
        return "FAIL", "측정 불가: 추적 파일이 0개"
    found, scanned = [], 0
    for f in files:
        try:
            text = f.read_bytes().decode("utf-8")
        except UnicodeDecodeError:
            continue  # 이진 파일
        scanned += 1
        for hit in scan_text(text):
            found.append(f"{f.relative_to(repo)}: {hit}")
    if scanned == 0:
        return "FAIL", "측정 불가: 읽은 글자 파일이 0개"
    if found:
        return "FAIL", f"{len(found)}건 — " + "; ".join(found[:10])
    return "PASS", f"글자 파일 {scanned}개에서 0건"


# ---- ⑤ 설명서 ----
def _pdf_text(path: Path) -> str:
    exe = shutil.which("pdftotext")
    if exe:
        out = subprocess.run([exe, "-layout", str(path), "-"], capture_output=True, text=True)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout
    if shutil.which("osascript"):
        js = ("ObjC.import('PDFKit'); function run(argv) { var d = $.PDFDocument.alloc.initWithURL("
              "$.NSURL.fileURLWithPath(argv[0])); return d.isNil() ? '' : ObjC.unwrap(d.string); }")
        out = subprocess.run(["osascript", "-l", "JavaScript", "-e", js, str(path)], capture_output=True, text=True)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout
    raise Unmeasurable(f"pdf 글자를 읽을 수 없음(pdftotext · PDFKit 실패): {path.name}")


def doc_text(path: Path) -> str:
    if not path.is_file():
        raise Unmeasurable(f"설명서가 없음: {path.name}")
    if path.suffix.lower() == ".pdf":
        return _pdf_text(path)
    return path.read_text(encoding="utf-8")


def check_doc(paths: list[Path]) -> tuple[str, str]:
    if not paths:
        return "FAIL", "측정 불가: 설명서 경로가 없음(--doc)"
    found, details = [], []
    for p in paths:
        try:
            text = doc_text(p)
        except Unmeasurable as e:
            return "FAIL", f"측정 불가: {e}"
        if not text.strip():
            return "FAIL", f"측정 불가: {p.name} 글자가 0자"
        for ph in PLACEHOLDERS:
            n = text.count(ph)
            if n:
                found.append(f"{p.name}: 「{ph}」 {n}건")
        details.append(f"{p.name} {len(text)}자")
    if found:
        return "FAIL", "; ".join(found)
    return "PASS", " · ".join(details) + " — 자리표시자 0건"


def run_checks(doc: list[Path], video: Path | None, runs: Path, repo: Path, skip_video: bool = False) -> list[tuple]:
    return [("① 영상 길이", *check_video(video, skip_video)),
            ("② 실행 기록 4종", *check_runs(runs)),
            ("③ README 실행 방법", *check_readme(repo / "README.md")),
            ("④ 비밀값 · 개인 경로", *check_secrets(repo)),
            ("⑤ 설명서 자리표시자", *check_doc(doc))]


def report(rows: list[tuple]) -> bool:
    for name, status, detail in rows:
        print(f"{status:4} {name}: {detail}")
    ok = all(status in ("PASS", "SKIP") for _n, status, _d in rows)
    skipped = [n for n, s, _d in rows if s == "SKIP"]
    print("\n결과: " + ("PASS" if ok else "FAIL") + (f"(검사 안 함: {', '.join(skipped)})" if skipped else ""))
    return ok


# ---- 자가 시험: 결함본 · 정상본 짝 ----
def _mp4(seconds: int) -> bytes:
    """mvhd 만 든 최소 MP4(길이 측정 시험용)."""
    mvhd_body = bytes(4) + struct.pack(">IIII", 0, 0, 1000, seconds * 1000) + bytes(80)
    mvhd = struct.pack(">I4s", 8 + len(mvhd_body), b"mvhd") + mvhd_body
    moov = struct.pack(">I4s", 8 + len(mvhd), b"moov") + mvhd
    ftyp = struct.pack(">I4s", 16, b"ftyp") + b"isom" + bytes(4)
    return ftyp + moov


def _pdf(text: str) -> bytes:
    """ASCII 글자 한 줄이 든 최소 PDF(글자 추출 시험용)."""
    stream = f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET".encode("latin-1")
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R "
            b"/Resources << /Font << /F1 5 0 R >> >> >>",
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offsets = b"%PDF-1.4\n", []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return out


def selftest() -> bool:
    """각 검사에 결함본(FAIL 이어야 함)과 정상본(PASS 이어야 함)을 넣어 본다. 과잉 차단도 함께 본다."""
    results = []

    def expect(name: str, got: tuple[str, str], want: str):
        ok = got[0] == want
        results.append(ok)
        print(f"{'ok ' if ok else 'BAD'} {name}: 기대 {want} · 결과 {got[0]} — {got[1]}")

    with tempfile.TemporaryDirectory(prefix="check-submission-") as tmp:
        t = Path(tmp)
        (t / "short.mp4").write_bytes(_mp4(120))
        (t / "long.mp4").write_bytes(_mp4(181))
        (t / "edge.mp4").write_bytes(_mp4(180))
        (t / "broken.mp4").write_bytes(b"not a video")
        expect("영상 120초(정상)", check_video(t / "short.mp4", False), "PASS")
        expect("영상 180초(경계, 정상)", check_video(t / "edge.mp4", False), "PASS")
        expect("영상 181초(결함)", check_video(t / "long.mp4", False), "FAIL")
        expect("영상 깨짐(측정 불가)", check_video(t / "broken.mp4", False), "FAIL")
        expect("영상 없음(측정 불가)", check_video(t / "none.mp4", False), "FAIL")
        expect("영상 경로 미지정(측정 불가)", check_video(None, False), "FAIL")

        good_runs, bad_runs, empty_runs = t / "runs_ok", t / "runs_bad", t / "runs_empty"
        for d in (good_runs, bad_runs, empty_runs):
            d.mkdir()
        rows = [{"final_action": a} for a in REQUIRED_ACTIONS]
        (good_runs / "a.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
        (bad_runs / "a.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows[:3]),
                                          encoding="utf-8")
        expect("실행 기록 4종(정상)", check_runs(good_runs), "PASS")
        expect("실행 기록 승인 거절 없음(결함)", check_runs(bad_runs), "FAIL")
        expect("실행 기록 0개(측정 불가)", check_runs(empty_runs), "FAIL")

        (t / "README_ok.md").write_text("## 설치와 실행\nuv run python -m purchase_agent run x --model offline\n",
                                        encoding="utf-8")
        (t / "README_bad.md").write_text("## 설치와 실행\nuv run python -m purchase_agent run x\n", encoding="utf-8")
        expect("README(정상)", check_readme(t / "README_ok.md"), "PASS")
        expect("README --model offline 없음(결함)", check_readme(t / "README_bad.md"), "FAIL")

        repo_ok, repo_bad = t / "repo_ok", t / "repo_bad"
        key = "sk" + "-ant-" + "api03-" + "x" * 12
        home = "/" + "Users" + "/someone/project"
        at = "@"
        for repo, body in ((repo_ok, "uid: e1@purchase-agent.local\nhttps://ganamall.example/p/tab-x\n"),
                           (repo_bad, f"KEY={key}\npath {home}\nmail: someone{at}realmail.co\n")):
            repo.mkdir()
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            (repo / "a.txt").write_text(body, encoding="utf-8")
        expect("비밀값 0건(정상, 예약 도메인 허용)", check_secrets(repo_ok), "PASS")
        got = check_secrets(repo_bad)
        expect("비밀값 · 경로 · 이메일(결함)", got, "FAIL")
        results.append(all(w in got[1] for w in ("Anthropic 키", "맥 홈 경로", "이메일")))
        print(f"{'ok ' if results[-1] else 'BAD'} 비밀값 결함 세 종류를 모두 잡음 — {got[1]}")
        expect("저장소 아님(측정 불가)", check_secrets(t / "runs_ok"), "FAIL")

        (t / "doc_ok.md").write_text("# 설명서\n완성본입니다.\n", encoding="utf-8")
        (t / "doc_bad.md").write_text("# 설명서\n{{제목}}\n[사용자 결정] 남음\n", encoding="utf-8")
        expect("설명서 md(정상)", check_doc([t / "doc_ok.md"]), "PASS")
        expect("설명서 md 자리표시자(결함)", check_doc([t / "doc_bad.md"]), "FAIL")
        expect("설명서 없음(측정 불가)", check_doc([t / "none.md"]), "FAIL")
        (t / "doc_ok.pdf").write_bytes(_pdf("Submission guide final"))
        (t / "doc_bad.pdf").write_bytes(_pdf("Title {{placeholder}}"))
        expect("설명서 pdf(정상)", check_doc([t / "doc_ok.pdf"]), "PASS")
        expect("설명서 pdf 자리표시자(결함)", check_doc([t / "doc_bad.pdf"]), "FAIL")
        (t / "broken.pdf").write_bytes(b"%PDF-1.4 broken")
        expect("설명서 pdf 깨짐(측정 불가)", check_doc([t / "broken.pdf"]), "FAIL")
    ok = all(results)
    print(f"\n자가 시험: {sum(results)}/{len(results)} " + ("PASS" if ok else "FAIL"))
    return ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="제출 규격 검사기")
    ap.add_argument("--doc", type=Path, action="append", default=[], help="설명서 md 또는 pdf(여러 번 줄 수 있음)")
    ap.add_argument("--video", type=Path, help="데모 영상 mp4")
    ap.add_argument("--skip-video", action="store_true", help="영상 검사를 하지 않음(결과에 SKIP 으로 남음)")
    ap.add_argument("--runs", type=Path, default=ROOT / "runs", help="실행 기록 폴더(기본: runs)")
    ap.add_argument("--repo", type=Path, default=ROOT, help="저장소 위치(기본: 이 저장소)")
    ap.add_argument("--selftest", action="store_true", help="결함본 · 정상본 짝으로 검사기 자체를 시험")
    args = ap.parse_args(argv)
    if args.selftest:
        return 0 if selftest() else 1
    ok = report(run_checks(args.doc, args.video, args.runs, args.repo, args.skip_video))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
