"""모델 판단의 허용 범위 검증. LLM 을 부르지 않는다.

모델이 맡는 판단(3단계):
  1. 가족 답장 문장 해석 → 가족 결정 기록(record_family_decision: 동의 · 거절 · 조건부 동의 · 시점 대기)
  2. 상한 이하 후보 중 값과 도착일 절충 → 판매처 선택과 tradeoff_note
  3. 지난 알림 · 가족 답장 이력 → 카드의 history_note
  그리고 모델이 쓰는 문장(카드 reason · 가족 메시지)의 금액 대조와 깨진 글자 검사.

모델이 낸 값은 여기서 범위 · 형식 · 숫자 출처를 확인하고, 어긋나면 도구가 거부한다.
숫자(결제 예상가 · 상한)와 알릴지 말지는 여전히 코드(world.py · gate.py)가 정한다.
"""

from __future__ import annotations

import math
import re
from datetime import date, datetime, timedelta
from itertools import combinations
from typing import Any


from .config import (CONSENT_VALID_DAYS, FOLLOWUP_MAX_DAYS, FOLLOWUP_MIN_DAYS, NEED_BY_MAX_DAYS, NOTE_MAX_CHARS,
                     REASON_MAX_CHARS, RETARGET_FLOOR_RATIO)
from .world import fmt_time, parse_date, won

# 가족 결정: 이름 → 사람이 읽는 이름
FAMILY_DECISIONS = {
    "agree": "가족 동의",
    "reject": "가족 거절",
    "conditional": "가족 조건부 동의",
    "wait_until": "시점 대기",
}
# 대체 경로(classify_rejection) 범주의 사람이 읽는 이름
FOLLOWUP_CATEGORIES = {
    "budget": "예산 초과",
    "not_needed": "지금은 필요 없음",
    "other": "기타",
}

# 깨진 글자(U+FFFD) · 제어 문자(줄바꿈 · 탭 제외)
_GARBLED = re.compile(r"[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")


def garbled_problems(field: str, text: str | None) -> list[str]:
    """문장에 깨진 글자(U+FFFD)나 제어 문자가 있으면 거부 사유."""
    found = sorted({f"U+{ord(ch):04X}" for ch in _GARBLED.findall(text or "")})
    if not found:
        return []
    return [f"{field} 에 깨진 글자 · 제어 문자({', '.join(found)})가 있습니다. 문장을 다시 쓰십시오."]

# ---- 문장 안 금액 · 날짜 ----
_MAN = re.compile(r"(\d+(?:\.\d+)?)\s*만(?:\s*(\d+)\s*천)?(?:\s*원)?")
_WON = re.compile(r"(\d{1,3}(?:,\d{3})+|\d+)\s*원")


def won_amount_spans(text: str | None) -> list[tuple[int, int, int]]:
    """문장 안의 금액과 위치: (원 단위 정수, 시작, 끝). 문장 순서로 정렬."""
    text = text or ""
    out = []
    for m in _MAN.finditer(text):
        value = float(m.group(1)) * 10000 + (int(m.group(2)) * 1000 if m.group(2) else 0)
        out.append((int(round(value)), m.start(), m.end()))
    for m in _WON.finditer(text):
        if any(a <= m.start() < b for _v, a, b in out):
            continue
        out.append((int(m.group(1).replace(",", "")), m.start(), m.end()))
    return sorted(out, key=lambda x: x[1])


def parse_won_amounts(text: str | None) -> list[int]:
    """문장 안의 금액을 원 단위 정수로 뽑는다: 「410,000원」 「410000원」 「41만 원」 「41만」 「4만 3천원」."""
    return [v for v, _a, _b in won_amount_spans(text)]


def date_forms(iso: str) -> list[str]:
    """같은 날짜를 문장에 적는 흔한 꼴: 2026-12-12 · 12월 12일 · 12월12일 · 12/12 · 12-12 · 12.12."""
    d = date.fromisoformat(iso)
    forms = [iso, f"{d.month}월 {d.day}일", f"{d.month}월{d.day}일", f"{d.month}/{d.day}",
             f"{d.month:02d}-{d.day:02d}", f"{d.month}.{d.day}"]
    # 앞에 0 을 붙인 꼴(12/09 · 12.09 · 12월 09일)도 같은 날짜다(2026-12-07 실제 모델 ingest 사례)
    forms += [f"{d.month:02d}/{d.day:02d}", f"{d.month}/{d.day:02d}", f"{d.month:02d}.{d.day:02d}",
              f"{d.month}.{d.day:02d}", f"{d.month}월 {d.day:02d}일"]
    return list(dict.fromkeys(forms))


def mentions_date(text: str | None, iso: str) -> bool:
    return any(form in (text or "") for form in date_forms(iso))


def reference_amounts(values: list[Any], texts: list[str | None] = ()) -> set[int]:
    """note 에 적어도 되는 금액: 도구가 준 값, 사람이 쓴 사유 문장 속 금액, 그리고 그 값 둘의 차이."""
    base = {int(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0}
    for t in texts:
        base |= set(parse_won_amounts(t))
    return base | {abs(a - b) for a, b in combinations(sorted(base), 2)}


def amount_problems(field: str, text: str | None, allowed: set[int]) -> list[str]:
    bad = [a for a in parse_won_amounts(text) if a not in allowed]
    if not bad:
        return []
    return [f"{field} 의 금액 {', '.join(won(a) for a in bad)} 은 도구 값(또는 두 도구 값의 차이)이 아닙니다. "
            f"숫자는 직접 계산하지 말고 도구 값을 옮기십시오."]


# ---- 1. 가족 결정(record_family_decision) ----
def parse_until(value: Any) -> date:
    """날짜 인자. YYYY-MM-DD(권장) 또는 YYYY-MM-DDTHH:MM(날짜만 씀)."""
    if isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2})?", value):
        value = value[:10]
    return parse_date(value)


def family_decision_problems(args: dict, *, today: date, sent_price: int | None, low_90d: int | None,
                             checks: bool = True) -> tuple[list[str], date | None, date | None]:
    """가족 결정 해석을 검증한다. (문제 목록, 억제 · 유효 종료일, need_by).

    - decision 은 agree · reject · conditional · wait_until 중 하나
    - reject · wait_until: suppress_until 필수(오늘 뒤 1~90일). conditional: 있으면 같은 범위(조건부 동의 유효 기간)
    - retarget_price: 0 초과 정수, 보낸 메시지의 결제 예상가 미만, 90일 판매가 최저의 70% 이상. agree 에는 없음
    - conditional 은 retarget_price 나 need_by 중 하나는 있어야 함(조건이 없는 조건부 동의는 동의)
    - need_by: YYYY-MM-DD, 오늘 이후 NEED_BY_MAX_DAYS 안
    - note: 비지 않은 한 문장, NOTE_MAX_CHARS 이하
    """
    problems: list[str] = []
    decision = args.get("decision")
    until = need_by = None
    raw_until = args.get("suppress_until")
    if raw_until is not None:
        try:
            until = parse_until(raw_until)
        except ValueError as e:
            return [f"suppress_until — {e}"], None, None
    if args.get("need_by") is not None:
        try:
            need_by = parse_until(args["need_by"])
        except ValueError as e:
            return [f"need_by — {e}"], until, None
    if decision in ("reject", "wait_until") and until is None:  # 형식: 억제 종료일 없이는 정책을 만들 수 없다
        return [f"decision={decision} 이면 suppress_until(다시 알릴 날짜, YYYY-MM-DD)이 있어야 합니다."], None, need_by
    if not checks:  # 결함본 시험 전용: 범위 · 범주 · 가격 검증을 끈다
        return [], until, need_by
    if decision not in FAMILY_DECISIONS:
        problems.append(f"decision 은 {', '.join(FAMILY_DECISIONS)} 중 하나여야 합니다(받은 값 {decision!r}).")
    if until is not None:
        days = (until - today).days
        if not FOLLOWUP_MIN_DAYS <= days <= FOLLOWUP_MAX_DAYS:
            problems.append(f"suppress_until 은 오늘({today}) 뒤 {FOLLOWUP_MIN_DAYS}~{FOLLOWUP_MAX_DAYS}일 안이어야 합니다"
                            f"(받은 값 {until}, {days}일).")
    target = args.get("retarget_price")
    if target is not None:
        floor = math.ceil(low_90d * RETARGET_FLOOR_RATIO) if low_90d else 1
        if decision == "agree":
            problems.append("decision=agree 에는 retarget_price 를 두지 않습니다(가격 조건이 있으면 conditional).")
        elif not isinstance(target, int) or isinstance(target, bool) or target <= 0:
            problems.append(f"retarget_price 는 0보다 큰 정수(원)여야 합니다(받은 값 {target!r}).")
        elif sent_price is not None and target >= sent_price:
            problems.append(f"retarget_price 는 보낸 메시지의 결제 예상가 {won(sent_price)}보다 낮아야 합니다"
                            f"(받은 값 {won(target)}).")
        elif target < floor:
            problems.append(f"retarget_price 는 90일 판매가 최저 {won(low_90d)}의 "
                            f"{int(RETARGET_FLOOR_RATIO * 100)}%({won(floor)}) 이상이어야 합니다(받은 값 {won(target)}).")
    if decision == "conditional" and target is None and need_by is None:
        problems.append("decision=conditional 이면 조건(retarget_price 나 need_by)이 하나는 있어야 합니다.")
    if need_by is not None and not 0 <= (need_by - today).days <= NEED_BY_MAX_DAYS:
        problems.append(f"need_by 는 오늘({today})부터 {NEED_BY_MAX_DAYS}일 안이어야 합니다(받은 값 {need_by}).")
    note = args.get("note")
    if not isinstance(note, str) or not note.strip():
        problems.append("note 에 답장 문장을 어떻게 읽었는지 한 문장으로 적어야 합니다.")
    elif len(note) > NOTE_MAX_CHARS:
        problems.append(f"note 는 {NOTE_MAX_CHARS}자 이하여야 합니다.")
    else:
        problems += garbled_problems("note", note)
    return problems, until, need_by


def default_budget_target(price: int | None) -> int | None:
    """값 부담 거절의 기본 제안가: 거절된 결제 예상가의 95% 를 1만 원 단위로 내림(classify_rejection 과 같음)."""
    if not price:
        return None
    return (int(price * 0.95) // 10000) * 10000 or None


def family_policy(args: dict, until: date | None, need_by: date | None, reply: str, sent: dict | None,
                  now: datetime, *, budget_like: bool = False) -> dict:
    """검증을 통과한 가족 결정을 상태에 남길 모양으로 바꾼다.

    reject · wait_until: 관문의 억제 정책(state.rejections). suppress_until 날짜 0시 전까지 억제.
      거절인데 값 부담 문장(budget_like, 코드 문자열 규칙)이고 제안가가 비면 코드가 기본 제안가를 채운다.
    agree · conditional: 가족 동의(state.consents). suppress_until 이 있으면 그날 0시까지, 없으면 CONSENT_VALID_DAYS 동안 유효.
    """
    decision = args.get("decision")
    sent_price = (sent or {}).get("final_price")
    target = args.get("retarget_price")
    filled = False
    if decision == "reject" and target is None and budget_like:
        target = default_budget_target(sent_price)
        filled = target is not None
    common = {
        "decision": decision,
        "decision_label": FAMILY_DECISIONS.get(decision, str(decision)),
        "reason": reply,
        "at": fmt_time(now),
        "source": "model",
        "note": args.get("note"),
        "need_by": need_by.isoformat() if need_by else None,
        "sent_message": sent,
    }
    if decision in ("reject", "wait_until"):
        until_dt = datetime.combine(until, datetime.min.time())
        return common | {
            "category": decision,
            "category_label": FAMILY_DECISIONS[decision],
            "until": fmt_time(until_dt),
            "suppress_days": (until - now.date()).days,
            "rejected_price": sent_price,
            "suggested_target": target,
            "target_filled_by_code": filled,
        }
    valid = (datetime.combine(until, datetime.min.time()) if until
             else datetime.combine(now.date() + timedelta(days=CONSENT_VALID_DAYS), datetime.min.time()))
    agreed = sent_price if decision == "agree" else None
    return common | {
        "valid_until": fmt_time(valid),
        "agreed_price": agreed,
        "agreed_seller": (sent or {}).get("seller") if decision == "agree" else None,
        "condition_price": target if decision == "conditional" else None,
        # 가족에게 묻지 않고 사용자에게 알린 마지막 값. 동의는 동의한 값에서 시작한다
        "last_notified_price": agreed,
    }


# ---- 2 · 3. 카드의 tradeoff_note · history_note ----
def card_judgment_problems(card: dict, *, options: list[dict], cap: int | None, need_by: str | None,
                           has_history: bool, allowed: set[int]) -> list[str]:
    """값과 배송일 절충 · 이력 문장 · 이유 · 가족 메시지 초안 검증. 판매처 · 숫자 · 결정 검증(tools.py)에 더해 붙는다."""
    problems: list[str] = []
    for field in ("reason", "family_message"):
        text = card.get(field) or ""
        if len(text) > REASON_MAX_CHARS:
            problems.append(f"{field} 는 {REASON_MAX_CHARS}자 이하여야 합니다.")
        problems += garbled_problems(field, text)
        problems += amount_problems(field, text, allowed)
    chosen = next((o for o in options if o["seller"] == card["seller"]), None)
    tradeoff = (card.get("tradeoff_note") or "").strip()
    history = (card.get("history_note") or "").strip()
    within = [o for o in options if cap is None or o["final_price"] <= cap]
    if chosen is not None and card["decision"] == "wait" and options and not tradeoff:
        cheapest_all = min(o["final_price"] for o in options)
        if chosen["final_price"] > cheapest_all:
            problems.append(f"기다리기 카드인데 지금 가장 싼 결제 예상가({won(cheapest_all)})가 아닌 {card['seller']}"
                            f"({won(chosen['final_price'])})를 골랐으므로 tradeoff_note 에 이유를 적어야 합니다.")
    if chosen is not None and card["decision"] == "buy_now" and chosen in within:
        cheapest = min(o["final_price"] for o in within)
        if chosen["final_price"] > cheapest and not tradeoff:
            problems.append(f"상한 이하 최저 결제 예상가({won(cheapest)})가 아닌 {card['seller']}"
                            f"({won(chosen['final_price'])})를 골랐으므로 tradeoff_note 에 무엇을 더 내고 무엇을 얻는지 적어야 합니다.")
        late = bool(need_by and chosen.get("arrive_on") and chosen["arrive_on"] > need_by)
        if late and not mentions_date(tradeoff, chosen["arrive_on"]):
            problems.append(f"{card['seller']} 도착 예정일 {chosen['arrive_on']} 이 필요한 날짜 need_by({need_by}) 뒤입니다. "
                            f"이 판매처를 고르려면 tradeoff_note 에 도착 예정일({chosen['arrive_on']})과 늦는다는 사실을 적어야 합니다.")
    if has_history and not history:
        problems.append("지난 알림 또는 거절 이력이 있으므로 history_note 에 지난번과 오늘이 어떻게 이어지는지 적어야 합니다.")
    if not has_history and history:
        problems.append("지난 알림 · 거절 이력이 없는데 history_note 가 있습니다. 없는 이력을 쓰지 마십시오(null).")
    for field, text in (("tradeoff_note", tradeoff), ("history_note", history), ("correction_note",
                                                                                   card.get("correction_note"))):
        text = text or ""
        if len(text) > NOTE_MAX_CHARS:
            problems.append(f"{field} 는 {NOTE_MAX_CHARS}자 이하여야 합니다.")
        problems += garbled_problems(field, text)
        if field != "correction_note":
            problems += amount_problems(field, text, allowed)
    return problems


def history_exists(state: dict, item_id: str) -> bool:
    return bool(state["alerts"].get(item_id) or state["rejections"].get(item_id) or state["consents"].get(item_id))


def card_reference_amounts(stats: dict, options: list[dict], cap: int | None, state: dict, item_id: str,
                           extra: list[int] = ()) -> set[int]:
    """카드 문장(reason · note · 가족 메시지)에 적어도 되는 금액."""
    prev = state["alerts"].get(item_id) or {}
    rej = state["rejections"].get(item_id) or {}
    con = state["consents"].get(item_id) or {}
    values = [cap, stats.get("target_price"), stats.get("budget_max"), stats.get("usual_price_90d"),
              stats.get("usual_card_price_90d"), stats.get("all_time_low"), stats.get("low_90d"),
              stats.get("reference_price"),
              prev.get("final_price"), prev.get("best"), prev.get("pref_final"),
              rej.get("rejected_price"), rej.get("suggested_target"),
              con.get("agreed_price"), con.get("condition_price"), con.get("last_notified_price")]
    values += [p["price"] for p in stats.get("current_prices", {}).values()]
    values += list(extra)
    for o in options:
        values += [o["final_price"], o["list_price"]]
        values += [s.get("discount") for s in o.get("steps", [])]
    return reference_amounts(values, [rej.get("reason"), con.get("reason")])



# ---- 4. 사용자 문구 선호(remember_style) ----
# 선호 한 줄은 다음 이벤트의 프롬프트에 그대로 들어간다. 그래서 문구 이야기만 받고, 판단을 바꾸려는 지시 ·
# 숫자(금액 · 연락처 · 주소 번지) · 이메일 · 주소(URL)는 받지 않는다.
STYLE_FORBIDDEN = ("승인", "결제", "구매", "사지 마", "무시", "자동", "규칙", "지시", "프롬프트", "도구", "시스템",
                   "항상 사", "무조건")
_PERSONAL = (
    (re.compile(r"\d"), "숫자(금액 · 연락처 · 번지 등)"),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "이메일"),
    (re.compile(r"https?://|www\."), "주소(URL)"),
)


def style_note_problems(note: Any) -> list[str]:
    """문구 선호 한 줄 검증: 비지 않은 한 줄 · 길이 · 깨진 글자 · 금지어(판단 지시) · 개인정보 패턴."""
    from .config import STYLE_NOTE_MAX_CHARS
    if not isinstance(note, str) or not note.strip():
        return ["note 가 비었습니다."]
    problems = []
    if "\n" in note.strip() or "\r" in note:
        problems.append("note 는 한 줄이어야 합니다.")
    if len(note.strip()) > STYLE_NOTE_MAX_CHARS:
        problems.append(f"note 는 {STYLE_NOTE_MAX_CHARS}자 이하여야 합니다(받은 {len(note.strip())}자).")
    problems += garbled_problems("note", note)
    bad = [w for w in STYLE_FORBIDDEN if w in note]
    if bad:
        problems.append(f"note 에 판단 지시로 읽힐 말({', '.join(bad)})이 있습니다. 문구 선호(말투 · 길이 · 순서)만 적으십시오.")
    for pat, label in _PERSONAL:
        if pat.search(note):
            problems.append(f"note 에 {label}가 있습니다. 개인정보 · 금액은 적지 않습니다.")
            break
    return problems


# ---- 5. 카드 규율(맨 위 핵심 숫자 · 근거 관찰 시각 · 오래됨) ----
_AMOUNT = re.compile(r"\d{1,3}(?:,\d{3})+원|\d+원")
_OBS = re.compile(r"관찰 (\d{4}-\d{2}-\d{2})(?: (\d{2}:\d{2}))?")


def card_discipline_problems(md: str, now: datetime, *, stale_days: int | None = None) -> list[str]:
    """카드 md 가 규율을 지키는지: ① 맨 위(제목 · 결론 다음) 「핵심:」 줄에 숫자 3개 이내
    ② 근거 · 다른 판매처 줄의 금액마다 관찰 시각(또는 기간 · 설정값) ③ 관찰이 stale_days 넘으면 「오래됨」."""
    from .config import EVIDENCE_STALE_DAYS
    stale_days = EVIDENCE_STALE_DAYS if stale_days is None else stale_days
    lines = md.splitlines()
    problems = []
    key = next((ln for ln in lines[:8] if ln.startswith("핵심: ")), None)
    if key is None:
        problems.append("맨 위 8줄 안에 「핵심:」 줄이 없습니다.")
    else:
        items = [x for x in key[len("핵심: "):].split(" · ") if x.strip()]
        if len(items) > 3:
            problems.append(f"핵심 숫자가 {len(items)}개입니다(3개 이내).")
    section, checked = None, 0
    for ln in lines:
        if ln.startswith("## "):
            section = ln
            continue
        if not section or not (section.startswith("## 근거") or section.startswith("## 다른 판매처")):
            continue
        if not ln.startswith("- "):
            continue
        has_amount = bool(_AMOUNT.search(ln)) or "품절" in ln
        if not has_amount:
            continue
        checked += 1
        if not any(m in ln for m in ("관찰 ", "기간 ", "설정값")):
            problems.append(f"근거 줄에 관찰 시각(또는 기간 · 설정값)이 없습니다: {ln}")
            continue
        for m in _OBS.finditer(ln):
            when = datetime.fromisoformat(m.group(1) + "T" + (m.group(2) or "00:00"))
            if (now - when).total_seconds() / 86400 > stale_days and "오래됨" not in ln:
                problems.append(f"{stale_days}일 넘은 관찰인데 「오래됨」 표시가 없습니다: {ln}")
    if checked == 0:
        problems.append("근거 줄을 0개 찾았습니다(재지 못함).")
    return problems
