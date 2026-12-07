"""모델 판단 세 가지의 허용 범위 검증. LLM 을 부르지 않는다.

모델이 맡는 판단(2단계):
  1. 가족 거절 사유 문장 해석 → 후속 조건 제안(propose_followup)
  2. 상한 이하 후보 중 값과 도착일 절충 → 판매처 선택과 tradeoff_note
  3. 지난 알림 · 거절 이력 → 카드의 history_note

모델이 낸 값은 여기서 범위 · 형식 · 숫자 출처를 확인하고, 어긋나면 도구가 거부한다.
숫자(결제 예상가 · 상한)와 알릴지 말지는 여전히 코드(world.py · gate.py)가 정한다.
"""

from __future__ import annotations

import math
import re
from datetime import date, datetime
from itertools import combinations
from typing import Any

from .config import FOLLOWUP_MAX_DAYS, FOLLOWUP_MIN_DAYS, NOTE_MAX_CHARS, RETARGET_FLOOR_RATIO
from .world import fmt_time, parse_date, won

# 후속 조건 범주: 이름 → 사람이 읽는 이름
FOLLOWUP_CATEGORIES = {
    "budget": "예산 초과",
    "not_needed": "지금은 필요 없음",
    "wait_until": "시점 대기",
    "deadline": "받는 날짜 조건",
    "other": "기타",
}

# ---- 문장 안 금액 · 날짜 ----
_MAN = re.compile(r"(\d+(?:\.\d+)?)\s*만(?:\s*(\d+)\s*천)?(?:\s*원)?")
_WON = re.compile(r"(\d{1,3}(?:,\d{3})+|\d+)\s*원")


def parse_won_amounts(text: str | None) -> list[int]:
    """문장 안의 금액을 원 단위 정수로 뽑는다: 「410,000원」 「410000원」 「41만 원」 「41만」 「4만 3천원」."""
    text = text or ""
    out, spans = [], []
    for m in _MAN.finditer(text):
        value = float(m.group(1)) * 10000 + (int(m.group(2)) * 1000 if m.group(2) else 0)
        out.append(int(round(value)))
        spans.append(m.span())
    for m in _WON.finditer(text):
        if any(a <= m.start() < b for a, b in spans):
            continue
        out.append(int(m.group(1).replace(",", "")))
    return out


def date_forms(iso: str) -> list[str]:
    """같은 날짜를 문장에 적는 흔한 꼴: 2026-12-12 · 12월 12일 · 12월12일 · 12/12 · 12-12 · 12.12."""
    d = date.fromisoformat(iso)
    return [iso, f"{d.month}월 {d.day}일", f"{d.month}월{d.day}일", f"{d.month}/{d.day}",
            f"{d.month:02d}-{d.day:02d}", f"{d.month}.{d.day}"]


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


# ---- 1. 후속 조건(propose_followup) ----
def parse_until(value: Any) -> date:
    """억제 종료일. YYYY-MM-DD(권장) 또는 YYYY-MM-DDTHH:MM(날짜만 씀)."""
    if isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2})?", value):
        value = value[:10]
    return parse_date(value)


def followup_problems(args: dict, *, today: date, rejected_price: int, low_90d: int | None,
                      checks: bool = True) -> tuple[list[str], date | None]:
    """후속 조건 제안을 검증한다. (문제 목록, 억제 종료일)."""
    problems: list[str] = []
    try:
        until = parse_until(args.get("suppress_until"))
    except ValueError as e:
        return [f"suppress_until — {e}"], None
    if not checks:  # 결함본 시험 전용: 범위 · 범주 · 가격 검증을 끈다
        return [], until
    if args.get("reason_category") not in FOLLOWUP_CATEGORIES:
        problems.append(f"reason_category 는 {', '.join(FOLLOWUP_CATEGORIES)} 중 하나여야 합니다"
                        f"(받은 값 {args.get('reason_category')!r}).")
    days = (until - today).days
    if not FOLLOWUP_MIN_DAYS <= days <= FOLLOWUP_MAX_DAYS:
        problems.append(f"suppress_until 은 오늘({today}) 뒤 {FOLLOWUP_MIN_DAYS}~{FOLLOWUP_MAX_DAYS}일 안이어야 합니다"
                        f"(받은 값 {until}, {days}일).")
    target = args.get("retarget_price")
    if target is not None:
        floor = math.ceil(low_90d * RETARGET_FLOOR_RATIO) if low_90d else 1
        if not isinstance(target, int) or isinstance(target, bool) or target <= 0:
            problems.append(f"retarget_price 는 0보다 큰 정수(원)여야 합니다(받은 값 {target!r}).")
        elif target >= rejected_price:
            problems.append(f"retarget_price 는 거절된 결제 예상가 {won(rejected_price)}보다 낮아야 합니다"
                            f"(받은 값 {won(target)}).")
        elif target < floor:
            problems.append(f"retarget_price 는 90일 판매가 최저 {won(low_90d)}의 "
                            f"{int(RETARGET_FLOOR_RATIO * 100)}%({won(floor)}) 이상이어야 합니다(받은 값 {won(target)}).")
    note = args.get("note")
    if not isinstance(note, str) or not note.strip():
        problems.append("note 에 사유 문장을 어떻게 읽었는지 한 문장으로 적어야 합니다.")
    elif len(note) > NOTE_MAX_CHARS:
        problems.append(f"note 는 {NOTE_MAX_CHARS}자 이하여야 합니다.")
    return problems, until


def followup_policy(args: dict, until: date, reason: str, rejected_price: int, now: datetime) -> dict:
    """검증을 통과한 제안을 관문이 읽는 억제 정책으로 바꾼다(rejection_policy 와 같은 모양).

    억제는 suppress_until 날짜 0시 전까지다(그날부터 다시 알릴 수 있음)."""
    category = args.get("reason_category")
    until_dt = datetime.combine(until, datetime.min.time())
    # 값 부담(budget) 사유인데 모델이 제안가를 비우면, 값이 내려와도 억제가 끝날 때까지 다시 알리지 못한다.
    # 그때는 규칙(classify_rejection)과 같은 기본 제안가(거절가의 95%, 1만 원 단위 내림)를 코드가 채운다.
    target = args.get("retarget_price")
    filled = False
    if category == "budget" and target is None:
        target = (int(rejected_price * 0.95) // 10000) * 10000 or None
        filled = target is not None
    return {
        "reason": reason,
        "category": category,
        "category_label": FOLLOWUP_CATEGORIES.get(category, str(category)),
        "at": fmt_time(now),
        "until": fmt_time(until_dt),
        "suppress_days": (until - now.date()).days,
        "rejected_price": rejected_price,
        "suggested_target": target,
        "source": "model",
        "note": args.get("note"),
        "target_filled_by_code": filled,
    }


# ---- 2 · 3. 카드의 tradeoff_note · history_note ----
def card_judgment_problems(card: dict, *, options: list[dict], cap: int | None, need_by: str | None,
                           has_history: bool, allowed: set[int]) -> list[str]:
    """값과 배송일 절충 · 이력 문장 검증. 판매처 · 숫자 · 결정 검증(tools.py)에 더해 붙는다."""
    problems: list[str] = []
    chosen = next((o for o in options if o["seller"] == card["seller"]), None)
    tradeoff = (card.get("tradeoff_note") or "").strip()
    history = (card.get("history_note") or "").strip()
    within = [o for o in options if cap is None or o["final_price"] <= cap]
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
    for field, text in (("tradeoff_note", tradeoff), ("history_note", history)):
        if len(text) > NOTE_MAX_CHARS:
            problems.append(f"{field} 는 {NOTE_MAX_CHARS}자 이하여야 합니다.")
        problems += amount_problems(field, text, allowed)
    return problems


def history_exists(state: dict, item_id: str) -> bool:
    return bool(state["alerts"].get(item_id) or state["rejections"].get(item_id))


def card_reference_amounts(stats: dict, options: list[dict], cap: int | None, state: dict, item_id: str) -> set[int]:
    prev = state["alerts"].get(item_id) or {}
    rej = state["rejections"].get(item_id) or {}
    values = [cap, stats.get("target_price"), stats.get("budget_max"), stats.get("usual_price_90d"),
              stats.get("usual_card_price_90d"), stats.get("all_time_low"), stats.get("low_90d"),
              stats.get("reference_price"),
              prev.get("final_price"), prev.get("best"), prev.get("pref_final"),
              rej.get("rejected_price"), rej.get("suggested_target")]
    values += [p["price"] for p in stats.get("current_prices", {}).values()]
    for o in options:
        values += [o["final_price"], o["list_price"]]
        values += [s.get("discount") for s in o.get("steps", [])]
    return reference_amounts(values, [rej.get("reason")])

