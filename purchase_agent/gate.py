"""① 규칙 관문. LLM 을 부르지 않고 침묵 · 보류 · 통과를 정한다.

- 보류: 입력 오류(형식 · 모르는 물건 · 이전 시각 · 중복 id), 측정 불가(읽기 실패 · 0원 이하 · 소수 가격 ·
  기준가 30% 미만 · 300% 초과 · 쿠폰 · 할인 뒤 결제 예상가 0원 이하 또는 기준가 30% 미만), 결제 후보 없음
- 침묵: 거절 사유에 따른 억제 기간 · 가격 변화 없음 · 상한(min(목표가, 예산)) 위 · 이미 알린 선호 후보 ·
  같은 결정의 알림 하루 한 번 · 오래된 쿠폰가 · 판단 값이 바뀌지 않은 프로필 변경
- 통과: 새 정보가 판단을 바꿀 수 있을 때. 지난 「지금 사기」 알림의 근거가 깨졌으면 「정정」으로 통과
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import timedelta

from .config import ALERT_TTL_DAYS, HIGH_RATIO, LOW_RATIO, STALE_DAYS
from .world import World, fmt_time, obs_key, parse_date, parse_time, won

EVENT_TYPES = ("price_recorded", "coupon_observed", "profile_changed")
# 판단에 쓰는 프로필 값. 이 밖의 값(user 등)만 바뀐 profile_changed 는 침묵한다.
DECISION_KEYS = ("preference", "budget_max", "cards", "allowed_sellers", "family_recipient", "need_by")
PREFERENCES = ("lowest_price", "fast_delivery")


@dataclass
class GateResult:
    verdict: str  # pass | silent | hold
    item_id: str | None
    reasons: list[str] = field(default_factory=list)
    mode: str = "normal"  # normal | correction
    alert_key: str | None = None
    excluded_coupons: set[str] = field(default_factory=set)  # 판단에서 뺀 쿠폰 관찰 건(obs_key)
    notes: dict = field(default_factory=dict)
    kind: str = "price"  # price | coupon | profile

    def as_dict(self, gate_mode: str) -> dict:
        return {
            "gate_mode": gate_mode,
            "verdict": self.verdict,
            "reasons": self.reasons,
            "mode": self.mode,
            "kind": self.kind,
            "alert_key": self.alert_key,
            "excluded_coupons": sorted(self.excluded_coupons),
            "notes": self.notes,
        }


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _number_problem(name: str, v) -> str | None:
    if _is_int(v):
        return None
    if isinstance(v, float):
        return f"측정 불가: 소수 {name}({v})"
    if isinstance(v, str):
        return f"입력 오류: {name}이 숫자가 아니라 문자열({v!r})"
    return f"입력 오류: {name} 형식({type(v).__name__})"


def validate_payload(event: dict, world: World) -> str | None:
    """이벤트 종류별 입력 검증. 문제가 있으면 사유, 없으면 None."""
    kind = event.get("type")
    if kind not in EVENT_TYPES:
        return f"입력 오류: 모르는 이벤트 종류 {kind!r}"
    if kind == "profile_changed":
        changes = event.get("changes")
        if not isinstance(changes, dict) or not changes:
            return "입력 오류: changes 가 비었거나 사전이 아님"
        if "preference" in changes and changes["preference"] not in PREFERENCES:
            return f"입력 오류: preference 는 {PREFERENCES} 중 하나({changes['preference']!r})"
        if "budget_max" in changes and changes["budget_max"] is not None and (
                not _is_int(changes["budget_max"]) or changes["budget_max"] <= 0):
            return f"입력 오류: budget_max 는 양의 정수 또는 null({changes['budget_max']!r})"
        if "need_by" in changes and changes["need_by"] is not None:
            try:
                parse_date(changes["need_by"])
            except ValueError as e:
                return f"입력 오류: need_by — {e}"
        for k in ("cards", "allowed_sellers"):
            if k in changes and not (isinstance(changes[k], list) and all(isinstance(x, str) for x in changes[k])):
                return f"입력 오류: {k} 는 문자열 목록"
        return None
    item_id = event.get("item_id")
    if item_id not in world.items:
        return f"입력 오류: 모르는 물건 {item_id!r}"
    if event.get("seller") not in world.sellers:
        return f"입력 오류: 모르는 판매처 {event.get('seller')!r}"
    try:
        if event.get("sale_end") is not None:
            parse_date(event["sale_end"])
    except ValueError as e:
        return f"입력 오류: sale_end — {e}"
    if kind == "price_recorded":
        if event.get("status") == "ok" and event.get("price") is not None:
            return _number_problem("가격", event["price"])
        return None
    # coupon_observed
    if not isinstance(event.get("coupon_id"), str) or not event["coupon_id"]:
        return "입력 오류: coupon_id 가 없음"
    if event.get("discount") is None:
        return "측정 불가: 쿠폰 할인액이 0 이하이거나 없음"
    if problem := _number_problem("쿠폰 할인액", event["discount"]):
        return problem
    if event["discount"] <= 0:
        return "측정 불가: 쿠폰 할인액이 0 이하이거나 없음"
    try:
        observed = parse_time(event.get("observed_at"))
    except ValueError as e:
        return f"입력 오류: observed_at — {e}"
    if observed > world.now:
        return f"입력 오류: 관찰 시각 {event['observed_at']} 이 이벤트 시각 {fmt_time(world.now)} 보다 늦음"
    return None


def _invalid_price_reason(world: World, event: dict) -> str | None:
    if event.get("status") != "ok" or event.get("price") is None:
        return f"측정 불가: 읽기 실패({event.get('error') or event.get('status')})"
    price = event["price"]
    if price <= 0:
        return "측정 불가: 0원 이하"
    ref = world.items[event["item_id"]].get("reference_price")
    if ref:
        if price < ref * LOW_RATIO:
            return f"측정 불가: {won(price)}은 기준가 {won(ref)}의 30% 미만"
        if price > ref * HIGH_RATIO:
            return f"측정 불가: {won(price)}은 기준가 {won(ref)}의 300% 초과"
    return None


def _apply(world: World, event: dict) -> None:
    """이벤트를 자료에 반영한다(보류된 값은 반영하지 않는다)."""
    kind = event["type"]
    if kind == "price_recorded" and event.get("price") is not None:
        world.prices.append({
            "at": parse_time(event["at"]), "item_id": event["item_id"], "seller": event["seller"],
            "price": event["price"], "source": event["id"], "sale_end": event.get("sale_end"),
        })
    elif kind == "coupon_observed":
        world.coupons.append({k: event[k] for k in ("coupon_id", "item_id", "seller", "discount", "observed_at")}
                             | {"label": event.get("label") or event["coupon_id"],
                                "sale_end": event.get("sale_end")})
    elif kind == "profile_changed":
        world.profile.update(event["changes"])


def _undo(world: World, event: dict) -> None:
    if event["type"] == "price_recorded":
        world.prices.pop()
    elif event["type"] == "coupon_observed":
        world.coupons.pop()


def _insane_final(world: World, item_id: str) -> str | None:
    """쿠폰 · 할인 반영 뒤 결제 예상가가 0원 이하이거나 기준가 30% 미만이면 사유."""
    ref = world.items[item_id].get("reference_price")
    for o in world.checkout_options(item_id, world.stale_obs_keys()):
        if o["final_price"] <= 0:
            return f"측정 불가: {o['seller']} 쿠폰 · 할인 뒤 결제 예상가 {won(o['final_price'])}(0원 이하)"
        if ref and o["final_price"] < ref * LOW_RATIO:
            return (f"측정 불가: {o['seller']} 쿠폰 · 할인 뒤 결제 예상가 {won(o['final_price'])}은 "
                    f"기준가 {won(ref)}의 30% 미만")
    return None


def _key(item_id: str, kind: str, day: str) -> str:
    return f"{item_id}:{kind}:{day}"


def decision_key(item_id: str, decision: str, day: str) -> str:
    """하루 한 번 열쇠. 결정 종류(buy/wait)를 넣어, 같은 날 기다리기 뒤 지금 사기는 막지 않는다."""
    return _key(item_id, "buy" if decision == "buy_now" else "wait", day)


def active_alert(world: World, item_id: str) -> dict | None:
    """만료(ALERT_TTL_DAYS) 전의 지난 알림. 만료됐으면 None."""
    prev = world.state["alerts"].get(item_id)
    if not prev:
        return None
    if world.now - parse_time(prev["at"]) > timedelta(days=ALERT_TTL_DAYS):
        return None
    return prev


def _prev_score(world: World, prev: dict) -> tuple:
    final = prev.get("pref_final", prev.get("best"))
    seller = prev.get("pref_seller") or prev.get("seller")
    delivery = prev.get("pref_delivery", world.sellers.get(seller, {}).get("delivery_days"))
    return world.pref_score(final, delivery)


def _basis_problems(world: World, item_id: str, prev: dict, options: list[dict], dropped: dict,
                    excluded: set[str], cap: int | None) -> tuple[list[str], list[str]]:
    """지난 「지금 사기」 알림의 근거가 깨졌는지: 근거 쿠폰 오래됨 · 세일 종료, 판매처 빠짐, 상한 위로 오름."""
    problems, broken_coupons = [], []
    for b in prev.get("basis_coupons", []):
        obs = [c for c in world.coupons if c["item_id"] == item_id
               and (obs_key(c) == b or ("@" not in b and c["coupon_id"] == b))]
        whys = [world.coupon_valid_reason(c, excluded) for c in obs]
        if obs and all(whys):
            problems.append(f"근거 쿠폰 {b} {whys[-1]}")
            broken_coupons.append(b)
    seller = prev.get("seller")
    opt = next((o for o in options if o["seller"] == seller), None)
    if opt is None:
        problems.append(f"근거 판매처 {seller} 가 결제 후보에서 빠짐({dropped.get(seller, '가격 기록 없음')})")
    elif cap is not None and opt["final_price"] > cap:
        problems.append(f"{seller} 결제 예상가가 {won(opt['final_price'])}로 지금 사기 상한 {won(cap)} 위로 오름")
    elif prev.get("sale_end") and opt.get("sale_end") and opt["sale_end"] < prev["sale_end"]:
        problems.append(f"{seller} 세일 · 쿠폰 종료일이 {prev['sale_end']} 에서 {opt['sale_end']} 로 앞당겨짐")
    return problems, broken_coupons


def _summary(o: dict | None) -> dict | None:
    return None if o is None else {k: o[k] for k in ("seller", "final_price", "delivery_days")}


def _downstream(world: World, item_id: str, key: str, *, kind: str,
                price_unchanged: str | None = None) -> GateResult:
    """반영 뒤 공통 판단: 후보 없음 → 거절 억제 → 정정 → (프로필) / 변화 없음 → 상한 위 → 이미 알림 → 하루 한 번."""
    state = world.state
    excluded = world.stale_obs_keys()
    options, dropped = world.candidate_view(item_id, excluded)
    cap = world.cap(item_id)
    pref = world.preferred_option(item_id, options)
    notes = {"buy_cap": cap, "preferred": _summary(pref), "dropped_sellers": dropped,
             "best_final": min((o["final_price"] for o in options), default=None)}

    def res(verdict: str, reasons: list[str], **kw) -> GateResult:
        return GateResult(verdict, item_id, reasons, excluded_coupons=excluded, notes=notes, kind=kind, **kw)

    if not options:
        detail = ", ".join(f"{s}: {why}" for s, why in dropped.items()) or "가격 기록 없음"
        return res("hold", [f"측정 불가: 결제 후보 판매처가 없음({detail})"])

    # 거절 사유에 따른 재알림 억제(정정 카드도 내지 않는다)
    rej = state["rejections"].get(item_id)
    if rej and world.now < parse_time(rej["until"]):
        target = rej.get("suggested_target")
        if target is not None and pref["final_price"] <= target:
            notes["suppression_lifted"] = f"제안 목표가 {won(target)} 이하({won(pref['final_price'])})"
        else:
            return res("silent", [
                f"거절 사유 「{rej['reason']}」({rej.get('category_label', '-')}, {_policy_source(rej)})로 "
                f"{rej['until']} 전까지 재알림 억제"
                + (f"(제안 목표가 {won(target)}, 현재 {won(pref['final_price'])})" if target else "")])

    prev = active_alert(world, item_id)
    notes["previous_alert"] = prev

    # 정정: 지난 「지금 사기」 알림의 근거가 깨짐
    if prev and prev.get("decision") == "buy_now":
        problems, broken_coupons = _basis_problems(world, item_id, prev, options, dropped, excluded, cap)
        if problems:
            notes |= {"basis_problems": problems, "stale_basis": broken_coupons}
            shown = prev.get("final_price", prev.get("best"))
            return res("pass", [
                f"정정 필요: 지난 「지금 사기」 알림({prev['at']}, {prev.get('seller')} {won(shown)})의 근거가 깨짐 — "
                + "; ".join(problems) + ". 다시 판단"],
                mode="correction", alert_key=_key(item_id, "correction", world.today))

    if kind == "profile":
        if key in state["sent_keys"]:
            return res("silent", [f"같은 알림 열쇠 {key} 는 하루 한 번(오늘 이미 알림)"], alert_key=key)
        return res("pass", ["판단 필요"], alert_key=key)

    buyable = cap is None or pref["final_price"] <= cap
    # 지난 알림이 거절되어 억제됐다가 그 억제가 끝났으면, 지난 알림 값과 비교하지 않고 다시 알린다
    # (「다음 주 월급 뒤에」처럼 시점을 기다린 거절은 그 시점에 같은 값이어도 다시 물어야 한다).
    resumed = bool(rej and prev and world.now >= parse_time(rej["until"]) and rej.get("at", "") >= prev.get("at", ""))
    if resumed:
        notes["suppression_ended"] = f"거절 억제가 {rej['until']} 에 끝남"
    improved = (resumed or prev is None or prev.get("decision") != "buy_now"
                or world.pref_score(pref["final_price"], pref["delivery_days"]) < _prev_score(world, prev))
    if price_unchanged and not (buyable and improved):
        return res("silent", [price_unchanged])
    if not buyable:
        return res("silent", [
            f"상한 위: 선호 후보 {pref['seller']} {won(pref['final_price'])}이 지금 사기 상한 {won(cap)}"
            f"(min(목표가, 예산)) 위라 알리지 않음"])
    if not improved:
        shown = prev.get("pref_final", prev.get("best"))
        return res("silent", [
            f"이미 알린 최저가({won(shown)}, {prev['at']})보다 선호 기준으로 낫지 않음"
            f"(현재 {pref['seller']} {won(pref['final_price'])}, {pref['delivery_days']}일)"])
    if prev and prev.get("key") == key:
        return res("silent", [f"같은 알림 열쇠 {key} 는 하루 한 번(오늘 이미 같은 결정으로 알림)"], alert_key=key)
    reason = "새 매수 신호: 판단 필요"
    if price_unchanged:
        reason = f"아직 알리지 못한 매수 신호({price_unchanged}): 판단 필요"
    if "suppression_lifted" in notes:
        reason += f" · 억제 해제: {notes['suppression_lifted']}"
    if resumed:
        reason += f" · {notes['suppression_ended']}, 첫 재알림"
    return res("pass", [reason], alert_key=key)


def _policy_source(rej: dict) -> str:
    return "모델 제안" if rej.get("source") == "model" else "코드 규칙"


def _hold(item_id, reason: str, kind: str = "price") -> list[GateResult]:
    return [GateResult("hold", item_id if isinstance(item_id, str) else None, [reason], kind=kind)]


def run_gate(event: dict, world: World, mode: str = "normal") -> list[GateResult]:
    """이벤트 하나를 관문에 통과시키고 자료에 반영한다. 물건마다 결과 하나."""
    if not isinstance(event, dict):
        return _hold(None, "입력 오류: 이벤트가 JSON 객체가 아님")
    item_id = event.get("item_id")
    kind_label = {"price_recorded": "price", "coupon_observed": "coupon", "profile_changed": "profile"}.get(
        event.get("type"), "price")
    if not isinstance(event.get("id"), str) or not event["id"]:
        return _hold(item_id, "입력 오류: 이벤트 id 가 없음", kind_label)
    seen = world.state.setdefault("seen_event_ids", [])
    if event["id"] in seen:
        return _hold(item_id, f"입력 오류: 이벤트 id {event['id']} 중복", kind_label)
    # 형식 오류로 보류한 이벤트는 「처리함」으로 적지 않는다. 고쳐서 같은 id 로 다시 보내면 받는다.
    try:
        at = parse_time(event.get("at"))
    except ValueError as e:
        return _hold(item_id, f"입력 오류: at — {e}", kind_label)
    if at < world.now:
        return _hold(item_id, f"이전 시각 이벤트: {event['at']} 은 현재 시계 {fmt_time(world.now)} 보다 이름. "
                              f"시계를 되돌리지 않고 보류", kind_label)
    before, world.now = world.now, at
    if problem := validate_payload(event, world):
        world.now = before  # 받지 않은 이벤트로 시계를 옮기지 않는다
        return _hold(item_id, problem, kind_label)
    seen.append(event["id"])

    kind = event["type"]
    day = world.today

    if kind == "profile_changed":
        changes = event["changes"]
        changed = {k: v for k, v in changes.items() if k in DECISION_KEYS and world.profile.get(k) != v}
        targets = list(world.state["alerts"]) or list(world.items)
        desc = ",".join(f"{k}={v}" for k, v in sorted(changed.items()))
    else:
        changed, targets, desc = {}, [item_id], ""

    if mode == "block_all":
        _apply(world, event)
        return [GateResult("silent", t, ["관문 결함 시험(block_all): 모든 이벤트를 막음"], kind=kind_label)
                for t in targets]

    if mode == "off":
        _apply(world, event)
        key_kind = f"profile:{desc}" if kind == "profile_changed" else "buy"
        return [GateResult("pass", t, ["관문 우회(off): 규칙 확인 없이 판단으로 넘김"],
                           alert_key=_key(t, key_kind, day), excluded_coupons=world.stale_obs_keys(),
                           kind=kind_label) for t in targets]

    # ---- normal ----
    if kind == "profile_changed":
        _apply(world, event)
        if not changed:
            return [GateResult("silent", t, [
                f"프로필 변경({', '.join(sorted(changes))}): 판단에 쓰는 값이 바뀌지 않음"], kind="profile")
                for t in targets]
        results = []
        for t in targets:
            r = _downstream(world, t, _key(t, f"profile:{desc}", day), kind="profile")
            if r.verdict == "pass" and r.mode == "normal":
                r.reasons = [f"프로필 변경({desc}): 같은 가격 자료로 다시 판단"]
            results.append(r)
        return results

    if kind == "price_recorded":
        if bad := _invalid_price_reason(world, event):
            return _hold(item_id, bad)
        last = world.latest_prices(item_id).get(event["seller"])
        unchanged = None
        if last and last["price"] == event["price"] and last.get("sale_end") == event.get("sale_end"):
            unchanged = f"가격 변화 없음({event['seller']} {won(event['price'])}, 직전 기록 {fmt_time(last['at'])})"
        _apply(world, event)
        if bad := _insane_final(world, item_id):
            _undo(world, event)
            return _hold(item_id, bad)
        return [_downstream(world, item_id, decision_key(item_id, "buy_now", day), kind="price",
                            price_unchanged=unchanged)]

    # coupon_observed
    _apply(world, event)
    added = world.coupons[-1]
    if obs_key(added) in world.stale_obs_keys():
        return [GateResult("silent", item_id, [
            f"오래됨: {event['coupon_id']} 는 관찰 후 {world.coupon_age_days(added):.1f}일 지난 쿠폰가라 "
            f"판단에서 제외({STALE_DAYS}일 기준)"], excluded_coupons=world.stale_obs_keys(), kind="coupon")]
    if bad := _insane_final(world, item_id):
        _undo(world, event)
        return _hold(item_id, bad, "coupon")
    return [_downstream(world, item_id, decision_key(item_id, "buy_now", day), kind="coupon")]


# ---- 거절 사유 → 재알림 억제 기간 · 목표가 제안(대체 경로) ----
# 2단계부터 거절 사유는 모델이 propose_followup 으로 해석해 제안하고(checks.py 가 검증),
# 아래 문자열 규칙은 모델이 부르지 않았거나 제안이 검증에 실패했을 때만 쓰는 대체 경로다.
REJECTION_CATEGORIES = {
    # 분류: (사람이 읽는 이름, 이 말이 들어 있으면, 억제 일수, 목표가 제안 방식)
    "budget": ("예산 초과", ("예산 초과", "예산초과", "예산을 초과", "예산을 넘", "예산 넘", "비싸", "가격 부담"), 14, "lower"),
    "not_needed": ("지금은 필요 없음", ("필요 없", "필요없", "안 필요", "필요하지 않"), 30, None),
}
DEFAULT_REJECTION = ("기타", 7, None)
_NEG_AFTER = re.compile(r"^\s*(?:은|는|이|가|도)?\s*(?:아니|아냐|않)")
_NEG_BEFORE = re.compile(r"(?:안|않|못)\s*$")


def classify_rejection(reason: str | None) -> str:
    """거절 사유 문장을 분류한다: budget · not_needed · other.

    문자열 포함으로 찾되, 「예산 초과는 아니고」처럼 바로 뒤에 부정이 오거나 「안 비싸」처럼 바로 앞에
    부정이 오면 그 말은 세지 않는다. 남은 말 중 문장에서 먼저 나온 것을 고른다.
    """
    text = reason or ""
    hits = []
    for cat, (_label, words, _days, _rule) in REJECTION_CATEGORIES.items():
        for w in words:
            for m in re.finditer(re.escape(w), text):
                negated = bool(_NEG_AFTER.match(text[m.end():]) or _NEG_BEFORE.search(text[:m.start()]))
                if not negated:
                    hits.append((m.start(), cat))
    return min(hits)[1] if hits else "other"


def rejection_policy(reason: str, rejected_price: int, now) -> dict:
    """가족 메시지(구매 의사) 거절 사유로 억제 기간과 제안 목표가를 정한다.

    예산 초과(「너무 비싸요」 등 포함): 14일 억제, 거절된 결제 예상가의 95% 를 1만원 단위로 내린 값을 새 목표가로 제안.
              억제 중이라도 그 목표가 이하로 내려오면 다시 알린다.
    지금은 필요 없음: 30일 억제, 목표가 제안 없음.
    그 밖: 7일 억제.
    """
    category = classify_rejection(reason)
    label, _words, days, target_rule = REJECTION_CATEGORIES.get(category, (None, None) + DEFAULT_REJECTION[1:])
    label = label or DEFAULT_REJECTION[0]
    target = (int(rejected_price * 0.95) // 10000) * 10000 if target_rule == "lower" else None
    if target is not None and target <= 0:
        target = None
    return {
        "reason": reason,
        "category": category,
        "category_label": label,
        "at": fmt_time(now),
        "until": fmt_time(now + timedelta(days=days)),
        "suppress_days": days,
        "rejected_price": rejected_price,
        "suggested_target": target,
        "source": "fallback",
        "note": None,
    }
