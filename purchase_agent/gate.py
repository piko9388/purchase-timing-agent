"""① 규칙 관문. LLM 을 부르지 않고 침묵 · 보류 · 통과를 정한다.

- 보류(측정 불가): 읽기 실패 · 0원 · 기준가 30% 미만 · 300% 초과, 쿠폰 할인액 이상
- 침묵: 가격 변화 없음 · 이미 알린 최저가 · 같은 알림 열쇠 하루 한 번 · 오래된 쿠폰가 · 거절 사유에 따른 억제 기간
- 통과: 새 정보가 판단을 바꿀 수 있을 때. 지난 알림의 근거 쿠폰이 오래됐으면 「정정」으로 통과
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import HIGH_RATIO, LOW_RATIO, STALE_DAYS
from .world import World, parse_time, won


@dataclass
class GateResult:
    verdict: str  # pass | silent | hold
    item_id: str | None
    reasons: list[str] = field(default_factory=list)
    mode: str = "normal"  # normal | correction
    alert_key: str | None = None
    excluded_coupons: set[str] = field(default_factory=set)
    notes: dict = field(default_factory=dict)

    def as_dict(self, gate_mode: str) -> dict:
        return {
            "gate_mode": gate_mode,
            "verdict": self.verdict,
            "reasons": self.reasons,
            "mode": self.mode,
            "alert_key": self.alert_key,
            "excluded_coupons": sorted(self.excluded_coupons),
            "notes": self.notes,
        }


def stale_coupon_ids(world: World) -> set[str]:
    return {c["coupon_id"] for c in world.coupons if world.is_stale(c)}


def _invalid_price_reason(world: World, event: dict) -> str | None:
    if event.get("status") != "ok" or event.get("price") is None:
        return f"측정 불가: 읽기 실패({event.get('error') or event.get('status')})"
    price = event["price"]
    if price <= 0:
        return "측정 불가: 0원"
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
        world.coupons.append({k: event[k] for k in
                              ("coupon_id", "item_id", "seller", "discount", "label", "observed_at")}
                             | {"sale_end": event.get("sale_end")})
    elif kind == "profile_changed":
        world.profile.update(event["changes"])


def _key(item_id: str, kind: str, day: str) -> str:
    return f"{item_id}:{kind}:{day}"


def _downstream(world: World, item_id: str, before_best: int | None, excluded: set[str],
                key: str, *, price_unchanged: str | None = None, new_info: bool = True) -> GateResult:
    """반영 뒤 공통 판단: 정정 → 거절 억제 → 변화 없음 → 이미 알림 → 하루 한 번."""
    state = world.state
    after_best = world.best_final(item_id, excluded)
    notes = {"best_before": before_best, "best_after": after_best}
    prev = state["alerts"].get(item_id)

    # 정정: 지난 알림의 근거였던 쿠폰가가 오래됨
    if prev:
        stale_basis = [c for c in prev.get("basis_coupons", []) if c in excluded]
        if stale_basis:
            return GateResult("pass", item_id, [
                f"정정 필요: 지난 알림({prev['at']}, {won(prev.get('best'))})의 근거 쿠폰 "
                f"{', '.join(stale_basis)} 가 {STALE_DAYS}일을 넘겨 오래됨. 빼고 다시 판단"],
                mode="correction", alert_key=_key(item_id, "correction", world.now.date().isoformat()),
                excluded_coupons=excluded, notes=notes | {"stale_basis": stale_basis, "previous_alert": prev})

    # 거절 사유에 따른 재알림 억제
    rej = state["rejections"].get(item_id)
    if rej and world.now < parse_time(rej["until"]):
        target = rej.get("suggested_target")
        if target is not None and after_best is not None and after_best <= target:
            notes["suppression_lifted"] = f"제안 목표가 {won(target)} 이하({won(after_best)})"
        else:
            return GateResult("silent", item_id, [
                f"거절 사유 「{rej['reason']}」로 {rej['until'][:10]}까지 재알림 억제"
                + (f"(제안 목표가 {won(target)}, 현재 {won(after_best)})" if target else "")],
                excluded_coupons=excluded, notes=notes)

    if price_unchanged:
        return GateResult("silent", item_id, [price_unchanged], excluded_coupons=excluded, notes=notes)
    if after_best is None:
        return GateResult("hold", item_id, ["측정 불가: 정상 가격이 하나도 없음"], excluded_coupons=excluded, notes=notes)
    # 프로필 변경(new_info=False)은 가격이 같아도 판단이 달라질 수 있으므로 아래 두 검사를 건너뛴다.
    if new_info and prev and prev.get("best") is not None and after_best >= prev["best"]:
        return GateResult("silent", item_id, [
            f"이미 알린 최저가({won(prev['best'])}, {prev['at']})보다 낮지 않음(현재 {won(after_best)})"],
            excluded_coupons=excluded, notes=notes)
    if new_info and before_best is not None and after_best >= before_best:
        return GateResult("silent", item_id, [
            f"쿠폰 · 카드 반영 최저가 변화 없음({won(after_best)})"], excluded_coupons=excluded, notes=notes)
    if key in state["sent_keys"]:
        return GateResult("silent", item_id, [f"같은 알림 열쇠 {key} 는 하루 한 번(오늘 이미 알림)"],
                          alert_key=key, excluded_coupons=excluded, notes=notes)
    reason = "새 최저가: 판단 필요" if new_info else "판단 필요"
    if "suppression_lifted" in notes:
        reason += f" · 억제 해제: {notes['suppression_lifted']}"
    return GateResult("pass", item_id, [reason], alert_key=key,
                      excluded_coupons=excluded, notes=notes)


def run_gate(event: dict, world: World, mode: str = "normal") -> list[GateResult]:
    """이벤트 하나를 관문에 통과시키고 자료에 반영한다. 물건마다 결과 하나."""
    world.now = parse_time(event["at"])
    kind = event["type"]
    day = world.now.date().isoformat()

    if kind == "profile_changed":
        targets = list(world.state["alerts"]) or list(world.items)
        change = ",".join(f"{k}={v}" for k, v in sorted(event["changes"].items()))
    else:
        targets = [event["item_id"]]
        change = ""

    if mode == "block_all":
        _apply(world, event)
        return [GateResult("silent", t, ["관문 결함 시험(block_all): 모든 이벤트를 막음"]) for t in targets]

    if mode == "off":
        _apply(world, event)
        key_kind = f"profile:{change}" if kind == "profile_changed" else "buy_signal"
        return [GateResult("pass", t, ["관문 우회(off): 규칙 확인 없이 판단으로 넘김"],
                           alert_key=_key(t, key_kind, day)) for t in targets]

    # ---- normal ----
    if kind == "profile_changed":
        excluded = stale_coupon_ids(world)
        befores = {t: world.best_final(t, excluded) for t in targets}
        _apply(world, event)
        excluded = stale_coupon_ids(world)
        results = []
        for t in targets:
            r = _downstream(world, t, befores[t], excluded, _key(t, f"profile:{change}", day), new_info=False)
            if r.verdict == "pass" and r.mode == "normal":
                r.reasons = [f"프로필 변경({change}): 같은 가격 자료로 다시 판단"]
            results.append(r)
        return results

    item_id = event["item_id"]
    excluded = stale_coupon_ids(world)
    before_best = world.best_final(item_id, excluded)
    key = _key(item_id, "buy_signal", day)

    if kind == "price_recorded":
        bad = _invalid_price_reason(world, event)
        if bad:
            return [GateResult("hold", item_id, [bad], excluded_coupons=excluded)]
        last = world.latest_prices(item_id).get(event["seller"])
        unchanged = None
        if last and last["price"] == event["price"]:
            unchanged = f"가격 변화 없음({event['seller']} {won(event['price'])}, 직전 기록 {last['at']:%Y-%m-%d %H:%M})"
        _apply(world, event)
        return [_downstream(world, item_id, before_best, stale_coupon_ids(world), key, price_unchanged=unchanged)]

    if kind == "coupon_observed":
        if not event.get("discount") or event["discount"] <= 0:
            return [GateResult("hold", item_id, ["측정 불가: 쿠폰 할인액이 0 이하이거나 없음"], excluded_coupons=excluded)]
        _apply(world, event)
        excluded = stale_coupon_ids(world)
        if event["coupon_id"] in excluded:
            age = world.coupon_age_days(world.coupons[-1])
            return [GateResult("silent", item_id, [
                f"오래됨: {event['coupon_id']} 는 관찰 후 {age:.1f}일 지난 쿠폰가라 판단에서 제외({STALE_DAYS}일 기준)"],
                excluded_coupons=excluded)]
        return [_downstream(world, item_id, before_best, excluded, key)]

    raise ValueError(f"모르는 이벤트 종류: {kind}")


# ---- 거절 사유 → 재알림 억제 기간 · 목표가 제안 ----
REJECTION_POLICY = {
    # 사유에 이 말이 들어 있으면: (억제 일수, 목표가 제안 방식)
    "예산 초과": (14, "lower"),
    "지금은 필요 없음": (30, None),
}
DEFAULT_REJECTION = (7, None)


def rejection_policy(reason: str, rejected_price: int, now) -> dict:
    """거절 사유로 억제 기간과 제안 목표가를 정한다.

    예산 초과: 14일 억제, 거절된 결제 예상가의 95% 를 1만원 단위로 내린 값을 새 목표가로 제안.
              억제 중이라도 그 목표가 이하로 내려오면 다시 알린다.
    지금은 필요 없음: 30일 억제, 목표가 제안 없음.
    그 밖: 7일 억제.
    """
    from datetime import timedelta

    days, target_rule = next(((d, t) for key, (d, t) in REJECTION_POLICY.items() if key in reason),
                             DEFAULT_REJECTION)
    target = (int(rejected_price * 0.95) // 10000) * 10000 if target_rule == "lower" else None
    return {
        "reason": reason,
        "at": now.isoformat(timespec="minutes"),
        "until": (now + timedelta(days=days)).isoformat(timespec="minutes"),
        "suppress_days": days,
        "rejected_price": rejected_price,
        "suggested_target": target,
    }
