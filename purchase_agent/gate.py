"""① 규칙 관문. LLM 을 부르지 않고 침묵 · 보류 · 통과 · 기록을 정한다.

- 보류: 입력 오류(형식 · 모르는 물건 · 이전 시각 · 중복 id), 측정 불가(읽기 실패 · 0원 이하 · 소수 가격 ·
  기준가 30% 미만 · 300% 초과 · 쿠폰 · 할인 뒤 결제 예상가 0원 이하 또는 기준가 30% 미만), 결제 후보 없음,
  직전에 보낸 가족 메시지가 없는 가족 답장
- 침묵: 구매 완료 · 가족 거절 · 시점 대기 억제 · 가족 동의 뒤 결제 대기(더 나은 값 없음) · 조건부 동의의 조건 미충족 ·
  가격 변화 없음 · 상한(min(목표가, 예산)) 위 · 이미 알린 값보다 문턱(REALERT_MIN_DROP_*) 이상 낫지 않음 ·
  7일 넘게 다시 확인하지 못한 쿠폰가 · 판단 값이 바뀌지 않은 프로필 변경
- 통과: 새 정보가 판단을 바꿀 수 있을 때. 지난 「지금 사기」 알림의 근거가 깨졌으면 「정정」, 가족이 동의했거나
  조건부 동의의 조건에 닿았으면 「가족 동의(consented)」로 통과(가족에게 다시 묻지 않음). 가족 답장은 모델이 해석
- 기록: 구매 완료(purchased)는 모델을 부르지 않고 상태에 적는다. 구매 뒤 같은 판매처가 더 싸지면 한 줄 알림(notice)
- 취소(user_cancelled): 사용자가 승인 · 가족 동의 뒤 결제 전에 그 물건을 그만두면 모델을 부르지 않고 상태에 적는다(cancel).
  이후 그 물건의 가격 · 쿠폰 · 프로필 · 가족 답장 · 예약 시각은 침묵(결제 안내 · 리마인더 없음)
- 예약 시각(tick): 「지금 사기」 알림 · 결제 안내가 나갔는데 구매 기록이 없고 세일 · 쿠폰 마감이 24시간 안이면
  「마감 임박 · 미결제」 리마인더(remind, 모델 호출 없음). 같은 리마인더는 한 번만. 그 밖은 침묵(사유)
- 품절(price_recorded status sold_out): 그 판매처를 결제 후보에서 빼고(사유 표시) 남은 후보로 다시 본다
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from .config import (ALERT_TTL_DAYS, HIGH_RATIO, LOW_RATIO, PRICE_PROTECTION_DAYS, REALERT_MIN_DROP_RATIO,
                     REALERT_MIN_DROP_WON, REMINDER_WINDOW_HOURS, STALE_DAYS)
from .world import World, fmt_time, obs_key, parse_date, parse_time, won, won_josa

EVENT_TYPES = ("price_recorded", "coupon_observed", "profile_changed", "family_reply", "purchased", "tick",
               "user_cancelled")
KIND_LABELS = {"price_recorded": "price", "coupon_observed": "coupon", "profile_changed": "profile",
               "family_reply": "family", "purchased": "purchase", "tick": "tick", "user_cancelled": "cancel"}
FAMILY_REPLY_MAX_CHARS = 1000
# 판단에 쓰는 프로필 값. 이 밖의 값(user 등)만 바뀐 profile_changed 는 침묵한다.
DECISION_KEYS = ("preference", "budget_max", "item_budgets", "cards", "allowed_sellers", "family_recipient", "need_by")
PRICE_STATUSES = ("ok", "sold_out")  # 이 밖의 status(read_failed 등)는 측정 불가 보류
PREFERENCES = ("lowest_price", "fast_delivery")


@dataclass
class GateResult:
    verdict: str  # pass | silent | hold | record(구매 기록) | notice(가격 보호 한 줄 알림) | remind(마감 리마인더) | cancel(취소 기록)
    item_id: str | None
    reasons: list[str] = field(default_factory=list)
    mode: str = "normal"  # normal | correction | consented(가족 동의 · 조건 충족: 가족에게 다시 묻지 않음)
    alert_key: str | None = None
    excluded_coupons: set[str] = field(default_factory=set)  # 판단에서 뺀 쿠폰 관찰 건(obs_key)
    notes: dict = field(default_factory=dict)
    kind: str = "price"  # price | coupon | profile | family | purchase | tick | cancel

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
    if kind == "tick":
        return None
    if kind == "profile_changed":
        changes = event.get("changes")
        if not isinstance(changes, dict) or not changes:
            return "입력 오류: changes 가 비었거나 사전이 아님"
        if "preference" in changes and changes["preference"] not in PREFERENCES:
            return f"입력 오류: preference 는 {PREFERENCES} 중 하나({changes['preference']!r})"
        if "budget_max" in changes and changes["budget_max"] is not None and (
                not _is_int(changes["budget_max"]) or changes["budget_max"] <= 0):
            return f"입력 오류: budget_max 는 양의 정수 또는 null({changes['budget_max']!r})"
        if "item_budgets" in changes and changes["item_budgets"] is not None:
            budgets = changes["item_budgets"]
            if not isinstance(budgets, dict):
                return f"입력 오류: item_budgets 는 {{물건 id: 양의 정수 또는 null}} 사전({budgets!r})"
            for k, v in budgets.items():
                if k not in world.items:
                    return f"입력 오류: item_budgets 에 모르는 물건 {k!r}"
                if v is not None and (not _is_int(v) or v <= 0):
                    return f"입력 오류: item_budgets[{k}] 는 양의 정수 또는 null({v!r})"
        if "need_by" in changes and changes["need_by"] is not None:
            try:
                parse_date(changes["need_by"])
            except ValueError as e:
                return f"입력 오류: need_by — {e}"
        for k in ("cards", "allowed_sellers"):
            if k in changes and not (isinstance(changes[k], list) and all(isinstance(x, str) for x in changes[k])):
                return f"입력 오류: {k} 는 문자열 목록"
        if "family_recipient" in changes and not (
                isinstance(changes["family_recipient"], str) and changes["family_recipient"].strip()):
            return f"입력 오류: family_recipient 는 비지 않은 문자열({changes['family_recipient']!r})"
        return None
    item_id = event.get("item_id")
    if item_id not in world.items:
        return f"입력 오류: 모르는 물건 {item_id!r}"
    if kind == "user_cancelled":
        text = event.get("text")
        if text is not None and (not isinstance(text, str) or len(text) > FAMILY_REPLY_MAX_CHARS):
            return f"입력 오류: user_cancelled 의 text 는 {FAMILY_REPLY_MAX_CHARS}자 이하 문자열"
        return None
    if kind == "family_reply":
        text = event.get("text")
        if not isinstance(text, str) or not text.strip():
            return "입력 오류: family_reply 의 text 가 비었거나 문자열이 아님"
        if len(text) > FAMILY_REPLY_MAX_CHARS:
            return f"입력 오류: family_reply 의 text 가 {FAMILY_REPLY_MAX_CHARS}자를 넘음"
        return None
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
    if kind == "purchased":
        if problem := _number_problem("구매가", event.get("price")):
            return problem
        if event["price"] <= 0:
            return "입력 오류: 구매가가 0원 이하"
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
    if event.get("status") == "sold_out":
        return None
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
    if kind == "price_recorded" and event.get("status") == "sold_out":
        # 품절 관찰: 그 판매처의 최근 기록이 되어 결제 후보에서 빠진다(재입고 가격이 오면 다시 후보)
        world.prices.append({
            "at": parse_time(event["at"]), "item_id": event["item_id"], "seller": event["seller"],
            "price": None, "status": "sold_out", "source": event["id"], "sale_end": None,
        })
    elif kind == "price_recorded" and event.get("price") is not None:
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
    elif kind == "purchased":
        state = world.state
        state["purchased"][event["item_id"]] = {
            "at": event["at"], "event_id": event["id"], "seller": event["seller"], "price": event["price"]}
        # 물건을 샀으면 답을 기다리던 가족 메시지도 닫는다
        state["pending_family"].pop(event["item_id"], None)
    elif kind == "user_cancelled":
        state = world.state
        item_id = event["item_id"]
        # 취소 전 상태를 함께 적는다(무엇을 멈췄는지 · 누구에게 알려야 하는지). 가족 동의 · 답을 기다리는 메시지는 닫는다.
        state["cancelled"][item_id] = {
            "at": event["at"], "event_id": event["id"], "text": event.get("text"),
            "stopped": {"alert": active_alert(world, item_id), "consent": state["consents"].pop(item_id, None),
                        "pending_family": state["pending_family"].pop(item_id, None),
                        "calendar": state["calendars"].get(item_id)}}


def _undo(world: World, event: dict) -> None:
    if event["type"] == "price_recorded":
        world.prices.pop()
    elif event["type"] == "coupon_observed":
        world.coupons.pop()


def _unsee(world: World, event: dict) -> None:
    """측정 불가로 보류해 자료에 반영하지 않은 이벤트는 「처리함」에서 뺀다(고쳐서 같은 id 로 다시 보내면 받는다)."""
    seen = world.state.get("seen_event_ids", [])
    if seen and seen[-1] == event["id"]:
        seen.pop()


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
        # 같은 쿠폰을 그 뒤에 다시 관찰했으면 가장 최근 관찰로 본다(다시 확인돼 유효해졌거나, 할인이 줄었을 수 있음)
        latest = [world.latest_coupon_obs(item_id, c["seller"], c["coupon_id"]) for c in obs]
        latest = [c for c in latest if c is not None]
        newer = [c for c, o in zip(latest, obs) if obs_key(c) != obs_key(o)]
        shrunk = [(o, c) for c, o in zip(latest, obs) if obs_key(c) != obs_key(o) and c["discount"] < o["discount"]]
        if shrunk:
            o, c = shrunk[-1]
            problems.append(f"근거 쿠폰 {o['coupon_id']} 할인이 {won(o['discount'])}에서 "
                            f"{won_josa(c['discount'], '으로')} 줄어듦({c['observed_at']} 관찰)")
            broken_coupons.append(b)
            continue
        check = newer or obs
        whys = [world.coupon_valid_reason(c, excluded) for c in check]
        if check and all(whys):
            problems.append(f"근거 쿠폰 {b} {whys[-1]}")
            broken_coupons.append(b)
    seller = prev.get("seller")
    opt = next((o for o in options if o["seller"] == seller), None)
    if opt is None:
        problems.append(f"근거 판매처 {seller} 가 결제 후보에서 빠짐({dropped.get(seller, '가격 기록 없음')})")
    elif cap is not None and opt["final_price"] > cap:
        problems.append(f"{seller} 결제 예상가가 {won_josa(opt['final_price'], '으로')} 지금 사기 상한 {won(cap)} 위로 오름")
    elif prev.get("sale_end") and opt.get("sale_end") and opt["sale_end"] < prev["sale_end"]:
        problems.append(f"{seller} 세일 · 쿠폰 종료일이 {prev['sale_end']} 에서 {opt['sale_end']} 로 앞당겨짐")
    return problems, broken_coupons


def _summary(o: dict | None) -> dict | None:
    return None if o is None else {k: o[k] for k in ("seller", "final_price", "delivery_days")}


def realert_threshold(previous_price: int) -> int:
    """다시 알리려면 지난 알림보다 이만큼 이상 낮아야 한다: 비율 · 원 문턱 중 작은 쪽(둘 중 하나만 넘으면 됨)."""
    return min(math.ceil(previous_price * REALERT_MIN_DROP_RATIO), REALERT_MIN_DROP_WON)


def _improvement(world: World, pref: dict, prev: dict) -> tuple[bool, str | None]:
    """지난 알림보다 선호 기준으로 나은지. 제때 도착 · 배송일이 나아졌으면 바로 낫고,
    값만 나아졌으면 문턱(realert_threshold) 이상 낮아야 낫다. (나은지, 문턱 미달 설명)."""
    cur = world.pref_score(pref["final_price"], pref["delivery_days"])
    old = _prev_score(world, prev)
    if cur >= old:
        return False, None
    if cur[:-1] != old[:-1]:  # 값 말고 다른 기준(제때 도착 · 배송일)이 나아짐
        return True, None
    drop, need = old[-1] - cur[-1], realert_threshold(old[-1])
    if drop >= need:
        return True, None
    return False, f"{won(drop)} 낮지만 다시 알림 문턱({won(need)}) 미달"


def active_consent(world: World, item_id: str) -> dict | None:
    """기한 안의 가족 동의 · 조건부 동의."""
    c = world.state["consents"].get(item_id)
    if not c or world.now >= parse_time(c["valid_until"]):
        return None
    return c


def condition_status(world: World, consent: dict, pref: dict) -> tuple[bool, list[str]]:
    """조건부 동의의 조건(제안가 이하 · need_by 까지 도착)에 닿았는지와 그 설명."""
    met, parts = True, []
    price = consent.get("condition_price")
    if price is not None:
        ok = pref["final_price"] <= price
        met &= ok
        parts.append(f"{won(price)} 이하 {'충족' if ok else '미충족'}(현재 {pref['seller']} {won(pref['final_price'])})")
    need_by = consent.get("need_by")
    if need_by:
        arrive = pref.get("arrive_on") or world.arrive_on(pref["delivery_days"])
        ok = bool(arrive and arrive <= need_by)
        met &= ok
        parts.append(f"{need_by} 까지 도착 {'충족' if ok else '미충족'}(도착 예정 {arrive})")
    return met, parts


def cancelled_reason(cancel: dict) -> str:
    said = f" 「{cancel['text']}」" if cancel.get("text") else ""
    return f"사용자 취소({cancel['at']}{said}): 이 물건 감시를 멈춤"


def _purchased_result(world: World, item_id: str, bought: dict, options: list[dict], res) -> GateResult:
    """구매 완료 뒤: 감시를 멈춘다. 구매 뒤 PRICE_PROTECTION_DAYS 안에 같은 판매처가 구매가보다 싸지면 한 줄 알림."""
    stop = f"구매 완료({bought['at']} {bought['seller']} {won(bought['price'])}): 이 물건 감시를 멈춤"
    same = next((o for o in options if o["seller"] == bought["seller"]), None)
    within = world.now - parse_time(bought["at"]) <= timedelta(days=PRICE_PROTECTION_DAYS)
    floor = min(bought["price"], bought.get("protection_noticed_price") or bought["price"])
    if same and within and same["final_price"] < floor:
        bought["protection_noticed_price"] = same["final_price"]
        return res("notice", [
            f"가격 보호 · 차액 확인: {bought['seller']} 결제 예상가가 {won_josa(same['final_price'], '으로')} 구매가 "
            f"{won(bought['price'])}보다 {won(bought['price'] - same['final_price'])} 낮음. "
            f"구매처의 가격 보호 · 차액 환급 정책을 확인해 보십시오"])
    return res("silent", [stop])


def _downstream(world: World, item_id: str, key: str, *, kind: str,
                price_unchanged: str | None = None) -> GateResult:
    """반영 뒤 공통 판단: 구매 완료 → 후보 없음 → 거절 억제 → 정정 → 가족 동의 → (프로필) / 변화 없음 → 상한 위 →
    이미 알림(문턱)."""
    state = world.state
    excluded = world.stale_obs_keys()
    options, dropped = world.candidate_view(item_id, excluded)
    cap = world.cap(item_id)
    pref = world.preferred_option(item_id, options)
    notes = {"buy_cap": cap, "preferred": _summary(pref), "dropped_sellers": dropped,
             "best_final": min((o["final_price"] for o in options), default=None)}

    def res(verdict: str, reasons: list[str], **kw) -> GateResult:
        return GateResult(verdict, item_id, reasons, excluded_coupons=excluded, notes=notes, kind=kind, **kw)

    bought = state["purchased"].get(item_id)
    if bought:
        notes["purchased"] = bought
        return _purchased_result(world, item_id, bought, options, res)

    cancel = state["cancelled"].get(item_id)
    if cancel:
        notes["cancelled"] = cancel
        return res("silent", [cancelled_reason(cancel) + ". 결제 안내 · 가족 메시지 없음"])

    if not options:
        detail = ", ".join(f"{s}: {why}" for s, why in dropped.items()) or "가격 기록 없음"
        return res("hold", [f"측정 불가: 결제 후보 판매처가 없음({detail})"])

    # 가족 거절 · 시점 대기에 따른 재알림 억제(정정 카드도 내지 않는다)
    rej = state["rejections"].get(item_id)
    if rej:
        notes["suppression"] = {k: rej.get(k) for k in ("decision", "until", "suggested_target", "source")}
    if rej and world.now < parse_time(rej["until"]):
        target = rej.get("suggested_target")
        if target is not None and pref["final_price"] <= target:
            notes["suppression_lifted"] = f"제안 목표가 {won(target)} 이하({won(pref['final_price'])})"
        else:
            return res("silent", [
                f"가족 답장 「{rej['reason']}」({rej.get('category_label', '-')}, {_policy_source(rej)})로 "
                f"{rej['until']} 전까지 재알림 억제"
                + (f"(제안 목표가 {won(target)}, 현재 {won(pref['final_price'])})" if target else "")])

    prev = active_alert(world, item_id)
    notes["previous_alert"] = prev

    # 정정: 지난 「지금 사기」 알림의 근거가 깨짐(가족 동의가 있어도 사용자에게 정정은 알린다)
    if prev and prev.get("decision") == "buy_now":
        problems, broken_coupons = _basis_problems(world, item_id, prev, options, dropped, excluded, cap)
        if problems:
            notes |= {"basis_problems": problems, "stale_basis": broken_coupons}
            shown = prev.get("final_price", prev.get("best"))
            return res("pass", [
                f"정정 필요: 지난 「지금 사기」 알림({prev['at']}, {prev.get('seller')} {won(shown)})의 근거가 깨짐 — "
                + "; ".join(problems) + ". 다시 판단"],
                mode="correction", alert_key=_key(item_id, "correction", world.today))

    # 가족 동의 · 조건부 동의: 가족에게 다시 묻지 않고, 사용자에게만 결제 안내
    consent = active_consent(world, item_id)
    if consent:
        notes["consent"] = {k: consent.get(k) for k in (
            "decision", "agreed_price", "condition_price", "need_by", "valid_until", "last_notified_price")}
        label = "가족 동의" if consent["decision"] == "agree" else "가족 조건부 동의"
        within = cap is None or pref["final_price"] <= cap
        met, parts = (True, []) if consent["decision"] == "agree" else condition_status(world, consent, pref)
        if not (met and within):
            why = "; ".join(parts) if parts else f"선호 후보 {pref['seller']} {won(pref['final_price'])}이 상한 {won(cap)} 위"
            return res("silent", [f"{label} · 조건 미충족으로 결제 대기: {why}"])
        last = consent.get("last_notified_price")
        if last is None:
            return res("pass", [f"{label} 조건 충족: {'; '.join(parts)}. 가족에게 다시 묻지 않고 결제 안내"],
                       mode="consented", alert_key=_key(item_id, "consented", world.today))
        drop, need = last - pref["final_price"], realert_threshold(last)
        if drop >= need:
            return res("pass", [f"{label}받은 값({won(last)})보다 {won(drop)} 낮음: 가족에게 다시 묻지 않고 사용자에게만 알림"],
                       mode="consented", alert_key=_key(item_id, "consented", world.today))
        return res("silent", [f"{label} · 결제 대기: 동의받은 값 {won(last)}보다 다시 알림 문턱({won(need)}) 이상 "
                              f"낮지 않음(현재 {pref['seller']} {won(pref['final_price'])})"])

    if kind == "profile":
        if key in state["sent_keys"]:
            return res("silent", [f"같은 알림 열쇠 {key} 는 하루 한 번(오늘 이미 알림)"], alert_key=key)
        return res("pass", ["판단 필요"], alert_key=key)

    buyable = cap is None or pref["final_price"] <= cap
    # 지난 알림이 가족 거절로 억제됐다가 그 억제가 끝났으면, 지난 알림 값과 비교하지 않고 다시 알린다
    # (「다음 주 월급 뒤에」처럼 시점을 기다린 거절은 그 시점에 같은 값이어도 다시 물어야 한다).
    resumed = bool(rej and prev and world.now >= parse_time(rej["until"]) and rej.get("at", "") >= prev.get("at", ""))
    if resumed:
        notes["suppression_ended"] = f"가족 답장 억제가 {rej['until']} 에 끝남"
    short = None
    if resumed or prev is None or prev.get("decision") != "buy_now":
        improved = True
    else:
        improved, short = _improvement(world, pref, prev)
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
            f"(현재 {pref['seller']} {won(pref['final_price'])}, {pref['delivery_days']}일"
            + (f"; {short}" if short else "") + ")"])
    reason = "새 매수 신호: 판단 필요"
    if price_unchanged:
        reason = f"아직 알리지 못한 매수 신호({price_unchanged}): 판단 필요"
    if prev and prev.get("decision") == "buy_now" and not resumed:
        shown = prev.get("pref_final", prev.get("best"))
        reason += f" · 지난 알림({won(shown)}, {prev['at']})보다 나아짐"
    if "suppression_lifted" in notes:
        reason += f" · 억제 해제: {notes['suppression_lifted']}"
    if resumed:
        reason += f" · {notes['suppression_ended']}, 첫 재알림"
    return res("pass", [reason], alert_key=key)


def _policy_source(rej: dict) -> str:
    return "모델 해석" if rej.get("source") == "model" else "코드 규칙"


def _hold(item_id, reason: str, kind: str = "price") -> list[GateResult]:
    return [GateResult("hold", item_id if isinstance(item_id, str) else None, [reason], kind=kind)]


def _deadline(sale_end: str) -> datetime:
    """세일 · 쿠폰 종료일(YYYY-MM-DD)의 마감 시각: 그날 23:59."""
    return datetime.combine(parse_date(sale_end), datetime.min.time()) + timedelta(hours=23, minutes=59)


def reminder_key(item_id: str, alert: dict, seller: str, sale_end: str | None) -> str:
    return f"{item_id}:{alert.get('at')}:{seller}:{sale_end}"


def _tick_one(world: World, item_id: str, mode: str) -> GateResult:
    """예약 시각(tick)에 물건 하나를 본다. 리마인더 조건: 「지금 사기」 알림 · 결제 안내가 나갔고, 구매 기록이 없고,
    세일 · 쿠폰 마감(종료일 23:59)이 REMINDER_WINDOW_HOURS 안. 같은 리마인더(알림 · 판매처 · 종료일)는 한 번만."""
    state = world.state
    excluded = world.stale_obs_keys()
    notes: dict = {}

    def res(verdict: str, reason: str) -> GateResult:
        return GateResult(verdict, item_id, [reason], excluded_coupons=excluded, notes=notes, kind="tick")

    bought = state["purchased"].get(item_id)
    alert = active_alert(world, item_id)
    notes["previous_alert"] = alert
    options, dropped = world.candidate_view(item_id, excluded)
    opt = next((o for o in options if alert and o["seller"] == alert.get("seller")), None)
    if mode == "off":  # 결함본: 규칙 확인 없이 알림이 있으면 리마인더
        if alert is None:
            return res("silent", "관문 우회(off): 지난 알림이 없음")
        notes["reminder"] = _reminder_view(world, item_id, alert, opt)
        return res("remind", "관문 우회(off): 규칙 확인 없이 리마인더")
    if bought:
        notes["purchased"] = bought
        return res("silent", f"구매 완료({bought['at']} {bought['seller']} {won(bought['price'])}): 리마인더 없음")
    cancel = state["cancelled"].get(item_id)
    if cancel:
        notes["cancelled"] = cancel
        return res("silent", cancelled_reason(cancel) + ". 마감 리마인더 없음")
    if not alert or alert.get("decision") != "buy_now":
        return res("silent", "예약 확인: 나간 「지금 사기」 알림 · 결제 안내가 없어 리마인더 없음")
    rej = state["rejections"].get(item_id)
    if rej and world.now < parse_time(rej["until"]):
        notes["suppression"] = {k: rej.get(k) for k in ("decision", "until", "suggested_target")}
        return res("silent", f"예약 확인: 가족 답장으로 {rej['until']} 전까지 억제 중이라 리마인더 없음")
    if opt is None:
        why = dropped.get(alert.get("seller"), "가격 기록 없음")
        return res("silent", f"예약 확인: 알린 판매처 {alert.get('seller')} 가 지금 결제 후보가 아님({why}). "
                             f"다음 가격 이벤트에서 다시 판단")
    cap = world.cap(item_id)
    if cap is not None and opt["final_price"] > cap:
        return res("silent", f"예약 확인: {opt['seller']} 결제 예상가 {won(opt['final_price'])}이 상한 {won(cap)} 위로 "
                             f"올라 리마인더 없음. 다음 가격 이벤트에서 정정")
    if not opt.get("sale_end"):
        return res("silent", f"예약 확인: {opt['seller']} 세일 · 쿠폰 종료일 정보가 없어 리마인더 없음")
    left = _deadline(opt["sale_end"]) - world.now
    hours = left.total_seconds() / 3600
    if hours <= 0:
        return res("silent", f"예약 확인: 마감({opt['sale_end']} 23:59)이 이미 지남")
    if hours > REMINDER_WINDOW_HOURS:
        return res("silent", f"예약 확인: 마감 {opt['sale_end']} 23:59 까지 {hours:.0f}시간 남음"
                             f"({REMINDER_WINDOW_HOURS}시간 안이 아님)")
    key = reminder_key(item_id, alert, opt["seller"], opt["sale_end"])
    sent = next((r for r in state["reminders"] if r["key"] == key), None)
    if sent:
        return res("silent", f"예약 확인: 같은 마감 리마인더를 이미 보냄({sent['at']})")
    notes["reminder"] = _reminder_view(world, item_id, alert, opt) | {"key": key}
    return res("remind", f"마감 임박 · 미결제: {opt['sale_end']} 23:59 까지 {hours:.0f}시간 남음, 구매 기록 없음")


def _reminder_view(world: World, item_id: str, alert: dict, opt: dict | None) -> dict:
    sale_end = (opt or {}).get("sale_end") or alert.get("sale_end")
    hours = None
    if sale_end:
        hours = round((_deadline(sale_end) - world.now).total_seconds() / 3600, 1)
    return {"item_id": item_id, "alert": {k: alert.get(k) for k in ("at", "decision", "seller", "final_price", "mode")},
            "option": opt, "sale_end": sale_end, "hours_left": hours,
            "pending_family": world.state["pending_family"].get(item_id),
            "key": reminder_key(item_id, alert, (opt or {}).get("seller") or alert.get("seller"), sale_end)}


def _family_reply_gate(event: dict, world: World, mode: str) -> list[GateResult]:
    item_id = event["item_id"]
    state = world.state
    bought = state["purchased"].get(item_id)
    pending = state["pending_family"].get(item_id)
    notes = {"pending_family": pending, "purchased": bought}
    if mode == "off":
        return [GateResult("pass", item_id, ["관문 우회(off): 규칙 확인 없이 판단으로 넘김"], notes=notes,
                           kind="family", excluded_coupons=world.stale_obs_keys())]
    if bought:
        return [GateResult("silent", item_id, [f"구매 완료({bought['at']}) 뒤의 가족 답장: 기록만 하고 판단하지 않음"],
                           notes=notes, kind="family")]
    if cancel := state["cancelled"].get(item_id):
        notes["cancelled"] = cancel
        return [GateResult("silent", item_id, [cancelled_reason(cancel) + ". 그 뒤 가족 답장은 기록만 하고 판단하지 않음"],
                           notes=notes, kind="family")]
    if not pending:
        return [GateResult("hold", item_id, ["보류: 이 물건으로 직전에 보낸 가족 메시지가 없어 답장을 이을 곳이 없음"],
                           notes=notes, kind="family")]
    return [GateResult("pass", item_id, [f"가족 답장: {pending['at']} 에 보낸 메시지({pending['seller']} "
                                         f"{won(pending['final_price'])})에 대한 답. 해석 필요"],
                       notes=notes, kind="family", excluded_coupons=world.stale_obs_keys())]


def run_gate(event: dict, world: World, mode: str = "normal") -> list[GateResult]:
    """이벤트 하나를 관문에 통과시키고 자료에 반영한다. 물건마다 결과 하나."""
    if not isinstance(event, dict):
        return _hold(None, "입력 오류: 이벤트가 JSON 객체가 아님")
    item_id = event.get("item_id")
    kind_label = KIND_LABELS.get(event.get("type"), "price")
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
        # 알림을 보낸 적이 없는 물건도 프로필이 바뀌면 다시 판단한다
        targets = list(world.items)
        desc = ",".join(f"{k}={v}" for k, v in sorted(changed.items()))
    elif kind == "tick":
        changed, targets, desc = {}, list(world.items), ""
    else:
        changed, targets, desc = {}, [item_id], ""

    if mode == "block_all":
        _apply(world, event)
        return [GateResult("silent", t, ["관문 결함 시험(block_all): 모든 이벤트를 막음"], kind=kind_label)
                for t in targets]

    if kind == "purchased":
        _apply(world, event)
        return [GateResult("record", item_id, [f"구매 기록: {event['seller']} {won(event['price'])}. "
                                               f"이후 이 물건의 가격 · 쿠폰 이벤트는 침묵(구매 완료)"],
                           notes={"purchased": world.state["purchased"][item_id]}, kind="purchase")]

    if kind == "family_reply":
        return _family_reply_gate(event, world, mode)

    if kind == "user_cancelled":
        state = world.state
        if bought := state["purchased"].get(item_id):
            return _hold(item_id, f"보류: 이미 구매 기록이 있음({bought['at']} {bought['seller']} {won(bought['price'])}). "
                                  f"결제 뒤 취소는 판매처의 주문 취소 · 반품 절차입니다", "cancel")
        if prev := state["cancelled"].get(item_id):
            return [GateResult("silent", item_id, [f"이미 취소함({prev['at']}): 다시 적지 않음"],
                               notes={"cancelled": prev}, kind="cancel")]
        _apply(world, event)
        cancel = state["cancelled"][item_id]
        return [GateResult("cancel", item_id, [
            cancelled_reason(cancel) + ". 이후 결제 안내 · 마감 리마인더 · 가족 메시지를 내지 않음"],
            notes={"cancelled": cancel}, kind="cancel")]

    if kind == "tick":
        return [_tick_one(world, t, mode) for t in targets]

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
            _unsee(world, event)
            return _hold(item_id, bad)
        last = world.latest_prices(item_id).get(event["seller"])
        unchanged = None
        if event.get("status") == "sold_out":
            if last and last.get("status") == "sold_out":
                unchanged = f"품절 그대로({event['seller']}, 직전 품절 관찰 {fmt_time(last['at'])})"
        elif (last and last.get("status", "ok") == "ok" and last["price"] == event["price"]
              and last.get("sale_end") == event.get("sale_end")):
            unchanged = f"가격 변화 없음({event['seller']} {won(event['price'])}, 직전 기록 {fmt_time(last['at'])})"
        _apply(world, event)
        if bad := _insane_final(world, item_id):
            _undo(world, event)
            _unsee(world, event)
            return _hold(item_id, bad)
        return [_downstream(world, item_id, decision_key(item_id, "buy_now", day), kind="price",
                            price_unchanged=unchanged)]

    # coupon_observed
    _apply(world, event)
    added = world.coupons[-1]
    if obs_key(added) in world.stale_obs_keys():
        return [GateResult("silent", item_id, [
            f"{STALE_DAYS}일 넘게 다시 확인하지 못한 쿠폰가: {event['coupon_id']} 는 관찰 후 "
            f"{world.coupon_age_days(added):.1f}일 지나 판단에서 제외"],
            excluded_coupons=world.stale_obs_keys(), kind="coupon")]
    if bad := _insane_final(world, item_id):
        _undo(world, event)
        _unsee(world, event)
        return _hold(item_id, bad, "coupon")
    return [_downstream(world, item_id, decision_key(item_id, "buy_now", day), kind="coupon")]


# ---- 거절 사유 → 재알림 억제 기간 · 목표가 제안(대체 경로) ----
# 3단계부터 가족 답장은 모델이 record_family_decision 으로 해석하고(checks.py 가 검증),
# 아래 문자열 규칙은 모델이 부르지 않았거나 해석이 검증에 실패했을 때만 쓰는 대체 경로다(늘 「거절」로 본다).
REJECTION_CATEGORIES = {
    # 분류: (사람이 읽는 이름, 이 말이 들어 있으면, 억제 일수, 목표가 제안 방식)
    "budget": ("예산 초과", ("예산 초과", "예산초과", "예산을 초과", "예산을 넘", "예산 넘", "비싸", "가격 부담"), 14, "lower"),
    "not_needed": ("지금은 필요 없음", ("필요 없", "필요없", "안 필요", "필요하지 않"), 30, None),
}
DEFAULT_REJECTION = ("기타", 7, None)
_NEG_AFTER = re.compile(r"^\s*(?:은|는|이|가|도)?\s*(?:아니|아냐|않)|^지\s*(?:않|도\s*않)")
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
    """대체 경로: 가족 답장 문장을 문자열 규칙으로 「거절」로 읽어 억제 기간과 제안 목표가를 정한다.

    모델 해석이 없을 때는 동의로 읽지 않는다(동의를 거절로 잘못 읽으면 알림이 늦어질 뿐이지만,
    거절을 동의로 잘못 읽으면 가족 동의 없이 결제 안내가 나간다).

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
        "decision": "reject",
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
