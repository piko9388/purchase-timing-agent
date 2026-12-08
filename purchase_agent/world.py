"""시나리오 자료(물건 · 판매처 · 프로필 · 가격 이력 · 쿠폰 관찰 · 상태)와 계산.

계산(평소가 · 역대 최저 · 쿠폰 → 카드 적용 순서 · 최종 결제 예상가 · 상한 · 선호 후보)은 모두 코드가 한다.
LLM 은 이 값을 읽어 고르고 설명만 한다.

시각은 한 형식만 쓴다: 현지 시각 `YYYY-MM-DDTHH:MM`(시간대 표기 없음). 날짜는 `YYYY-MM-DD`.
"""

from __future__ import annotations

import copy
import csv
import json
import re
import statistics
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from .config import PRICE_STALE_DAYS, REPO_ROOT, STALE_DAYS, USUAL_WINDOW_DAYS

COMMON_DIR_NAME = "_common"
FALLBACK_COMMON = REPO_ROOT / "examples" / COMMON_DIR_NAME

_TIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def parse_time(value: Any) -> datetime:
    """`YYYY-MM-DDTHH:MM` 만 받는다. 시간대 · 초 · 다른 형식은 ValueError."""
    if not isinstance(value, str) or not _TIME_RE.match(value):
        raise ValueError(f"시각 형식은 YYYY-MM-DDTHH:MM(시간대 표기 없음)이어야 합니다: {value!r}")
    return datetime.fromisoformat(value)


def fmt_time(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M")


def parse_date(value: Any) -> date:
    """`YYYY-MM-DD` 만 받는다."""
    if not isinstance(value, str) or not _DATE_RE.match(value):
        raise ValueError(f"날짜 형식은 YYYY-MM-DD 여야 합니다: {value!r}")
    return date.fromisoformat(value)


def _days(n: int | None) -> int:
    return 99 if n is None else n


def won(n: int | None) -> str:
    return "-" if n is None else f"{n:,}원"


_JOSA = {"으로": ("으로", "로"), "을": ("을", "를"), "이": ("이", "가"), "은": ("은", "는"), "과": ("과", "와")}


def josa(word: str, particle: str) -> str:
    """받침에 맞는 조사를 붙인다: josa("434,000원", "으로") → 「434,000원으로」, josa("A카드", "으로") → 「A카드로」.

    won() 은 「원」(받침 ㄴ)으로 끝나므로 「원으로 · 원을 · 원이 · 원은 · 원과」가 된다.
    「으로」는 ㄹ 받침 뒤에서도 「로」다. 한글이 아닌 끝 글자는 받침 없음으로 본다."""
    with_batchim, without = _JOSA[particle]
    last = word[-1] if word else ""
    if "가" <= last <= "힣":
        jong = (ord(last) - 0xAC00) % 28
        if jong == 0 or (particle == "으로" and jong == 8):
            return word + without
        return word + with_batchim
    return word + without


def won_josa(n: int | None, particle: str) -> str:
    return josa(won(n), particle)


def obs_key(coupon: dict) -> str:
    """쿠폰 관찰 한 건의 열쇠. 같은 쿠폰을 새로 관찰하면 다른 열쇠가 된다."""
    return f"{coupon['coupon_id']}@{coupon['observed_at']}"


def _bases(scenario: Path) -> list[Path]:
    out = [scenario, scenario.parent / COMMON_DIR_NAME]
    if FALLBACK_COMMON not in out:
        out.append(FALLBACK_COMMON)
    return out


def _load_json(scenario: Path, name: str) -> Any:
    """시나리오 폴더에 있으면 그것을, 없으면 _common(옆 폴더, 그다음 examples/_common)의 것을 읽는다."""
    for base in _bases(scenario):
        path = base / name
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"{name} 이 {scenario} 와 {COMMON_DIR_NAME} 어디에도 없습니다")


def _load_history(scenario: Path) -> list[dict]:
    for base in _bases(scenario):
        path = base / "history.csv"
        if path.is_file():
            with path.open(encoding="utf-8") as f:
                return [
                    {
                        "at": datetime.combine(parse_date(r["date"]), datetime.min.time()),
                        "item_id": r["item_id"],
                        "seller": r["seller"],
                        "price": int(r["price"]),
                        "source": "history",
                    }
                    for r in csv.DictReader(f)
                ]
    raise FileNotFoundError("history.csv 가 없습니다")


def load_events(scenario: Path) -> list[dict]:
    path = scenario / "events.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"이벤트 파일이 없습니다: {path}")
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not events:
        raise ValueError(f"이벤트가 0건입니다: {path}")
    return events


@dataclass
class World:
    """한 번의 재생 동안 바뀌는 자료 전체."""

    items: dict[str, dict]
    sellers: dict[str, dict]
    profile: dict
    prices: list[dict]
    coupons: list[dict]
    state: dict
    approvals: dict
    now: datetime = field(default_factory=lambda: datetime(2026, 1, 1))

    @classmethod
    def load(cls, scenario: Path) -> "World":
        items = {it["id"]: it for it in _load_json(scenario, "items.json")["items"]}
        state = _load_json(scenario, "state.json")
        state.setdefault("alerts", {})
        state.setdefault("sent_keys", [])
        state.setdefault("rejections", {})
        state.setdefault("consents", {})
        state.setdefault("pending_family", {})
        state.setdefault("purchased", {})
        state.setdefault("profile_overrides", {})
        state.setdefault("reminders", [])
        state.setdefault("user_style", [])
        state.setdefault("calendars", {})  # 물건별 사용자 승인으로 남긴 캘린더 등록(.ics UID). 취소 때 지움 파일을 만든다
        state.setdefault("cancelled", {})  # 물건별 사용자 취소(user_cancelled)
        profile = {k: v for k, v in _load_json(scenario, "profile.json").items() if not k.startswith("_")}
        # 가족 답장으로 정해진 값(need_by 등)은 상태에 남아 프로필을 덮는다
        profile.update(state["profile_overrides"])
        return cls(
            items=items,
            sellers=_load_json(scenario, "market.json")["sellers"],
            profile=profile,
            prices=_load_history(scenario),
            coupons=_load_json(scenario, "coupons.json")["coupons"],
            state=copy.deepcopy(state),
            approvals=_load_json(scenario, "approvals.json"),
        )

    @property
    def today(self) -> str:
        return self.now.date().isoformat()

    # ---- 상한 · 선호 ----
    def budget(self, item_id: str) -> int | None:
        """이 물건의 예산 상한: 프로필 item_budgets 에 물건별 값이 있으면 그것, 없으면 budget_max."""
        per_item = self.profile.get("item_budgets") or {}
        if per_item.get(item_id) is not None:
            return per_item[item_id]
        return self.profile.get("budget_max")

    def cap(self, item_id: str) -> int | None:
        """지금 사기 상한 = min(목표가, 예산 상한). 둘 다 없으면 None(상한 없음)."""
        values = [v for v in (self.items[item_id].get("target"), self.budget(item_id)) if v is not None]
        return min(values) if values else None

    def preference(self) -> str:
        return self.profile.get("preference", "lowest_price")

    def preferred_option(self, item_id: str, options: list[dict]) -> dict | None:
        """프로필 선호로 고른 후보. lowest_price: 결제 예상가 최저. fast_delivery: 상한 이하 중 가장 빨리(없으면 전체에서)."""
        if not options:
            return None
        cap = self.cap(item_id)
        if self.need_by():
            # need_by 가 있으면 상한 이하이면서 그날까지 받는 후보를 먼저 본다(관문의 「이미 알린 값」 비교도 같은 기준)
            ok = [o for o in options if (cap is None or o["final_price"] <= cap) and self._late(o["delivery_days"]) == 0]
            if ok:
                options = ok
        if self.preference() == "fast_delivery":
            within = [o for o in options if cap is None or o["final_price"] <= cap]
            return min(within or options, key=lambda o: (_days(o["delivery_days"]), o["final_price"]))
        return min(options, key=lambda o: (o["final_price"], _days(o["delivery_days"])))

    def _late(self, delivery_days: int | None) -> int:
        """need_by 보다 늦게 도착하면 1, 제때거나 need_by 가 없으면 0."""
        nb = self.need_by()
        if not nb:
            return 0
        return int(self.now.date() + timedelta(days=_days(delivery_days)) > date.fromisoformat(nb))

    def pref_score(self, final_price: int, delivery_days: int | None) -> tuple:
        """선호 기준 비교값(작을수록 좋다). need_by 가 있으면 제때 받는지가 먼저다."""
        late = self._late(delivery_days)
        if self.preference() == "fast_delivery":
            return (late, _days(delivery_days), final_price)
        return (late, final_price)

    # ---- 가격 ----
    def latest_prices(self, item_id: str) -> dict[str, dict]:
        """판매처별 가장 최근의 가격 기록. 품절 관찰(status sold_out, price None)도 최근 기록이 된다."""
        out: dict[str, dict] = {}
        for rec in self.prices:
            if rec["item_id"] == item_id and rec["at"] <= self.now:
                if rec["seller"] not in out or rec["at"] >= out[rec["seller"]]["at"]:
                    out[rec["seller"]] = rec
        return out

    def _card_discount(self, seller: str, price: int) -> tuple[dict, int] | None:
        cards = set(self.profile.get("cards") or [])
        best = None
        for offer in self.sellers.get(seller, {}).get("card_offers", []):
            if offer["card"] not in cards:
                continue
            disc = min(price * offer["percent"] // 100, offer["max_won"])
            if best is None or disc > best[1]:
                best = (offer, disc)
        return best

    def price_stats(self, item_id: str) -> dict:
        item = self.items[item_id]
        start = self.now - timedelta(days=USUAL_WINDOW_DAYS)
        daily_min: dict[date, int] = {}
        daily_card_min: dict[date, int] = {}
        all_time_low = None
        low_90d = None
        for rec in self.prices:
            if rec["item_id"] != item_id or rec["at"] > self.now or rec.get("price") is None:
                continue
            if all_time_low is None or rec["price"] < all_time_low["price"]:
                all_time_low = rec
            if rec["at"] >= start:
                low_90d = rec["price"] if low_90d is None else min(low_90d, rec["price"])
                d = rec["at"].date()
                daily_min[d] = min(daily_min.get(d, rec["price"]), rec["price"])
                card = self._card_discount(rec["seller"], rec["price"])
                paid = rec["price"] - (card[1] if card else 0)
                daily_card_min[d] = min(daily_card_min.get(d, paid), paid)
        usual = int(statistics.median(daily_min.values())) if daily_min else None
        usual_card = int(statistics.median(daily_card_min.values())) if daily_card_min else None
        latest = self.latest_prices(item_id)
        return {
            "item_id": item_id,
            "name": item["name"],
            "target_price": item.get("target"),
            "budget_max": self.budget(item_id),
            "buy_cap": self.cap(item_id),
            "reference_price": item.get("reference_price"),
            "usual_price_90d": usual,
            "usual_basis": f"최근 {USUAL_WINDOW_DAYS}일 일별 최저 판매가(쿠폰 · 카드 반영 전) {len(daily_min)}일치의 중앙값",
            "usual_card_price_90d": usual_card,
            "usual_card_basis": (f"최근 {USUAL_WINDOW_DAYS}일 일별 최저 「판매가 - 보유 카드 상시 할인」(쿠폰 제외) "
                                 f"{len(daily_card_min)}일치의 중앙값"),
            "all_time_low": all_time_low["price"] if all_time_low else None,
            "all_time_low_date": all_time_low["at"].date().isoformat() if all_time_low else None,
            "all_time_low_seller": all_time_low["seller"] if all_time_low else None,
            "low_90d": low_90d,
            "current_prices": {
                s: {"price": r["price"], "status": r.get("status", "ok"), "at": fmt_time(r["at"]),
                    "age_days": round((self.now - r["at"]).total_seconds() / 86400, 1),
                    "sale_end": r.get("sale_end"),
                    "delivery_days": self.sellers.get(s, {}).get("delivery_days")}
                for s, r in sorted(latest.items())
            },
        }

    # ---- 쿠폰 ----
    def coupon_age_days(self, coupon: dict) -> float:
        return (self.now - parse_time(coupon["observed_at"])).total_seconds() / 86400

    def is_stale(self, coupon: dict) -> bool:
        return self.coupon_age_days(coupon) > STALE_DAYS

    def stale_obs_keys(self) -> set[str]:
        """오래된(7일 초과) 쿠폰 관찰 건의 열쇠. coupon_id 가 아니라 관찰 건 기준이다."""
        return {obs_key(c) for c in self.coupons if self.is_stale(c)}

    def coupon_valid_reason(self, coupon: dict, excluded: set[str]) -> str | None:
        """쓸 수 없으면 사유, 쓸 수 있으면 None."""
        if obs_key(coupon) in excluded:
            return f"{STALE_DAYS}일 넘게 다시 확인하지 못함(마지막 관찰 {coupon['observed_at']})"
        if coupon.get("sale_end") and coupon["sale_end"] < self.today:
            return "세일 종료"
        return None

    def latest_coupon_obs(self, item_id: str, seller: str, coupon_id: str) -> dict | None:
        """같은 판매처 · 같은 coupon_id 의 가장 최근 관찰(이벤트 시각까지). 할인이 줄었으면 줄어든 값이 맞다."""
        obs = [c for c in self.coupons if c["item_id"] == item_id and c["seller"] == seller
               and c["coupon_id"] == coupon_id and parse_time(c["observed_at"]) <= self.now]
        return max(obs, key=lambda c: c["observed_at"], default=None)

    def coupon_view(self, item_id: str, excluded: set[str]) -> dict:
        valid, dropped = [], []
        for c in self.coupons:
            if c["item_id"] != item_id or parse_time(c["observed_at"]) > self.now:
                continue
            row = dict(c, obs_key=obs_key(c), age_days=round(self.coupon_age_days(c), 1))
            latest = self.latest_coupon_obs(item_id, c["seller"], c["coupon_id"])
            if latest is not None and obs_key(latest) != obs_key(c):
                dropped.append(dict(row, excluded_reason=(
                    f"같은 쿠폰의 더 최근 관찰({latest['observed_at']}, 할인 {won(latest['discount'])})로 대체됨")))
                continue
            why = self.coupon_valid_reason(c, excluded)
            if why:
                dropped.append(dict(row, excluded_reason=why))
            else:
                valid.append(row)
        return {"valid": valid, "excluded": dropped}

    # ---- 결제 예상가 ----
    def candidate_view(self, item_id: str, excluded: set[str]) -> tuple[list[dict], dict[str, str]]:
        """판매처마다 판매가 → 쿠폰 → 카드 순서로 적용한 최종 결제 예상가, 그리고 후보에서 뺀 판매처와 사유."""
        # 키가 없거나 null 이면 모든 판매처, 빈 목록이면 허용 판매처 없음(후보 0 → 보류)
        raw = self.profile.get("allowed_sellers")
        allowed = set(self.sellers) if raw is None else set(raw)
        coupons = self.coupon_view(item_id, excluded)["valid"]
        latest = self.latest_prices(item_id)
        options, dropped = [], {}
        for seller, rec in sorted(latest.items()):
            if seller not in allowed:
                dropped[seller] = "허용 판매처 아님"
                continue
            age = (self.now - rec["at"]).total_seconds() / 86400
            if age > PRICE_STALE_DAYS:
                dropped[seller] = f"판매가 관찰이 {age:.1f}일 전({PRICE_STALE_DAYS}일 초과)"
                continue
            if rec.get("status") == "sold_out":
                dropped[seller] = f"품절({fmt_time(rec['at'])} 관찰). 재입고 가격이 들어오면 다시 후보"
                continue
            if rec.get("sale_end") and rec["sale_end"] < self.today:
                dropped[seller] = f"판매가 세일 종료({rec['sale_end']})"
                continue
            price = rec["price"]
            steps = [{"step": "판매가", "amount": price, "after": price}]
            used = []
            ends = [rec["sale_end"]] if rec.get("sale_end") else []
            best_coupon = max(
                (c for c in coupons if c["seller"] == seller), key=lambda c: c["discount"], default=None
            )
            if best_coupon:
                price -= best_coupon["discount"]
                steps.append({"step": f"쿠폰: {best_coupon['label']}", "discount": best_coupon["discount"],
                              "after": price, "coupon_id": best_coupon["coupon_id"],
                              "obs_key": best_coupon["obs_key"], "observed_at": best_coupon["observed_at"]})
                used.append(best_coupon["obs_key"])
                if best_coupon.get("sale_end"):
                    ends.append(best_coupon["sale_end"])
            best_card = self._card_discount(seller, price) if price > 0 else None
            if best_card:
                offer, disc = best_card
                price -= disc
                steps.append({"step": f"{offer['card']} {offer['percent']}% 할인(최대 {offer['max_won']:,}원)",
                              "discount": disc, "after": price})
            delivery = self.sellers.get(seller, {}).get("delivery_days")
            options.append({
                "seller": seller,
                "url": self.product_url(seller, item_id),
                "list_price": rec["price"],
                "final_price": price,
                "delivery_days": delivery,
                # 오늘 주문하면 받는 날(오늘 + 배송일). 값과 배송일 절충 판단의 근거
                "arrive_on": self.arrive_on(delivery),
                "steps": steps,
                "coupons_used": used,
                # 판매가 세일 종료와 쿠폰 종료 중 이른 날
                "sale_end": min(ends) if ends else None,
                "price_at": fmt_time(rec["at"]),
            })
        return options, dropped

    def product_url(self, seller: str, item_id: str) -> str | None:
        """판매처의 상품 주소(합성, market.json 의 product_url 틀에 item_id 를 넣음)."""
        tmpl = self.sellers.get(seller, {}).get("product_url")
        return tmpl.replace("{item_id}", item_id) if tmpl else None

    def card_offer_amounts(self) -> list[int]:
        """판매처 카드 할인 최대액(카드 문장에 적혀도 되는 금액)."""
        return [o["max_won"] for s in self.sellers.values() for o in s.get("card_offers", [])]

    def arrive_on(self, delivery_days: int | None) -> str | None:
        return None if delivery_days is None else (self.now.date() + timedelta(days=delivery_days)).isoformat()

    def need_by(self) -> str | None:
        """프로필의 필요한 날짜(YYYY-MM-DD). 없으면 None."""
        return self.profile.get("need_by") or None

    def checkout_options(self, item_id: str, excluded: set[str]) -> list[dict]:
        return self.candidate_view(item_id, excluded)[0]

    def best_final(self, item_id: str, excluded: set[str]) -> int | None:
        opts = self.checkout_options(item_id, excluded)
        return min((o["final_price"] for o in opts), default=None)
