"""시나리오 자료(물건 · 판매처 · 프로필 · 가격 이력 · 쿠폰 관찰 · 상태)와 계산.

계산(평소가 · 역대 최저 · 쿠폰 → 카드 적용 순서 · 최종 결제 예상가)은 모두 코드가 한다.
LLM 은 이 값을 읽어 고르고 설명만 한다.
"""

from __future__ import annotations

import copy
import csv
import json
import statistics
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from .config import STALE_DAYS, USUAL_WINDOW_DAYS

COMMON_DIR_NAME = "_common"


def parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value)


def won(n: int | None) -> str:
    return "-" if n is None else f"{n:,}원"


def _load_json(scenario: Path, name: str) -> Any:
    """시나리오 폴더에 있으면 그것을, 없으면 examples/_common 의 것을 읽는다."""
    for base in (scenario, scenario.parent / COMMON_DIR_NAME):
        path = base / name
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"{name} 이 {scenario} 와 {COMMON_DIR_NAME} 어디에도 없습니다")


def _load_history(scenario: Path) -> list[dict]:
    for base in (scenario, scenario.parent / COMMON_DIR_NAME):
        path = base / "history.csv"
        if path.is_file():
            with path.open(encoding="utf-8") as f:
                return [
                    {
                        "at": datetime.fromisoformat(r["date"] + "T00:00"),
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
        return cls(
            items=items,
            sellers=_load_json(scenario, "market.json")["sellers"],
            profile={k: v for k, v in _load_json(scenario, "profile.json").items() if not k.startswith("_")},
            prices=_load_history(scenario),
            coupons=_load_json(scenario, "coupons.json")["coupons"],
            state=copy.deepcopy(state),
            approvals=_load_json(scenario, "approvals.json"),
        )

    # ---- 가격 ----
    def latest_prices(self, item_id: str) -> dict[str, dict]:
        """판매처별 가장 최근의 정상 가격 기록."""
        out: dict[str, dict] = {}
        for rec in self.prices:
            if rec["item_id"] == item_id and rec["at"] <= self.now:
                if rec["seller"] not in out or rec["at"] >= out[rec["seller"]]["at"]:
                    out[rec["seller"]] = rec
        return out

    def price_stats(self, item_id: str) -> dict:
        item = self.items[item_id]
        start = self.now - timedelta(days=USUAL_WINDOW_DAYS)
        daily_min: dict[date, int] = {}
        all_time_low = None
        for rec in self.prices:
            if rec["item_id"] != item_id or rec["at"] > self.now:
                continue
            if all_time_low is None or rec["price"] < all_time_low["price"]:
                all_time_low = rec
            if rec["at"] >= start:
                d = rec["at"].date()
                daily_min[d] = min(daily_min.get(d, rec["price"]), rec["price"])
        usual = int(statistics.median(daily_min.values())) if daily_min else None
        latest = self.latest_prices(item_id)
        return {
            "item_id": item_id,
            "name": item["name"],
            "target_price": item.get("target"),
            "reference_price": item.get("reference_price"),
            "usual_price_90d": usual,
            "usual_basis": f"최근 {USUAL_WINDOW_DAYS}일 일별 최저가 {len(daily_min)}일치의 중앙값",
            "all_time_low": all_time_low["price"] if all_time_low else None,
            "all_time_low_date": all_time_low["at"].date().isoformat() if all_time_low else None,
            "all_time_low_seller": all_time_low["seller"] if all_time_low else None,
            "current_prices": {
                s: {"price": r["price"], "at": r["at"].isoformat(timespec="minutes"),
                    "delivery_days": self.sellers.get(s, {}).get("delivery_days")}
                for s, r in sorted(latest.items())
            },
        }

    # ---- 쿠폰 ----
    def coupon_age_days(self, coupon: dict) -> float:
        return (self.now - parse_time(coupon["observed_at"])).total_seconds() / 86400

    def is_stale(self, coupon: dict) -> bool:
        return self.coupon_age_days(coupon) > STALE_DAYS

    def coupon_view(self, item_id: str, excluded: set[str]) -> dict:
        valid, dropped = [], []
        for c in self.coupons:
            if c["item_id"] != item_id or parse_time(c["observed_at"]) > self.now:
                continue
            row = dict(c, age_days=round(self.coupon_age_days(c), 1))
            if c["coupon_id"] in excluded:
                dropped.append(dict(row, excluded_reason=f"오래됨({STALE_DAYS}일 초과)"))
            elif c.get("sale_end") and c["sale_end"] < self.now.date().isoformat():
                dropped.append(dict(row, excluded_reason="세일 종료"))
            else:
                valid.append(row)
        return {"valid": valid, "excluded": dropped}

    # ---- 결제 예상가 ----
    def checkout_options(self, item_id: str, excluded: set[str]) -> list[dict]:
        """판매처마다 판매가 → 쿠폰 → 카드 순서로 적용한 최종 결제 예상가."""
        allowed = set(self.profile.get("allowed_sellers") or self.sellers)
        cards = set(self.profile.get("cards") or [])
        coupons = self.coupon_view(item_id, excluded)["valid"]
        latest = self.latest_prices(item_id)
        options = []
        for seller, rec in sorted(latest.items()):
            if seller not in allowed:
                continue
            price = rec["price"]
            steps = [{"step": "판매가", "amount": price, "after": price}]
            used = []
            sale_end = rec.get("sale_end")
            best_coupon = max(
                (c for c in coupons if c["seller"] == seller), key=lambda c: c["discount"], default=None
            )
            if best_coupon:
                price -= best_coupon["discount"]
                steps.append({"step": f"쿠폰: {best_coupon['label']}", "discount": best_coupon["discount"],
                              "after": price, "coupon_id": best_coupon["coupon_id"]})
                used.append(best_coupon["coupon_id"])
                sale_end = best_coupon.get("sale_end") or sale_end
            best_card = None
            for offer in self.sellers.get(seller, {}).get("card_offers", []):
                if offer["card"] not in cards:
                    continue
                disc = min(price * offer["percent"] // 100, offer["max_won"])
                if best_card is None or disc > best_card[1]:
                    best_card = (offer, disc)
            if best_card:
                offer, disc = best_card
                price -= disc
                steps.append({"step": f"{offer['card']} {offer['percent']}% 할인(최대 {offer['max_won']:,}원)",
                              "discount": disc, "after": price})
            options.append({
                "seller": seller,
                "list_price": rec["price"],
                "final_price": price,
                "delivery_days": self.sellers.get(seller, {}).get("delivery_days"),
                "steps": steps,
                "coupons_used": used,
                "sale_end": sale_end,
                "price_at": rec["at"].isoformat(timespec="minutes"),
            })
        return options

    def best_final(self, item_id: str, excluded: set[str]) -> int | None:
        opts = self.checkout_options(item_id, excluded)
        return min((o["final_price"] for o in opts), default=None)
