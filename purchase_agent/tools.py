"""② 판단에 주는 도구: 읽기 6개 · 쓰기 1개(구매 준비 한 장) · 승인 필요 2개(.ics 등록 · 가족 메시지).

승인 필요 도구는 실제로 보내지 않고 outbox/ 에 파일로만 남긴다.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from .gate import GateResult
from .world import World, won

APPROVAL_TOOLS = ("register_sale_end_ics", "send_family_message")


@dataclass
class EventContext:
    """이벤트 한 건을 판단하는 동안 도구가 함께 쓰는 자리."""

    world: World
    gate: GateResult
    event: dict
    outbox: Path
    evidence: dict = field(default_factory=dict)
    card: dict | None = None
    written: list[str] = field(default_factory=list)

    @property
    def excluded(self) -> set[str]:
        return self.gate.excluded_coupons

    def file_stem(self) -> str:
        return f"{self.event['id']}-{self.gate.item_id}"


def _dump(data) -> str:
    return json.dumps(data, ensure_ascii=False, indent=1, default=str)


class PurchaseCard(BaseModel):
    """구매 준비 한 장. 숫자는 읽기 도구가 준 값을 그대로 옮긴다."""

    item_id: str
    decision: Literal["buy_now", "wait"] = Field(description="buy_now: 지금 사기 / wait: 기다리기")
    seller: str = Field(description="권하는 판매처(get_checkout_options 의 seller)")
    final_price: int = Field(description="그 판매처의 최종 결제 예상가(get_checkout_options 의 final_price)")
    usual_price_90d: int = Field(description="get_price_stats 의 usual_price_90d")
    all_time_low: int = Field(description="get_price_stats 의 all_time_low")
    reason: str = Field(description="판단 이유 2~3문장. 프로필 선호와 근거 수치를 밝힌다")
    sale_end: str | None = Field(default=None, description="세일 · 쿠폰 종료일 YYYY-MM-DD, 없으면 null")
    suggested_target: int | None = Field(default=None, description="기다리기일 때 제안하는 목표가, 없으면 null")
    correction_note: str | None = Field(default=None, description="정정일 때: 이전 알림과 무엇이 달라졌는지")


def _render_card(card: dict, option: dict, stats: dict, mode: str) -> str:
    title = "(정정)" if mode == "correction" else ""
    verdict = "지금 사기" if card["decision"] == "buy_now" else "기다리기"
    usual = stats["usual_price_90d"]
    low = stats["all_time_low"]
    lines = [
        f"# 구매 준비 한 장{title} — {stats['name']}",
        "",
        f"- 판단: **{verdict}**",
        f"- 권하는 판매처: {card['seller']} (받기까지 {option['delivery_days']}일)",
        f"- 최종 결제 예상가: **{won(card['final_price'])}**",
        "",
        "## 적용 순서",
    ]
    for i, s in enumerate(option["steps"], 1):
        if "discount" in s:
            lines.append(f"{i}. {s['step']}: -{won(s['discount'])} → {won(s['after'])}")
        else:
            lines.append(f"{i}. {s['step']}: {won(s['amount'])}")
    lines += ["", "## 근거"]
    if usual:
        lines.append(f"- 90일 평소가 {won(usual)} 대비 {(card['final_price'] - usual) / usual * 100:+.1f}%")
    if low:
        lines.append(f"- 역대 최저 {won(low)}({stats['all_time_low_date']}, 쿠폰 · 카드 반영 전 판매가) 대비 "
                     f"{card['final_price'] - low:+,}원")
    if stats.get("target_price"):
        lines.append(f"- 목표가 {won(stats['target_price'])} 대비 {card['final_price'] - stats['target_price']:+,}원")
    if card.get("sale_end"):
        lines.append(f"- 세일 · 쿠폰 종료: {card['sale_end']}")
    if card.get("suggested_target"):
        lines.append(f"- 제안 목표가: {won(card['suggested_target'])}")
    lines += ["", "## 이유", card["reason"]]
    if card.get("correction_note"):
        lines += ["", "## 정정", card["correction_note"]]
    return "\n".join(lines) + "\n"


def make_tools(ctx: EventContext) -> list:
    world = ctx.world

    def _check_item(item_id: str) -> str | None:
        if item_id != ctx.gate.item_id:
            return f"오류: 이번 판단 대상은 {ctx.gate.item_id} 입니다(받은 값 {item_id})."
        return None

    @tool
    def get_price_stats(item_id: str) -> str:
        """물건의 90일 평소가 · 역대 최저 · 목표가 · 판매처별 현재가(쿠폰 · 카드 반영 전)를 읽는다."""
        if err := _check_item(item_id):
            return err
        data = world.price_stats(item_id)
        ctx.evidence["get_price_stats"] = data
        return _dump(data)

    @tool
    def get_coupon_observations(item_id: str) -> str:
        """7일 안에 관찰한 쿠폰가와, 오래됨 · 세일 종료로 판단에서 뺀 관찰을 읽는다."""
        if err := _check_item(item_id):
            return err
        data = world.coupon_view(item_id, ctx.excluded)
        ctx.evidence["get_coupon_observations"] = data
        return _dump(data)

    @tool
    def get_checkout_options(item_id: str) -> str:
        """판매처마다 판매가 → 쿠폰 → 카드 순서로 적용한 최종 결제 예상가와 배송일을 계산해 읽는다."""
        if err := _check_item(item_id):
            return err
        data = world.checkout_options(item_id, ctx.excluded)
        ctx.evidence["get_checkout_options"] = data
        return _dump(data)

    @tool
    def get_previous_alerts(item_id: str) -> str:
        """이 물건에 지난번에 보낸 알림(가격 · 판매처 · 근거 쿠폰)과 오늘 보낸 알림 열쇠를 읽는다."""
        if err := _check_item(item_id):
            return err
        data = {"previous_alert": world.state["alerts"].get(item_id),
                "sent_keys_today": [k for k in world.state["sent_keys"]
                                    if k.startswith(item_id) and k.endswith(world.now.date().isoformat())]}
        ctx.evidence["get_previous_alerts"] = data
        return _dump(data)

    @tool
    def get_user_profile() -> str:
        """사용자 프로필(선호 lowest_price/fast_delivery · 예산 상한 · 보유 카드 · 허용 판매처)을 읽는다."""
        data = dict(world.profile)
        ctx.evidence["get_user_profile"] = data
        return _dump(data)

    @tool
    def get_rejection_history(item_id: str) -> str:
        """사용자가 이전에 승인을 거절한 사유와 억제 기간 · 제안 목표가를 읽는다."""
        if err := _check_item(item_id):
            return err
        data = {"rejection": world.state["rejections"].get(item_id)}
        ctx.evidence["get_rejection_history"] = data
        return _dump(data)

    @tool(args_schema=PurchaseCard)
    def write_purchase_card(**kwargs) -> str:
        """구매 준비 한 장을 outbox 에 쓴다. 숫자가 읽기 도구 값과 다르면 오류를 돌려준다."""
        card = PurchaseCard(**kwargs).model_dump()
        if err := _check_item(card["item_id"]):
            return err
        options = {o["seller"]: o for o in world.checkout_options(card["item_id"], ctx.excluded)}
        stats = world.price_stats(card["item_id"])
        problems = []
        option = options.get(card["seller"])
        if option is None:
            problems.append(f"판매처 {card['seller']} 는 결제 후보에 없습니다({', '.join(options)}).")
        elif card["final_price"] != option["final_price"]:
            problems.append(f"{card['seller']} 의 최종 결제 예상가는 {option['final_price']} 입니다"
                            f"(받은 값 {card['final_price']}).")
        if card["usual_price_90d"] != stats["usual_price_90d"]:
            problems.append(f"90일 평소가는 {stats['usual_price_90d']} 입니다.")
        if card["all_time_low"] != stats["all_time_low"]:
            problems.append(f"역대 최저는 {stats['all_time_low']} 입니다.")
        if ctx.gate.mode == "correction" and not card.get("correction_note"):
            problems.append("정정 판단이므로 correction_note 를 채워야 합니다.")
        if problems:
            return "오류: 카드를 쓰지 않았습니다. " + " ".join(problems)
        card["steps"] = option["steps"]
        card["delivery_days"] = option["delivery_days"]
        card["coupons_used"] = option["coupons_used"]
        card["mode"] = ctx.gate.mode
        ctx.card = card
        ctx.outbox.mkdir(parents=True, exist_ok=True)
        md = ctx.outbox / f"{ctx.file_stem()}-card.md"
        md.write_text(_render_card(card, option, stats, ctx.gate.mode), encoding="utf-8")
        js = ctx.outbox / f"{ctx.file_stem()}-card.json"
        js.write_text(_dump(card), encoding="utf-8")
        ctx.written += [str(md), str(js)]
        return f"카드를 썼습니다: {md.name}"

    @tool
    def register_sale_end_ics(item_id: str, title: str, sale_end_date: str) -> str:
        """[사람 승인 필요] 세일 · 쿠폰 종료일을 캘린더 파일(.ics)로 등록한다. 실제 캘린더에는 넣지 않고 outbox 에 남긴다."""
        if err := _check_item(item_id):
            return err
        day = sale_end_date.replace("-", "")
        uid = f"{ctx.file_stem()}-sale-end@purchase-agent.local"
        ics = "\r\n".join([
            "BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//purchase-agent//KO", "BEGIN:VEVENT",
            f"UID:{uid}", f"DTSTAMP:{world.now:%Y%m%dT%H%M%S}",
            f"DTSTART;VALUE=DATE:{day}", f"SUMMARY:{title}", "END:VEVENT", "END:VCALENDAR", "",
        ])
        ctx.outbox.mkdir(parents=True, exist_ok=True)
        path = ctx.outbox / f"{ctx.file_stem()}-sale-end.ics"
        path.write_text(ics, encoding="utf-8")
        ctx.written.append(str(path))
        return f"등록 파일을 남겼습니다: {path.name}"

    @tool
    def send_family_message(recipient: str, message: str) -> str:
        """[사람 승인 필요] 가족에게 구매 상의 메시지를 보낸다. 실제로 보내지 않고 outbox 에 남긴다."""
        ctx.outbox.mkdir(parents=True, exist_ok=True)
        path = ctx.outbox / f"{ctx.file_stem()}-family-message.txt"
        path.write_text(f"받는 사람: {recipient}\n(실제 발송하지 않음 · 승인 기록용 파일)\n\n{message}\n",
                        encoding="utf-8")
        ctx.written.append(str(path))
        return f"메시지 파일을 남겼습니다: {path.name}"

    return [get_price_stats, get_coupon_observations, get_checkout_options, get_previous_alerts,
            get_user_profile, get_rejection_history, write_purchase_card, register_sale_end_ics,
            send_family_message]
