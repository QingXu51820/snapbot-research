"""Name matching and verified pinning for the Card shop."""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import json
import re
import time
from pathlib import Path
from typing import Any, Callable, Iterable


def _words(card_def_id: str) -> str:
    value = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", card_def_id)
    return " ".join(value.replace("_", " ").split())


def _alias(value: str) -> str:
    return re.sub(r"[\s·•:：\-_/()（）]+", "", value).casefold()


@dataclass(frozen=True)
class CardNameDictionary:
    glossary: dict[str, str]

    @classmethod
    def load(cls, path: Path) -> "CardNameDictionary":
        payload = json.loads(
            Path(path).read_text(encoding="utf-8-sig")
        )
        values: dict[str, str] = {}
        for section in ("glossary", "game_terms"):
            raw = payload.get(section)
            if isinstance(raw, dict):
                values.update(
                    {
                        str(key): str(value)
                        for key, value in raw.items()
                        if str(key).strip() and str(value).strip()
                    }
                )
        return cls(values)

    def aliases(self, card_def_id: str) -> set[str]:
        english = _words(card_def_id)
        result = {_alias(card_def_id), _alias(english)}
        folded = english.casefold()
        exact = [
            (key, value)
            for key, value in self.glossary.items()
            if key.casefold() == folded
        ]
        related = [
            (key, value)
            for key, value in self.glossary.items()
            if key.casefold().startswith(folded + " ")
        ]
        for _key, chinese in exact:
            result.add(_alias(chinese))
            base = chinese.split(" - ", 1)[0].strip()
            if base:
                result.add(_alias(base))
        chinese_values = [
            value.split(" - ", 1)[0].strip()
            for _key, value in related
            if value.strip()
        ]
        if not exact and chinese_values:
            prefix = chinese_values[0]
            for value in chinese_values[1:]:
                while not value.startswith(prefix) and prefix:
                    prefix = prefix[:-1]
            prefix = prefix.rstrip("：: -")
            if prefix:
                result.add(_alias(prefix))
        return {value for value in result if value}

    def display_name(self, card_def_id: str) -> str:
        english = _words(card_def_id)
        folded = english.casefold()
        exact = next(
            (
                chinese
                for key, chinese in self.glossary.items()
                if key.casefold() == folded
            ),
            "",
        )
        if exact:
            return exact.split(" - ", 1)[0].strip()
        related = [
            value.split(" - ", 1)[0].strip()
            for key, value in self.glossary.items()
            if key.casefold().startswith(folded + " ") and value.strip()
        ]
        if related:
            prefix = related[0]
            for value in related[1:]:
                while not value.startswith(prefix) and prefix:
                    prefix = prefix[:-1]
            prefix = prefix.rstrip("：: -")
            if prefix:
                return prefix
        return english

    def match(
        self,
        offers: Iterable[dict[str, Any]],
        requested: Iterable[str],
    ) -> tuple[list[dict[str, Any]], list[str]]:
        card_offers = [
            offer
            for offer in offers
            if offer.get("card_def_id")
            and offer.get("card_def_id") != "None"
        ]
        matched: list[dict[str, Any]] = []
        problems: list[str] = []
        for raw_name in requested:
            name = raw_name.strip()
            if not name:
                continue
            wanted = _alias(name)
            hits = [
                offer
                for offer in card_offers
                if wanted in self.aliases(str(offer["card_def_id"]))
            ]
            # Identical variants of the same base card are one request.
            by_card = {
                str(offer["card_def_id"]): offer for offer in hits
            }
            if not by_card:
                problems.append(f"未在当前 Card 商店找到：{name}")
                continue
            if len(by_card) > 1:
                choices = "、".join(sorted(by_card))
                problems.append(f"{name} 对应多张卡：{choices}")
                continue
            offer = next(iter(by_card.values()))
            if offer not in matched:
                matched.append(offer)
        return matched, problems

    def suggestions(
        self,
        offers: Iterable[dict[str, Any]],
        query: str,
        *,
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        wanted = _alias(query)
        if not wanted:
            return []
        scored: list[dict[str, Any]] = []
        for offer in offers:
            card_id = str(offer.get("card_def_id") or "")
            if not card_id or card_id == "None":
                continue
            best_score = 0.0
            best_alias = ""
            for alias in self.aliases(card_id):
                if alias == wanted:
                    score = 1.0
                elif alias.startswith(wanted):
                    score = 0.95
                elif wanted in alias:
                    score = 0.90
                else:
                    score = SequenceMatcher(None, wanted, alias).ratio()
                if score > best_score:
                    best_score, best_alias = score, alias
            if best_score >= 0.55:
                scored.append(
                    {
                        "score": round(best_score, 3),
                        "card_def_id": card_id,
                        "art_variant_id": offer.get("art_variant_id"),
                        "matched_alias": best_alias,
                        "display_name": self.display_name(card_id),
                        "is_pinned": bool(
                            offer.get("is_pinned")
                            or offer.get("frozen")
                        ),
                    }
                )
        scored.sort(key=lambda item: (-item["score"], item["card_def_id"]))
        return scored[: max(1, int(limit))]


def catalog_offers() -> list[dict[str, Any]]:
    from snapbot.cards import default_registry

    registry = default_registry()
    return [
        {
            "card_def_id": spec.card_def_id,
            "art_variant_id": "None",
            "display_name": spec.name,
        }
        for key in registry.cards
        if (spec := registry.card(key)) is not None
        and spec.kind == "character"
        and spec.released
    ]


@dataclass(frozen=True)
class LockResult:
    locked: tuple[str, ...]
    already_pinned: tuple[str, ...]
    problems: tuple[str, ...]


def pin_requested_cards(
    bridge,
    dictionary: CardNameDictionary,
    requested: Iterable[str],
    *,
    sleep: Callable[[float], None] = time.sleep,
    timeout: float = 5.0,
) -> LockResult:
    offers = [
        offer
        for offer in bridge.card_shop_offers()
        if offer.get("art_variant_id") in {"", "None", None}
    ]
    matched, problems = dictionary.match(offers, requested)
    locked: list[str] = []
    already: list[str] = []
    for offer in matched:
        label = (
            f"{offer['card_def_id']}"
            + (
                f" / {offer['art_variant_id']}"
                if offer.get("art_variant_id") not in {"", "None", None}
                else ""
            )
        )
        if bool(offer.get("is_pinned") or offer.get("frozen")):
            already.append(label)
            continue
        if not offer.get("is_pinnable"):
            problems.append(f"该报价不可锁定：{label}")
            continue
        button_id = int(offer.get("pin_button_id") or 0)
        if button_id <= 0:
            problems.append(f"没有可用锁定按钮：{label}")
            continue
        bridge.click(button_id)
        deadline = time.monotonic() + timeout
        confirmed = False
        while time.monotonic() < deadline:
            sleep(0.25)
            refreshed = bridge.card_shop_offers()
            current = next(
                (
                    item
                    for item in refreshed
                    if item.get("item_state_guid")
                    == offer.get("item_state_guid")
                ),
                None,
            )
            if current is not None and bool(
                current.get("is_pinned") or current.get("frozen")
            ):
                confirmed = True
                break
        if confirmed:
            locked.append(label)
        else:
            problems.append(f"点击后未确认锁定成功：{label}")
    return LockResult(tuple(locked), tuple(already), tuple(problems))
