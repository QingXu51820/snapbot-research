"""Loads the card/location DSL and answers coverage questions."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping

from snapbot.paths import CARD_DATA_DIR, PROJECT_ROOT

DATA_DIR = Path(__file__).resolve().parent / "data"

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def normalise_id(value: str) -> str:
    """Normalise a card/location identifier so aliases resolve to one key."""

    return _NON_ALNUM.sub("", value.lower())


@dataclass(frozen=True)
class CardSpec:
    card_def_id: str
    name: str
    cost: int
    power: int
    series: str
    text: str = ""
    keywords: tuple[str, ...] = ()
    triggers: tuple[Mapping[str, Any], ...] = ()
    statics: tuple[Mapping[str, Any], ...] = ()
    aliases: tuple[str, ...] = ()
    token: bool = False

    @property
    def key(self) -> str:
        return normalise_id(self.card_def_id)

    def has_keyword(self, keyword: str) -> bool:
        return keyword in self.keywords


@dataclass(frozen=True)
class LocationSpec:
    def_id: str
    name: str
    text: str = ""
    effects: tuple[Mapping[str, Any], ...] = ()
    aliases: tuple[str, ...] = ()

    @property
    def key(self) -> str:
        return normalise_id(self.def_id)


@dataclass
class Registry:
    cards: dict[str, CardSpec] = field(default_factory=dict)
    locations: dict[str, LocationSpec] = field(default_factory=dict)
    _card_aliases: dict[str, str] = field(default_factory=dict)
    _location_aliases: dict[str, str] = field(default_factory=dict)

    # -- lookup ---------------------------------------------------------
    def card(self, def_id: str) -> CardSpec:
        key = normalise_id(def_id)
        if key in self.cards:
            return self.cards[key]
        if key in self._card_aliases:
            return self.cards[self._card_aliases[key]]
        raise KeyError(f"unknown card definition: {def_id!r}")

    def try_card(self, def_id: str) -> CardSpec | None:
        try:
            return self.card(def_id)
        except KeyError:
            return None

    def location(self, def_id: str) -> LocationSpec:
        key = normalise_id(def_id)
        if key in self.locations:
            return self.locations[key]
        if key in self._location_aliases:
            return self.locations[self._location_aliases[key]]
        raise KeyError(f"unknown location definition: {def_id!r}")

    # -- loading --------------------------------------------------------
    @staticmethod
    def from_json(cards: Iterable[Mapping[str, Any]], locations: Iterable[Mapping[str, Any]]) -> "Registry":
        registry = Registry()
        for raw in cards:
            spec = CardSpec(
                card_def_id=str(raw["card_def_id"]),
                name=str(raw.get("name", raw["card_def_id"])),
                cost=int(raw.get("cost", 0)),
                power=int(raw.get("power", 0)),
                series=str(raw.get("series", "")),
                text=str(raw.get("text", "")),
                keywords=tuple(raw.get("keywords", ())),
                triggers=tuple(raw.get("triggers", ())),
                statics=tuple(raw.get("statics", ())),
                aliases=tuple(raw.get("aliases", ())),
                token=bool(raw.get("token", False)),
            )
            registry.cards[spec.key] = spec
            for alias in (spec.card_def_id, spec.name, *spec.aliases):
                registry._card_aliases[normalise_id(alias)] = spec.key
        for raw in locations:
            spec = LocationSpec(
                def_id=str(raw["def_id"]),
                name=str(raw.get("name", raw["def_id"])),
                text=str(raw.get("text", "")),
                effects=tuple(raw.get("effects", ())),
                aliases=tuple(raw.get("aliases", ())),
            )
            registry.locations[spec.key] = spec
            for alias in (spec.def_id, spec.name, *spec.aliases):
                registry._location_aliases[normalise_id(alias)] = spec.key
        return registry

    @staticmethod
    def load(
        cards_path: Path | None = None,
        locations_path: Path | None = None,
    ) -> "Registry":
        cards_path = cards_path or (DATA_DIR / "implemented.json")
        locations_path = locations_path or (DATA_DIR / "locations.json")
        cards = json.loads(Path(cards_path).read_text(encoding="utf-8"))
        locations = json.loads(Path(locations_path).read_text(encoding="utf-8"))
        return Registry.from_json(cards, locations)


@lru_cache(maxsize=1)
def default_registry() -> Registry:
    return Registry.load()


def _community_cards_path() -> Path:
    return CARD_DATA_DIR / "community_cards.json"


def coverage_report(registry: Registry | None = None) -> dict[str, Any]:
    """How much of the live card pool the engine can execute.

    Uses the community catalogue when it has been fetched with
    ``tools/fetch_data.py``; otherwise reports only the local catalogue.
    """

    registry = registry or default_registry()
    report: dict[str, Any] = {
        "implemented_cards": len([c for c in registry.cards.values() if not c.token]),
        "tokens": len([c for c in registry.cards.values() if c.token]),
        "implemented_locations": len(registry.locations),
        "by_series": {},
        "missing_by_series": {},
    }
    for spec in registry.cards.values():
        if spec.token:
            continue
        bucket = report["by_series"].setdefault(spec.series or "unknown", {"implemented": 0})
        bucket["implemented"] += 1

    community_path = _community_cards_path()
    if community_path.exists():
        community = json.loads(community_path.read_text(encoding="utf-8"))
        total: dict[str, int] = {}
        missing: dict[str, list[str]] = {}
        for raw in community:
            if not raw.get("released", False):
                continue
            series = str(raw.get("series", "unknown"))
            total[series] = total.get(series, 0) + 1
            if registry.try_card(str(raw.get("name", ""))) is None:
                missing.setdefault(series, []).append(str(raw.get("name")))
        report["released_cards"] = sum(total.values())
        report["total_by_series"] = total
        report["missing_by_series"] = {k: sorted(v) for k, v in sorted(missing.items())}
        implemented = report["implemented_cards"]
        report["coverage_ratio"] = round(implemented / max(1, sum(total.values())), 4)
    return report


def repo_data_dir() -> Path:
    return PROJECT_ROOT / "data"
