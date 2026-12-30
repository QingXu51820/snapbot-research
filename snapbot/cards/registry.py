"""Loads the card/location DSL and answers coverage questions."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Mapping

from snapbot.paths import CARD_DATA_DIR, PROJECT_ROOT

if TYPE_CHECKING:
    from snapbot.catalog.models import CatalogSnapshot

DATA_DIR = Path(__file__).resolve().parent / "data"

_NON_ALNUM = re.compile(r"[^a-z0-9]+")

_CLIENT_GENERATED_CARD_IDS = (
    "Tiger",
    "EvolvedWasp",
    "EvolvedShocker",
    "EvolvedMistyKnight",
    "EvolvedCyclops",
    "EvolvedTheThing",
    "EvolvedHulk",
    "EvolvedAbomination",
    "Chimichanga",
    "Djinn",
    "DoomGuard",
    "Monster",
    "Ninja",
    "PizzaSlice",
    "Raptor",
    "Symbiote",
)


def infer_card_keywords(text: str) -> tuple[str, ...]:
    """Infer executable keyword headers without matching prose references."""

    lowered = (text or "").casefold()
    return tuple(
        keyword
        for keyword, pattern in (
            ("ongoing", r"\bongoing\s*:"),
            ("on_reveal", r"\bon reveal(?:\s+and\b[^:.]*)?\s*:"),
            ("activate", r"\bactivate\s*:"),
            ("end_of_turn", r"\bend of turn\s*:"),
        )
        if re.search(pattern, lowered)
    )


def normalise_id(value: str) -> str:
    """Normalise a card/location identifier so aliases resolve to one key."""

    return _NON_ALNUM.sub("", value.lower())


def location_lane_capacity(
    registry: "Registry | None",
    def_id: str,
    *,
    default: int = 4,
) -> int:
    """Return the effective per-side card capacity for a location."""

    capacity = max(0, int(default))
    if registry is None or not def_id:
        return capacity
    spec = registry.try_location(def_id)
    if spec is None:
        return capacity
    for effect in spec.effects:
        if (
            isinstance(effect, Mapping)
            and str(effect.get("op", "")) == "location_capacity"
            and not effect.get("condition")
        ):
            try:
                capacity = min(
                    capacity,
                    int(effect.get("amount", capacity)),
                )
            except (TypeError, ValueError):
                continue
    return max(0, capacity)


@dataclass(frozen=True)
class CardSpec:
    card_def_id: str
    name: str
    kind: str
    cost: int
    power: int
    series: str
    text: str = ""
    keywords: tuple[str, ...] = ()
    triggers: tuple[Mapping[str, Any], ...] = ()
    statics: tuple[Mapping[str, Any], ...] = ()
    aliases: tuple[str, ...] = ()
    token: bool = False
    source_hash: str = ""
    test_refs: tuple[str, ...] = ()
    released: bool = True
    ranked_legal: bool = True
    release_timestamps: tuple[float, ...] = ()
    card_type: str = ""

    def __post_init__(self) -> None:
        inferred = infer_card_keywords(self.text)
        merged = tuple(dict.fromkeys((*self.keywords, *inferred)))
        if merged != self.keywords:
            object.__setattr__(self, "keywords", merged)

    @property
    def key(self) -> str:
        return normalise_id(self.card_def_id)

    def has_keyword(self, keyword: str) -> bool:
        return keyword in self.keywords

    @property
    def is_character(self) -> bool:
        return self.card_type == "character" or (
            not self.card_type and self.kind == "character"
        )

    @property
    def is_skill(self) -> bool:
        return self.card_type == "skill" or (
            not self.card_type and self.kind == "skill"
        )

    @property
    def card_class(self) -> str:
        return self.card_type or self.kind


@dataclass(frozen=True)
class LocationSpec:
    def_id: str
    name: str
    text: str = ""
    effects: tuple[Mapping[str, Any], ...] = ()
    aliases: tuple[str, ...] = ()
    source_hash: str = ""
    test_refs: tuple[str, ...] = ()
    released: bool = True
    ranked_legal: bool = True

    @property
    def key(self) -> str:
        return normalise_id(self.def_id)


@dataclass
class Registry:
    cards: dict[str, CardSpec] = field(default_factory=dict)
    locations: dict[str, LocationSpec] = field(default_factory=dict)
    _card_aliases: dict[str, str] = field(default_factory=dict)
    _location_aliases: dict[str, str] = field(default_factory=dict)
    _card_def_keys: dict[str, str] = field(default_factory=dict)
    _location_def_keys: dict[str, str] = field(default_factory=dict)

    # -- lookup ---------------------------------------------------------
    def card(self, def_id: str) -> CardSpec:
        if def_id in self._card_def_keys:
            return self.cards[self._card_def_keys[def_id]]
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
        if def_id in self._location_def_keys:
            return self.locations[self._location_def_keys[def_id]]
        key = normalise_id(def_id)
        if key in self.locations:
            return self.locations[key]
        if key in self._location_aliases:
            return self.locations[self._location_aliases[key]]
        raise KeyError(f"unknown location definition: {def_id!r}")

    def try_location(self, def_id: str) -> LocationSpec | None:
        try:
            return self.location(def_id)
        except KeyError:
            return None

    # -- loading --------------------------------------------------------
    @staticmethod
    def from_json(cards: Iterable[Mapping[str, Any]], locations: Iterable[Mapping[str, Any]]) -> "Registry":
        registry = Registry()
        for raw in cards:
            spec = CardSpec(
                card_def_id=str(raw["card_def_id"]),
                name=str(raw.get("name", raw["card_def_id"])),
                kind=str(raw.get("kind", "character")),
                cost=int(raw.get("cost", 0)),
                power=int(raw.get("power", 0)),
                series=str(raw.get("series", "")),
                text=str(raw.get("text", "")),
                keywords=tuple(raw.get("keywords", ())),
                triggers=tuple(raw.get("triggers", ())),
                statics=tuple(raw.get("statics", ())),
                aliases=tuple(raw.get("aliases", ())),
                token=bool(raw.get("token", False)),
                release_timestamps=tuple(
                    float(value)
                    for value in raw.get("release_timestamps", ())
                ),
                card_type=str(raw.get("card_type") or ""),
            )
            storage_key = spec.key
            if storage_key in registry.cards:
                storage_key = spec.card_def_id
            registry.cards[storage_key] = spec
            registry._card_def_keys[spec.card_def_id] = storage_key
            for alias in (spec.card_def_id, spec.name, *spec.aliases):
                registry._card_aliases.setdefault(
                    normalise_id(alias), storage_key
                )
        for raw in locations:
            spec = LocationSpec(
                def_id=str(raw["def_id"]),
                name=str(raw.get("name", raw["def_id"])),
                text=str(raw.get("text", "")),
                effects=tuple(raw.get("effects", ())),
                aliases=tuple(raw.get("aliases", ())),
            )
            storage_key = spec.key
            if storage_key in registry.locations:
                storage_key = spec.def_id
            registry.locations[storage_key] = spec
            registry._location_def_keys[spec.def_id] = storage_key
            for alias in (spec.def_id, spec.name, *spec.aliases):
                registry._location_aliases.setdefault(
                    normalise_id(alias), storage_key
                )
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

    @staticmethod
    def from_snapshot(snapshot: "CatalogSnapshot") -> "Registry":
        records = {
            str(record.get("def_id")): record
            for record in snapshot.resources.get("ranked_entities", ())
        }
        manifest = {
            str(entity.get("def_id")): entity
            for entity in (snapshot.compiled_manifest or {}).get("entities", ())
        }
        registry = Registry()
        for def_id, record in records.items():
            compiled = manifest.get(def_id)
            if not compiled or not compiled.get("effects") or not compiled.get("test_refs"):
                continue
            kind = str(record.get("kind") or "character")
            test_refs = tuple(str(ref) for ref in compiled.get("test_refs") or ())
            if kind == "location":
                effects: list[Mapping[str, Any]] = []
                for item in compiled.get("effects") or ():
                    if "effects" in item:
                        effects.extend(item.get("effects") or ())
                    elif "op" in item:
                        effects.append(item)
                spec = LocationSpec(
                    def_id=def_id,
                    name=str(record.get("name") or def_id),
                    text=str(record.get("text") or ""),
                    effects=tuple(effects),
                    source_hash=str(record.get("source_hash") or ""),
                    test_refs=test_refs,
                    released=bool(record.get("released", True)),
                    ranked_legal=bool(record.get("ranked_legal", True)),
                )
                storage_key = spec.key
                if storage_key in registry.locations:
                    storage_key = spec.def_id
                registry.locations[storage_key] = spec
                registry._location_def_keys[spec.def_id] = storage_key
                registry._location_aliases.setdefault(
                    normalise_id(spec.def_id), storage_key
                )
                registry._location_aliases.setdefault(
                    normalise_id(spec.name), storage_key
                )
                continue

            triggers: list[Mapping[str, Any]] = []
            statics: list[Mapping[str, Any]] = []
            for item in compiled.get("effects") or ():
                triggers.extend(item.get("triggers") or ())
                statics.extend(item.get("statics") or ())
            text = str(record.get("text") or "")
            keywords = infer_card_keywords(text)
            spec = CardSpec(
                card_def_id=def_id,
                name=str(record.get("name") or def_id),
                kind=kind,
                cost=int(record.get("cost") or 0),
                power=int(record.get("power") or 0),
                series=str(record.get("series") or ""),
                text=text,
                keywords=keywords,
                triggers=tuple(triggers),
                statics=tuple(statics),
                token=kind not in ("character", "skill"),
                source_hash=str(record.get("source_hash") or ""),
                test_refs=test_refs,
                released=bool(record.get("released", True)),
                ranked_legal=bool(record.get("ranked_legal", True)),
                release_timestamps=tuple(
                    float(value)
                    for value in record.get("release_timestamps", ())
                ),
                card_type=str(record.get("card_type") or ""),
            )
            storage_key = spec.key
            if storage_key in registry.cards:
                storage_key = spec.card_def_id
            registry.cards[storage_key] = spec
            registry._card_def_keys[spec.card_def_id] = storage_key
            registry._card_aliases.setdefault(
                normalise_id(spec.card_def_id), storage_key
            )
            registry._card_aliases.setdefault(
                normalise_id(spec.name), storage_key
            )
        local = default_registry()
        for def_id in _CLIENT_GENERATED_CARD_IDS:
            if def_id in registry._card_def_keys:
                continue
            spec = local.try_card(def_id)
            if spec is None:
                continue
            storage_key = spec.key
            if storage_key in registry.cards:
                storage_key = spec.card_def_id
            registry.cards[storage_key] = spec
            registry._card_def_keys[spec.card_def_id] = storage_key
            for alias in (spec.card_def_id, spec.name, *spec.aliases):
                registry._card_aliases.setdefault(
                    normalise_id(alias), storage_key
                )
        return registry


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
