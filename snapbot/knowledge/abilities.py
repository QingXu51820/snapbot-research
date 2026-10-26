"""Deterministic card-ability feature extraction."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping


_TAG_RE = re.compile(r"<[^>]+>")
_EVENTS = {
    "on_reveal": r"\bon reveal\b",
    "ongoing": r"\bongoing\b",
    "activate": r"\bactivate\b",
    "discarded": r"\bwhen (?:this is|you) discard|\bdiscarded\b",
    "destroyed": r"\b(?:when|if).{0,40}destroyed\b|\bdestroyed\b",
    "moved": r"\b(?:when|after).{0,40}moved\b",
    "played": r"\bwhen you play\b",
    "end_of_turn": r"\bend of turn\b",
    "game_start": r"\bstart of game\b|\bgame start\b",
}
_EFFECTS = (
    "destroy",
    "discard",
    "move",
    "add",
    "draw",
    "copy",
    "return",
    "double",
    "set",
    "cost",
    "power",
    "energy",
    "fill",
    "shuffle",
    "steal",
    "merge",
    "resurrect",
)
_TARGETS = (
    "here",
    "hand",
    "deck",
    "location",
    "enemy",
    "opponent",
    "other",
    "random",
)


@dataclass(frozen=True)
class AbilityRecord:
    def_id: str
    name: str
    cost: int
    power: int
    series: str
    text: str
    events: tuple[str, ...]
    effects: tuple[str, ...]
    targets: tuple[str, ...]
    unresolved: bool = False


def extract_ability(raw: Mapping[str, Any]) -> AbilityRecord:
    text = re.sub(r"\s+", " ", _TAG_RE.sub(" ", str(raw.get("description", "")))).strip()
    lowered = text.lower()
    events = tuple(name for name, pattern in _EVENTS.items() if re.search(pattern, lowered))
    effects = tuple(
        word for word in _EFFECTS if re.search(rf"\b{re.escape(word)}", lowered)
    )
    targets = tuple(word for word in _TARGETS if re.search(rf"\b{word}\b", lowered))
    return AbilityRecord(
        def_id=str(raw["defId"]),
        name=str(raw["name"]),
        cost=int(raw.get("cost", 0)),
        power=int(raw.get("power", 0)),
        series=str(raw.get("series", "")),
        text=text,
        events=events,
        effects=effects,
        targets=targets,
        unresolved=not bool(events or effects),
    )


class AbilityIndex:
    def __init__(self, records: Mapping[str, AbilityRecord]):
        self.records = dict(records)

    @staticmethod
    def from_records(records: Iterable[Mapping[str, Any]]) -> "AbilityIndex":
        parsed = [extract_ability(raw) for raw in records]
        return AbilityIndex({record.def_id: record for record in parsed})

    @staticmethod
    def from_snapshot(snapshot) -> "AbilityIndex":
        return AbilityIndex.from_records(snapshot.cards("en"))

    def get(self, def_id: str) -> AbilityRecord | None:
        return self.records.get(def_id)
