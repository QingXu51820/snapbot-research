"""Deterministic isolation for training, validation, promotion and exam."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping


def _deck_tuple(deck: Iterable[str]) -> tuple[str, ...]:
    return tuple(str(card) for card in deck)


@dataclass(frozen=True)
class BenchmarkSplit:
    """The identity of one evaluation tier."""

    name: str
    seeds: tuple[int, ...] = ()
    opponent_keys: tuple[str, ...] = ()
    decks: tuple[tuple[str, ...], ...] = ()
    location_cohorts: tuple[str, ...] = ()
    location_holdout_claimed: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "seeds": list(self.seeds),
            "opponent_keys": list(self.opponent_keys),
            "decks": [list(deck) for deck in self.decks],
            "location_cohorts": list(self.location_cohorts),
            "location_holdout_claimed": self.location_holdout_claimed,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "BenchmarkSplit":
        holdout = payload.get("location_holdout_claimed", False)
        if not isinstance(holdout, bool):
            raise ValueError("location_holdout_claimed must be a boolean")
        return cls(
            name=str(payload["name"]),
            seeds=tuple(int(seed) for seed in payload.get("seeds") or ()),
            opponent_keys=tuple(
                str(key) for key in payload.get("opponent_keys") or ()
            ),
            decks=tuple(
                _deck_tuple(deck)
                for deck in payload.get("decks") or ()
            ),
            location_cohorts=tuple(
                str(location)
                for location in payload.get("location_cohorts") or ()
            ),
            location_holdout_claimed=holdout,
        )


@dataclass(frozen=True)
class ControlledDeckExposure:
    """A declared, restricted training-to-exam deck reuse."""

    deck: tuple[str, ...]
    training_policy_family: str
    exam_policy_family: str
    training_seeds: tuple[int, ...] = ()
    exam_seeds: tuple[int, ...] = ()


def resolve_exam_seeds(
    *,
    validation_seed: int,
    promotion_seeds: Iterable[int] = (),
    configured: Iterable[int] = (),
) -> tuple[int, ...]:
    configured = tuple(int(seed) for seed in configured)
    if configured:
        return configured
    occupied = {validation_seed, *tuple(int(seed) for seed in promotion_seeds)}
    seeds: list[int] = []
    candidate = max(occupied, default=validation_seed) + 1
    while len(seeds) < 4:
        if candidate not in occupied:
            seeds.append(candidate)
        candidate += 1
    return tuple(seeds)


def _overlap_blocks(
    label: str,
    left: set,
    right: set,
    blockers: list[str],
) -> None:
    for value in sorted(left & right):
        blockers.append(f"{label} overlap: {value}")


def _allowed_controlled_deck(
    deck: tuple[str, ...],
    exposures: Iterable[ControlledDeckExposure],
) -> bool:
    for exposure in exposures:
        if _deck_tuple(exposure.deck) != deck:
            continue
        if exposure.training_policy_family == exposure.exam_policy_family:
            continue
        if set(exposure.training_seeds) & set(exposure.exam_seeds):
            continue
        return True
    return False


def benchmark_split_blockers(
    *,
    training_keys: Iterable[str] = (),
    validation_keys: Iterable[str] = (),
    promotion_keys: Iterable[str] = (),
    exam_keys: Iterable[str] = (),
    training_decks: Iterable[Iterable[str]] = (),
    validation_decks: Iterable[Iterable[str]] = (),
    promotion_decks: Iterable[Iterable[str]] = (),
    exam_decks: Iterable[Iterable[str]] = (),
    training_seeds: Iterable[int] = (),
    validation_seeds: Iterable[int] = (),
    promotion_seeds: Iterable[int] = (),
    exam_seeds: Iterable[int] = (),
    training_location_cohorts: Iterable[str] = (),
    validation_location_cohorts: Iterable[str] = (),
    promotion_location_cohorts: Iterable[str] = (),
    exam_location_cohorts: Iterable[str] = (),
    controlled_deck_exposures: Iterable[ControlledDeckExposure] = (),
) -> list[str]:
    training_keys = set(str(key) for key in training_keys)
    validation_keys = set(str(key) for key in validation_keys)
    promotion_keys = set(str(key) for key in promotion_keys)
    exam_keys = set(str(key) for key in exam_keys)

    training_decks = {_deck_tuple(deck) for deck in training_decks}
    validation_decks = {_deck_tuple(deck) for deck in validation_decks}
    promotion_decks = {_deck_tuple(deck) for deck in promotion_decks}
    exam_decks = {_deck_tuple(deck) for deck in exam_decks}

    training_seeds = {int(seed) for seed in training_seeds}
    validation_seeds = {int(seed) for seed in validation_seeds}
    promotion_seeds = {int(seed) for seed in promotion_seeds}
    exam_seeds = {int(seed) for seed in exam_seeds}

    training_locations = set(str(item) for item in training_location_cohorts)
    validation_locations = set(
        str(item) for item in validation_location_cohorts
    )
    promotion_locations = set(str(item) for item in promotion_location_cohorts)
    exam_locations = set(str(item) for item in exam_location_cohorts)

    blockers: list[str] = []

    _overlap_blocks("training/validation opponent", training_keys, validation_keys, blockers)
    _overlap_blocks("training/promotion opponent", training_keys, promotion_keys, blockers)
    _overlap_blocks("training/exam opponent", training_keys, exam_keys, blockers)
    _overlap_blocks("validation/exam opponent", validation_keys, exam_keys, blockers)
    _overlap_blocks("promotion/exam opponent", promotion_keys, exam_keys, blockers)

    for deck in sorted(training_decks & validation_decks):
        blockers.append(f"training/validation deck overlap: {sorted(deck)}")
    for deck in sorted(training_decks & promotion_decks):
        blockers.append(f"training/promotion deck overlap: {sorted(deck)}")
    for deck in sorted(validation_decks & exam_decks):
        blockers.append(f"validation/exam deck overlap: {sorted(deck)}")
    for deck in sorted(promotion_decks & exam_decks):
        blockers.append(f"promotion/exam deck overlap: {sorted(deck)}")

    controlled_exposures = tuple(controlled_deck_exposures)
    for deck in sorted(training_decks & exam_decks):
        if not _allowed_controlled_deck(deck, controlled_exposures):
            blockers.append(f"training/exam deck overlap: {sorted(deck)}")

    _overlap_blocks("training/validation seed", training_seeds, validation_seeds, blockers)
    _overlap_blocks("training/promotion seed", training_seeds, promotion_seeds, blockers)
    _overlap_blocks("training/exam seed", training_seeds, exam_seeds, blockers)
    _overlap_blocks("validation/promotion seed", validation_seeds, promotion_seeds, blockers)
    _overlap_blocks("validation/exam seed", validation_seeds, exam_seeds, blockers)
    _overlap_blocks("promotion/exam seed", promotion_seeds, exam_seeds, blockers)

    _overlap_blocks(
        "training/validation location cohort",
        training_locations,
        validation_locations,
        blockers,
    )
    _overlap_blocks(
        "training/promotion location cohort",
        training_locations,
        promotion_locations,
        blockers,
    )
    _overlap_blocks(
        "training/exam location cohort",
        training_locations,
        exam_locations,
        blockers,
    )
    _overlap_blocks(
        "validation/exam location cohort",
        validation_locations,
        exam_locations,
        blockers,
    )
    _overlap_blocks(
        "promotion/exam location cohort",
        promotion_locations,
        exam_locations,
        blockers,
    )

    return blockers


def write_split_manifests(
    output_dir: Path,
    splits: Mapping[str, BenchmarkSplit],
) -> dict[str, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for key, split in splits.items():
        path = output_dir / f"{split.name}_split.json"
        path.write_text(
            json.dumps(split.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        written[key] = path
    return written
