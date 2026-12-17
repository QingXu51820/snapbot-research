"""Deck-aware opponent library contract for training and evaluation splits."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

OpponentKind = Literal["greedy", "combo", "model", "random"]
OpponentSplit = Literal["train", "validation", "exam"]

_KINDS = {"greedy", "combo", "model", "random"}
_SPLITS = {"train", "validation", "exam"}


@dataclass(frozen=True)
class OpponentSpec:
    """One immutable opponent-library entry."""

    key: str
    kind: OpponentKind
    split: OpponentSplit
    deck: tuple[str, ...]
    checkpoint: Path | None = None
    strategy: Path | None = None
    weight: float = 1.0


@dataclass(frozen=True)
class OpponentLibrary:
    """A validated, immutable opponent library."""

    entries: tuple[OpponentSpec, ...]

    @classmethod
    def load(cls, path: Path) -> "OpponentLibrary":
        path = Path(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("version") != 1:
            raise ValueError("opponent library version must be 1")
        if not isinstance(payload.get("entries"), list) or not payload["entries"]:
            raise ValueError("opponent library entries must be a non-empty list")

        entries: list[OpponentSpec] = []
        seen_keys: set[str] = set()
        checkpoint_splits: dict[Path, set[str]] = {}

        for raw in payload["entries"]:
            if not isinstance(raw, dict):
                raise ValueError("opponent library entry must be an object")

            key = str(raw.get("key") or "").strip()
            if not key:
                raise ValueError("opponent key must not be empty")
            if key in seen_keys:
                raise ValueError(f"duplicate opponent key: {key}")
            seen_keys.add(key)

            kind = str(raw.get("kind") or "")
            if kind not in _KINDS:
                raise ValueError(f"unknown kind: {kind}")
            split = str(raw.get("split") or "")
            if split not in _SPLITS:
                raise ValueError(f"unknown split: {split}")

            deck_path = _resolve(path, raw.get("deck"))
            if deck_path is None:
                raise ValueError(f"deck not found for opponent: {key}")
            if not deck_path.is_file():
                raise ValueError(f"deck not found: {deck_path}")
            deck = _load_deck(deck_path, key)

            checkpoint = _resolve(path, raw.get("checkpoint"))
            if checkpoint is not None and not checkpoint.is_file():
                raise ValueError(f"checkpoint not found: {checkpoint}")
            if kind == "model" and checkpoint is None:
                raise ValueError(f"model opponent requires a checkpoint: {key}")

            strategy = _resolve(path, raw.get("strategy"))
            if strategy is not None and not strategy.is_file():
                raise ValueError(f"strategy not found: {strategy}")
            if kind == "combo" and strategy is None:
                raise ValueError(f"combo opponent requires a strategy: {key}")

            weight = float(raw.get("weight", 1.0))
            if weight <= 0:
                raise ValueError("weight must be positive")

            if checkpoint is not None:
                checkpoint_splits.setdefault(checkpoint, set()).add(split)

            entries.append(
                OpponentSpec(
                    key=key,
                    kind=kind,
                    split=split,
                    deck=deck,
                    checkpoint=checkpoint,
                    strategy=strategy,
                    weight=weight,
                )
            )

        for checkpoint, splits in checkpoint_splits.items():
            if "exam" in splits and (splits - {"exam"}):
                raise ValueError(
                    f"exam checkpoint also used outside exam split: {checkpoint}"
                )

        return cls(entries=tuple(entries))

    def by_split(self, split: str) -> tuple[OpponentSpec, ...]:
        return tuple(item for item in self.entries if item.split == split)


def opponent_library_evidence_blockers(library: OpponentLibrary) -> list[str]:
    """Reject an evidence library whose train split is only scripted."""
    train = library.by_split("train")
    if not train:
        return ["opponent library has no train split"]
    if not any(entry.kind in {"model", "combo"} for entry in train):
        return [
            "opponent library train split has no non-scripted calibrated opponent"
        ]
    return []


def _resolve(manifest: Path, value: object) -> Path | None:
    if value in (None, ""):
        return None
    if not isinstance(value, (str, bytes)):
        raise ValueError("opponent path values must be strings")
    candidate = Path(str(value))
    if not candidate.is_absolute():
        candidate = manifest.parent / candidate
    return candidate.resolve()


def _load_deck(path: Path, key: str) -> tuple[str, ...]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"unable to read opponent deck {path}") from error
    cards = payload.get("card_def_ids")
    if not isinstance(cards, list):
        raise ValueError(f"opponent deck {path} has no card_def_ids list")
    deck = tuple(str(card) for card in cards)
    if len(deck) != 12 or len(set(deck)) != 12:
        raise ValueError(
            f"opponent deck {path} must contain 12 unique cards"
        )
    if any(not card for card in deck):
        raise ValueError(f"opponent deck {path} contains an empty card id")
    return deck
