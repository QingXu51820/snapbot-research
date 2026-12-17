"""Deck pools for training a policy that is not tied to one fixed deck."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Iterable, Sequence

from snapbot.cards import Registry
from snapbot.meta.snapcomplete import MetaDeck, train_test_split


@dataclass(frozen=True)
class GeneralistDeckPool:
    training_decks: tuple[tuple[str, ...], ...]
    evaluation_decks: tuple[tuple[str, ...], ...]
    training_weights: tuple[float, ...]
    deckable_cards: tuple[str, ...]

    def manifest(self) -> dict[str, object]:
        train_cards = {
            card
            for deck in self.training_decks
            for card in deck
        }
        evaluation_cards = {
            card
            for deck in self.evaluation_decks
            for card in deck
        }
        return {
            "schema_version": 1,
            "deckable_cards": len(self.deckable_cards),
            "training_decks": len(self.training_decks),
            "evaluation_decks": len(self.evaluation_decks),
            "training_card_coverage": len(train_cards),
            "evaluation_card_coverage": len(evaluation_cards),
            "missing_training_cards": sorted(
                set(self.deckable_cards) - train_cards
            ),
            "training_sha256": _deck_pool_digest(
                self.training_decks,
                self.training_weights,
            ),
            "evaluation_sha256": _deck_pool_digest(
                self.evaluation_decks,
            ),
        }


def executable_cards(registry: Registry) -> list[str]:
    """Return stable ids for cards that can legally occupy a 12-card deck."""

    return sorted(
        {
            spec.card_def_id
            for spec in registry.cards.values()
            if not spec.token
        }
    )


def build_generalist_deck_pool(
    registry: Registry,
    meta_decks: Sequence[MetaDeck],
    *,
    seed: int = 0,
    training_contexts: int = 3,
    evaluation_contexts: int = 2,
    meta_weight: float = 1.0,
    coverage_weight: float = 0.35,
) -> GeneralistDeckPool:
    """Combine real meta decks with deterministic all-card coverage decks.

    Meta decks preserve realistic 12-card synergy. Coverage decks ensure every
    executable card is sampled in training, including cards absent from the
    current SnapComplete meta list. Evaluation uses a different holdout split
    and a different coverage ordering.
    """

    if training_contexts < 1 or evaluation_contexts < 1:
        raise ValueError("deck coverage contexts must be positive")
    if meta_weight <= 0 or coverage_weight <= 0:
        raise ValueError("deck pool weights must be positive")
    cards = executable_cards(registry)
    if len(cards) < 12:
        raise ValueError("at least 12 executable non-token cards are required")

    executable_meta = [
        deck
        for deck in meta_decks
        if len(deck.def_ids) == 12
        and len(set(deck.def_ids)) == 12
        and all(registry.try_card(card) is not None for card in deck.def_ids)
    ]
    if len(executable_meta) >= 2:
        meta_train, meta_evaluation = train_test_split(
            executable_meta,
            seed=seed,
        )
    else:
        meta_train = executable_meta
        meta_evaluation = []

    train_meta = [tuple(deck.def_ids) for deck in meta_train]
    eval_meta = [tuple(deck.def_ids) for deck in meta_evaluation]
    train_coverage = _coverage_decks(
        cards,
        seed=seed,
        contexts=training_contexts,
    )
    eval_coverage = _coverage_decks(
        cards,
        seed=seed + 1_000_003,
        contexts=evaluation_contexts,
    )
    training = [*train_meta, *train_coverage]
    evaluation = [*eval_meta, *eval_coverage]
    weights = [
        meta_weight if index < len(train_meta) else coverage_weight
        for index in range(len(training))
    ]
    if not evaluation:
        evaluation = list(training)
    return GeneralistDeckPool(
        training_decks=tuple(training),
        evaluation_decks=tuple(evaluation),
        training_weights=tuple(weights),
        deckable_cards=tuple(cards),
    )


def _coverage_decks(
    cards: Sequence[str],
    *,
    seed: int,
    contexts: int,
) -> list[tuple[str, ...]]:
    decks: list[tuple[str, ...]] = []
    deck_count = math.ceil(len(cards) / 12)
    for context in range(contexts):
        ordered = sorted(
            cards,
            key=lambda card: hashlib.sha256(
                f"{seed}:{context}:{card}".encode("utf-8")
            ).hexdigest(),
        )
        for start in range(0, len(ordered), 12):
            deck = list(ordered[start : start + 12])
            if len(deck) < 12:
                used = set(deck)
                for card in ordered:
                    if card not in used:
                        deck.append(card)
                        used.add(card)
                    if len(deck) == 12:
                        break
            if len(deck) == 12:
                decks.append(tuple(deck))
    expected = deck_count * contexts
    if len(decks) != expected:  # pragma: no cover - defensive invariant
        raise RuntimeError("coverage deck construction lost a complete deck")
    return decks


def _deck_pool_digest(
    decks: Iterable[Sequence[str]],
    weights: Iterable[float] = (),
) -> str:
    digest = hashlib.sha256()
    for deck in decks:
        digest.update("|".join(deck).encode("utf-8"))
        digest.update(b"\n")
    for weight in weights:
        digest.update(f"{weight:.8f}\n".encode("ascii"))
    return digest.hexdigest()
