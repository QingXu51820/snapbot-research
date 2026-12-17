from __future__ import annotations

from pathlib import Path

from snapbot.ml.evaluation_splits import (
    BenchmarkSplit,
    ControlledDeckExposure,
    benchmark_split_blockers,
    resolve_exam_seeds,
    write_split_manifests,
)


def _deck(*cards: str) -> tuple[str, ...]:
    return tuple(cards)


def test_overlap_rejects_training_opponent_inside_exam() -> None:
    blockers = benchmark_split_blockers(
        training_keys={"frozen-hybrid", "history-a"},
        validation_keys={"meta-b"},
        exam_keys={"frozen-hybrid"},
    )

    assert "training/exam opponent overlap: frozen-hybrid" in blockers


def test_disjoint_splits_have_no_blockers() -> None:
    blockers = benchmark_split_blockers(
        training_keys={"train-a"},
        training_decks={_deck("Sunspot", "Blade")},
        validation_keys={"valid-a"},
        validation_decks={_deck("Zabu", "Thanos")},
        exam_keys={"exam-a"},
        exam_decks={_deck("Nebula", "Venus")},
        training_seeds={1},
        validation_seeds={2},
        promotion_seeds={3, 4},
        exam_seeds={5, 6},
    )

    assert blockers == []


def test_controlled_deck_reuse_is_allowed_only_for_declared_exposure() -> None:
    shared_deck = _deck("Sunspot", "Blade")
    blockers = benchmark_split_blockers(
        training_keys={"train-a"},
        training_decks={shared_deck},
        exam_keys={"exam-a"},
        exam_decks={shared_deck},
        controlled_deck_exposures=(
            ControlledDeckExposure(
                deck=shared_deck,
                training_policy_family="model-only",
                exam_policy_family="combo",
                training_seeds=(1, 2),
                exam_seeds=(3, 4),
            ),
        ),
    )

    assert blockers == []


def test_seed_overlap_between_exam_and_promotion_is_rejected() -> None:
    blockers = benchmark_split_blockers(
        promotion_seeds={10, 11},
        exam_seeds={10, 12},
    )

    assert "promotion/exam seed overlap: 10" in blockers


def test_controlled_deck_reuse_requires_disjoint_policy_families() -> None:
    shared_deck = _deck("Sunspot", "Blade")
    blockers = benchmark_split_blockers(
        training_keys={"train-a"},
        training_decks={shared_deck},
        exam_keys={"exam-a"},
        exam_decks={shared_deck},
        controlled_deck_exposures=(
            ControlledDeckExposure(
                deck=shared_deck,
                training_policy_family="same",
                exam_policy_family="same",
                training_seeds=(1,),
                exam_seeds=(2,),
            ),
        ),
    )

    assert blockers == [f"training/exam deck overlap: {sorted(shared_deck)}"]


def test_training_validation_seed_overlap_is_rejected() -> None:
    blockers = benchmark_split_blockers(
        training_seeds={7},
        validation_seeds={7},
    )

    assert "training/validation seed overlap: 7" in blockers


def test_training_validation_opponent_and_deck_overlap_is_rejected() -> None:
    deck = _deck("Sunspot", "Blade")
    blockers = benchmark_split_blockers(
        training_keys={"same-key"},
        validation_keys={"same-key"},
        training_decks={deck},
        validation_decks={deck},
        training_seeds={1},
        validation_seeds={2},
        promotion_seeds={3, 4},
        exam_seeds={5, 6},
    )

    assert "training/validation opponent overlap: same-key" in blockers
    assert f"training/validation deck overlap: {sorted(deck)}" in blockers


def test_write_split_manifests_round_trips(tmp_path: Path) -> None:
    split = BenchmarkSplit(
        name="exam",
        seeds=(5, 6),
        opponent_keys=("exam-a",),
        decks=(_deck("Sunspot", "Blade"),),
        location_cohorts=("Knowhere",),
    )

    written = write_split_manifests(tmp_path, {"exam": split})

    assert (written["exam"]).name == "exam_split.json"
    assert BenchmarkSplit.from_dict(
        __import__("json").loads(written["exam"].read_text(encoding="utf-8"))
    ) == split


def test_resolve_exam_seeds_avoids_validation_and_promotion() -> None:
    seeds = resolve_exam_seeds(
        validation_seed=7,
        promotion_seeds=(8, 9, 10),
    )

    assert seeds == (11, 12, 13, 14)
