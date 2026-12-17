from snapbot.catalog import CatalogSnapshot
import pytest

from snapbot.ml.gate import (
    TrainingBlocked,
    behavior_test_blockers,
    model_usability_blockers,
    promotion_blockers,
    require_training_registry,
    runtime_execution_blockers,
    training_blockers,
)
from snapbot.ml.promotion import load_production_floor


def test_training_gate_reports_catalog_and_deck_blockers():
    snapshot = CatalogSnapshot(
        version="v1",
        fetched_at=100.0,
        etags={},
        last_modified={},
        resources={
            "ranked_entities": (
                {
                    "def_id": "Hulk",
                    "kind": "character",
                    "name": "Hulk",
                    "cost": 6,
                    "power": 12,
                    "text": "",
                    "released": True,
                    "ranked_legal": True,
                },
            )
        },
        compiled_manifest={
            "source": "snapcomplete",
            "entities": [
                {"def_id": "Hulk", "effects": [{"passive": True}], "test_refs": ["test_hulk"]}
            ],
            "unresolved": [],
        },
        verified_at=100.0,
    )

    blockers = training_blockers(
        snapshot,
        deck=("Hulk", "Batroc"),
        now=101.0,
    )

    assert blockers == ("deck card is not executable: Batroc",)


def test_training_gate_accepts_complete_snapshot_and_deck():
    snapshot = CatalogSnapshot(
        version="v1",
        fetched_at=100.0,
        etags={},
        last_modified={},
        resources={
            "ranked_entities": (
                {
                    "def_id": "Hulk",
                    "kind": "character",
                    "name": "Hulk",
                    "cost": 6,
                    "power": 12,
                    "text": "",
                    "released": True,
                    "ranked_legal": True,
                },
            )
        },
        compiled_manifest={
            "source": "snapcomplete",
            "entities": [
                {"def_id": "Hulk", "effects": [{"passive": True}], "test_refs": ["test_hulk"]}
            ],
            "unresolved": [],
        },
        verified_at=100.0,
    )

    assert training_blockers(snapshot, deck=("Hulk",), now=101.0) == ()
    registry = require_training_registry(snapshot, deck=("Hulk",), now=101.0)
    assert registry.card("Hulk").power == 12


def test_training_gate_raises_when_any_blocker_exists():
    snapshot = CatalogSnapshot(
        version="v1",
        fetched_at=100.0,
        etags={},
        last_modified={},
        resources={},
        compiled_manifest={
            "source": "snapcomplete",
            "entities": [],
            "unresolved": ["Hulk: unknown"],
        },
        verified_at=100.0,
    )

    with pytest.raises(TrainingBlocked, match="unknown"):
        require_training_registry(snapshot, deck=(), now=101.0)


def test_training_gate_rejects_reference_to_missing_generated_card():
    snapshot = CatalogSnapshot(
        version="v1",
        fetched_at=100.0,
        etags={},
        last_modified={},
        resources={
            "ranked_entities": (
                {
                    "def_id": "KateBishop",
                    "kind": "character",
                    "name": "Hawkeye Kate Bishop",
                    "cost": 2,
                    "power": 3,
                    "text": "On Reveal: Add 2 Arrows to your hand.",
                    "released": True,
                    "ranked_legal": True,
                },
            )
        },
        compiled_manifest={
            "source": "snapcomplete",
            "entities": [
                {
                    "def_id": "KateBishop",
                    "effects": [
                        {
                            "triggers": [
                                {
                                    "event": "on_reveal",
                                    "effects": [
                                        {
                                            "op": "add_to_hand",
                                            "card_def_id": "2Arrows",
                                            "count": 1,
                                        }
                                    ],
                                }
                            ]
                        }
                    ],
                    "test_refs": ["test_kate"],
                }
            ],
            "unresolved": [],
        },
        verified_at=100.0,
    )

    assert runtime_execution_blockers(snapshot) == (
        "effect reference is not executable: KateBishop -> 2Arrows",
    )
    assert training_blockers(snapshot, deck=("KateBishop",), now=101.0) == (
        "effect reference is not executable: KateBishop -> 2Arrows",
    )


def test_training_gate_rejects_catalog_entity_without_named_behavior_test():
    snapshot = CatalogSnapshot(
        version="v1",
        fetched_at=100.0,
        etags={},
        last_modified={},
        resources={
            "ranked_entities": (
                {
                    "def_id": "UnknownCard",
                    "kind": "character",
                    "name": "Unknown Card",
                    "cost": 1,
                    "power": 1,
                    "text": "",
                    "released": True,
                    "ranked_legal": True,
                },
            )
        },
        compiled_manifest={
            "source": "snapcomplete",
            "entities": [
                {
                    "def_id": "UnknownCard",
                    "kind": "character",
                    "effects": [{"passive": True}],
                    "test_refs": ["tests/test_catalog_compiler.py"],
                }
            ],
            "unresolved": [],
        },
        verified_at=100.0,
    )

    assert behavior_test_blockers(snapshot) == (
        "entity has no named behavior test: UnknownCard",
    )
    assert training_blockers(snapshot, deck=("UnknownCard",), now=101.0) == (
        "entity has no named behavior test: UnknownCard",
    )


def test_promotion_gate_accepts_model_at_fifty_percent():
    manifest = {
        "live_use_allowed": False,
        "training": {
            "eval_matches_vs_greedy": 200,
            "eval_win_rate_vs_greedy": 0.575,
            "eval_mean_cubes_vs_greedy": -0.045,
        },
    }

    assert promotion_blockers(manifest) == ()


def test_low_win_rate_model_remains_technically_usable(
    tmp_path,
) -> None:
    checkpoint = tmp_path / "candidate.pt"
    checkpoint.write_bytes(b"checkpoint")
    manifest = {
        "usable": True,
        "usable_reason": "",
        "checkpoint": str(checkpoint),
        "live_use_allowed": True,
        "promotion_passed": False,
        "performance_warning": "below promotion threshold",
    }

    assert model_usability_blockers(manifest) == ()
    assert promotion_blockers(manifest) == (
        "model has not passed champion promotion",
    )


def test_technical_usability_still_rejects_missing_artifacts(
    tmp_path,
) -> None:
    assert model_usability_blockers(
        {
            "usable": True,
            "checkpoint": str(tmp_path / "missing.pt"),
        }
    ) == (
        f"checkpoint not found: {tmp_path / 'missing.pt'}",
    )


def test_load_production_floor_reads_win_rate_and_cube_floor(
    tmp_path,
) -> None:
    floor_path = tmp_path / "production-floor.json"
    floor_path.write_text(
        '{"candidate_win_rate": 0.76, "candidate_mean_cubes": 0.45, '
        '"group_min_gain": 0.0}',
        encoding="utf-8",
    )

    floor = load_production_floor(floor_path)

    assert floor == {
        "candidate_win_rate": 0.76,
        "candidate_mean_cubes": 0.45,
        "group_min_gain": 0.0,
    }


def test_load_production_floor_rejects_non_finite_cube(tmp_path) -> None:
    floor_path = tmp_path / "nan-cube.json"
    floor_path.write_text(
        '{"candidate_win_rate": 0.76, "candidate_mean_cubes": NaN}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="candidate_mean_cubes must be finite"):
        load_production_floor(floor_path)


def test_load_production_floor_rejects_negative_group_min_gain(
    tmp_path,
) -> None:
    floor_path = tmp_path / "negative-group.json"
    floor_path.write_text(
        '{"candidate_win_rate": 0.76, "candidate_mean_cubes": 0.45, '
        '"group_min_gain": -0.1}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="group_min_gain must be non-negative"):
        load_production_floor(floor_path)


def test_load_production_floor_rejects_missing_cube(tmp_path) -> None:
    floor_path = tmp_path / "missing-cube.json"
    floor_path.write_text(
        '{"candidate_win_rate": 0.76}',
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="production floor is missing candidate_mean_cubes",
    ):
        load_production_floor(floor_path)
