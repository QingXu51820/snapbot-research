from snapbot.catalog import CatalogSnapshot
import pytest

from snapbot.ml.gate import TrainingBlocked, require_training_registry, training_blockers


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
