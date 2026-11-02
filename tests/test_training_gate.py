from snapbot.catalog import CatalogSnapshot
from snapbot.ml.gate import training_blockers


def test_training_gate_reports_catalog_and_deck_blockers():
    snapshot = CatalogSnapshot(
        version="v1",
        fetched_at=100.0,
        etags={},
        last_modified={},
        resources={
            "ranked_entities": (
                {"def_id": "Hulk", "kind": "character", "released": True, "ranked_legal": True},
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
                {"def_id": "Hulk", "kind": "character", "released": True, "ranked_legal": True},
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
