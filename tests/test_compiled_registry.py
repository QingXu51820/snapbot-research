from snapbot.catalog import CatalogSnapshot
from snapbot.cards.registry import Registry


def test_registry_loads_cards_and_locations_from_compiled_snapshot():
    snapshot = CatalogSnapshot(
        version="v1",
        fetched_at=1.0,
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
                    "source_hash": "hulk-hash",
                },
                {
                    "def_id": "Ruins",
                    "kind": "location",
                    "name": "Ruins",
                    "text": "No effect.",
                    "released": True,
                    "ranked_legal": True,
                    "source_hash": "ruins-hash",
                },
            )
        },
        compiled_manifest={
            "source": "snapcomplete",
            "unresolved": [],
            "entities": [
                {
                    "def_id": "Hulk",
                    "kind": "character",
                    "effects": [{"triggers": [], "statics": []}],
                    "test_refs": ["test_hulk"],
                },
                {
                    "def_id": "Ruins",
                    "kind": "location",
                    "effects": [{"effects": []}],
                    "test_refs": ["test_ruins"],
                },
            ],
        },
    )

    registry = Registry.from_snapshot(snapshot)

    assert registry.card("Hulk").cost == 6
    assert registry.card("Hulk").source_hash == "hulk-hash"
    assert registry.location("Ruins").source_hash == "ruins-hash"
