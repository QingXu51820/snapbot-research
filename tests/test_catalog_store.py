from snapbot.catalog import CatalogSnapshot, CatalogStore


def test_snapshot_round_trip(tmp_path):
    snapshot = CatalogSnapshot(
        version="v1",
        fetched_at=100.0,
        etags={"en_cards": '"abc"'},
        last_modified={"en_cards": "today"},
        resources={
            "en_cards": ({"defId": "Hulk", "name": "Hulk", "description": "Big."},),
            "zh_cards": ({"defId": "Hulk", "name": "浩克", "description": "巨大。"},),
            "en_locations": ({"defId": "Ruins", "name": "Ruins", "description": "None."},),
            "zh_locations": ({"defId": "Ruins", "name": "废墟", "description": "无。"},),
        },
    )
    store = CatalogStore(tmp_path)
    store.save(snapshot)
    assert store.load_current() == snapshot


def test_snapshot_round_trip_preserves_compiled_manifest(tmp_path):
    snapshot = CatalogSnapshot(
        version="v2",
        fetched_at=100.0,
        etags={},
        last_modified={},
        resources={"ranked_entities": ({"def_id": "Hulk", "kind": "character"},)},
        verified_at=110.0,
        compiled_manifest={
            "source": "snapcomplete",
            "unresolved": [],
            "entities": [{"def_id": "Hulk", "test_refs": ["test_hulk"]}],
        },
        candidate=True,
    )

    store = CatalogStore(tmp_path)
    target = store.save(snapshot, activate=False)

    assert not store.pointer.exists()
    assert store.load_version("v2") == snapshot
    assert target.exists()


def test_training_blockers_require_healthy_complete_manifest():
    incomplete = CatalogSnapshot(
        version="v1",
        fetched_at=1.0,
        etags={},
        last_modified={},
        resources={},
        compiled_manifest={
            "source": "snapcomplete",
            "unresolved": ["Hulk: unknown phrase"],
            "entities": [{"def_id": "Hulk"}],
        },
        candidate=True,
    )
    complete = CatalogSnapshot(
        version="v2",
        fetched_at=2.0,
        etags={},
        last_modified={},
        resources={},
        compiled_manifest={
            "source": "snapcomplete",
            "unresolved": [],
            "entities": [{"def_id": "Hulk", "test_refs": ["test_hulk"]}],
        },
    )

    assert "candidate snapshot is not activated" in incomplete.training_blockers(now=2.0)
    assert any("unknown phrase" in blocker for blocker in incomplete.training_blockers(now=2.0))
    assert complete.training_blockers(now=2.0) == ()
