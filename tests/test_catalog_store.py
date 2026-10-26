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
