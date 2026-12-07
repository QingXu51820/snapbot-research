import pytest

from snapbot.catalog import CatalogSnapshot, CatalogStore
from snapbot.catalog.sync import CatalogSyncError, CatalogSyncer, HttpResponse
from snapbot.cli import build_parser


class FakeHttp:
    def __init__(self, responses):
        self.responses = responses

    def get(self, url, etag=None):
        return self.responses[url]


def test_sync_rejects_missing_effects(tmp_path):
    urls = {
        "https://snapjson.untapped.gg/v2/latest/en/cards.json": HttpResponse(
            200, b'[{"defId":"A","name":"A","description":""}]', {}
        ),
        "https://snapjson.untapped.gg/v2/latest/zh/cards.json": HttpResponse(
            200, b'[{"defId":"A","name":"A","description":""}]', {}
        ),
        "https://snapjson.untapped.gg/v2/latest/en/locations.json": HttpResponse(
            200, b'[{"defId":"L","name":"L","description":"x"}]', {}
        ),
        "https://snapjson.untapped.gg/v2/latest/zh/locations.json": HttpResponse(
            200, b'[{"defId":"L","name":"L","description":"x"}]', {}
        ),
    }
    with pytest.raises(CatalogSyncError, match="description"):
        CatalogSyncer(CatalogStore(tmp_path), FakeHttp(urls)).sync()


def test_sync_returns_unchanged_on_all_304(tmp_path):
    snapshot = CatalogSnapshot(
        "v1",
        1.0,
        {},
        {},
        {
            "en_cards": ({"defId": "A", "name": "A", "description": "x"},),
            "zh_cards": ({"defId": "A", "name": "A", "description": "x"},),
            "en_locations": ({"defId": "L", "name": "L", "description": "x"},),
            "zh_locations": ({"defId": "L", "name": "L", "description": "x"},),
        },
    )
    http = FakeHttp(
        {url: HttpResponse(304, b"", {}) for url in CatalogSyncer.SOURCES.values()}
    )
    result = CatalogSyncer(CatalogStore(tmp_path), http).sync(snapshot)
    assert result.changed is False
    assert result.snapshot.version == snapshot.version
    assert result.snapshot.resources == snapshot.resources


def test_cli_exposes_catalog_and_agent_commands():
    parser = build_parser()
    assert parser.parse_args(["catalog-sync"]).command == "catalog-sync"
    args = parser.parse_args(
        ["agent-run", "--config", "deck.json", "--max-matches", "2"]
    )
    assert args.command == "agent-run"
    assert args.max_matches == 2


def test_sync_uses_def_id_for_blank_special_object_name(tmp_path):
    urls = {
        "https://snapjson.untapped.gg/v2/latest/en/cards.json": HttpResponse(
            200, b'[{"defId":"A","name":"A","description":"x"}]', {}
        ),
        "https://snapjson.untapped.gg/v2/latest/zh/cards.json": HttpResponse(
            200, b'[{"defId":"A","name":"A","description":"x"}]', {}
        ),
        "https://snapjson.untapped.gg/v2/latest/en/locations.json": HttpResponse(
            200, b'[{"defId":"RevealOn1","name":" ","description":"Will reveal."}]', {}
        ),
        "https://snapjson.untapped.gg/v2/latest/zh/locations.json": HttpResponse(
            200, b'[{"defId":"RevealOn1","name":" ","description":"Will reveal."}]', {}
        ),
    }
    result = CatalogSyncer(CatalogStore(tmp_path), FakeHttp(urls)).sync()
    assert result.snapshot.locations("en")[0]["name"] == "RevealOn1"


def test_sync_preserves_blank_location_effect(tmp_path):
    urls = {
        "https://snapjson.untapped.gg/v2/latest/en/cards.json": HttpResponse(
            200, b'[{"defId":"A","name":"A","description":"x"}]', {}
        ),
        "https://snapjson.untapped.gg/v2/latest/zh/cards.json": HttpResponse(
            200, b'[{"defId":"A","name":"A","description":"x"}]', {}
        ),
        "https://snapjson.untapped.gg/v2/latest/en/locations.json": HttpResponse(
            200, b'[{"defId":"Ruins","name":"Ruins","description":" "}]', {}
        ),
        "https://snapjson.untapped.gg/v2/latest/zh/locations.json": HttpResponse(
            200, b'[{"defId":"Ruins","name":"\\u5e9f\\u589f","description":" "}]', {}
        ),
    }
    result = CatalogSyncer(CatalogStore(tmp_path), FakeHttp(urls)).sync()
    record = result.snapshot.locations("en")[0]
    assert record["defId"] == "Ruins"
    assert record["description_missing"] is True


def test_successful_304_refreshes_freshness_timestamp(tmp_path):
    store = CatalogStore(tmp_path)
    snapshot = CatalogSnapshot(
        "v1",
        1.0,
        {},
        {},
        {
            "en_cards": ({"defId": "A", "name": "A", "description": "x"},),
            "zh_cards": ({"defId": "A", "name": "A", "description": "x"},),
            "en_locations": ({"defId": "L", "name": "L", "description": "x"},),
            "zh_locations": ({"defId": "L", "name": "L", "description": "x"},),
        },
    )
    store.save(snapshot)
    http = FakeHttp(
        {url: HttpResponse(304, b"", {}) for url in CatalogSyncer.SOURCES.values()}
    )

    result = CatalogSyncer(store, http, clock=lambda: 100_000.0).sync(snapshot)

    assert result.snapshot.is_fresh(100_000.0)
    assert store.load_current().is_fresh(100_000.0)
