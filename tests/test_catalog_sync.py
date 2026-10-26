import pytest

from snapbot.catalog import CatalogSnapshot, CatalogStore
from snapbot.catalog.sync import CatalogSyncError, CatalogSyncer, HttpResponse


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
    assert result.snapshot == snapshot
