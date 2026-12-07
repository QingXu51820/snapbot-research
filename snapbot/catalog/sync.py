"""Synchronize the complete bilingual card and location catalogue."""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, replace
from typing import Any, Callable, Mapping, Protocol

from snapbot.catalog.models import CatalogSnapshot, CatalogSyncResult
from snapbot.catalog.store import CatalogStore


class CatalogSyncError(RuntimeError):
    pass


@dataclass(frozen=True)
class HttpResponse:
    status: int
    body: bytes
    headers: Mapping[str, str]


class HttpClient(Protocol):
    def get(self, url: str, etag: str | None = None) -> HttpResponse: ...


class UrllibHttpClient:
    def get(self, url: str, etag: str | None = None) -> HttpResponse:
        headers = {"User-Agent": "snapbot/0.1"}
        if etag:
            headers["If-None-Match"] = etag
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310
                return HttpResponse(response.status, response.read(), dict(response.headers))
        except urllib.error.HTTPError as exc:
            if exc.code == 304:
                return HttpResponse(304, b"", dict(exc.headers))
            raise


def _header(headers: Mapping[str, str], name: str) -> str:
    lowered = name.lower()
    return next((str(value) for key, value in headers.items() if key.lower() == lowered), "")


def _records(content: bytes, name: str) -> tuple[dict[str, Any], ...]:
    try:
        data = json.loads(content)
    except json.JSONDecodeError as exc:
        raise CatalogSyncError(f"{name} is not valid JSON") from exc
    if not isinstance(data, list) or not data:
        raise CatalogSyncError(f"{name} must be a non-empty list")
    normalized: list[dict[str, Any]] = []
    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise CatalogSyncError(f"{name}[{index}] must be an object")
        record = dict(item)
        if not str(record.get("defId", "")).strip():
            raise CatalogSyncError(f"{name}[{index}] missing defId")
        if not str(record.get("description", "")).strip():
            if name.endswith("_cards"):
                raise CatalogSyncError(f"{name}[{index}] missing description")
            record["description"] = ""
            record["description_missing"] = True
        if not str(record.get("name", "")).strip():
            record["name"] = str(record["defId"])
        normalized.append(record)
    return tuple(normalized)


def validate_catalog(
    resources: Mapping[str, tuple[dict[str, Any], ...]],
    previous: CatalogSnapshot | None = None,
) -> None:
    expected = {"en_cards", "zh_cards", "en_locations", "zh_locations"}
    if set(resources) != expected:
        raise CatalogSyncError(f"catalogue resources must be exactly {sorted(expected)}")

    en_cards = {str(item["defId"]) for item in resources["en_cards"]}
    zh_cards = {str(item["defId"]) for item in resources["zh_cards"]}
    en_locations = {str(item["defId"]) for item in resources["en_locations"]}
    zh_locations = {str(item["defId"]) for item in resources["zh_locations"]}
    if en_cards != zh_cards:
        raise CatalogSyncError("English and Chinese card ids differ")
    if en_locations != zh_locations:
        raise CatalogSyncError("English and Chinese location ids differ")

    for name, records in resources.items():
        ids = [str(item["defId"]) for item in records]
        if len(ids) != len(set(ids)):
            raise CatalogSyncError(f"{name} contains duplicate defId values")
        previous_count = len(previous.resources.get(name, ())) if previous is not None else 0
        if previous_count and len(records) < previous_count * 0.95:
            raise CatalogSyncError(f"{name} dropped by more than five percent")


class CatalogSyncer:
    SOURCES = {
        "en_cards": "https://snapjson.untapped.gg/v2/latest/en/cards.json",
        "zh_cards": "https://snapjson.untapped.gg/v2/latest/zh/cards.json",
        "en_locations": "https://snapjson.untapped.gg/v2/latest/en/locations.json",
        "zh_locations": "https://snapjson.untapped.gg/v2/latest/zh/locations.json",
    }

    def __init__(
        self,
        store: CatalogStore,
        http: HttpClient | None = None,
        clock: Callable[[], float] = time.time,
    ):
        self.store = store
        self.http = http or UrllibHttpClient()
        self.clock = clock

    def sync(self, current: CatalogSnapshot | None = None) -> CatalogSyncResult:
        current = current or self.store.load_current()
        resources: dict[str, tuple[dict[str, Any], ...]] = {}
        etags: dict[str, str] = {}
        modified: dict[str, str] = {}
        changed = current is None
        all_not_modified = True

        for name, url in self.SOURCES.items():
            etag = current.etags.get(name) if current else None
            try:
                response = self.http.get(url, etag)
            except Exception as exc:
                raise CatalogSyncError(f"{name} request failed: {exc}") from exc
            if response.status == 304 and current is not None:
                resources[name] = current.resources[name]
                etags[name] = current.etags.get(name, "")
                modified[name] = current.last_modified.get(name, "")
                continue
            all_not_modified = False
            if response.status != 200:
                raise CatalogSyncError(f"{name} returned HTTP {response.status}")
            records = _records(response.body, name)
            resources[name] = records
            etags[name] = _header(response.headers, "ETag")
            modified[name] = _header(response.headers, "Last-Modified")
            changed = changed or current is None or records != current.resources.get(name)

        if current is not None and all_not_modified:
            verified = replace(current, verified_at=self.clock())
            self.store.mark_verified(verified)
            return CatalogSyncResult(False, False, verified, "catalogue unchanged")

        validate_catalog(resources, current)
        digest = hashlib.sha256(
            json.dumps(
                resources,
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()[:16]
        if current is not None and not changed and digest == current.version:
            verified = replace(current, verified_at=self.clock())
            self.store.mark_verified(verified)
            return CatalogSyncResult(False, False, verified, "catalogue unchanged")

        now = self.clock()
        snapshot = CatalogSnapshot(
            digest,
            now,
            etags,
            modified,
            resources,
            verified_at=now,
        )
        self.store.save(snapshot)
        return CatalogSyncResult(True, False, snapshot, f"saved catalogue {digest}")
