"""SnapComplete catalogue extraction and Ranked release filtering."""

from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.request
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import urljoin

from snapbot.catalog.js_literals import JavaScriptLiteralError, extract_assigned_literal
from snapbot.catalog.models import CatalogSnapshot


@dataclass(frozen=True)
class CatalogEntity:
    def_id: str
    kind: str
    released: bool
    ranked_legal: bool
    parent_def_ids: tuple[str, ...]
    name: str
    cost: int
    power: int
    text: str
    source_hash: str
    description_language: str = "en"
    release_timestamps: tuple[float, ...] = ()
    card_type: str = ""

    def as_record(self) -> dict[str, Any]:
        record = {
            "def_id": self.def_id,
            "kind": self.kind,
            "released": self.released,
            "ranked_legal": self.ranked_legal,
            "parent_def_ids": list(self.parent_def_ids),
            "name": self.name,
            "cost": self.cost,
            "power": self.power,
            "text": self.text,
            "source_hash": self.source_hash,
            "description_language": self.description_language,
            "release_timestamps": list(self.release_timestamps),
        }
        if self.card_type:
            record["card_type"] = self.card_type
        return record


@dataclass(frozen=True)
class SnapCompleteCatalog:
    version: str
    fetched_at: float
    entities: tuple[CatalogEntity, ...]
    asset_urls: tuple[str, ...] = ()

    def by_id(self, def_id: str) -> CatalogEntity | None:
        return next((entity for entity in self.entities if entity.def_id == def_id), None)

    def of_kind(self, kind: str) -> tuple[CatalogEntity, ...]:
        return tuple(entity for entity in self.entities if entity.kind == kind)

    def to_snapshot(self, compiled_manifest: Mapping[str, Any]) -> CatalogSnapshot:
        records = tuple(entity.as_record() for entity in self.entities)
        cards = tuple(record for record in records if record["kind"] != "location")
        locations = tuple(record for record in records if record["kind"] == "location")
        return CatalogSnapshot(
            version=self.version,
            fetched_at=self.fetched_at,
            etags={},
            last_modified={},
            resources={
                "ranked_entities": records,
                "en_cards": cards,
                "en_locations": locations,
            },
            verified_at=self.fetched_at,
            compiled_manifest=dict(compiled_manifest),
            candidate=bool(compiled_manifest.get("unresolved")),
        )


def _clean_text(value: Any) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", str(value or ""))).strip()


def _source_hash(record: Mapping[str, Any]) -> str:
    payload = json.dumps(
        {
            key: value
            for key, value in record.items()
            if not str(key).startswith("_")
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def decode_compressed_rows(module_source: str, marker: str = "var[t,n,r]=") -> list[dict[str, Any]]:
    data = extract_assigned_literal(module_source, marker)
    if not isinstance(data, list) or len(data) != 3:
        raise JavaScriptLiteralError("compressed card table must contain tables, rows and values")
    tables, rows, shared = data
    if not all(isinstance(value, list) for value in (tables, rows, shared)):
        raise JavaScriptLiteralError("compressed card table has invalid components")
    decoded: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, list) or not row:
            continue
        table_index = int(row[0])
        headers, flags = tables[table_index]
        values = row[1:]
        record: dict[str, Any] = {}
        for header, flag, value in zip(headers, flags, values):
            if flag == "r":
                try:
                    record[str(header)] = json.loads(shared[int(value)])
                except (TypeError, ValueError, IndexError, json.JSONDecodeError) as exc:
                    raise JavaScriptLiteralError(
                        f"invalid shared value for {header!r} in row {row!r}"
                    ) from exc
            else:
                record[str(header)] = value
        decoded.append(record)
    return decoded


def parse_json_array_assignment(module_source: str, variable: str) -> list[dict[str, Any]]:
    match = re.search(
        rf"(?:var\s+)?{re.escape(variable)}=JSON\.parse\(`([\s\S]*?)`\)",
        module_source,
    )
    if not match:
        raise JavaScriptLiteralError(f"JSON.parse assignment for {variable!r} was not found")
    try:
        value = json.loads(match.group(1).replace("\\\\", "\\"))
    except json.JSONDecodeError as exc:
        raise JavaScriptLiteralError(f"invalid JSON in {variable!r} assignment") from exc
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise JavaScriptLiteralError(f"{variable!r} must contain an array of objects")
    return value


def _runtime_arrays(module_source: str) -> list[tuple[str, list[dict[str, Any]]]]:
    arrays: list[tuple[str, list[dict[str, Any]]]] = [
        ("card_token", parse_json_array_assignment(module_source, "t"))
    ]
    categories = {
        "n": "card_token",
        "r": "card_token",
        "i": "card_token",
        "a": "location_token",
        "o": "ability_state",
        "s": "champion_skill",
        "l": "ability_state",
        "u": "champion_skill",
    }
    for variable, kind in categories.items():
        try:
            records = extract_assigned_literal(module_source, f"{variable}=[")
        except (ValueError, JavaScriptLiteralError):
            continue
        if isinstance(records, list):
            arrays.append((kind, [record for record in records if isinstance(record, dict)]))
    return arrays


def parse_cards_asset(module_source: str) -> list[dict[str, Any]]:
    return decode_compressed_rows(module_source)


def parse_runtime_asset(module_source: str) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for kind, records in _runtime_arrays(module_source):
        for record in records:
            output.append({**record, "kind": kind})
    return output


def parse_location_asset(module_source: str) -> list[dict[str, Any]]:
    raw = extract_assigned_literal(module_source, "var t=")
    if not isinstance(raw, dict):
        raise JavaScriptLiteralError("SnapComplete location data must be an object")
    records: list[dict[str, Any]] = []
    for def_id, value in raw.items():
        if not isinstance(value, dict):
            continue
        name = str(value.get("name") or def_id)
        is_reveal_indicator = (
            bool(re.fullmatch(r"RevealOn\d+", str(def_id)))
            and name.strip().casefold() == "unrevealed"
        )
        records.append(
            {
                **value,
                "defId": str(value.get("defId") or def_id),
                "name": name,
                "description": str(value.get("description") or ""),
                "released": not is_reveal_indicator,
                "ranked_legal": True,
            }
        )
    return records


def _is_released(record: Mapping[str, Any], now: float) -> bool:
    if "released" in record:
        return bool(record["released"])
    if record.get("unreleased"):
        return False
    timestamps = record.get("seriesStartTimestamps") or []
    numeric = [float(value) / 1000.0 for value in timestamps if isinstance(value, (int, float))]
    return any(value <= now for value in numeric)


def _is_ranked_legal(record: Mapping[str, Any]) -> bool:
    if "ranked_legal" in record:
        return bool(record["ranked_legal"])
    return not bool(record.get("personalOnly")) and not bool(record.get("eventOnly"))


def _entity(record: Mapping[str, Any], kind: str) -> CatalogEntity:
    parents = list(record.get("parent_def_ids") or ())
    if not parents:
        parents.extend(record.get("parentCards") or ())
        parents.extend(record.get("parentLocations") or ())
    card_type = str(record.get("cardType") or "")
    if not card_type and kind == "card_token" and "type" in record:
        card_type = {
            0: "character",
            1: "skill",
        }.get(int(record["type"]), "")
    return CatalogEntity(
        def_id=str(record.get("defId") or record.get("def_id") or ""),
        kind=kind,
        released=_is_released(record, now=float(record.get("_now", time.time()))),
        ranked_legal=_is_ranked_legal(record),
        parent_def_ids=tuple(dict.fromkeys(str(parent) for parent in parents)),
        name=str(record.get("name") or record.get("defId") or ""),
        cost=int(record.get("cost") or 0),
        power=int(record.get("power") or 0),
        text=_clean_text(record.get("description") or record.get("text") or ""),
        source_hash=_source_hash(record),
        description_language="en",
        release_timestamps=tuple(
            float(value) / 1000.0
            for value in (record.get("seriesStartTimestamps") or ())
            if isinstance(value, (int, float))
        ),
        card_type=card_type if kind == "card_token" else "",
    )


def build_ranked_catalog(
    base_cards: Iterable[Mapping[str, Any]],
    generated: Iterable[Mapping[str, Any]],
    locations: Iterable[Mapping[str, Any]],
    *,
    now: float | None = None,
    asset_urls: Sequence[str] = (),
    location_lifecycle: Mapping[str, Mapping[str, Any]] | None = None,
) -> SnapCompleteCatalog:
    current_time = time.time() if now is None else now
    included: dict[str, CatalogEntity] = {}

    for raw in base_cards:
        record = dict(raw)
        record["_now"] = current_time
        entity = _entity(record, str(record.get("cardType") or record.get("kind") or "character"))
        if not entity.def_id or not entity.released or not entity.ranked_legal:
            continue
        included[entity.def_id] = entity

    for raw in locations:
        record = dict(raw)
        record["_now"] = current_time
        if location_lifecycle is not None:
            life = location_lifecycle.get(str(record.get("defId") or ""))
            if not isinstance(life, Mapping):
                continue
            if str(life.get("status") or "").casefold() != "active":
                continue
        entity = _entity(record, "location")
        if entity.def_id and entity.released and entity.ranked_legal:
            included[entity.def_id] = entity

    for raw in generated:
        record = dict(raw)
        record["_now"] = current_time
        record.setdefault("released", not bool(record.get("unreleased")))
        kind = str(record.get("kind") or "generated")
        entity = _entity(record, kind)
        if not entity.def_id or not entity.released or not entity.ranked_legal:
            continue
        if entity.parent_def_ids and not any(parent in included for parent in entity.parent_def_ids):
            continue
        included[entity.def_id] = entity

    ordered = tuple(sorted(included.values(), key=lambda entity: entity.def_id))
    digest = hashlib.sha256(
        json.dumps(
            [entity.as_record() for entity in ordered],
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()[:16]
    return SnapCompleteCatalog(
        version=digest,
        fetched_at=current_time,
        entities=ordered,
        asset_urls=tuple(asset_urls),
    )


class _UrllibClient:
    def get(self, url: str, etag: str | None = None):
        from snapbot.catalog.sync import HttpResponse

        request = urllib.request.Request(
            url,
            headers={
                "User-Agent": "snapbot/0.1",
                "Accept": "text/html,application/javascript,application/json",
            },
        )
        with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310
            return HttpResponse(response.status, response.read(), dict(response.headers))

    def post_json(
        self,
        url: str,
        payload: Mapping[str, Any],
        *,
        headers: Mapping[str, str] | None = None,
    ) -> Any:
        body = json.dumps(dict(payload)).encode("utf-8")
        request_headers = {
            "User-Agent": "snapbot/0.1",
            "Accept": "application/json",
            **dict(headers or {}),
        }
        request = urllib.request.Request(
            url,
            data=body,
            headers=request_headers,
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310
            if response.status != 200:
                raise JavaScriptLiteralError(
                    f"request failed for {url}: HTTP {response.status}"
                )
            return json.loads(response.read().decode("utf-8"))


class SnapCompleteCatalogClient:
    HOME_URL = "https://snapcomplete.com/play/decks"
    ASSET_BASE = "https://app-assets.snapcomplete.com/"
    SUPABASE_URL = "https://ytdzngkbndthkutccrkn.supabase.co"
    SUPABASE_KEY = "sb_publishable_VlU5KB6tysM0IlsvxsskUg_Bo9Jz6BO"

    def __init__(
        self,
        http=None,
        *,
        home_url: str | None = None,
        asset_base: str | None = None,
    ):
        self.http = http or _UrllibClient()
        self.home_url = home_url or self.HOME_URL
        self.asset_base = asset_base or self.ASSET_BASE

    def _text(self, url: str) -> str:
        response = self.http.get(url)
        if response.status != 200:
            raise JavaScriptLiteralError(f"request failed for {url}: HTTP {response.status}")
        return response.body.decode("utf-8")

    def _discover(self, html: str) -> dict[str, str]:
        assets: dict[str, str] = {}
        patterns = {
            "cards": r"(?:https?://[^\"' ]+/)?(?:assets/)?cards\.json-[A-Za-z0-9_-]+\.js",
            "runtime": r"(?:https?://[^\"' ]+/)?(?:assets/)?cardRuntimeCache-[A-Za-z0-9_-]+\.js",
        }
        for name, pattern in patterns.items():
            match = re.search(pattern, html)
            if match:
                assets[name] = urljoin(self.asset_base, match.group(0))
        route_match = re.search(
            r"(?:https?://[^\"' ]+/)?(?:assets/)?"
            r"route(?:-preloads|Prefetch)-[A-Za-z0-9_-]+\.js",
            html,
        )
        if route_match:
            assets["routes"] = urljoin(
                self.asset_base,
                route_match.group(0),
            )
        missing = {"cards", "runtime", "routes"} - set(assets)
        if missing:
            raise JavaScriptLiteralError(f"SnapComplete assets missing: {sorted(missing)}")
        routes = self._text(assets["routes"])
        location = re.search(
            r"(?:https?://[^\"' ]+/)?(?:assets/)?locationData-[A-Za-z0-9_-]+\.js",
            routes,
        )
        if not location:
            raise JavaScriptLiteralError("SnapComplete locationData asset was not found")
        assets["locations"] = urljoin(self.asset_base, location.group(0))
        return assets

    def fetch(self, *, now: float | None = None) -> SnapCompleteCatalog:
        html = self._text(self.home_url)
        assets = self._discover(html)
        sources = {name: self._text(url) for name, url in assets.items()}
        base_cards = parse_cards_asset(sources["cards"])
        generated = parse_runtime_asset(sources["runtime"])
        locations = parse_location_asset(sources["locations"])
        lifecycle = self._location_lifecycle()
        return build_ranked_catalog(
            base_cards,
            generated,
            locations,
            now=now,
            asset_urls=tuple(assets.values()),
            location_lifecycle=lifecycle,
        )

    def _location_lifecycle(self) -> Mapping[str, Mapping[str, Any]] | None:
        """Return SnapComplete's authoritative location Active/Inactive state."""

        post_json = getattr(self.http, "post_json", None)
        if post_json is None:
            return None
        from snapbot.knowledge.active_locations import (
            SnapCompleteLocationClient,
        )

        def post(method: str, payload: Mapping[str, Any]) -> Any:
            return post_json(
                f"{self.SUPABASE_URL}/rest/v1/rpc/{method}",
                payload,
                headers={
                    "apikey": self.SUPABASE_KEY,
                    "Authorization": f"Bearer {self.SUPABASE_KEY}",
                    "Content-Type": "application/json",
                },
            )

        records, _source_method = SnapCompleteLocationClient(
            post=post
        ).fetch_lifecycle()
        return records
