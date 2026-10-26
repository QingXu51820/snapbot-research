# Continuous Ladder MCP Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a fixed-deck continuous Marvel Snap ladder agent whose per-match model loop uses a local MCP server for visibility-filtered observations, legal actions, live card knowledge, and persistent Combo Memory.

**Architecture:** Keep card synchronization, MCP tool logic, live game adaptation, per-match Agents SDK execution, and the outer ladder state machine in separate modules. The MCP transport is a thin adapter over injectable services; tests use fake state sources, fake input, fake clocks, and fake model runtimes.

**Tech Stack:** Python 3.13, existing `snapbot` dataclasses and live input layer, SQLite, `mcp>=1.30,<2`, `openai-agents==0.24.0`, pytest.

## Global Constraints

- Use a fixed preconfigured deck; do not implement dynamic deck selection or deck construction.
- Learn combo evidence only from own games and opponent-visible play.
- Never expose hidden opponent hands, deck order, or internal client-only fields through MCP.
- Reject stale snapshots and duplicate actions; re-observe after every action.
- Preserve all card, skill, token, and special-object catalogue records.
- Block new matches when the last verified catalogue is more than 24 hours old.
- Keep the MCP server local and private over stdio.
- Do not modify or stage the existing user changes in `snapbot/collectors/recorder.py`, `tests/test_collector.py`, or `tools/inspect_state.py`.
- Use `apply_patch` for source edits and run each focused test before implementation.

---

## File Structure

### Card catalogue and knowledge

- Create `snapbot/catalog/__init__.py` — public catalogue exports.
- Create `snapbot/catalog/models.py` — immutable catalogue snapshot and sync result types.
- Create `snapbot/catalog/store.py` — versioned atomic snapshot storage.
- Create `snapbot/catalog/sync.py` — HTTP sync, ETag handling, and validation.
- Create `snapbot/knowledge/__init__.py` — public knowledge exports.
- Create `snapbot/knowledge/abilities.py` — deterministic ability extraction.
- Create `snapbot/knowledge/synergies.py` — directed synergy edges.
- Create `snapbot/knowledge/memory.py` — SQLite Combo Memory.

### Live game and MCP

- Create `snapbot/mcp/__init__.py` — MCP exports.
- Create `snapbot/live/observation.py` — current-state normalizer and legal-action generation.
- Create `snapbot/live/execution.py` — snapshot-bound action transaction.
- Create `snapbot/mcp/service.py` — transport-independent MCP tool operations.
- Create `snapbot/mcp/server.py` — FastMCP stdio transport.

### Agents and continuous ladder

- Create `snapbot/agent/__init__.py` — orchestration exports.
- Create `snapbot/agent/config.py` — fixed-deck and runtime configuration.
- Create `snapbot/agent/runner.py` — per-match Agents SDK runner.
- Create `snapbot/agent/ladder.py` — outer supervisor state machine.
- Create `snapbot/live/ladder.py` — live controller used by the supervisor.
- Modify `snapbot/live/geometry.py` — ladder-menu normalized button positions.
- Modify `snapbot/cli.py` — `catalog-sync` and `agent-run` commands.
- Modify `requirements.txt`, `pyproject.toml`, `.gitignore`, and `README.md`.

### Tests

- Create `tests/test_catalog_store.py`.
- Create `tests/test_catalog_sync.py`.
- Create `tests/test_abilities.py`.
- Create `tests/test_synergies.py`.
- Create `tests/test_combo_memory.py`.
- Create `tests/test_live_observation.py`.
- Create `tests/test_live_execution.py`.
- Create `tests/test_mcp_service.py`.
- Create `tests/test_agent_runner.py`.
- Create `tests/test_ladder.py`.

---

### Task 1: Versioned Catalogue Snapshot Storage

**Files:**
- Create: `snapbot/catalog/__init__.py`
- Create: `snapbot/catalog/models.py`
- Create: `snapbot/catalog/store.py`
- Test: `tests/test_catalog_store.py`
- Modify: `.gitignore`

**Interfaces:**
- Consumes: Python standard-library `dataclasses`, `json`, `os`, `hashlib`, and `pathlib`.
- Produces: `CatalogSnapshot`, `CatalogStore`, and `CatalogStore.load_current() -> CatalogSnapshot | None`.

- [ ] **Step 1: Write the failing snapshot round-trip test**

```python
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
```

- [ ] **Step 2: Run the test and verify RED**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_catalog_store.py -v`

Expected: FAIL because `snapbot.catalog` does not exist.

- [ ] **Step 3: Implement the catalogue models**

```python
# snapbot/catalog/models.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CatalogSnapshot:
    version: str
    fetched_at: float
    etags: dict[str, str]
    last_modified: dict[str, str]
    resources: dict[str, tuple[dict[str, Any], ...]]

    def cards(self, locale: str) -> tuple[dict[str, Any], ...]:
        return self.resources[f"{locale}_cards"]

    def locations(self, locale: str) -> tuple[dict[str, Any], ...]:
        return self.resources[f"{locale}_locations"]

    def age_seconds(self, now: float) -> float:
        return max(0.0, now - self.fetched_at)

    def is_fresh(self, now: float, max_age: float = 86400.0) -> bool:
        return self.age_seconds(now) <= max_age


@dataclass(frozen=True)
class CatalogSyncResult:
    changed: bool
    stale: bool
    snapshot: CatalogSnapshot
    message: str
```

- [ ] **Step 4: Implement atomic versioned storage**

```python
# snapbot/catalog/store.py
from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

from snapbot.catalog.models import CatalogSnapshot


class CatalogStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.versions = self.root / "versions"
        self.pointer = self.root / "CURRENT"

    def save(self, snapshot: CatalogSnapshot) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        self.versions.mkdir(parents=True, exist_ok=True)
        target = self.versions / snapshot.version
        if target.exists():
            self._point_to(snapshot.version)
            return target
        temp = Path(tempfile.mkdtemp(prefix="catalog-", dir=self.root))
        try:
            for name, records in snapshot.resources.items():
                (temp / f"{name}.json").write_text(
                    json.dumps(list(records), ensure_ascii=False, separators=(",", ":")),
                    encoding="utf-8",
                )
            manifest = {
                "version": snapshot.version,
                "fetched_at": snapshot.fetched_at,
                "etags": snapshot.etags,
                "last_modified": snapshot.last_modified,
                "resources": list(snapshot.resources),
            }
            (temp / "manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(temp, target)
        except Exception:
            shutil.rmtree(temp, ignore_errors=True)
            raise
        self._point_to(snapshot.version)
        return target

    def _point_to(self, version: str) -> None:
        temp = self.pointer.with_suffix(".tmp")
        temp.write_text(version, encoding="utf-8")
        os.replace(temp, self.pointer)

    def load_current(self) -> CatalogSnapshot | None:
        if not self.pointer.exists():
            return None
        return self.load_version(self.pointer.read_text(encoding="utf-8").strip())

    def load_version(self, version: str) -> CatalogSnapshot | None:
        path = self.versions / version
        manifest_path = path / "manifest.json"
        if not manifest_path.exists():
            return None
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        resources = {
            name: tuple(json.loads((path / f"{name}.json").read_text(encoding="utf-8")))
            for name in manifest["resources"]
        }
        return CatalogSnapshot(
            version=manifest["version"],
            fetched_at=float(manifest["fetched_at"]),
            etags=dict(manifest.get("etags") or {}),
            last_modified=dict(manifest.get("last_modified") or {}),
            resources=resources,
        )
```

- [ ] **Step 5: Export the public types and ignore runtime data**

```python
# snapbot/catalog/__init__.py
from snapbot.catalog.models import CatalogSnapshot, CatalogSyncResult
from snapbot.catalog.store import CatalogStore

__all__ = ["CatalogSnapshot", "CatalogStore", "CatalogSyncResult"]
```

Append to `.gitignore`:

```text
data/catalog/
data/runtime/
```

- [ ] **Step 6: Run the focused and existing tests**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_catalog_store.py tests/test_collector.py -q
```

Expected: all selected tests pass; existing collector tests remain untouched.

- [ ] **Step 7: Commit**

```powershell
git add .gitignore snapbot/catalog tests/test_catalog_store.py
git commit -m "feat: add versioned card catalogue storage"
```

---

### Task 2: Latest Catalogue Synchronization

**Files:**
- Create: `snapbot/catalog/sync.py`
- Modify: `snapbot/catalog/__init__.py`
- Test: `tests/test_catalog_sync.py`

**Interfaces:**
- Consumes: `CatalogStore` and `CatalogSnapshot` from Task 1.
- Produces: `CatalogSyncer(store, http, clock).sync(current=None) -> CatalogSyncResult`; `validate_catalog(...)`.

- [ ] **Step 1: Write failing sync and validation tests**

```python
import json

import pytest

from snapbot.catalog import CatalogStore
from snapbot.catalog.sync import CatalogSyncError, CatalogSyncer, HttpResponse


class FakeHttp:
    def __init__(self, responses):
        self.responses = responses

    def get(self, url, etag=None):
        return self.responses[url]


def payload(cards, locations):
    return json.dumps({"en_cards": cards, "zh_cards": cards, "en_locations": locations, "zh_locations": locations})


def test_sync_rejects_missing_effects(tmp_path):
    urls = {
        "https://snapjson.untapped.gg/v2/latest/en/cards.json": HttpResponse(200, b'[{"defId":"A","name":"A","description":""}]', {}),
        "https://snapjson.untapped.gg/v2/latest/zh/cards.json": HttpResponse(200, b'[{"defId":"A","name":"A","description":""}]', {}),
        "https://snapjson.untapped.gg/v2/latest/en/locations.json": HttpResponse(200, b'[{"defId":"L","name":"L","description":"x"}]', {}),
        "https://snapjson.untapped.gg/v2/latest/zh/locations.json": HttpResponse(200, b'[{"defId":"L","name":"L","description":"x"}]', {}),
    }
    with pytest.raises(CatalogSyncError, match="description"):
        CatalogSyncer(CatalogStore(tmp_path), FakeHttp(urls)).sync()


def test_sync_returns_unchanged_on_all_304(tmp_path):
    from snapbot.catalog import CatalogSnapshot

    snapshot = CatalogSnapshot("v1", 1.0, {}, {}, {
        "en_cards": ({"defId": "A", "name": "A", "description": "x"},),
        "zh_cards": ({"defId": "A", "name": "A", "description": "x"},),
        "en_locations": ({"defId": "L", "name": "L", "description": "x"},),
        "zh_locations": ({"defId": "L", "name": "L", "description": "x"},),
    })
    http = FakeHttp({url: HttpResponse(304, b"", {}) for url in CatalogSyncer.SOURCES.values()})
    result = CatalogSyncer(CatalogStore(tmp_path), http).sync(snapshot)
    assert result.changed is False
    assert result.snapshot == snapshot
```

- [ ] **Step 2: Run RED**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_catalog_sync.py -v`

Expected: FAIL because `snapbot.catalog.sync` is missing.

- [ ] **Step 3: Implement HTTP and validation**

```python
# snapbot/catalog/sync.py
from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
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


def _records(content: bytes, name: str) -> tuple[dict[str, Any], ...]:
    data = json.loads(content)
    if not isinstance(data, list) or not data:
        raise CatalogSyncError(f"{name} must be a non-empty list")
    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise CatalogSyncError(f"{name}[{index}] must be an object")
        for field in ("defId", "name", "description"):
            if not str(item.get(field, "")).strip():
                raise CatalogSyncError(f"{name}[{index}] missing {field}")
    return tuple(data)


def validate_catalog(
    resources: Mapping[str, tuple[dict[str, Any], ...]],
    previous: CatalogSnapshot | None = None,
) -> None:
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
        if previous is not None and len(records) < len(previous.resources.get(name, ())) * 0.95:
            raise CatalogSyncError(f"{name} dropped by more than five percent")
```

- [ ] **Step 4: Implement the sync transaction**

```python
class CatalogSyncer:
    SOURCES = {
        "en_cards": "https://snapjson.untapped.gg/v2/latest/en/cards.json",
        "zh_cards": "https://snapjson.untapped.gg/v2/latest/zh/cards.json",
        "en_locations": "https://snapjson.untapped.gg/v2/latest/en/locations.json",
        "zh_locations": "https://snapjson.untapped.gg/v2/latest/zh/locations.json",
    }

    def __init__(self, store: CatalogStore, http: HttpClient | None = None, clock: Callable[[], float] = time.time):
        self.store = store
        self.http = http or UrllibHttpClient()
        self.clock = clock

    def sync(self, current: CatalogSnapshot | None = None) -> CatalogSyncResult:
        current = current or self.store.load_current()
        resources: dict[str, tuple[dict[str, Any], ...]] = {}
        etags: dict[str, str] = {}
        modified: dict[str, str] = {}
        changed = False
        for name, url in self.SOURCES.items():
            etag = current.etags.get(name) if current else None
            response = self.http.get(url, etag)
            if response.status == 304 and current is not None:
                resources[name] = current.resources[name]
                etags[name] = current.etags.get(name, "")
                modified[name] = current.last_modified.get(name, "")
                continue
            if response.status != 200:
                raise CatalogSyncError(f"{name} returned HTTP {response.status}")
            records = _records(response.body, name)
            resources[name] = records
            etags[name] = str(response.headers.get("ETag", ""))
            modified[name] = str(response.headers.get("Last-Modified", ""))
            changed = changed or current is None or records != current.resources.get(name)
        validate_catalog(resources, current)
        digest = hashlib.sha256(
            json.dumps(resources, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
        ).hexdigest()[:16]
        if current is not None and not changed:
            return CatalogSyncResult(False, False, current, "catalogue unchanged")
        snapshot = CatalogSnapshot(digest, self.clock(), etags, modified, resources)
        self.store.save(snapshot)
        return CatalogSyncResult(True, False, snapshot, f"saved catalogue {digest}")
```

- [ ] **Step 5: Run GREEN and all catalogue tests**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_catalog_store.py tests/test_catalog_sync.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit**

```powershell
git add snapbot/catalog tests/test_catalog_sync.py
git commit -m "feat: sync and validate latest card catalogues"
```

---

### Task 3: Structured Ability and Synergy Index

**Files:**
- Create: `snapbot/knowledge/__init__.py`
- Create: `snapbot/knowledge/abilities.py`
- Create: `snapbot/knowledge/synergies.py`
- Test: `tests/test_abilities.py`
- Test: `tests/test_synergies.py`

**Interfaces:**
- Consumes: `CatalogSnapshot`.
- Produces: `AbilityRecord`, `extract_ability(raw)`, `AbilityIndex.from_snapshot(snapshot)`, `SynergyEdge`, and `SynergyIndex.from_abilities(abilities)`.

- [ ] **Step 1: Write failing ability tests**

```python
from snapbot.knowledge.abilities import extract_ability


def test_extracts_destroy_trigger_and_effect():
    record = extract_ability({
        "defId": "Carnage",
        "name": "Carnage",
        "description": "<b>On Reveal:</b> Destroy your other cards here. +2 Power for each destroyed.",
        "cost": 2,
        "power": 2,
        "series": 3,
    })
    assert "on_reveal" in record.events
    assert "destroy" in record.effects
    assert "power" in record.effects
    assert "here" in record.targets
```

- [ ] **Step 2: Write failing synergy test**

```python
from snapbot.knowledge.abilities import AbilityIndex
from snapbot.knowledge.synergies import SynergyIndex


def test_destroy_source_links_to_destroy_payoff():
    abilities = AbilityIndex.from_records([
        {"defId": "Carnage", "name": "Carnage", "description": "On Reveal: Destroy your other cards here.", "cost": 2, "power": 2, "series": 3},
        {"defId": "Knull", "name": "Knull", "description": "Ongoing: Has the combined Power of all cards destroyed this game.", "cost": 6, "power": 0, "series": 5},
    ])
    edges = SynergyIndex.from_abilities(abilities).edges_for(["Carnage"], limit=10)
    assert any(edge.source_def_id == "Carnage" and edge.target_def_id == "Knull" for edge in edges)
```

- [ ] **Step 3: Run RED**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_abilities.py tests/test_synergies.py -v`

Expected: FAIL because the knowledge package is missing.

- [ ] **Step 4: Implement deterministic ability extraction**

```python
# snapbot/knowledge/abilities.py
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping


_TAG_RE = re.compile(r"<[^>]+>")
_EVENTS = {
    "on_reveal": r"\bon reveal\b",
    "ongoing": r"\bongoing\b",
    "activate": r"\bactivate\b",
    "discarded": r"\bwhen (?:this is|you) discard",
    "destroyed": r"\bwhen (?:this is|a card is) destroyed",
    "moved": r"\b(?:when|after).*moved\b",
    "played": r"\bwhen you play\b",
    "end_of_turn": r"\bend of turn\b",
}
_EFFECTS = ("destroy", "discard", "move", "add", "draw", "copy", "return", "double", "set", "cost", "power", "energy")


@dataclass(frozen=True)
class AbilityRecord:
    def_id: str
    name: str
    cost: int
    power: int
    series: str
    text: str
    events: tuple[str, ...]
    effects: tuple[str, ...]
    targets: tuple[str, ...]
    unresolved: bool = False


def extract_ability(raw: Mapping[str, Any]) -> AbilityRecord:
    text = re.sub(r"\s+", " ", _TAG_RE.sub(" ", str(raw.get("description", "")))).strip()
    lowered = text.lower()
    events = tuple(name for name, pattern in _EVENTS.items() if re.search(pattern, lowered))
    effects = tuple(word for word in _EFFECTS if re.search(rf"\b{re.escape(word)}", lowered))
    targets = tuple(word for word in ("here", "hand", "deck", "location", "enemy", "opponent") if word in lowered)
    return AbilityRecord(
        def_id=str(raw["defId"]),
        name=str(raw["name"]),
        cost=int(raw.get("cost", 0)),
        power=int(raw.get("power", 0)),
        series=str(raw.get("series", "")),
        text=text,
        events=events,
        effects=effects,
        targets=targets,
        unresolved=not bool(events or effects),
    )


class AbilityIndex:
    def __init__(self, records: Mapping[str, AbilityRecord]):
        self.records = dict(records)

    @staticmethod
    def from_records(records: Iterable[Mapping[str, Any]]) -> "AbilityIndex":
        parsed = [extract_ability(raw) for raw in records]
        return AbilityIndex({record.def_id: record for record in parsed})

    @staticmethod
    def from_snapshot(snapshot) -> "AbilityIndex":
        return AbilityIndex.from_records(snapshot.cards("en"))

    def get(self, def_id: str) -> AbilityRecord | None:
        return self.records.get(def_id)
```

- [ ] **Step 5: Implement directed synergy edges**

```python
# snapbot/knowledge/synergies.py
from __future__ import annotations

from dataclasses import dataclass

from snapbot.knowledge.abilities import AbilityIndex


@dataclass(frozen=True)
class SynergyEdge:
    source_def_id: str
    target_def_id: str
    mechanism: str
    rationale: str
    evidence: str


_PAYOFFS = {
    "destroy": ("destroyed", "destroy"),
    "discard": ("discarded", "discard"),
    "move": ("moved", "move"),
    "draw": ("draw",),
}


class SynergyIndex:
    def __init__(self, edges: list[SynergyEdge]):
        self.edges = edges

    @staticmethod
    def from_abilities(abilities: AbilityIndex) -> "SynergyIndex":
        records = list(abilities.records.values())
        edges: list[SynergyEdge] = []
        for source in records:
            for mechanism, payoff_words in _PAYOFFS.items():
                if mechanism not in source.effects:
                    continue
                for target in records:
                    if target.def_id == source.def_id:
                        continue
                    if any(word in target.text.lower() for word in payoff_words):
                        edges.append(SynergyEdge(
                            source.def_id,
                            target.def_id,
                            mechanism,
                            f"{source.name} provides {mechanism}; {target.name} benefits from it.",
                            f"{source.text} || {target.text}",
                        ))
        return SynergyIndex(edges)

    def edges_for(self, def_ids: list[str], limit: int = 30) -> list[SynergyEdge]:
        wanted = set(def_ids)
        return [edge for edge in self.edges if edge.source_def_id in wanted or edge.target_def_id in wanted][:limit]
```

- [ ] **Step 6: Export and run GREEN**

```python
# snapbot/knowledge/__init__.py
from snapbot.knowledge.abilities import AbilityIndex, AbilityRecord, extract_ability
from snapbot.knowledge.synergies import SynergyEdge, SynergyIndex

__all__ = ["AbilityIndex", "AbilityRecord", "SynergyEdge", "SynergyIndex", "extract_ability"]
```

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_abilities.py tests/test_synergies.py -q
```

Expected: PASS.

- [ ] **Step 7: Commit**

```powershell
git add snapbot/knowledge tests/test_abilities.py tests/test_synergies.py
git commit -m "feat: index card abilities and synergy edges"
```

---

### Task 4: Persistent Combo Memory

**Files:**
- Create: `snapbot/knowledge/memory.py`
- Modify: `snapbot/knowledge/__init__.py`
- Test: `tests/test_combo_memory.py`

**Interfaces:**
- Consumes: SQLite, card `def_id` values, mechanism names, and match evidence.
- Produces: `ComboObservation`, `ComboSummary`, and `ComboMemory.record`, `.summarize`, `.mark_stale`.

- [ ] **Step 1: Write failing memory tests**

```python
from snapbot.knowledge.memory import ComboMemory, ComboObservation


def test_combo_memory_aggregates_confirmed_evidence(tmp_path):
    memory = ComboMemory(tmp_path / "agent.sqlite")
    memory.record(ComboObservation("m1", 3, "Carnage", "Knull", "destroy", "confirmed", {"lane": 1}, "v1", 10.0))
    memory.record(ComboObservation("m2", 4, "Carnage", "Knull", "destroy", "confirmed", {"lane": 2}, "v1", 11.0))
    memory.record(ComboObservation("m3", 4, "Carnage", "Knull", "destroy", "failed", {}, "v1", 12.0))
    summary = memory.summarize(["Carnage", "Knull"])[0]
    assert summary.attempts == 3
    assert summary.confirmed == 2
    assert summary.failed == 1
```

- [ ] **Step 2: Run RED**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_combo_memory.py -v`

Expected: FAIL because `ComboMemory` is missing.

- [ ] **Step 3: Implement SQLite storage and aggregation**

```python
# snapbot/knowledge/memory.py
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ComboObservation:
    match_id: str
    turn: int
    source_def_id: str
    target_def_id: str
    mechanism: str
    status: str
    context: dict[str, Any]
    catalog_version: str
    observed_at: float


@dataclass(frozen=True)
class ComboSummary:
    source_def_id: str
    target_def_id: str
    mechanism: str
    attempts: int
    confirmed: int
    failed: int
    stale: bool


class ComboMemory:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(self.path)
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS combo_observations (
                id INTEGER PRIMARY KEY,
                match_id TEXT NOT NULL,
                turn INTEGER NOT NULL,
                source_def_id TEXT NOT NULL,
                target_def_id TEXT NOT NULL,
                mechanism TEXT NOT NULL,
                status TEXT NOT NULL,
                context_json TEXT NOT NULL,
                catalog_version TEXT NOT NULL,
                observed_at REAL NOT NULL,
                stale INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        self._connection.commit()

    def record(self, observation: ComboObservation) -> int:
        cursor = self._connection.execute(
            """
            INSERT INTO combo_observations
            (match_id, turn, source_def_id, target_def_id, mechanism, status,
             context_json, catalog_version, observed_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                observation.match_id,
                observation.turn,
                observation.source_def_id,
                observation.target_def_id,
                observation.mechanism,
                observation.status,
                json.dumps(observation.context, ensure_ascii=False),
                observation.catalog_version,
                observation.observed_at,
            ),
        )
        self._connection.commit()
        return int(cursor.lastrowid)

    def summarize(self, def_ids: list[str]) -> list[ComboSummary]:
        wanted = set(def_ids)
        rows = self._connection.execute(
            """
            SELECT source_def_id, target_def_id, mechanism,
                   COUNT(*) AS attempts,
                   SUM(CASE WHEN status = 'confirmed' THEN 1 ELSE 0 END) AS confirmed,
                   SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS failed,
                   MAX(stale) AS stale
            FROM combo_observations
            GROUP BY source_def_id, target_def_id, mechanism
            """
        ).fetchall()
        return [
            ComboSummary(*row)
            for row in rows
            if row[0] in wanted or row[1] in wanted
        ]

    def mark_stale(self, def_ids: set[str]) -> int:
        if not def_ids:
            return 0
        placeholders = ",".join("?" for _ in def_ids)
        cursor = self._connection.execute(
            f"UPDATE combo_observations SET stale = 1 "
            f"WHERE source_def_id IN ({placeholders}) OR target_def_id IN ({placeholders})",
            tuple(def_ids) + tuple(def_ids),
        )
        self._connection.commit()
        return cursor.rowcount

    def close(self) -> None:
        self._connection.close()
```

- [ ] **Step 4: Export and run GREEN**

Add `ComboMemory`, `ComboObservation`, and `ComboSummary` to `snapbot/knowledge/__init__.py`.

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_combo_memory.py tests/test_abilities.py tests/test_synergies.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git add snapbot/knowledge tests/test_combo_memory.py
git commit -m "feat: persist combo evidence in SQLite"
```

---

### Task 5: Live Observation and Legal Actions

**Files:**
- Create: `snapbot/live/observation.py`
- Test: `tests/test_live_observation.py`

**Interfaces:**
- Consumes: `StateFile` values from `ClientStateReader`, optional `CatalogSnapshot`, and visible client JSON.
- Produces: `LivePhase`, `ActionRef`, `GameObservation`, and `LiveObservationSource.observe()`.

- [ ] **Step 1: Write failing observation tests**

```python
import json

from snapbot.collectors.synthetic import build_game_state
from snapbot.live.observation import LivePhase, LiveObservationSource


def test_completed_fixture_is_reported_finished(tmp_path):
    state = build_game_state()
    (tmp_path / "GameState.json").write_text(json.dumps(state), encoding="utf-8")
    source = LiveObservationSource(tmp_path)
    observation = source.observe()
    assert observation is not None
    assert observation.phase == LivePhase.MATCH_ENDED


def test_missing_state_returns_none(tmp_path):
    assert LiveObservationSource(tmp_path).observe() is None
```

- [ ] **Step 2: Run RED**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_live_observation.py -v`

Expected: FAIL because `snapbot.live.observation` is missing.

- [ ] **Step 3: Implement the normalized observation**

```python
# snapbot/live/observation.py
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

from snapbot.collectors.client_state import ClientStateReader, deref
from snapbot.collectors.parser import find_result_message


class LivePhase(str, Enum):
    NO_CLIENT = "no_client"
    UNKNOWN = "unknown"
    MENU = "menu"
    IN_MATCH = "in_match"
    MATCH_ENDED = "match_ended"


@dataclass(frozen=True)
class ActionRef:
    action_id: str
    kind: str
    card_slot: int | None = None
    card_def_id: str | None = None
    lane: int | None = None


@dataclass
class GameObservation:
    snapshot_id: str
    client_revision: int
    phase: LivePhase
    match_id: str = ""
    turn: int = 0
    energy: int = 0
    stake: int = 1
    hand: list[dict[str, Any]] = field(default_factory=list)
    board: list[list[list[dict[str, Any]]]] = field(default_factory=list)
    locations: list[dict[str, Any]] = field(default_factory=list)
    legal_actions: list[ActionRef] = field(default_factory=list)
    visible_warnings: list[str] = field(default_factory=list)
```

- [ ] **Step 4: Implement visible-state parsing and action generation**

```python
def _get(data, *keys, default=None):
    value = data
    for key in keys:
        if not isinstance(value, Mapping) or key not in value:
            return default
        value = value[key]
    return value


def _turn(game: Mapping[str, Any]) -> int:
    for key in ("_turn", "_currentTurn", "Turn", "_turnsTaken"):
        value = game.get(key)
        if isinstance(value, int) and value >= 0:
            return value
    resolved = [
        int(card.get("TurnResolved", 0))
        for lane in game.get("_to", []) or []
        if isinstance(lane, Mapping)
        for key in ("_player1Cards", "_player2Cards")
        for card in lane.get(key, []) or []
        if isinstance(card, Mapping)
    ]
    return min(6, max(resolved, default=0)) + 1


def _visible_card(card: Mapping[str, Any], visible: bool) -> dict[str, Any]:
    result = {
        "def_id": str(card.get("CardDefId", "")) if visible else "",
        "hidden": not visible,
        "cost": card.get("Cost"),
        "power": card.get("Power"),
        "turn_resolved": card.get("TurnResolved"),
    }
    return result


class LiveObservationSource:
    def __init__(self, root: Path | None = None, local_account_id: str | None = None):
        self.reader = ClientStateReader(root)
        self.local_account_id = local_account_id
        self._revision = 0

    def observe(self) -> GameObservation | None:
        states = self.reader.read_all()
        game_file = states.get("GameState.json")
        if game_file is None:
            return None
        payload = deref(game_file.payload)
        digest = hashlib.sha256(
            "|".join(f"{name}:{state.sha256}" for name, state in sorted(states.items())).encode()
        ).hexdigest()
        self._revision += 1
        result = find_result_message(payload)
        remote = _get(payload, "RemoteGame", default={}) or {}
        game = remote.get("GameState", {}) or {}
        if result:
            return GameObservation(digest, self._revision, LivePhase.MATCH_ENDED, _get(result, "GameId", default=""))
        lanes = game.get("_to") or []
        players = game.get("_players") or []
        if not lanes or not players:
            return GameObservation(digest, self._revision, LivePhase.MENU)
        turn = _turn(game)
        local_index = 0 if game.get("_localIsPlayer1", True) else 1
        serialized_player = local_index + 1
        played = remote.get("ClientPlayerInfo", {}).get("CardsPlayed", []) or []
        spent = sum(int(card.get("cost", 0)) for card in played if card.get("player") == serialized_player and card.get("turn") == turn)
        energy = max(0, min(turn, 6) - spent)
        location_ids = _get(result, "LocationDefIdsAtEndOfGame", default=[]) or []
        locations = []
        for index, lane in enumerate(lanes[:3]):
            defined = _get(lane, "DefId", default=None)
            locations.append({"def_id": defined or (location_ids[index] if index < len(location_ids) else "")})
        board = [
            [[_visible_card(card, owner == 0) for card in (lanes[lane_index].get(f"_player{owner + 1}Cards", []) if lane_index < len(lanes) else [])]
             for lane_index in range(3)]
            for owner in (0, 1)
        ]
        hand = self._hand(remote, turn, serialized_player)
        actions = [
            ActionRef(f"play:{slot}:{lane}", "play", slot, card["def_id"], lane)
            for slot, card in enumerate(hand)
            for lane in range(3)
            if int(card.get("cost", 99)) <= energy and len(board[0][lane]) < 4
        ]
        actions.extend([
            ActionRef("end_turn", "end_turn"),
            ActionRef("snap", "snap"),
            ActionRef("retreat", "retreat"),
        ])
        return GameObservation(
            digest, self._revision, LivePhase.IN_MATCH,
            match_id=str(_get(remote, "ClientGameInfo", "GameId", default="")),
            turn=turn, energy=energy, hand=hand, board=board,
            locations=locations, legal_actions=actions,
        )

    def _hand(self, remote: Mapping[str, Any], turn: int, player: int) -> list[dict[str, Any]]:
        info = remote.get("ClientPlayerInfo", {}) or {}
        drawn = [card for card in info.get("CardsDrawn", []) or [] if int(card.get("TurnDrawn", 0)) <= turn]
        remaining = list(drawn)
        for played in info.get("CardsPlayed", []) or []:
            if played.get("player") != player or played.get("turn", 99) > turn:
                continue
            for index, card in enumerate(remaining):
                if card.get("CardDefId") == played.get("card"):
                    remaining.pop(index)
                    break
        return [
            {"slot": index, "def_id": str(card.get("CardDefId", "")), "cost": int(card.get("cost", 0))}
            for index, card in enumerate(remaining)
        ]
```

- [ ] **Step 5: Run GREEN**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_live_observation.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit**

```powershell
git add snapbot/live/observation.py tests/test_live_observation.py
git commit -m "feat: normalize live game observations"
```

---

### Task 6: Snapshot-Bound Action Execution

**Files:**
- Create: `snapbot/live/execution.py`
- Test: `tests/test_live_execution.py`

**Interfaces:**
- Consumes: `GameObservation`, `ActionRef`, `MouseController`, `LiveLayout`, and a window-rectangle callable.
- Produces: `ExecutionResult` and `ActionExecutor.execute(snapshot_id, action_id)`.

- [ ] **Step 1: Write failing stale and duplicate tests**

```python
from snapbot.live.execution import ActionExecutor
from snapbot.live.geometry import Rect
from snapbot.live.input import InputConfig, MouseController


def test_rejects_stale_snapshot():
    mouse = MouseController(InputConfig(dry_run=True))
    executor = ActionExecutor(lambda: None, mouse, lambda: Rect(0, 0, 1000, 600))
    result = executor.execute("old", "end_turn")
    assert result.accepted is False
    assert "stale" in result.reason
```

- [ ] **Step 2: Run RED**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_live_execution.py -v`

Expected: FAIL because `ActionExecutor` is missing.

- [ ] **Step 3: Implement the transaction**

```python
# snapbot/live/execution.py
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

from snapbot.live.geometry import LiveLayout, Rect
from snapbot.live.input import MouseController
from snapbot.live.observation import GameObservation


@dataclass(frozen=True)
class ExecutionResult:
    accepted: bool
    executed: bool
    verified: bool
    state_changed: bool
    reason: str
    record_id: str | None


class ActionExecutor:
    def __init__(
        self,
        observe: Callable[[], GameObservation | None],
        mouse: MouseController,
        window: Callable[[], Rect],
        layout: LiveLayout | None = None,
        max_actions: int = 120,
    ):
        self.observe = observe
        self.mouse = mouse
        self.window = window
        self.layout = layout or LiveLayout()
        self.max_actions = max_actions
        self._action_count = 0
        self._executed: set[tuple[str, str]] = set()

    def execute(self, snapshot_id: str, action_id: str) -> ExecutionResult:
        if self._action_count >= self.max_actions:
            return ExecutionResult(False, False, False, False, "action budget exhausted", None)
        current = self.observe()
        if current is None or current.snapshot_id != snapshot_id:
            return ExecutionResult(False, False, False, False, "stale snapshot", None)
        action = next((item for item in current.legal_actions if item.action_id == action_id), None)
        if action is None:
            return ExecutionResult(False, False, False, False, "illegal action", None)
        key = (snapshot_id, action_id)
        if key in self._executed:
            return ExecutionResult(False, False, False, False, "duplicate action", None)
        rect = self.window()
        if action.kind == "play":
            self.mouse.drag(self.layout.hand_point(rect, action.card_slot or 0), self.layout.lane_point(rect, action.lane or 0), rect)
        elif action.kind == "end_turn":
            self.mouse.click(self.layout.button_point(rect, "end_turn"), rect)
        elif action.kind == "snap":
            self.mouse.click(self.layout.button_point(rect, "snap_button"), rect)
            self.mouse.click(self.layout.button_point(rect, "snap_confirm"), rect)
        elif action.kind == "retreat":
            self.mouse.click(self.layout.button_point(rect, "retreat_button"), rect)
            self.mouse.click(self.layout.button_point(rect, "retreat_confirm"), rect)
        self._executed.add(key)
        self._action_count += 1
        after = self.observe()
        changed = after is not None and (
            after.snapshot_id != snapshot_id
            or after.phase.value != current.phase.value
            or action.kind == "play"
        )
        return ExecutionResult(True, True, changed, changed, "executed" if changed else "executed; change not observed", action_id)
```

- [ ] **Step 4: Add a verified play test**

```python
def test_play_is_dry_run_and_accepted():
    from snapbot.live.observation import ActionRef, GameObservation, LivePhase

    before = GameObservation("s1", 1, LivePhase.IN_MATCH, legal_actions=[
        ActionRef("play:0:1", "play", 0, "Hulk", 1)
    ])
    after = GameObservation("s2", 2, LivePhase.IN_MATCH)
    observations = iter([before, before, after])
    mouse = MouseController(InputConfig(dry_run=True))
    executor = ActionExecutor(lambda: next(observations, after), mouse, lambda: Rect(0, 0, 1000, 600))
    result = executor.execute("s1", "play:0:1")
    assert result.accepted and result.verified
    assert mouse.history[0]["gesture"] == "drag"
```

- [ ] **Step 5: Run GREEN and existing live tests**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_live_execution.py tests/test_live.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit**

```powershell
git add snapbot/live/execution.py tests/test_live_execution.py
git commit -m "feat: bind live actions to observation snapshots"
```

---

### Task 7: MCP Tool Service and Stdio Server

**Files:**
- Create: `snapbot/mcp/__init__.py`
- Create: `snapbot/mcp/service.py`
- Create: `snapbot/mcp/server.py`
- Modify: `requirements.txt`
- Modify: `pyproject.toml`
- Test: `tests/test_mcp_service.py`

**Interfaces:**
- Consumes: `LiveObservationSource`, `ActionExecutor`, `AbilityIndex`, `SynergyIndex`, and `ComboMemory`.
- Produces: `SnapToolService` methods matching the approved MCP contracts.

- [ ] **Step 1: Install the MCP development dependency**

Run:

```powershell
.\.venv\Scripts\python.exe -m pip install "mcp>=1.30,<2"
```

Expected: installation succeeds.

- [ ] **Step 2: Write a failing service test**

```python
from snapbot.knowledge.abilities import AbilityIndex
from snapbot.mcp.service import SnapToolService


class Source:
    def __init__(self, value):
        self.value = value

    def observe(self):
        return self.value


def test_get_card_returns_visible_catalogue_record():
    abilities = AbilityIndex.from_records([
        {"defId": "Hulk", "name": "Hulk", "description": "Big.", "cost": 6, "power": 12, "series": 1}
    ])
    service = SnapToolService(Source(None), None, abilities, None, None, "v1")
    card = service.get_card("Hulk")
    assert card["name"] == "Hulk"
    assert card["cost"] == 6
```

- [ ] **Step 3: Run RED**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_mcp_service.py -v`

Expected: FAIL because `SnapToolService` is missing.

- [ ] **Step 4: Implement transport-independent tools**

```python
# snapbot/mcp/service.py
from __future__ import annotations

from dataclasses import asdict

from snapbot.knowledge.abilities import AbilityIndex
from snapbot.knowledge.memory import ComboMemory
from snapbot.knowledge.synergies import SynergyIndex
from snapbot.live.execution import ActionExecutor
from snapbot.live.observation import LiveObservationSource


class SnapToolService:
    def __init__(
        self,
        source: LiveObservationSource,
        executor: ActionExecutor | None,
        abilities: AbilityIndex,
        synergies: SynergyIndex | None,
        combo: ComboMemory | None,
        catalog_version: str,
    ):
        self.source = source
        self.executor = executor
        self.abilities = abilities
        self.synergies = synergies
        self.combo = combo
        self.catalog_version = catalog_version

    def observe_game(self) -> dict | None:
        observation = self.source.observe()
        return asdict(observation) if observation is not None else None

    def get_card(self, def_id: str) -> dict:
        record = self.abilities.get(def_id)
        if record is None:
            return {"error": "unknown card", "def_id": def_id}
        return {**asdict(record), "catalog_version": self.catalog_version}

    def get_synergies(self, def_ids: list[str], limit: int = 30) -> list[dict]:
        if self.synergies is None:
            return []
        return [asdict(edge) for edge in self.synergies.edges_for(def_ids, limit=min(max(limit, 1), 100))]

    def get_combo_memory(self, def_ids: list[str]) -> list[dict]:
        if self.combo is None:
            return []
        return [asdict(item) for item in self.combo.summarize(def_ids)]

    def execute_action(self, snapshot_id: str, action_id: str) -> dict:
        if self.executor is None:
            return {"accepted": False, "reason": "executor unavailable"}
        return asdict(self.executor.execute(snapshot_id, action_id))
```

- [ ] **Step 5: Add FastMCP transport**

```python
# snapbot/mcp/server.py
from __future__ import annotations

import os
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from snapbot.catalog import CatalogStore
from snapbot.knowledge import AbilityIndex, ComboMemory, SynergyIndex
from snapbot.live.execution import ActionExecutor
from snapbot.live.input import MouseController
from snapbot.live.observation import LiveObservationSource
from snapbot.live.window import window_rect_or_default
from snapbot.mcp.service import SnapToolService


store = CatalogStore(Path(os.environ.get("SNAPBOT_CATALOG_DIR", "data/catalog")))
snapshot = store.load_current()
if snapshot is None:
    raise RuntimeError("catalogue not initialized; run snapbot catalog-sync first")
abilities = AbilityIndex.from_snapshot(snapshot)
source = LiveObservationSource(os.environ.get("SNAPBOT_CLIENT_STATE_DIR") or None)
executor = ActionExecutor(
    source.observe,
    MouseController(dry_run=False),
    window_rect_or_default,
    max_actions=int(os.environ.get("SNAPBOT_MAX_ACTIONS_PER_MATCH", "120")),
)
service = SnapToolService(
    source,
    executor,
    abilities,
    SynergyIndex.from_abilities(abilities),
    ComboMemory(Path("data/runtime/combo.sqlite")),
    snapshot.version,
)
mcp = FastMCP("snapbot")


@mcp.tool()
def observe_game() -> dict | None:
    """Return the current player-visible game state and legal semantic actions."""
    return service.observe_game()


@mcp.tool()
def execute_action(snapshot_id: str, action_id: str) -> dict:
    """Execute one legal action from the supplied observation snapshot."""
    return service.execute_action(snapshot_id, action_id)


@mcp.tool()
def get_card(def_id: str) -> dict:
    """Return the current-card definition and parsed effect tags."""
    return service.get_card(def_id)


@mcp.tool()
def get_synergies(def_ids: list[str], limit: int = 30) -> list[dict]:
    """Return evidence-bearing card relationships for the supplied definitions."""
    return service.get_synergies(def_ids, limit)


@mcp.tool()
def get_combo_memory(def_ids: list[str]) -> list[dict]:
    """Return aggregated combo evidence learned only from visible play."""
    return service.get_combo_memory(def_ids)


if __name__ == "__main__":
    mcp.run(transport="stdio")
```

- [ ] **Step 6: Add dependencies**

Append to `requirements.txt`:

```text
mcp>=1.30,<2
openai-agents==0.24.0
```

Add to `pyproject.toml` dependencies:

```toml
"mcp>=1.30,<2",
"openai-agents==0.24.0",
```

- [ ] **Step 7: Run focused tests**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_mcp_service.py -q
```

Expected: PASS.

- [ ] **Step 8: Commit**

```powershell
git add snapbot/mcp tests/test_mcp_service.py requirements.txt pyproject.toml
git commit -m "feat: expose Snap knowledge through MCP"
```

---

### Task 8: Per-Match Agents SDK Runner

**Files:**
- Create: `snapbot/agent/__init__.py`
- Create: `snapbot/agent/config.py`
- Create: `snapbot/agent/runner.py`
- Test: `tests/test_agent_runner.py`

**Interfaces:**
- Consumes: `MCPServerStdio`, `Agent`, `Runner`, the MCP server module, and a fake model-runtime protocol in tests.
- Produces: `DeckConfig`, `AgentsMatchRuntime`, and `MatchRunner.run_match(observation) -> MatchRunResult`.

- [ ] **Step 1: Install the Agents SDK**

Run:

```powershell
.\.venv\Scripts\python.exe -m pip install "openai-agents==0.24.0"
```

Expected: installation succeeds.

- [ ] **Step 2: Write a failing runner test with a fake runtime**

```python
from snapbot.agent.runner import MatchRunner
from snapbot.live.observation import GameObservation, LivePhase


class FakeRuntime:
    def run_match(self, observation, max_decisions=120):
        return f"finished {observation.snapshot_id} after {max_decisions}"


def test_match_runner_returns_runtime_output():
    observation = GameObservation("s1", 1, LivePhase.IN_MATCH, turn=2)
    result = MatchRunner(FakeRuntime()).run_match(observation)
    assert result.final_output.startswith("finished s1")
```

- [ ] **Step 3: Run RED**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_agent_runner.py -v`

Expected: FAIL because `snapbot.agent.runner` is missing.

- [ ] **Step 4: Implement configuration and runner**

```python
# snapbot/agent/config.py
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DeckConfig:
    name: str
    card_def_ids: tuple[str, ...]

    def validate(self) -> None:
        if len(self.card_def_ids) != 12 or len(set(self.card_def_ids)) != 12:
            raise ValueError("fixed deck must contain 12 unique card def ids")

    @staticmethod
    def load(path: Path) -> "DeckConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        config = DeckConfig(str(data["name"]), tuple(str(card) for card in data["card_def_ids"]))
        config.validate()
        return config
```

```python
# snapbot/agent/runner.py
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Protocol

from snapbot.live.observation import GameObservation


@dataclass(frozen=True)
class MatchRunResult:
    final_output: str


class MatchRuntime(Protocol):
    def run_match(self, observation: GameObservation, max_decisions: int = 120) -> str: ...


class MatchRunner:
    def __init__(self, runtime: MatchRuntime):
        self.runtime = runtime

    def run_match(self, observation: GameObservation) -> MatchRunResult:
        return MatchRunResult(self.runtime.run_match(observation))


class AgentsMatchRuntime:
    INSTRUCTIONS = """Play the current match to completion.
Call observe_game before every decision. Choose exactly one action_id from the
latest legal_actions and call execute_action with that snapshot_id. Query
get_card, get_synergies, or get_combo_memory only when useful. Never invent
actions, coordinates, hidden information, or stale snapshot ids. When the
observation phase is match_ended, stop and report the visible result."""

    def __init__(self, model: str | None = None, max_turns: int = 160, dry_run: bool = False):
        self.model = model
        self.max_turns = max_turns
        self.dry_run = dry_run

    def run_match(self, observation: GameObservation, max_decisions: int = 120) -> str:
        return asyncio.run(self._run(observation, max_decisions))

    async def _run(self, observation: GameObservation, max_decisions: int) -> str:
        from agents import Agent, Runner
        from agents.mcp import MCPServerStdio

        params = {
            "command": __import__("sys").executable,
            "args": ["-m", "snapbot.mcp.server"],
            "cwd": str(__import__("pathlib").Path(__file__).resolve().parents[2]),
        }
        async with MCPServerStdio(name="snapbot", params=params) as server:
            agent = Agent(
                name="Marvel Snap player",
                instructions=self.INSTRUCTIONS,
                mcp_servers=[server],
                model=self.model,
            )
            prompt = (
                f"Play the match from snapshot {observation.snapshot_id}. "
                f"Use at most {max_decisions} action calls."
            )
            result = await Runner.run(agent, prompt)
            return str(result.final_output or "")
```

- [ ] **Step 5: Run GREEN**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_agent_runner.py -q
```

Expected: PASS without making a model request.

- [ ] **Step 6: Commit**

```powershell
git add snapbot/agent tests/test_agent_runner.py
git commit -m "feat: add per-match Agents SDK runner"
```

---

### Task 9: Combo Trace and Post-Match Attribution

**Files:**
- Create: `snapbot/knowledge/attribution.py`
- Modify: `snapbot/mcp/service.py`
- Modify: `snapbot/knowledge/__init__.py`
- Test: `tests/test_attribution.py`

**Interfaces:**
- Consumes: `GameObservation`, `SynergyIndex`, and `ComboMemory`.
- Produces: `MatchTraceEntry`, `ComboAttributor.attribute(entries, synergies)`, and automatic Combo Memory recording when the MCP service first observes `MATCH_ENDED`.

- [ ] **Step 1: Write the failing attribution test**

```python
from snapbot.knowledge.attribution import ComboAttributor, MatchTraceEntry
from snapbot.knowledge.synergies import SynergyEdge, SynergyIndex
from snapbot.live.observation import ActionRef, GameObservation, LivePhase


def test_visible_power_change_confirms_destroy_payoff():
    before = GameObservation("s1", 1, LivePhase.IN_MATCH, match_id="m1", turn=4, board=[
        [], [], []
    ])
    before.board[0][1] = [{"def_id": "Knull", "hidden": False, "power": 2}]
    after = GameObservation("s2", 2, LivePhase.IN_MATCH, match_id="m1", turn=4, board=[
        [], [], []
    ])
    after.board[0][1] = [{"def_id": "Knull", "hidden": False, "power": 5}]
    entry = MatchTraceEntry(before, ActionRef("play:0:1", "play", 0, "Carnage", 1), after)
    synergies = SynergyIndex([
        SynergyEdge("Carnage", "Knull", "destroy", "Destroy feeds Knull", "evidence")
    ])
    observations = ComboAttributor().attribute([entry], synergies, "v1", 100.0)
    assert observations[0].status == "confirmed"
    assert observations[0].target_def_id == "Knull"
```

- [ ] **Step 2: Run RED**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_attribution.py -v`

Expected: FAIL because `snapbot.knowledge.attribution` is missing.

- [ ] **Step 3: Implement trace attribution**

```python
# snapbot/knowledge/attribution.py
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from snapbot.knowledge.memory import ComboObservation
from snapbot.knowledge.synergies import SynergyIndex
from snapbot.live.observation import ActionRef, GameObservation


@dataclass(frozen=True)
class MatchTraceEntry:
    before: GameObservation
    action: ActionRef
    after: GameObservation


def _powers(observation: GameObservation) -> dict[str, list[float]]:
    result: dict[str, list[float]] = defaultdict(list)
    for owner in observation.board:
        for lane in owner:
            for card in lane:
                if not card.get("hidden") and card.get("def_id") and card.get("power") is not None:
                    result[str(card["def_id"])].append(float(card["power"]))
    return result


class ComboAttributor:
    def attribute(
        self,
        entries: list[MatchTraceEntry],
        synergies: SynergyIndex,
        catalog_version: str,
        observed_at: float,
    ) -> list[ComboObservation]:
        result: list[ComboObservation] = []
        for entry in entries:
            if entry.action.kind != "play" or not entry.action.card_def_id:
                continue
            edges = [edge for edge in synergies.edges if edge.source_def_id == entry.action.card_def_id]
            before_power = _powers(entry.before)
            after_power = _powers(entry.after)
            for edge in edges:
                before = before_power.get(edge.target_def_id, [])
                after = after_power.get(edge.target_def_id, [])
                visible = bool(before or after)
                if not visible:
                    continue
                changed = before != after
                status = "confirmed" if changed else "unconfirmed"
                result.append(ComboObservation(
                    match_id=entry.before.match_id,
                    turn=entry.before.turn,
                    source_def_id=edge.source_def_id,
                    target_def_id=edge.target_def_id,
                    mechanism=edge.mechanism,
                    status=status,
                    context={
                        "lane": entry.action.lane,
                        "before_power": before,
                        "after_power": after,
                    },
                    catalog_version=catalog_version,
                    observed_at=observed_at,
                ))
        return result
```

- [ ] **Step 4: Connect trace collection to the MCP service**

Add `trace: list[MatchTraceEntry]` and `_finalized_match: str | None` fields to `SnapToolService`. In `observe_game`, finalize once when phase is `MATCH_ENDED`:

```python
def observe_game(self) -> dict | None:
    observation = self.source.observe()
    if observation is None:
        return None
    if observation.phase.value == "match_ended" and self._finalized_match != observation.match_id:
        if self.combo is not None and self.synergies is not None:
            for evidence in ComboAttributor().attribute(
                self._trace, self.synergies, self.catalog_version, time.time()
            ):
                self.combo.record(evidence)
        self._finalized_match = observation.match_id
        self._trace.clear()
    return asdict(observation)
```

In `execute_action`, call `source.observe()` before and after the executor, then append a `MatchTraceEntry` when the action was accepted and both observations exist.

- [ ] **Step 5: Run GREEN**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_attribution.py tests/test_mcp_service.py tests/test_combo_memory.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit**

```powershell
git add snapbot/knowledge snapbot/mcp tests/test_attribution.py
git commit -m "feat: learn visible combos from match traces"
```

---

### Task 10: Continuous Ladder Supervisor and Live Navigation

**Files:**
- Create: `snapbot/agent/ladder.py`
- Create: `snapbot/live/ladder.py`
- Modify: `snapbot/live/geometry.py`
- Test: `tests/test_ladder.py`

**Interfaces:**
- Consumes: `DeckConfig`, `MatchRunner`, a ladder-controller protocol, a clock, and a stop-file path.
- Produces: `LadderRunResult`, `LadderSupervisor.run(max_matches)`, and `LiveLadderController`.

- [ ] **Step 1: Write a failing 20-match simulation test**

```python
import asyncio

from snapbot.agent.config import DeckConfig
from snapbot.agent.ladder import LadderSupervisor
from snapbot.live.observation import GameObservation, LivePhase


class Controller:
    def __init__(self):
        self.started = 0
        self.finished = 0

    async def prepare(self, deck):
        return True

    async def start_match(self):
        self.started += 1

    async def wait_for_match(self, timeout):
        return GameObservation(str(self.started), self.started, LivePhase.IN_MATCH, match_id=str(self.started))

    async def wait_for_result(self, timeout):
        self.finished += 1
        return GameObservation(f"r{self.started}", self.started, LivePhase.MATCH_ENDED, match_id=str(self.started))


class Runner:
    def run_match(self, observation):
        from snapbot.agent.runner import MatchRunResult
        return MatchRunResult("won")


def test_supervisor_runs_sequential_matches(tmp_path):
    controller = Controller()
    deck = DeckConfig("test", tuple(f"Card{i}" for i in range(12)))
    supervisor = LadderSupervisor(controller, Runner(), deck, stop_file=tmp_path / "STOP", sleep=lambda _: asyncio.sleep(0))
    result = asyncio.run(supervisor.run(max_matches=20))
    assert controller.started == 20
    assert result.completed == 20
```

- [ ] **Step 2: Run RED**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_ladder.py -v`

Expected: FAIL because `snapbot.agent.ladder` is missing.

- [ ] **Step 3: Implement the supervisor**

```python
# snapbot/agent/ladder.py
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Awaitable, Callable, Protocol

from snapbot.agent.config import DeckConfig
from snapbot.agent.runner import MatchRunner, MatchRunResult
from snapbot.live.observation import GameObservation


class LadderController(Protocol):
    async def prepare(self, deck: DeckConfig) -> bool: ...
    async def start_match(self) -> None: ...
    async def wait_for_match(self, timeout: float) -> GameObservation: ...
    async def wait_for_result(self, timeout: float) -> GameObservation: ...
    def current_observation(self) -> GameObservation: ...


@dataclass(frozen=True)
class LadderRunResult:
    completed: int
    stopped_reason: str
    outputs: tuple[str, ...]


class LadderSupervisor:
    def __init__(
        self,
        controller: LadderController,
        runner: MatchRunner,
        deck: DeckConfig,
        *,
        stop_file: Path,
        cooldown: float = 20.0,
        match_timeout: float = 900.0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        self.controller = controller
        self.runner = runner
        self.deck = deck
        self.stop_file = Path(stop_file)
        self.cooldown = cooldown
        self.match_timeout = match_timeout
        self.sleep = sleep

    async def run(self, max_matches: int) -> LadderRunResult:
        self.deck.validate()
        if not await self.controller.prepare(self.deck):
            return LadderRunResult(0, "deck_unavailable", ())
        outputs: list[str] = []
        for _ in range(max_matches):
            if self.stop_file.exists():
                return LadderRunResult(len(outputs), "stop_requested", tuple(outputs))
            await self.controller.start_match()
            await self.controller.wait_for_match(self.match_timeout)
            observation = self.controller.current_observation()
            output = self.runner.run_match(observation).final_output
            await self.controller.wait_for_result(self.match_timeout)
            outputs.append(output)
            if len(outputs) < max_matches:
                await self.sleep(self.cooldown)
        return LadderRunResult(len(outputs), "max_matches", tuple(outputs))
```

Add `current_observation()` to the controller protocol and fake:

```python
def current_observation(self):
    return GameObservation(str(self.started), self.started, LivePhase.IN_MATCH)
```

- [ ] **Step 4: Add fixed-deck and stop-file tests**

```python
def test_supervisor_stops_when_stop_file_exists(tmp_path):
    stop = tmp_path / "STOP"
    stop.write_text("stop", encoding="utf-8")
    controller = Controller()
    deck = DeckConfig("test", tuple(f"Card{i}" for i in range(12)))
    supervisor = LadderSupervisor(controller, Runner(), deck, stop_file=stop)
    result = asyncio.run(supervisor.run(max_matches=3))
    assert result.stopped_reason == "stop_requested"
    assert controller.started == 0
```

- [ ] **Step 5: Run GREEN**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_ladder.py -q
```

Expected: PASS and 20 simulated matches complete.

- [ ] **Step 6: Add live ladder menu coordinates**

Extend `LiveLayout` in `snapbot/live/geometry.py` with:

```python
play_button: tuple[float, float] = (0.83, 0.91)
deck_button: tuple[float, float] = (0.12, 0.90)
deck_first_slot: tuple[float, float] = (0.20, 0.32)
post_match_continue: tuple[float, float] = (0.50, 0.78)
```

Include these fields in `to_json()` through `asdict` automatically and convert them back to tuples in `LiveLayout.load()`.

- [ ] **Step 7: Implement the live controller**

```python
# snapbot/live/ladder.py
from __future__ import annotations

import asyncio
import time
from pathlib import Path

from snapbot.agent.config import DeckConfig
from snapbot.live.geometry import LiveLayout
from snapbot.live.input import MouseController
from snapbot.live.observation import GameObservation, LiveObservationSource, LivePhase
from snapbot.live.window import window_rect_or_default


class LiveLadderController:
    def __init__(
        self,
        client_root: Path | None = None,
        layout: LiveLayout | None = None,
        mouse: MouseController | None = None,
        poll_interval: float = 0.5,
        dry_run: bool = True,
    ):
        self.source = LiveObservationSource(client_root)
        self.layout = layout or LiveLayout.load()
        self.mouse = mouse or MouseController(dry_run=dry_run)
        self.poll_interval = poll_interval
        self._current: GameObservation | None = None

    def current_observation(self) -> GameObservation:
        if self._current is None:
            raise RuntimeError("no current observation")
        return self._current

    async def prepare(self, deck: DeckConfig) -> bool:
        deck.validate()
        self._current = self.source.observe()
        return self._current is not None

    async def start_match(self) -> None:
        rect = window_rect_or_default()
        self.mouse.click(self.layout.button_point(rect, "play_button"), rect)

    async def wait_for_match(self, timeout: float) -> GameObservation:
        return await self._wait_for(LivePhase.IN_MATCH, timeout)

    async def wait_for_result(self, timeout: float) -> GameObservation:
        return await self._wait_for(LivePhase.MATCH_ENDED, timeout)

    async def _wait_for(self, phase: LivePhase, timeout: float) -> GameObservation:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            observation = self.source.observe()
            if observation is not None and observation.phase == phase:
                self._current = observation
                return observation
            await asyncio.sleep(self.poll_interval)
        raise TimeoutError(f"timed out waiting for {phase.value}")
```

- [ ] **Step 8: Run live/ladder tests**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_ladder.py tests/test_live.py -q
```

Expected: PASS.

- [ ] **Step 9: Commit**

```powershell
git add snapbot/agent/ladder.py snapbot/live/ladder.py snapbot/live/geometry.py tests/test_ladder.py
git commit -m "feat: add continuous ladder supervisor"
```

---

### Task 11: CLI, Final Catalogue Command, and Verification

**Files:**
- Modify: `snapbot/cli.py`
- Modify: `README.md`
- Test: `tests/test_catalog_sync.py`
- Test: `tests/test_ladder.py`

**Interfaces:**
- Consumes: all previous services.
- Produces: `snapbot catalog-sync` and `snapbot agent-run --config ... --max-matches N` commands.

- [ ] **Step 1: Add parser tests through command invocation**

```python
from snapbot.cli import build_parser


def test_cli_exposes_catalog_and_agent_commands():
    parser = build_parser()
    assert parser.parse_args(["catalog-sync"]).command == "catalog-sync"
    assert parser.parse_args(["agent-run", "--config", "deck.json", "--max-matches", "2"]).max_matches == 2
```

- [ ] **Step 2: Run RED**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_catalog_sync.py -v`

Expected: FAIL because the subcommands are not registered.

- [ ] **Step 3: Add CLI handlers**

Add to `snapbot/cli.py`:

```python
def cmd_catalog_sync(args: argparse.Namespace) -> int:
    from snapbot.catalog import CatalogStore
    from snapbot.catalog.sync import CatalogSyncer

    store = CatalogStore(Path(args.root))
    result = CatalogSyncer(store).sync()
    print(json.dumps({"changed": result.changed, "version": result.snapshot.version, "message": result.message}, indent=2))
    return 0


def cmd_agent_run(args: argparse.Namespace) -> int:
    import asyncio
    import time

    from snapbot.agent.config import DeckConfig
    from snapbot.agent.ladder import LadderSupervisor
    from snapbot.agent.runner import AgentsMatchRuntime, MatchRunner
    from snapbot.catalog import CatalogStore
    from snapbot.catalog.sync import CatalogSyncer
    from snapbot.live.input import InputConfig, MouseController
    from snapbot.live.ladder import LiveLadderController
    from snapbot.paths import RUNS_DIR

    catalogue_store = CatalogStore(Path("data/catalog"))
    sync_result = CatalogSyncer(catalogue_store).sync()
    if not sync_result.snapshot.is_fresh(time.time(), max_age=86400.0):
        print("catalogue is older than 24 hours; refusing to start a new match", file=sys.stderr)
        return 2
    deck = DeckConfig.load(Path(args.config))
    controller = LiveLadderController(
        client_root=Path(args.root) if args.root else None,
        mouse=MouseController(InputConfig(dry_run=not args.live)),
        dry_run=not args.live,
    )
    supervisor = LadderSupervisor(
        controller,
        MatchRunner(AgentsMatchRuntime(model=args.model)),
        deck,
        stop_file=RUNS_DIR / "STOP",
        cooldown=args.cooldown,
    )
    result = asyncio.run(supervisor.run(max_matches=args.max_matches))
    print(json.dumps(result.__dict__, ensure_ascii=False, indent=2))
    return 0 if result.stopped_reason in {"max_matches", "stop_requested"} else 2
```

Register:

```python
catalog_sync = sub.add_parser("catalog-sync", help="sync the latest complete card catalogue")
catalog_sync.add_argument("--root", default="data/catalog")
catalog_sync.set_defaults(func=cmd_catalog_sync)

agent_run = sub.add_parser("agent-run", help="run the continuous fixed-deck ladder agent")
agent_run.add_argument("--config", required=True)
agent_run.add_argument("--root", default=None)
agent_run.add_argument("--model", default=None)
agent_run.add_argument("--max-matches", type=int, default=1)
agent_run.add_argument("--cooldown", type=float, default=20.0)
agent_run.add_argument("--live", action="store_true")
agent_run.set_defaults(func=cmd_agent_run)
```

- [ ] **Step 4: Document setup and fixed-deck config**

Add a README section with this exact configuration shape:

```json
{
  "name": "Configured Deck",
  "card_def_ids": [
    "MistyKnight",
    "Hawkeye",
    "SquirrelGirl",
    "AntMan",
    "Angela",
    "Armor",
    "Bishop",
    "CaptainAmerica",
    "Punisher",
    "Gamora",
    "IronMan",
    "Hulk"
  ]
}
```

Document:

```powershell
.\.venv\Scripts\python.exe -m snapbot.cli catalog-sync
$env:OPENAI_API_KEY = "sk-..."
.\.venv\Scripts\python.exe -m snapbot.cli agent-run --config runs\deck.json --max-matches 5 --live
```

- [ ] **Step 5: Run all tests**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Expected: all existing and new tests pass.

- [ ] **Step 6: Run catalogue integration check**

Run:

```powershell
.\.venv\Scripts\python.exe -m snapbot.cli catalog-sync
```

Expected: output reports `changed: true`, a non-empty version, and the saved catalogue contains 791 English and 791 Chinese card records plus 230 locations when the upstream source remains unchanged.

- [ ] **Step 7: Commit**

```powershell
git add snapbot/cli.py README.md tests/test_catalog_sync.py tests/test_ladder.py
git commit -m "feat: add catalogue and continuous ladder CLI"
```

---

## Final Verification

- [ ] Run `.\.venv\Scripts\python.exe -m pytest -q`.
- [ ] Run `.\.venv\Scripts\python.exe -m snapbot.cli catalog-sync`.
- [ ] Run `.\.venv\Scripts\python.exe -m snapbot.cli agent-run --config runs\deck.json --max-matches 1` in dry-run mode.
- [ ] Inspect `.git status --short` and confirm the pre-existing user changes remain uncommitted.
- [ ] Confirm no model API call is required for unit tests.
- [ ] Confirm real-client prerequisites are documented: calibrated layout, installed game client, fixed deck JSON, `OPENAI_API_KEY`, and an explicit `--live` flag.
