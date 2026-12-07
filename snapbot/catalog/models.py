"""Immutable card-catalogue snapshots and sync results."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class CatalogSnapshot:
    version: str
    fetched_at: float
    etags: dict[str, str]
    last_modified: dict[str, str]
    resources: dict[str, tuple[dict[str, Any], ...]]
    verified_at: float | None = None
    compiled_manifest: dict[str, Any] | None = field(default=None)
    candidate: bool = False

    def cards(self, locale: str) -> tuple[dict[str, Any], ...]:
        return self.resources[f"{locale}_cards"]

    def locations(self, locale: str) -> tuple[dict[str, Any], ...]:
        return self.resources[f"{locale}_locations"]

    def age_seconds(self, now: float) -> float:
        return max(0.0, now - (self.verified_at or self.fetched_at))

    def is_fresh(self, now: float, max_age: float = 86400.0) -> bool:
        return self.age_seconds(now) <= max_age

    def training_blockers(self, *, now: float | None = None) -> tuple[str, ...]:
        blockers: list[str] = []
        if self.candidate:
            blockers.append("candidate snapshot is not activated")
        manifest = self.compiled_manifest
        if not manifest:
            blockers.append("compiled manifest is missing")
            return tuple(blockers)
        if manifest.get("source") != "snapcomplete":
            blockers.append("compiled manifest source is not snapcomplete")
        entities = manifest.get("entities") or []
        if not entities:
            blockers.append("compiled manifest contains no entities")
        for item in manifest.get("unresolved") or []:
            blockers.append(f"unresolved effect: {item}")
        missing_tests = [
            str(entity.get("def_id") or "<unknown>")
            for entity in entities
            if not entity.get("test_refs")
        ]
        if missing_tests:
            blockers.append(
                f"{len(missing_tests)} entities have no behavior test reference"
            )
        if now is not None and not self.is_fresh(now):
            blockers.append("catalogue snapshot is stale")
        return tuple(blockers)


@dataclass(frozen=True)
class CatalogSyncResult:
    changed: bool
    stale: bool
    snapshot: CatalogSnapshot
    message: str
