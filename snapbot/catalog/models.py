"""Immutable card-catalogue snapshots and sync results."""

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
    verified_at: float | None = None

    def cards(self, locale: str) -> tuple[dict[str, Any], ...]:
        return self.resources[f"{locale}_cards"]

    def locations(self, locale: str) -> tuple[dict[str, Any], ...]:
        return self.resources[f"{locale}_locations"]

    def age_seconds(self, now: float) -> float:
        return max(0.0, now - (self.verified_at or self.fetched_at))

    def is_fresh(self, now: float, max_age: float = 86400.0) -> bool:
        return self.age_seconds(now) <= max_age


@dataclass(frozen=True)
class CatalogSyncResult:
    changed: bool
    stale: bool
    snapshot: CatalogSnapshot
    message: str
