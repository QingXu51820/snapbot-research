"""Fail-closed training readiness checks."""

from __future__ import annotations

import time
from typing import Iterable

from snapbot.catalog.models import CatalogSnapshot
from snapbot.cards import default_registry


def training_blockers(
    snapshot: CatalogSnapshot | None,
    *,
    deck: Iterable[str],
    now: float | None = None,
) -> tuple[str, ...]:
    if snapshot is None:
        return ("no SnapComplete catalogue snapshot is available",)
    blockers = list(snapshot.training_blockers(now=now or time.time()))
    manifest = snapshot.compiled_manifest or {}
    compiled = {
        str(entity.get("def_id")): entity
        for entity in manifest.get("entities") or []
        if entity.get("effects") and entity.get("test_refs")
    }
    registry = default_registry()
    for def_id in deck:
        entity = compiled.get(def_id)
        if entity is None or registry.try_card(def_id) is None:
            blockers.append(f"deck card is not executable: {def_id}")
    return tuple(blockers)
