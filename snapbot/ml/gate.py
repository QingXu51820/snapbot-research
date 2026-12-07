"""Fail-closed training readiness checks."""

from __future__ import annotations

import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping

from snapbot.catalog.models import CatalogSnapshot
from snapbot.cards import Registry
from snapbot.paths import PROJECT_ROOT

LIVE_USE_MIN_WIN_RATE = 0.5
LIVE_USE_MIN_EVALUATION_MATCHES = 100


class TrainingBlocked(RuntimeError):
    def __init__(self, blockers: tuple[str, ...]):
        self.blockers = blockers
        super().__init__("\n".join(blockers))


@lru_cache(maxsize=1)
def _behavior_test_text() -> str:
    files = [
        path
        for path in (Path(PROJECT_ROOT) / "tests").glob("test_*.py")
        if path.name.startswith(
            (
                "test_active_catalog",
                "test_cards_effects",
                "test_native",
                "test_ranked_catalog",
            )
        )
    ]
    return "\n".join(
        path.read_text(encoding="utf-8", errors="replace")
        for path in files
    )


def behavior_test_blockers(
    snapshot: CatalogSnapshot | None,
) -> tuple[str, ...]:
    if snapshot is None:
        return ("no SnapComplete catalogue snapshot is available",)
    manifest = snapshot.compiled_manifest or {}
    test_text = _behavior_test_text()
    return tuple(
        f"entity has no named behavior test: {entity['def_id']}"
        for entity in manifest.get("entities") or []
        if not re.search(
            rf"""["']{re.escape(str(entity["def_id"]))}["']""",
            test_text,
            re.IGNORECASE,
        )
    )


def _effect_references(value: Any):
    if isinstance(value, Mapping):
        for key, item in value.items():
            if key in {"card_def_id", "next_def_id"} and isinstance(item, str):
                yield "card", item
            elif key == "card_def_ids":
                values = (item,) if isinstance(item, str) else item or ()
                for def_id in values:
                    if isinstance(def_id, str):
                        yield "card", def_id
            elif key == "location_def_id" and isinstance(item, str):
                yield "location", item
            else:
                yield from _effect_references(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _effect_references(item)


def runtime_execution_blockers(
    snapshot: CatalogSnapshot | None,
    *,
    registry: Registry | None = None,
) -> tuple[str, ...]:
    if snapshot is None:
        return ("no SnapComplete catalogue snapshot is available",)
    manifest = snapshot.compiled_manifest or {}
    entities = manifest.get("entities") or []
    registry = registry or Registry.from_snapshot(snapshot)
    blockers: list[str] = []
    seen: set[str] = set()

    for entity in entities:
        def_id = str(entity.get("def_id") or "<unknown>")
        if entity.get("kind") == "location":
            spec = registry.try_location(def_id)
            executable = spec is not None and spec.def_id == def_id
        else:
            spec = registry.try_card(def_id)
            executable = spec is not None and spec.card_def_id == def_id
        if not executable:
            blocker = f"catalogue entity is missing from runtime registry: {def_id}"
            if blocker not in seen:
                blockers.append(blocker)
                seen.add(blocker)

        for kind, ref_id in _effect_references(entity.get("effects") or ()):
            target = (
                registry.try_location(ref_id)
                if kind == "location"
                else registry.try_card(ref_id)
            )
            target_id = (
                getattr(target, "def_id", None)
                if kind == "location"
                else getattr(target, "card_def_id", None)
            )
            if target is not None and target_id == ref_id:
                continue
            blocker = f"effect reference is not executable: {def_id} -> {ref_id}"
            if blocker not in seen:
                blockers.append(blocker)
                seen.add(blocker)

    return tuple(blockers)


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
    registry = Registry.from_snapshot(snapshot)
    blockers.extend(runtime_execution_blockers(snapshot, registry=registry))
    blockers.extend(behavior_test_blockers(snapshot))
    for def_id in deck:
        entity = compiled.get(def_id)
        if entity is None or registry.try_card(def_id) is None:
            blockers.append(f"deck card is not executable: {def_id}")
    return tuple(dict.fromkeys(blockers))


def require_training_registry(
    snapshot: CatalogSnapshot | None,
    *,
    deck: Iterable[str],
    now: float | None = None,
) -> Registry:
    blockers = training_blockers(snapshot, deck=deck, now=now)
    if blockers:
        raise TrainingBlocked(blockers)
    assert snapshot is not None
    return Registry.from_snapshot(snapshot)


def promotion_blockers(
    manifest: Mapping[str, Any],
    *,
    minimum_win_rate: float = LIVE_USE_MIN_WIN_RATE,
    minimum_matches: int = LIVE_USE_MIN_EVALUATION_MATCHES,
) -> tuple[str, ...]:
    """Evaluate the stronger champion-promotion threshold."""

    if manifest.get("promotion_passed") is True:
        return ()
    if manifest.get("promotion_passed") is False:
        return ("model has not passed champion promotion",)
    training = manifest.get("training")
    if not isinstance(training, Mapping):
        return ("local evaluation is incomplete",)
    matches = training.get("eval_matches_vs_greedy")
    win_rate = training.get("eval_win_rate_vs_greedy")
    if (
        isinstance(matches, bool)
        or not isinstance(matches, (int, float))
        or isinstance(win_rate, bool)
        or not isinstance(win_rate, (int, float))
    ):
        return ("local evaluation is incomplete",)

    blockers: list[str] = []
    if int(matches) < minimum_matches:
        blockers.append(
            f"local evaluation has {int(matches)} matches; "
            f"{minimum_matches} are required"
        )
    if float(win_rate) < minimum_win_rate:
        blockers.append(
            f"local evaluation win rate {float(win_rate):.3f} is below "
            f"the configured {minimum_win_rate:.0%} target"
        )
    return tuple(blockers)


def live_use_blockers(
    manifest: Mapping[str, Any],
    *,
    minimum_win_rate: float = LIVE_USE_MIN_WIN_RATE,
    minimum_matches: int = LIVE_USE_MIN_EVALUATION_MATCHES,
) -> tuple[str, ...]:
    """Backward-compatible alias for the promotion-quality gate."""

    return promotion_blockers(
        manifest,
        minimum_win_rate=minimum_win_rate,
        minimum_matches=minimum_matches,
    )


def model_usability_blockers(
    manifest: Mapping[str, Any],
) -> tuple[str, ...]:
    """Check whether a trained model can be loaded and selected.

    Performance thresholds belong to promotion, not usability. A candidate
    with a sub-50% evaluation remains runnable as long as its artifact and
    manifest are technically valid.
    """

    if manifest.get("usable") is False:
        reason = str(
            manifest.get("usability_reason")
            or manifest.get("blocking_reason")
            or "model manifest marks the artifact unusable"
        )
        return (reason,)
    checkpoint = manifest.get("checkpoint") or manifest.get(
        "best_checkpoint"
    )
    if not isinstance(checkpoint, str) or not checkpoint.strip():
        return ("model manifest has no checkpoint",)
    checkpoint_path = Path(checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = Path(PROJECT_ROOT) / checkpoint_path
    if not checkpoint_path.exists():
        return (f"checkpoint not found: {checkpoint}",)
    return ()
