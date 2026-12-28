"""Deck-agnostic policy diagnostics used for evaluation and promotion."""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence


_COUNT_KEYS = (
    "end_turn_with_play",
    "unspent_energy_with_play",
    "illegal_actions",
    "rejected_actions",
)


def policy_diagnostics_for_match(
    action_metrics: Mapping[str, int] | None = None,
) -> dict[str, int]:
    """Return raw per-match policy counters without deck-specific assumptions."""

    metrics = action_metrics or {}
    return {
        key: max(0, int(metrics.get(key, 0) or 0))
        for key in _COUNT_KEYS
    }


def _rate(total: int, matches: int) -> float:
    return float(total) / max(1, matches)


def _summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    matches = len(rows)
    totals = {
        key: sum(int(row.get(key, 0) or 0) for row in rows)
        for key in _COUNT_KEYS
    }
    return {
        "matches": matches,
        "end_turn_with_play_rate": _rate(
            totals["end_turn_with_play"],
            matches,
        ),
        "unspent_energy_with_play_rate": _rate(
            totals["unspent_energy_with_play"],
            matches,
        ),
        "illegal_action_rate": _rate(
            totals["illegal_actions"],
            matches,
        ),
        "rejected_action_rate": _rate(
            totals["rejected_actions"],
            matches,
        ),
    }


def aggregate_policy_diagnostics(
    matches: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate generic policy counters overall and by opponent category."""

    rows = list(matches)
    by_category: dict[str, list[Mapping[str, Any]]] = {}
    diagnostics: list[Mapping[str, Any]] = []
    for match in rows:
        item = match.get("policy_diagnostics") or {}
        diagnostics.append(item)
        category = str(match.get("opponent_class") or "calibrated")
        by_category.setdefault(category, []).append(item)
    return {
        "overall": _summarize(diagnostics),
        "by_opponent_category": {
            category: _summarize(items)
            for category, items in sorted(by_category.items())
        },
    }


def policy_regression_blockers(
    baseline: Mapping[str, float],
    candidate: Mapping[str, float],
) -> list[str]:
    """Block only objective execution failures, not legal strategic choices."""

    blockers: list[str] = []
    for key, label in (
        ("illegal_action_rate", "illegal-action"),
        ("rejected_action_rate", "rejected-action"),
    ):
        if float(candidate.get(key, 0.0)) > float(baseline.get(key, 0.0)) + 1e-9:
            blockers.append(f"{label} rate increased")
    return blockers
