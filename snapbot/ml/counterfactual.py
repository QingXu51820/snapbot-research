"""Counterfactual labels for learned Snap decisions."""

from __future__ import annotations

from collections.abc import Sequence


def preferred_snap_branch(
    snap_cube: float,
    continue_cube: float,
    *,
    minimum_advantage: float = 0.0,
) -> str:
    """Return the preferred first action for two counterfactual branches."""

    if snap_cube > continue_cube + minimum_advantage:
        return "snap"
    return "continue"


def select_snap_threshold(
    probabilities: Sequence[float],
    advantages: Sequence[float],
    *,
    thresholds: Sequence[float],
) -> tuple[float, float]:
    """Choose the threshold with the highest held-out Cube advantage."""

    if len(probabilities) != len(advantages):
        raise ValueError(
            "probabilities and advantages must have equal length"
        )
    candidates = []
    for threshold in thresholds:
        score = sum(
            advantage
            for probability, advantage in zip(
                probabilities,
                advantages,
            )
            if probability >= threshold
        )
        candidates.append((float(score), float(threshold)))
    if not candidates:
        raise ValueError("at least one threshold is required")
    score, threshold = max(candidates)
    return threshold, score
