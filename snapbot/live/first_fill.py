"""Shared first-to-fill reward availability rules."""

from __future__ import annotations

from typing import Any, Sequence


FIRST_FILL_EFFECTS = frozenset(
    {
        "first_fill_gain_max_energy",
        "first_fill_add_random_card_cost_zero",
    }
)


def first_fill_available(
    turn_start_lane_counts: Any,
    lane: int,
    *,
    capacity: int = 4,
) -> bool:
    """Return whether neither side had already filled before this turn."""

    if (
        not isinstance(turn_start_lane_counts, Sequence)
        or isinstance(turn_start_lane_counts, (str, bytes))
        or len(turn_start_lane_counts) < 2
    ):
        return True
    try:
        own_count = int(turn_start_lane_counts[0][lane])
        enemy_count = int(turn_start_lane_counts[1][lane])
    except (IndexError, KeyError, TypeError, ValueError):
        return True
    return own_count < capacity and enemy_count < capacity
