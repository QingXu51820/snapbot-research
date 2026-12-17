"""Paired champion/challenger promotion evidence."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from math import comb
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from snapbot.cards import Registry, default_registry
from snapbot.ml.evaluate import play_match
from snapbot.ml.strong_guy_diagnostics import (
    aggregate_strong_guy_diagnostics,
    behavior_regression_blockers,
)


AgentFactory = Callable[[], Any]


_CUBE_MIN = -8.0
_CUBE_MAX = 8.0


def _finite_float(value: object, *, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be numeric") from error
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def _validate_production_floor(
    floor: Mapping[str, float],
) -> dict[str, float]:
    required = ("candidate_win_rate", "candidate_mean_cubes")
    for key in required:
        if key not in floor:
            raise ValueError(f"production floor is missing {key}")

    win_rate = _finite_float(
        floor["candidate_win_rate"],
        label="candidate_win_rate",
    )
    if not 0.0 <= win_rate <= 1.0:
        raise ValueError("candidate_win_rate must be between 0 and 1")

    cube_ev = _finite_float(
        floor["candidate_mean_cubes"],
        label="candidate_mean_cubes",
    )
    if not _CUBE_MIN <= cube_ev <= _CUBE_MAX:
        raise ValueError(
            f"candidate_mean_cubes must be between {_CUBE_MIN} and {_CUBE_MAX}"
        )

    group_min_gain = _finite_float(
        floor.get("group_min_gain", 0.0),
        label="group_min_gain",
    )
    if group_min_gain < 0.0:
        raise ValueError("group_min_gain must be non-negative")

    return {
        "candidate_win_rate": win_rate,
        "candidate_mean_cubes": cube_ev,
        "group_min_gain": group_min_gain,
    }


def load_production_floor(path: Path) -> dict[str, float]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("production floor must be a JSON object")
    return _validate_production_floor(payload)


def exact_binomial_tail(wins: int, total: int) -> float:
    if total <= 0:
        return 1.0
    return sum(comb(total, index) for index in range(wins, total + 1)) / 2**total


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    seed: int = 0,
    samples: int = 4000,
) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    if not len(array):
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    means = array[
        rng.integers(0, len(array), size=(samples, len(array)))
    ].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def _agent_outcome(result: dict[str, Any], seat: int) -> float:
    winner = result["winner"]
    if winner is None:
        return 0.5
    return 1.0 if winner == seat else 0.0


def _agent_cubes(result: dict[str, Any], seat: int) -> float:
    winner = result["winner"]
    if winner is None:
        return 0.0
    return float(result["cubes"] if winner == seat else -result["cubes"])


def paired_benchmark_panel(
    *,
    candidate_factory: AgentFactory,
    champion_factory: AgentFactory,
    benchmarks: Sequence[tuple[str, AgentFactory]],
    matches: int,
    seed: int,
    additional_seeds: Sequence[int] = (),
    deck: Sequence[str],
    opponent_decks: Sequence[Sequence[str]],
    candidate_decks: Sequence[Sequence[str]] | None = None,
    registry: Registry | None = None,
    location_pool: Sequence[str] | None = None,
    min_snap_turn: int = 0,
    min_retreat_turn: int = 0,
    allow_end_turn_with_play: bool = True,
) -> dict[str, Any]:
    """Compare two policies on identical seats, decks and benchmark opponents."""

    registry = registry or default_registry()
    if matches < 1:
        raise ValueError("matches must be positive")
    if not benchmarks:
        raise ValueError("benchmark panel cannot be empty")
    opponent_decks = [list(item) for item in opponent_decks] or [list(deck)]
    candidate_decks = [
        list(item) for item in (candidate_decks or [deck])
    ]
    if not candidate_decks:
        candidate_decks = [list(deck)]
    rows: list[dict[str, Any]] = []
    candidate_diagnostic_rows: list[dict[str, Any]] = []
    champion_diagnostic_rows: list[dict[str, Any]] = []
    panel_seeds = list(dict.fromkeys((seed, *additional_seeds)))
    for panel_seed in panel_seeds:
        for index in range(matches):
            benchmark_name, benchmark_factory = benchmarks[
                index % len(benchmarks)
            ]
            candidate_deck = candidate_decks[index % len(candidate_decks)]
            opponent_deck = opponent_decks[index % len(opponent_decks)]
            seat = index % 2
            match_seed = panel_seed * 1_000_003 + index
            match_location_kwargs = (
                {"location_pool": location_pool}
                if location_pool is not None
                else {}
            )
            if min_retreat_turn > 0:
                match_location_kwargs["min_retreat_turn"] = min_retreat_turn
            if min_snap_turn > 0:
                match_location_kwargs["min_snap_turn"] = min_snap_turn
            if not allow_end_turn_with_play:
                match_location_kwargs["allow_end_turn_with_play"] = False

            def run(factory: AgentFactory) -> dict[str, Any]:
                if seat == 0:
                    return play_match(
                        factory(),
                        benchmark_factory(),
                        deck0=candidate_deck,
                        deck1=opponent_deck,
                        seed=match_seed,
                        registry=registry,
                        **match_location_kwargs,
                    )
                return play_match(
                    benchmark_factory(),
                    factory(),
                    deck0=opponent_deck,
                    deck1=candidate_deck,
                    seed=match_seed,
                    registry=registry,
                    **match_location_kwargs,
                )

            candidate = run(candidate_factory)
            champion = run(champion_factory)
            candidate_diagnostic_rows.append(
                {
                    "opponent_class": benchmark_name,
                    "location_triplet": candidate.get("location_triplet", ()),
                    "strong_guy_diagnostics": candidate.get(
                        "strong_guy_diagnostics",
                        {},
                    ),
                }
            )
            champion_diagnostic_rows.append(
                {
                    "opponent_class": benchmark_name,
                    "location_triplet": champion.get("location_triplet", ()),
                    "strong_guy_diagnostics": champion.get(
                        "strong_guy_diagnostics",
                        {},
                    ),
                }
            )
            candidate_outcome = _agent_outcome(candidate, seat)
            champion_outcome = _agent_outcome(champion, seat)
            rows.append(
                {
                    "match": index,
                    "panel_seed": panel_seed,
                    "benchmark": benchmark_name,
                    "seat": seat,
                    "seed": match_seed,
                    "candidate_deck": candidate_deck,
                    "candidate": candidate_outcome,
                    "champion": champion_outcome,
                    "candidate_cubes": _agent_cubes(candidate, seat),
                    "champion_cubes": _agent_cubes(champion, seat),
                }
            )

    deltas = np.asarray(
        [row["candidate"] - row["champion"] for row in rows],
        dtype=np.float64,
    )
    gain = float(deltas.mean())
    ci_low, ci_high = bootstrap_mean_ci(deltas, seed=seed)
    gains = int((deltas > 0).sum())
    losses = int((deltas < 0).sum())
    non_tied = gains + losses
    groups: dict[str, Any] = {}
    by_benchmark: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_deck: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_benchmark[row["benchmark"]].append(row)
        by_deck["|".join(row["candidate_deck"])].append(row)
    for name, group_rows in sorted(by_benchmark.items()):
        candidate_rate = float(
            np.mean([row["candidate"] for row in group_rows])
        )
        champion_rate = float(
            np.mean([row["champion"] for row in group_rows])
        )
        groups[name] = {
            "matches": len(group_rows),
            "candidate_win_rate": candidate_rate,
            "champion_win_rate": champion_rate,
            "gain": candidate_rate - champion_rate,
        }
    deck_groups: dict[str, Any] = {}
    for key, group_rows in sorted(by_deck.items()):
        deck_groups[key] = {
            "matches": len(group_rows),
            "candidate_win_rate": float(
                np.mean([row["candidate"] for row in group_rows])
            ),
            "champion_win_rate": float(
                np.mean([row["champion"] for row in group_rows])
            ),
        }
    candidate_rate = float(np.mean([row["candidate"] for row in rows]))
    champion_rate = float(np.mean([row["champion"] for row in rows]))
    candidate_diagnostics = aggregate_strong_guy_diagnostics(
        candidate_diagnostic_rows
    )
    champion_diagnostics = aggregate_strong_guy_diagnostics(
        champion_diagnostic_rows
    )
    return {
        "matches": len(rows),
        "matches_per_seed": matches,
        "seeds": panel_seeds,
        "candidate_win_rate": candidate_rate,
        "champion_win_rate": champion_rate,
        "candidate_mean_cubes": float(
            np.mean([row["candidate_cubes"] for row in rows])
        ),
        "champion_mean_cubes": float(
            np.mean([row["champion_cubes"] for row in rows])
        ),
        "candidate_strong_guy_diagnostics": candidate_diagnostics,
        "champion_strong_guy_diagnostics": champion_diagnostics,
        "gain": gain,
        "gain_ci95": [ci_low, ci_high],
        "gains": gains,
        "losses": losses,
        "mcnemar_p": exact_binomial_tail(gains, non_tied),
        "groups": groups,
        "deck_groups": deck_groups,
        "rows": rows,
    }


def promotion_decision(
    report: dict[str, Any],
    *,
    min_gain: float = 0.03,
    min_champion_rate: float = 0.55,
    max_benchmark_drop: float = 0.03,
    pure_no_snap: bool = False,
    production_floor: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    floor: dict[str, float] | None = None
    if production_floor is not None:
        floor = _validate_production_floor(production_floor)

    regressions = {
        name: values["gain"]
        for name, values in (report.get("groups") or {}).items()
        if values["gain"] < -max_benchmark_drop
    }
    production_blocked = False
    production_failures: list[str] = []
    behavior_blockers: list[str] = []
    candidate_diagnostics = report.get("candidate_strong_guy_diagnostics") or {}
    champion_diagnostics = report.get("champion_strong_guy_diagnostics") or {}
    if candidate_diagnostics.get("overall") and champion_diagnostics.get("overall"):
        behavior_blockers = behavior_regression_blockers(
            champion_diagnostics["overall"],
            candidate_diagnostics["overall"],
            baseline_by_location=champion_diagnostics.get("by_location"),
            candidate_by_location=candidate_diagnostics.get("by_location"),
        )
    if floor is not None:
        candidate_win_rate = _finite_float(
            report.get("candidate_win_rate"),
            label="report candidate_win_rate",
        )
        candidate_mean_cubes = _finite_float(
            report.get("candidate_mean_cubes"),
            label="report candidate_mean_cubes",
        )
        if candidate_win_rate < floor["candidate_win_rate"]:
            production_blocked = True
            production_failures.append("candidate_win_rate")
        if candidate_mean_cubes < floor["candidate_mean_cubes"]:
            production_blocked = True
            production_failures.append("candidate_mean_cubes")
        group_min_gain = floor["group_min_gain"]
        for name, values in (report.get("groups") or {}).items():
            if values["gain"] < group_min_gain:
                production_blocked = True
                production_failures.append(name)
    if pure_no_snap:
        accepted = bool(
            not production_blocked
            and not behavior_blockers
            and report["gain"] >= min_gain
            and report["gain_ci95"][0] > 0.0
            and report["candidate_win_rate"]
            >= report["champion_win_rate"] + min_gain
            and report["candidate_mean_cubes"]
            >= report["champion_mean_cubes"] - 0.20
            and not regressions
        )
    else:
        accepted = bool(
            not production_blocked
            and not behavior_blockers
            and report["gain"] >= min_gain
            and report["gain_ci95"][0] > 0.0
            and report["candidate_win_rate"] >= min_champion_rate
            and report["candidate_mean_cubes"] > 0.0
            and not regressions
        )
    if accepted:
        reason = (
            "pure_no_snap_improvement"
            if pure_no_snap
            else "paired_improvement"
        )
    elif production_blocked:
        reason = "below_production_floor"
    elif behavior_blockers:
        reason = "behavior_regression"
    elif regressions:
        reason = "benchmark_regression"
    elif report["gain_ci95"][0] <= 0.0:
        reason = "inconclusive_paired_interval"
    elif report["gain"] < min_gain:
        reason = "insufficient_gain"
    elif report["candidate_mean_cubes"] <= 0.0:
        reason = "non_positive_cube_ev"
    else:
        reason = "below_strength_floor"
    return {
        "accepted": accepted,
        "reason": reason,
        "minimum_gain": min_gain,
        "minimum_candidate_win_rate": min_champion_rate,
        "maximum_benchmark_drop": max_benchmark_drop,
        "pure_no_snap": pure_no_snap,
        "production_floor": floor,
        "production_floor_failures": production_failures,
        "behavior_blockers": behavior_blockers,
        "regressions": regressions,
        "test": "paired_bootstrap_and_exact_mcnemar",
    }
