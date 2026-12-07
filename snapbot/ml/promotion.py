"""Paired champion/challenger promotion evidence."""

from __future__ import annotations

from collections import defaultdict
from math import comb
from typing import Any, Callable, Sequence

import numpy as np

from snapbot.cards import Registry, default_registry
from snapbot.ml.evaluate import play_match


AgentFactory = Callable[[], Any]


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
    deck: Sequence[str],
    opponent_decks: Sequence[Sequence[str]],
    candidate_decks: Sequence[Sequence[str]] | None = None,
    registry: Registry | None = None,
    location_pool: Sequence[str] | None = None,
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
    for index in range(matches):
        benchmark_name, benchmark_factory = benchmarks[index % len(benchmarks)]
        candidate_deck = candidate_decks[index % len(candidate_decks)]
        opponent_deck = opponent_decks[index % len(opponent_decks)]
        seat = index % 2
        match_seed = seed * 1_000_003 + index
        match_location_kwargs = (
            {"location_pool": location_pool}
            if location_pool is not None
            else {}
        )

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
        candidate_outcome = _agent_outcome(candidate, seat)
        champion_outcome = _agent_outcome(champion, seat)
        rows.append(
            {
                "match": index,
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
    return {
        "matches": matches,
        "candidate_win_rate": candidate_rate,
        "champion_win_rate": champion_rate,
        "candidate_mean_cubes": float(
            np.mean([row["candidate_cubes"] for row in rows])
        ),
        "champion_mean_cubes": float(
            np.mean([row["champion_cubes"] for row in rows])
        ),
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
) -> dict[str, Any]:
    regressions = {
        name: values["gain"]
        for name, values in (report.get("groups") or {}).items()
        if values["gain"] < -max_benchmark_drop
    }
    accepted = bool(
        report["gain"] >= min_gain
        and report["gain_ci95"][0] > 0.0
        and report["candidate_win_rate"] >= min_champion_rate
        and report["candidate_mean_cubes"] > 0.0
        and not regressions
    )
    if accepted:
        reason = "paired_improvement"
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
        "regressions": regressions,
        "test": "paired_bootstrap_and_exact_mcnemar",
    }
