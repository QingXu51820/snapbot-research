"""Head-to-head evaluation with win rate and cube EV."""

from __future__ import annotations

import random
from typing import Any, Sequence

from snapbot.cards import Registry, default_registry
from snapbot.engine.env import MatchConfig, SnapEnv, default_deck
from snapbot.ml.curriculum import CurriculumConfig, match_strategy_metrics
from snapbot.ml.policy_diagnostics import policy_diagnostics_for_match
from snapbot.ml.strong_guy_diagnostics import strong_guy_diagnostics_for_match
from snapbot.types import ActionType


def _filter_retreats_for_turn(
    actions: Sequence[Any],
    *,
    turn: int,
    min_retreat_turn: int,
) -> list[Any]:
    if min_retreat_turn <= 0 or turn >= min_retreat_turn:
        return list(actions)
    return [
        action
        for action in actions
        if action.type is not ActionType.RETREAT
    ]


def _filter_snaps_for_turn(
    actions: Sequence[Any],
    *,
    turn: int,
    min_snap_turn: int,
) -> list[Any]:
    if min_snap_turn <= 0 or turn >= min_snap_turn:
        return list(actions)
    return [
        action
        for action in actions
        if action.type is not ActionType.SNAP
    ]


def _filter_pass_with_play(
    actions: Sequence[Any],
    *,
    allow_end_turn_with_play: bool,
) -> list[Any]:
    filtered = list(actions)
    if (
        not allow_end_turn_with_play
        and any(action.type is ActionType.PLAY for action in filtered)
    ):
        filtered = [
            action
            for action in filtered
            if action.type not in {ActionType.END_TURN, ActionType.RETREAT}
        ]
    return filtered


def play_match(
    agent0,
    agent1,
    *,
    deck0: Sequence[str] | None = None,
    deck1: Sequence[str] | None = None,
    seed: int = 0,
    registry: Registry | None = None,
    max_steps: int = 256,
    curriculum: CurriculumConfig | None = None,
    min_snap_turn: int = 0,
    min_retreat_turn: int = 0,
    allow_end_turn_with_play: bool = True,
    location_pool: Sequence[str] | None = None,
    location_def_ids: Sequence[str] | None = None,
    trace_actions: bool = False,
) -> dict[str, Any]:
    registry = registry or default_registry()
    deck0 = tuple(deck0 or default_deck(registry))
    deck1 = tuple(deck1 or default_deck(registry))
    env = SnapEnv(
        MatchConfig(
            deck0=deck0,
            deck1=deck1,
            seed=seed,
            registry=registry,
            max_steps=max_steps,
            location_pool=tuple(location_pool) if location_pool else None,
            location_def_ids=(
                tuple(location_def_ids)
                if location_def_ids
                else None
            ),
        )
    )
    observation = env.reset()
    initial_locations = list(
        env.state.flags.get(
            "initial_location_def_ids",
            (location.def_id for location in env.state.locations),
        )
    )
    for agent in (agent0, agent1):
        if hasattr(agent, "reset"):
            agent.reset()
    steps = 0
    energy_spent = [0, 0]
    end_turn_with_play = [0, 0]
    unspent_energy_with_play = [0, 0]
    action_trace: list[dict[str, Any]] = []
    while steps < max_steps:
        legal = env.legal_actions()
        if curriculum is not None:
            legal = curriculum.allowed_actions(legal)
        legal = _filter_retreats_for_turn(
            legal,
            turn=int(observation.get("turn", 0)),
            min_retreat_turn=min_retreat_turn,
        )
        legal = _filter_snaps_for_turn(
            legal,
            turn=int(observation.get("turn", 0)),
            min_snap_turn=min_snap_turn,
        )
        legal = _filter_pass_with_play(
            legal,
            allow_end_turn_with_play=allow_end_turn_with_play,
        )
        if not legal:
            break
        player = env.current_player
        agent = agent0 if player == 0 else agent1
        had_play = any(action.type is ActionType.PLAY for action in legal)
        energy = int(observation.get("energy", 0))
        action = agent.act(observation, legal)
        if action not in set(legal):
            agent_name = getattr(agent, "name", type(agent).__name__)
            raise RuntimeError(
                f"{agent_name} returned illegal action {action} for player "
                f"{player}; legal actions were {list(legal)}"
            )
        if action.type is ActionType.END_TURN and had_play:
            end_turn_with_play[player] += 1
            if energy > 0:
                unspent_energy_with_play[player] += 1
        if action.type.value == "play" and action.card_eid is not None:
            energy_spent[player] += env.state.cost_of(action.card_eid)
        if trace_actions:
            decision_trace = getattr(
                agent,
                "last_decision_trace",
                None,
            )
            action_trace.append(
                {
                    "step": steps + 1,
                    "player": player,
                    "turn": observation.get("turn"),
                    "type": action.type.value,
                    "card_def_id": action.card_def_id,
                    "location": action.location,
                    "decision_source": (
                        decision_trace.get("decision_source")
                        if isinstance(decision_trace, dict)
                        else None
                    ),
                    "snap_probability": (
                        decision_trace.get("snap_probability")
                        if isinstance(decision_trace, dict)
                        else None
                    ),
                    "snap_gate_probability": (
                        decision_trace.get("snap_gate_probability")
                        if isinstance(decision_trace, dict)
                        else None
                    ),
                    "raw_model_action": (
                        decision_trace.get("raw_model_action")
                        if isinstance(decision_trace, dict)
                        else None
                    ),
                    "expert_action": (
                        decision_trace.get("expert_action")
                        if isinstance(decision_trace, dict)
                        else None
                    ),
                    "strategy_action": (
                        decision_trace.get("strategy_action")
                        if isinstance(decision_trace, dict)
                        else None
                    ),
                    "guard_layers": (
                        decision_trace.get("guard_layers")
                        if isinstance(decision_trace, dict)
                        else None
                    ),
                }
            )
        result = env.step(action)
        observation = result.observation
        steps += 1
        if result.done:
            break
    state = env.state
    assert state is not None
    policy_diagnostics_by_player = [
        policy_diagnostics_for_match(
            {
                "end_turn_with_play": end_turn_with_play[player],
                "unspent_energy_with_play": unspent_energy_with_play[player],
                "illegal_actions": 0,
                "rejected_actions": 0,
            }
        )
        for player in (0, 1)
    ]
    payload = {
        "seed": seed,
        "winner": state.winner,
        "cubes": state.cubes,
        "retreat_player": state.retreat_player,
        "snaps": [int(player.snaps) for player in state.players],
        "turns": state.turn,
        "steps": steps,
        "location_triplet": initial_locations,
        "strategy_by_player": [
            match_strategy_metrics(
                state,
                player=player,
                energy_spent=energy_spent[player],
            )
            for player in (0, 1)
        ],
        "policy_diagnostics_by_player": policy_diagnostics_by_player,
        "policy_diagnostics": policy_diagnostics_by_player[0],
        "strong_guy_diagnostics": strong_guy_diagnostics_for_match(
            state,
            events=state.log,
            action_metrics={
                "end_turn_with_play": end_turn_with_play[0],
                "unspent_energy_with_play": unspent_energy_with_play[0],
                "illegal_actions": 0,
                "rejected_actions": 0,
            },
        ),
    }
    if trace_actions:
        payload["action_trace"] = action_trace
    return payload


def evaluate(
    agent0,
    agent1,
    *,
    matches: int = 100,
    seed: int = 0,
    registry: Registry | None = None,
    deck0: Sequence[str] | None = None,
    deck1: Sequence[str] | None = None,
    verbose: bool = False,
    curriculum: CurriculumConfig | None = None,
    min_snap_turn: int = 0,
    min_retreat_turn: int = 0,
    allow_end_turn_with_play: bool = True,
    location_pool: Sequence[str] | None = None,
) -> dict[str, Any]:
    rng = random.Random(seed)
    results = []
    candidate_strategies = []
    candidate_snaps: list[int] = []
    opponent_snaps: list[int] = []
    for index in range(matches):
        match_seed = seed * 100000 + index
        # Alternate sides so deck/priority asymmetry does not favour one agent.
        first, second = (agent0, agent1) if index % 2 == 0 else (agent1, agent0)
        match_kwargs = {
            "deck0": deck0,
            "deck1": deck1,
            "seed": match_seed,
            "registry": registry,
        }
        if location_pool is not None:
            match_kwargs["location_pool"] = location_pool
        if curriculum is not None:
            match_kwargs["curriculum"] = curriculum
        if min_retreat_turn > 0:
            match_kwargs["min_retreat_turn"] = min_retreat_turn
        if min_snap_turn > 0:
            match_kwargs["min_snap_turn"] = min_snap_turn
        if not allow_end_turn_with_play:
            match_kwargs["allow_end_turn_with_play"] = False
        result = play_match(
            first,
            second,
            **match_kwargs,
        )
        candidate_seat = 0 if index % 2 == 0 else 1
        snaps = list(result.get("snaps") or (0, 0))
        if len(snaps) >= 2:
            candidate_snaps.append(int(snaps[candidate_seat]))
            opponent_snaps.append(int(snaps[1 - candidate_seat]))
        strategy_by_player = result.get("strategy_by_player") or []
        if candidate_seat < len(strategy_by_player):
            candidate_strategies.append(
                strategy_by_player[candidate_seat]
            )
        if index % 2 == 1 and result["winner"] is not None:
            result["winner"] = 1 - result["winner"]
        if index % 2 == 1 and result["retreat_player"] is not None:
            result["retreat_player"] = 1 - result["retreat_player"]
        results.append(result)
        if verbose and index % 25 == 0:
            print(f"  eval {index}/{matches}")
    wins = sum(1 for r in results if r["winner"] == 0)
    losses = sum(1 for r in results if r["winner"] == 1)
    draws = sum(1 for r in results if r["winner"] is None)
    cube_delta = sum((r["cubes"] if r["winner"] == 0 else -r["cubes"]) for r in results if r["winner"] is not None)
    loss_results = [r for r in results if r["winner"] == 1]
    location_counts: dict[str, int] = {}
    for result in results:
        for def_id in result.get("location_triplet", ()):
            location_counts[def_id] = location_counts.get(def_id, 0) + 1
    return {
        "matches": matches,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate": wins / max(1, wins + losses),
        "mean_cubes": cube_delta / max(1, matches),
        "retreats": sum(
            r["retreat_player"] == 0 for r in results
        ),
        "opponent_retreats": sum(
            r["retreat_player"] == 1 for r in results
        ),
        "snaps": sum(candidate_snaps),
        "opponent_snaps": sum(opponent_snaps),
        "snap_rate": sum(candidate_snaps) / max(1, matches),
        "avg_loss_cubes": (
            sum(r["cubes"] for r in loss_results) / len(loss_results)
            if loss_results
            else 0.0
        ),
        "avg_turns": sum(r["turns"] for r in results) / max(1, matches),
        "strategy_metrics": _aggregate_strategy_metrics(
            candidate_strategies
        ),
        "location_counts": location_counts,
    }


def evaluate_deck_panel(
    agent0,
    agent1,
    *,
    decks: Sequence[Sequence[str]],
    matches: int = 100,
    seed: int = 0,
    registry: Registry | None = None,
    verbose: bool = False,
    curriculum: CurriculumConfig | None = None,
    min_snap_turn: int = 0,
    min_retreat_turn: int = 0,
    allow_end_turn_with_play: bool = True,
    location_pool: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Evaluate one policy across many learner and opponent decks."""

    if matches < 1:
        raise ValueError("matches must be positive")
    deck_pool = [tuple(deck) for deck in decks]
    if not deck_pool:
        raise ValueError("evaluation deck pool cannot be empty")
    for deck in deck_pool:
        if len(deck) != 12 or len(set(deck)) != 12:
            raise ValueError(
                "every evaluation deck must contain 12 unique card def ids"
            )

    results: list[dict[str, Any]] = []
    candidate_strategies: list[dict[str, float]] = []
    candidate_snaps: list[int] = []
    opponent_snaps: list[int] = []
    deck_results: dict[str, dict[str, float | int]] = {}
    for index in range(matches):
        candidate_deck = deck_pool[index % len(deck_pool)]
        opponent_deck = deck_pool[
            (index * 7 + 3) % len(deck_pool)
        ]
        match_seed = seed * 100000 + index
        first, second = (agent0, agent1) if index % 2 == 0 else (agent1, agent0)
        deck0 = candidate_deck if index % 2 == 0 else opponent_deck
        deck1 = opponent_deck if index % 2 == 0 else candidate_deck
        match_kwargs: dict[str, Any] = {
            "deck0": deck0,
            "deck1": deck1,
            "seed": match_seed,
            "registry": registry,
        }
        if location_pool is not None:
            match_kwargs["location_pool"] = location_pool
        if curriculum is not None:
            match_kwargs["curriculum"] = curriculum
        if min_retreat_turn > 0:
            match_kwargs["min_retreat_turn"] = min_retreat_turn
        if min_snap_turn > 0:
            match_kwargs["min_snap_turn"] = min_snap_turn
        if not allow_end_turn_with_play:
            match_kwargs["allow_end_turn_with_play"] = False
        result = play_match(first, second, **match_kwargs)
        candidate_seat = index % 2
        snaps = list(result.get("snaps") or (0, 0))
        if len(snaps) >= 2:
            candidate_snaps.append(int(snaps[candidate_seat]))
            opponent_snaps.append(int(snaps[1 - candidate_seat]))
        strategy_by_player = result.get("strategy_by_player") or []
        if candidate_seat < len(strategy_by_player):
            candidate_strategies.append(strategy_by_player[candidate_seat])
        if index % 2 == 1 and result["winner"] is not None:
            result["winner"] = 1 - result["winner"]
        if index % 2 == 1 and result["retreat_player"] is not None:
            result["retreat_player"] = 1 - result["retreat_player"]
        results.append(result)

        key = "|".join(candidate_deck)
        row = deck_results.setdefault(
            key,
            {
                "matches": 0,
                "wins": 0,
                "losses": 0,
                "draws": 0,
                "cube_delta": 0.0,
            },
        )
        row["matches"] = int(row["matches"]) + 1
        if result["winner"] == 0:
            row["wins"] = int(row["wins"]) + 1
            row["cube_delta"] = float(row["cube_delta"]) + float(
                result["cubes"]
            )
        elif result["winner"] == 1:
            row["losses"] = int(row["losses"]) + 1
            row["cube_delta"] = float(row["cube_delta"]) - float(
                result["cubes"]
            )
        else:
            row["draws"] = int(row["draws"]) + 1
        if verbose and index % 25 == 0:
            print(f"  deck eval {index}/{matches}")

    wins = sum(1 for result in results if result["winner"] == 0)
    losses = sum(1 for result in results if result["winner"] == 1)
    draws = sum(1 for result in results if result["winner"] is None)
    cube_delta = sum(
        (
            result["cubes"]
            if result["winner"] == 0
            else -result["cubes"]
        )
        for result in results
        if result["winner"] is not None
    )
    loss_results = [result for result in results if result["winner"] == 1]
    location_counts: dict[str, int] = {}
    for result in results:
        for def_id in result.get("location_triplet", ()):
            location_counts[def_id] = location_counts.get(def_id, 0) + 1
    for row in deck_results.values():
        decided = int(row["wins"]) + int(row["losses"])
        row["win_rate"] = (
            float(row["wins"]) / decided if decided else 0.0
        )
        row["mean_cubes"] = float(row["cube_delta"]) / max(
            1,
            int(row["matches"]),
        )
        row.pop("cube_delta", None)
    deck_win_rates = [
        float(row["win_rate"])
        for row in deck_results.values()
        if int(row["wins"]) + int(row["losses"]) > 0
    ]
    return {
        "matches": matches,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate": wins / max(1, wins + losses),
        "mean_cubes": cube_delta / max(1, matches),
        "retreats": sum(
            result["retreat_player"] == 0 for result in results
        ),
        "opponent_retreats": sum(
            result["retreat_player"] == 1 for result in results
        ),
        "snaps": sum(candidate_snaps),
        "opponent_snaps": sum(opponent_snaps),
        "snap_rate": sum(candidate_snaps) / max(1, matches),
        "avg_loss_cubes": (
            sum(result["cubes"] for result in loss_results)
            / len(loss_results)
            if loss_results
            else 0.0
        ),
        "avg_turns": (
            sum(result["turns"] for result in results) / matches
        ),
        "strategy_metrics": _aggregate_strategy_metrics(
            candidate_strategies
        ),
        "location_counts": location_counts,
        "decks_evaluated": len(deck_results),
        "deck_win_rate_min": min(deck_win_rates, default=0.0),
        "deck_win_rate_mean": (
            sum(deck_win_rates) / len(deck_win_rates)
            if deck_win_rates
            else 0.0
        ),
        "deck_results": [
            {"deck": key.split("|"), **row}
            for key, row in sorted(deck_results.items())
        ],
    }


def _aggregate_strategy_metrics(
    rows: Sequence[dict[str, float]],
) -> dict[str, float]:
    if not rows:
        return {}
    keys = (
        "own_total_power",
        "power_per_energy",
        "energy_spent",
        "two_lane_win",
        "second_lane_margin",
        "overkill",
        "allocation_potential",
        "power_potential",
    )
    return {
        key: sum(float(row.get(key, 0.0)) for row in rows) / len(rows)
        for key in keys
    }
