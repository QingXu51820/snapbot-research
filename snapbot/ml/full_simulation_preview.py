"""Full-engine counterfactual action outcomes for every canonical candidate."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from snapbot.cards import Registry, default_registry
from snapbot.engine.simulation import (
    FULL_SIMULATION_FEATURES,
    FULL_SIMULATION_FEATURE_NAMES,
    FULL_SIMULATION_PER_SCENARIO_FEATURES,
    match_state_from_observation,
    outcome_feature_vector,
    simulate_action,
)
from snapbot.ml.actions import index_to_action, legal_mask
from snapbot.types import Action, ActionType


FULL_SIMULATION_PREVIEW_FEATURES = FULL_SIMULATION_FEATURES


def full_simulation_feature(name: str) -> int:
    return FULL_SIMULATION_FEATURE_NAMES.index(name)


def _contains_stochastic_op(effects: Any) -> bool:
    if isinstance(effects, dict):
        op = str(effects.get("op", "")).casefold()
        if (
            "random" in op
            or "chance" in op
            or "shuffle" in op
            or "deck_top" in op
            or op.startswith("copy_highest")
        ):
            return True
        return any(
            _contains_stochastic_op(value)
            for key, value in effects.items()
            if key not in {"op"}
        )
    if isinstance(effects, (list, tuple)):
        return any(_contains_stochastic_op(item) for item in effects)
    return False


def _candidate_needs_scenarios(
    observation: Mapping[str, Any],
    action: Action | None,
    registry: Registry,
) -> bool:
    if action is None:
        return False
    for location in observation.get("locations", ()):
        location_spec = registry.try_location(
            str(location.get("def_id", ""))
        )
        if (
            location_spec is not None
            and location.get("revealed", True)
            and _contains_stochastic_op(location_spec.effects)
        ):
            return True
    if action.type is not ActionType.PLAY:
        return False
    card = next(
        (
            item
            for item in observation.get("hand", ())
            if int(item.get("eid", -1))
            == int(action.card_eid if action.card_eid is not None else -2)
        ),
        None,
    )
    if card is None:
        card = next(
            (
                item
                for item in observation.get("hand", ())
                if item.get("def_id") == action.card_def_id
            ),
            None,
        )
    if card is None:
        return False
    spec = registry.try_card(str(card.get("def_id", "")))
    if spec is not None and _contains_stochastic_op(
        {"triggers": list(spec.triggers), "statics": list(spec.statics)}
    ):
        return True
    for locations in observation.get("board", ())[:2]:
        for lane in locations:
            for board_card in lane:
                board_spec = registry.try_card(
                    str(board_card.get("def_id", ""))
                )
                if (
                    board_spec is None
                    or not board_card.get("revealed", False)
                    or board_card.get("ability_removed", False)
                ):
                    continue
                for trigger in board_spec.triggers:
                    if _contains_stochastic_op(trigger):
                        return True
    return False


def encode_full_simulation_previews(
    observation: Mapping[str, Any],
    *,
    registry: Registry | None = None,
    scenarios: int = 1,
    seed: int = 0,
    adaptive_scenarios: bool = True,
) -> np.ndarray:
    """Simulate every legal candidate through the full game engine."""

    registry = registry or default_registry()
    mask = legal_mask(observation, registry)
    rows = np.zeros(
        (len(mask), FULL_SIMULATION_PREVIEW_FEATURES),
        dtype=np.float32,
    )
    scenario_count = max(1, int(scenarios))
    sums = np.zeros(
        (len(mask), FULL_SIMULATION_PER_SCENARIO_FEATURES),
        dtype=np.float32,
    )
    squares = np.zeros_like(sums)
    counts = np.zeros(len(mask), dtype=np.int32)
    actions = [index_to_action(observation, index) for index in range(len(mask))]
    needs_scenarios = [
        _candidate_needs_scenarios(observation, action, registry)
        for action in actions
    ]
    for scenario in range(scenario_count):
        scenario_seed = int(seed) + scenario * 104729
        base = match_state_from_observation(
            observation,
            registry,
            seed=scenario_seed,
        )
        baseline = (
            None
            if observation.get("pending_choice")
            else simulate_action(base, Action.end_turn())
        )
        for index, allowed in enumerate(mask):
            if not allowed:
                continue
            if (
                scenario > 0
                and adaptive_scenarios
                and not needs_scenarios[index]
            ):
                continue
            action = actions[index]
            if action is None:
                continue
            result = simulate_action(base, action)
            vector = outcome_feature_vector(
                base,
                result,
                baseline=baseline,
            )
            values = np.asarray(vector, dtype=np.float32)
            sums[index] += values
            squares[index] += values * values
            counts[index] += 1
    divisor = np.maximum(1, counts)[:, None]
    mean = sums / divisor
    variance = np.maximum(
        0.0,
        squares / divisor - mean * mean,
    )
    variance[variance < 1e-9] = 0.0
    rows[:, :FULL_SIMULATION_PER_SCENARIO_FEATURES] = mean
    variance_sources = {
        "sim_projected_win_variance": "sim_projected_win",
        "sim_terminal_won_variance": "sim_terminal_won",
        "sim_terminal_cube_variance": "sim_terminal_signed_cube",
        "sim_own_power_delta_variance": "sim_own_total_power_delta",
    }
    for target_name, source_name in variance_sources.items():
        target = FULL_SIMULATION_FEATURE_NAMES.index(target_name)
        source = FULL_SIMULATION_FEATURE_NAMES.index(source_name)
        rows[:, target] = variance[:, source]
    return rows
