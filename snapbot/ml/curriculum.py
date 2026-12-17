"""Staged objectives: power generation, lane allocation, then cubes."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Sequence

from snapbot.engine.state import BOARD_LOCATIONS, MatchState
from snapbot.cards.registry import normalise_id
from snapbot.types import Action, ActionType

ALLOCATION_MARGIN_SCALE = 3.0
ALLOCATION_OVERKILL_COEFFICIENT = 0.35


class CurriculumStage(str, Enum):
    POWER = "power"
    ALLOCATION = "allocation"
    CUBE = "cube"


@dataclass(frozen=True)
class StageRequirements:
    min_decisions: int
    min_matches: int


@dataclass(frozen=True)
class CurriculumConfig:
    stage: CurriculumStage = CurriculumStage.POWER
    power_weight: float = 1.0
    allocation_weight: float = 0.0
    cube_weight: float = 0.0
    power_floor: float | None = None
    power_floor_weight: float = 0.0
    auxiliary_coef: float = 0.05
    requirements: Mapping[CurriculumStage, StageRequirements] | None = None

    def __post_init__(self) -> None:
        requirements = self.requirements or {
            CurriculumStage.POWER: StageRequirements(80_000, 8_000),
            CurriculumStage.ALLOCATION: StageRequirements(80_000, 8_000),
            CurriculumStage.CUBE: StageRequirements(120_000, 12_000),
        }
        object.__setattr__(self, "requirements", requirements)

    @classmethod
    def for_stage(cls, stage: CurriculumStage) -> "CurriculumConfig":
        if stage is CurriculumStage.POWER:
            return cls(
                stage=stage,
                power_weight=1.0,
                allocation_weight=0.0,
                cube_weight=0.0,
            )
        if stage is CurriculumStage.ALLOCATION:
            return cls(
                stage=stage,
                power_weight=0.2,
                allocation_weight=1.0,
                cube_weight=0.0,
            )
        return cls(
            stage=stage,
            power_weight=0.0,
            allocation_weight=0.0,
            cube_weight=1.0,
        )

    def allowed_actions(self, legal: Sequence[Action]) -> list[Action]:
        if self.stage is CurriculumStage.CUBE:
            return list(legal)
        actions = [
            action
            for action in legal
            if action.type in {ActionType.PLAY, ActionType.END_TURN}
        ]
        if actions:
            if any(action.type is ActionType.PLAY for action in actions):
                actions = [
                    action
                    for action in actions
                    if action.type is not ActionType.END_TURN
                ]
            return actions
        choices = [
            action
            for action in legal
            if action.type is ActionType.CHOOSE
        ]
        return choices or [
            action
            for action in legal
            if action.type is ActionType.END_TURN
        ]

    def match_reward(
        self,
        *,
        state_before: MatchState,
        state_after: MatchState,
        terminal: float,
        player: int = 0,
        done: bool = False,
    ) -> tuple[float, dict[str, float]]:
        power_delta = power_potential(state_after, player) - power_potential(
            state_before,
            player,
        )
        allocation_delta = allocation_potential(
            state_after,
            player,
        ) - allocation_potential(
            state_before,
            player,
        )
        components = {
            "power": self.power_weight * power_delta,
            "allocation": self.allocation_weight * allocation_delta,
            "cube": self.cube_weight * terminal,
        }
        if (
            done
            and self.power_floor is not None
            and self.power_floor_weight > 0
        ):
            components["power"] -= self.power_floor_weight * max(
                0.0,
                float(self.power_floor)
                - float(state_after.total_power(player)),
            )
        return float(sum(components.values())), components


def power_potential(state: MatchState, player: int = 0) -> float:
    return math.log1p(max(0.0, float(state.total_power(player))))


def lane_differences(state: MatchState, player: int = 0) -> list[int]:
    return [
        state.lane_power(player, lane)
        - state.lane_power(1 - player, lane)
        for lane in range(BOARD_LOCATIONS)
    ]


def allocation_potential(state: MatchState, player: int = 0) -> float:
    diffs = sorted(lane_differences(state, player))
    second = float(diffs[1])
    overkill = max(0.0, float(diffs[2] - max(second, 0.0)))
    return (
        math.tanh(second / ALLOCATION_MARGIN_SCALE)
        - ALLOCATION_OVERKILL_COEFFICIENT
        * math.tanh(overkill / 10.0)
    )


def match_strategy_metrics(
    state: MatchState,
    *,
    player: int = 0,
    energy_spent: int = 0,
) -> dict[str, float]:
    diffs = lane_differences(state, player)
    sorted_diffs = sorted(diffs)
    own_power = float(state.total_power(player))
    return {
        "own_total_power": own_power,
        "power_per_energy": (
            own_power / energy_spent if energy_spent > 0 else 0.0
        ),
        "energy_spent": float(energy_spent),
        "two_lane_win": 1.0 if sorted_diffs[1] > 0 else 0.0,
        "second_lane_margin": float(sorted_diffs[1]),
        "overkill": float(
            max(0.0, sorted_diffs[2] - max(sorted_diffs[1], 0))
        ),
        "allocation_potential": allocation_potential(state, player),
        "power_potential": power_potential(state, player),
    }


def aggregate_strategy_metrics(
    matches: Sequence[Mapping[str, Any]],
) -> dict[str, float]:
    if not matches:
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
        key: float(sum(float(match.get(key, 0.0)) for match in matches))
        / len(matches)
        for key in keys
    }


def stage_decision(
    stage: CurriculumConfig | CurriculumStage,
    metrics: Mapping[str, float],
    *,
    decisions: int,
    matches: int,
    baseline: Mapping[str, float] | None = None,
    location_sampling: Mapping[str, Any] | None = None,
    pure_model: bool = False,
    block_snap: bool = False,
) -> dict[str, Any]:
    config = (
        stage
        if isinstance(stage, CurriculumConfig)
        else CurriculumConfig.for_stage(stage)
    )
    stage = config.stage
    requirement = config.requirements[stage]
    baseline = baseline or {}
    blockers: list[str] = []
    if (
        stage is not CurriculumStage.CUBE
        or (pure_model and block_snap)
    ) and not baseline:
        blockers.append("baseline metrics are missing")
    if stage is CurriculumStage.POWER:
        if (
            decisions < requirement.min_decisions
            or matches < requirement.min_matches
        ):
            blockers.append("insufficient power-stage samples")
        if pure_model:
            if metrics.get("own_total_power", 0.0) < (
                baseline.get("own_total_power", 0.0) * 0.98
            ):
                blockers.append("total power regressed more than 2%")
            if metrics.get("power_per_energy", 0.0) < baseline.get(
                "power_per_energy",
                0.0,
            ):
                blockers.append("power-per-energy regressed below baseline")
        else:
            if metrics.get("own_total_power", 0.0) < (
                baseline.get("own_total_power", 0.0) * 1.05
            ):
                blockers.append("final total power gain below 5%")
            if metrics.get("power_per_energy", 0.0) < (
                baseline.get("power_per_energy", 0.0) * 1.05
            ):
                blockers.append("power-per-energy gain below 5%")
    elif stage is CurriculumStage.ALLOCATION:
        if (
            decisions < requirement.min_decisions
            or matches < requirement.min_matches
        ):
            blockers.append("insufficient allocation-stage samples")
        if pure_model:
            baseline_two_lane = baseline.get("two_lane_win", 0.0)
            baseline_allocation = baseline.get(
                "allocation_potential",
                0.0,
            )
            baseline_overkill = baseline.get("overkill", 0.0)
            if metrics.get("two_lane_win", 0.0) < baseline_two_lane:
                blockers.append("two-lane win rate regressed below baseline")
            if metrics.get("allocation_potential", 0.0) < baseline_allocation:
                blockers.append(
                    "allocation potential regressed below baseline"
                )
            if (
                baseline_overkill > 0
                and metrics.get("overkill", 0.0)
                > baseline_overkill * 1.05
            ):
                blockers.append("overkill regressed more than 5%")
            materially_improved = (
                metrics.get("two_lane_win", 0.0)
                >= baseline_two_lane + 0.01
                or metrics.get("allocation_potential", 0.0)
                >= baseline_allocation
                + abs(baseline_allocation) * 0.02
                or (
                    baseline_overkill > 0
                    and metrics.get("overkill", 0.0)
                    <= baseline_overkill * 0.98
                )
            )
            if not materially_improved:
                blockers.append(
                    "allocation metrics show no material improvement"
                )
        else:
            if metrics.get("two_lane_win", 0.0) < (
                baseline.get("two_lane_win", 0.0) + 0.03
            ):
                blockers.append("two-lane win rate gain below 3 points")
            if metrics.get("allocation_potential", 0.0) < (
                baseline.get("allocation_potential", 0.0) * 1.05
            ):
                blockers.append("allocation potential gain below 5%")
            if (
                baseline.get("second_lane_margin", 0.0) > 0
                and metrics.get("second_lane_margin", 0.0)
                < baseline.get("second_lane_margin", 0.0) * 1.05
            ):
                blockers.append("second-lane margin gain below 5%")
            if (
                baseline.get("overkill", 0.0) > 0
                and metrics.get("overkill", 0.0)
                > baseline.get("overkill", 0.0) * 0.95
            ):
                blockers.append("overkill reduction below 5%")
        if metrics.get("own_total_power", 0.0) < (
            baseline.get("own_total_power", 0.0) * 0.98
        ):
            blockers.append("total power regressed more than 2%")
    else:
        if (
            decisions < requirement.min_decisions
            or matches < requirement.min_matches
        ):
            blockers.append("insufficient cube-stage samples")
        if pure_model and block_snap:
            if metrics.get("win_rate", 0.0) < (
                baseline.get("win_rate", 0.0) + 0.03
            ):
                blockers.append("no-Snap win rate gain below 3 points")
            if metrics.get("own_total_power", 0.0) < (
                baseline.get("own_total_power", 0.0) * 0.95
            ):
                blockers.append(
                    "no-Snap total power regressed more than 5%"
                )
            if metrics.get("mean_cubes", 0.0) < (
                baseline.get("mean_cubes", 0.0) - 0.20
            ):
                blockers.append(
                    "no-Snap cube EV regressed by more than 0.20"
                )
        else:
            if metrics.get("win_rate", 0.0) < 0.5:
                blockers.append("win rate below 50%")
            if metrics.get("mean_cubes", 0.0) <= 0:
                blockers.append("mean cube EV is not positive")
    if location_sampling is not None:
        if location_sampling.get("missing_location_ids"):
            blockers.append("some catalogue locations were not sampled")
        if location_sampling.get("uniformity_ok") is False:
            blockers.append("location sampling deviates from uniform")
    return {
        "stage": stage.value,
        "advance": not blockers,
        "blockers": blockers,
        "metrics": dict(metrics),
        "baseline": dict(baseline),
        "profile": (
            "pure-no-snap"
            if pure_model and block_snap
            else "pure-model"
            if pure_model
            else "strategy-package"
        ),
        "location_sampling": (
            dict(location_sampling)
            if location_sampling is not None
            else None
        ),
    }


def generalist_stage_decision(
    stage: CurriculumConfig | CurriculumStage,
    metrics: Mapping[str, float],
    *,
    decisions: int,
    matches: int,
    card_use_coverage: float,
    baseline: Mapping[str, float] | None = None,
    location_sampling: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Bootstrap gates for a deck-agnostic base policy.

    A generalist is allowed to trail a specialized deck policy, but it must not
    materially regress the generic scripted baseline or leave cards/locations
    uncovered.
    """

    config = (
        stage
        if isinstance(stage, CurriculumConfig)
        else CurriculumConfig.for_stage(stage)
    )
    stage = config.stage
    requirement = config.requirements[stage]
    baseline = baseline or {}
    blockers: list[str] = []
    if decisions < requirement.min_decisions or matches < requirement.min_matches:
        blockers.append(f"insufficient {stage.value}-stage samples")
    if card_use_coverage < 0.99:
        blockers.append("card use coverage is below 99%")
    if stage is not CurriculumStage.CUBE and not baseline:
        blockers.append("baseline metrics are missing")
    if stage is CurriculumStage.POWER:
        if metrics.get("own_total_power", 0.0) < (
            baseline.get("own_total_power", 0.0) * 0.98
        ):
            blockers.append("total power regresses more than 2%")
        if metrics.get("power_per_energy", 0.0) < baseline.get(
            "power_per_energy",
            0.0,
        ):
            blockers.append("power-per-energy regresses below baseline")
    elif stage is CurriculumStage.ALLOCATION:
        if metrics.get("two_lane_win", 0.0) < (
            baseline.get("two_lane_win", 0.0) + 0.015
        ):
            blockers.append("two-lane win rate gain below 1.5 points")
        if metrics.get("allocation_potential", 0.0) < baseline.get(
            "allocation_potential",
            0.0,
        ):
            blockers.append("allocation potential regresses below baseline")
        if metrics.get("overkill", 0.0) > (
            baseline.get("overkill", 0.0) * 1.10
        ):
            blockers.append("overkill regresses more than 10%")
        if metrics.get("own_total_power", 0.0) < (
            baseline.get("own_total_power", 0.0) * 0.97
        ):
            blockers.append("total power regresses more than 3%")
    else:
        if metrics.get("win_rate", 0.0) < 0.40:
            blockers.append("win rate below 40%")
        if metrics.get("mean_cubes", 0.0) < -0.36:
            blockers.append("mean cube EV below -0.36")
        if metrics.get("eval_matches", 0.0) < 800:
            blockers.append("fewer than 800 deterministic evaluation matches")
    if location_sampling is not None:
        if location_sampling.get("missing_location_ids"):
            blockers.append("some catalogue locations were not sampled")
        if location_sampling.get("uniformity_ok") is False:
            blockers.append("location sampling deviates from uniform")
    return {
        "stage": stage.value,
        "profile": "generalist-bootstrap",
        "advance": not blockers,
        "blockers": blockers,
        "metrics": dict(metrics),
        "baseline": dict(baseline),
        "card_use_coverage": float(card_use_coverage),
        "location_sampling": (
            dict(location_sampling)
            if location_sampling is not None
            else None
        ),
    }


def location_sampling_report(
    counts: Mapping[str, int],
    expected_ids: Sequence[str],
) -> dict[str, Any]:
    expected = list(dict.fromkeys(str(def_id) for def_id in expected_ids))
    counts_by_key: dict[str, int] = {}
    for def_id, count in counts.items():
        key = normalise_id(str(def_id))
        counts_by_key[key] = counts_by_key.get(key, 0) + int(count)
    unique_expected = list(
        dict.fromkeys(normalise_id(def_id) for def_id in expected)
    )
    multiplicity: dict[str, int] = {}
    for def_id in expected:
        key = normalise_id(def_id)
        multiplicity[key] = multiplicity.get(key, 0) + 1
    total = sum(
        counts_by_key.get(key, 0)
        for key in unique_expected
    )
    average = total / max(1, len(unique_expected))
    expected_by_key = {
        key: (
            total
            * multiplicity.get(key, 1)
            / max(1, len(expected))
        )
        for key in unique_expected
    }
    missing = [
        def_id
        for def_id in expected
        if counts_by_key.get(normalise_id(def_id), 0) == 0
    ]
    chi_square = sum(
        (
            (counts_by_key.get(key, 0) - expected_count)
            ** 2
            / expected_count
        )
        for key in unique_expected
        if (expected_count := expected_by_key[key]) > 0
    )
    max_relative_deviation = max(
        (
            abs(counts_by_key.get(key, 0) - expected_by_key[key])
            / expected_by_key[key]
            for key in unique_expected
            if expected_by_key[key] > 0
        ),
        default=0.0,
    )
    critical = max(10.0, 1.6 * len(unique_expected))
    return {
        "expected_locations": len(expected),
        "unique_location_keys": len(unique_expected),
        "total_draws": total,
        "expected_per_location": average,
        "expected_per_location_key": expected_by_key,
        "missing_location_ids": missing,
        "chi_square": chi_square,
        "critical_chi_square": critical,
        "max_relative_deviation": max_relative_deviation,
        "uniformity_ok": not missing and chi_square <= critical,
        "counts": {
            def_id: counts_by_key.get(normalise_id(def_id), 0)
            for def_id in sorted(expected)
        },
    }
