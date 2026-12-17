from __future__ import annotations

import random
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from snapbot.catalog import CatalogStore
from snapbot.cards import Registry
from snapbot.cli import build_parser, cmd_train_ppo
from snapbot.engine.rules import build_locations
from snapbot.ml.curriculum import (
    CurriculumConfig,
    CurriculumStage,
    StageRequirements,
    allocation_potential,
    generalist_stage_decision,
    location_sampling_report,
    power_potential,
    stage_decision,
)
from snapbot.types import Action, ActionType


def _state(powers: list[int]) -> SimpleNamespace:
    return SimpleNamespace(
        total_power=lambda player: sum(powers) if player == 0 else 0,
        lane_power=lambda player, lane: (
            powers[lane] if player == 0 else 0
        ),
    )


def test_power_stage_forbids_snap_retreat_and_end_turn_with_a_play() -> None:
    config = CurriculumConfig.for_stage(CurriculumStage.POWER)
    legal = [
        Action.play(1, 0, "Hulk"),
        Action.end_turn(),
        Action.snap(),
        Action.retreat(),
    ]

    filtered = config.allowed_actions(legal)

    assert filtered == [Action.play(1, 0, "Hulk")]
    assert all(action.type is not ActionType.SNAP for action in filtered)
    assert all(action.type is not ActionType.RETREAT for action in filtered)


def test_train_cli_exposes_stage_reward_weight_overrides() -> None:
    args = build_parser().parse_args(
        [
            "train-ppo",
            "--out",
            "tmp-run",
            "--curriculum-stage",
            "allocation",
            "--curriculum-power-weight",
            "0.5",
            "--curriculum-allocation-weight",
            "1.0",
            "--curriculum-power-floor",
            "48",
            "--curriculum-power-floor-weight",
            "0.5",
            "--auxiliary-coef",
            "0.5",
            "--long-horizon-coef",
            "0.15",
        ]
    )

    assert args.curriculum_power_weight == 0.5
    assert args.curriculum_allocation_weight == 1.0
    assert args.curriculum_power_floor == 48
    assert args.curriculum_power_floor_weight == 0.5
    assert args.auxiliary_coef == 0.5
    assert args.long_horizon_coef == 0.15


def test_location_sampling_accounts_for_case_alias_multiplicity() -> None:
    report = location_sampling_report(
        {
            "MotherMold": 100,
            "Mothermold": 100,
            "Ruins": 100,
            "TVA": 100,
        },
        ["MotherMold", "Mothermold", "Ruins", "TVA"],
    )

    assert report["unique_location_keys"] == 3
    assert report["chi_square"] == 0.0
    assert report["uniformity_ok"] is True


def test_active_catalogue_initial_locations_are_uniform() -> None:
    snapshot = CatalogStore(Path("runs/spectrum-zoo.catalog")).load_current()
    assert snapshot is not None
    registry = Registry.from_snapshot(snapshot)
    expected = sorted(registry.locations)
    counts: Counter[str] = Counter()
    rng = random.Random(20261127)

    for _ in range(10_000):
        locations, _remaining = build_locations(registry, rng)
        counts.update(location.def_id for location in locations)

    average = sum(counts.values()) / len(expected)
    chi_square = sum(
        (counts[def_id] - average) ** 2 / average
        for def_id in expected
    )

    assert len(expected) == 249
    assert set(counts) == set(expected)
    assert chi_square <= 393.6


def test_allocation_power_floor_penalizes_only_terminal_regression() -> None:
    before = _state([20, 20, 20])
    after = _state([13, 13, 14])
    config = CurriculumConfig(
        stage=CurriculumStage.ALLOCATION,
        power_weight=0.0,
        allocation_weight=0.0,
        cube_weight=0.0,
        power_floor=50.0,
        power_floor_weight=0.5,
    )

    early_reward, _ = config.match_reward(
        state_before=before,
        state_after=after,
        terminal=0.0,
        done=False,
    )
    final_reward, _ = config.match_reward(
        state_before=before,
        state_after=after,
        terminal=0.0,
        done=True,
    )

    assert early_reward == 0.0
    assert final_reward == -5.0


def test_power_potential_does_not_reward_an_unchanged_state() -> None:
    before = _state([5, 4, 3])
    after = _state([5, 4, 3])
    config = CurriculumConfig.for_stage(CurriculumStage.POWER)

    reward, breakdown = config.match_reward(
        state_before=before,
        state_after=after,
        terminal=0.0,
    )

    assert reward == 0.0
    assert breakdown["power"] == 0.0
    assert power_potential(before) == power_potential(after)


def test_pure_no_snap_terminal_reward_is_not_replaced_by_power(
    monkeypatch,
) -> None:
    import snapbot.ml.curriculum as curriculum_module

    monkeypatch.setattr(
        curriculum_module,
        "power_potential",
        lambda state, player=0: 10.0 if state == "before" else 40.0,
    )
    monkeypatch.setattr(
        curriculum_module,
        "allocation_potential",
        lambda state, player=0: 0.1 if state == "before" else 0.9,
    )
    config = CurriculumConfig.for_stage(CurriculumStage.CUBE)

    early_reward, early_breakdown = config.match_reward(
        state_before="before",
        state_after="after",
        terminal=0.0,
        done=False,
    )
    reward, breakdown = config.match_reward(
        state_before="before",
        state_after="after",
        terminal=-2.0,
        done=True,
    )

    assert early_reward == 0.0
    assert early_breakdown["power"] == 0.0
    assert early_breakdown["allocation"] == 0.0
    assert early_breakdown["cube"] == 0.0
    assert reward == -2.0
    assert breakdown["power"] == 0.0
    assert breakdown["allocation"] == 0.0
    assert breakdown["cube"] == -2.0


def test_allocation_objective_prefers_two_lanes_over_overkill() -> None:
    split = _state([5, 5, 0])
    overkill = _state([0, 0, 10])

    assert allocation_potential(split) > allocation_potential(overkill)
    assert allocation_potential(_state([3, 3, 0])) > allocation_potential(
        _state([0, 0, 6])
    )


def test_all_locations_are_sampled_and_have_no_fixed_slot() -> None:
    snapshot = CatalogStore(
        Path(__file__).resolve().parents[1]
        / "runs"
        / "spectrum-zoo.catalog"
    ).load_current()
    assert snapshot is not None
    registry = Registry.from_snapshot(snapshot)
    rng = random.Random(840)
    counts = {def_id: 0 for def_id in registry.locations}
    first_slot: dict[str, int] = {}
    gap_counts = [0] * 3

    for _ in range(10_000):
        locations, _remaining = build_locations(registry, rng)
        selected = [location.def_id for location in locations]
        for location in selected:
            counts[location] += 1
        first_slot.setdefault(selected[0], 1)
        gap_counts[0] += len(set(selected))

    assert len(registry.locations) == 249
    assert all(count > 0 for count in counts.values())
    assert 80 <= min(counts.values()) <= max(counts.values()) <= 170
    assert len(first_slot) > 220
    assert gap_counts == [30_000, 0, 0]


def test_stage_gate_uses_configured_minimum_samples() -> None:
    requirements = {
        stage: StageRequirements(1, 1)
        for stage in CurriculumStage
    }
    config = CurriculumConfig(
        stage=CurriculumStage.ALLOCATION,
        requirements=requirements,
    )
    decision = stage_decision(
        config,
        {
            "two_lane_win": 0.6,
            "allocation_potential": 0.2,
            "own_total_power": 10.0,
        },
        decisions=1,
        matches=1,
        baseline={
            "two_lane_win": 0.5,
            "allocation_potential": 0.1,
            "own_total_power": 10.0,
        },
    )

    assert decision["advance"] is True


def test_pure_power_gate_accepts_near_greedy_without_hand_strategy() -> None:
    decision = stage_decision(
        CurriculumStage.POWER,
        {
            "own_total_power": 45.7,
            "power_per_energy": 3.08,
        },
        decisions=80_000,
        matches=8_000,
        baseline={
            "own_total_power": 46.442,
            "power_per_energy": 2.897,
        },
        pure_model=True,
    )

    assert decision["advance"] is True
    assert decision["profile"] == "pure-model"


def test_pure_power_gate_rejects_material_regression() -> None:
    decision = stage_decision(
        CurriculumStage.POWER,
        {
            "own_total_power": 45.0,
            "power_per_energy": 2.8,
        },
        decisions=80_000,
        matches=8_000,
        baseline={
            "own_total_power": 46.442,
            "power_per_energy": 2.897,
        },
        pure_model=True,
    )

    assert decision["advance"] is False
    assert "total power regressed more than 2%" in decision["blockers"]
    assert "power-per-energy regressed below baseline" in decision["blockers"]


def test_pure_allocation_gate_accepts_measured_improvement() -> None:
    decision = stage_decision(
        CurriculumStage.ALLOCATION,
        {
            "two_lane_win": 0.38625,
            "allocation_potential": -0.2948668,
            "overkill": 9.48375,
            "own_total_power": 46.97625,
        },
        decisions=172_458,
        matches=12_288,
        baseline={
            "two_lane_win": 0.37375,
            "allocation_potential": -0.3081429,
            "overkill": 10.8125,
            "own_total_power": 47.51625,
        },
        pure_model=True,
    )

    assert decision["advance"] is True


def test_pure_allocation_gate_rejects_unchanged_metrics() -> None:
    baseline = {
        "two_lane_win": 0.37375,
        "allocation_potential": -0.3081429,
        "overkill": 10.8125,
        "own_total_power": 47.51625,
    }
    decision = stage_decision(
        CurriculumStage.ALLOCATION,
        dict(baseline),
        decisions=172_458,
        matches=12_288,
        baseline=baseline,
        pure_model=True,
    )

    assert decision["advance"] is False
    assert "allocation metrics show no material improvement" in decision["blockers"]


def test_pure_no_snap_cube_gate_accepts_real_improvement() -> None:
    decision = stage_decision(
        CurriculumStage.CUBE,
        {
            "win_rate": 0.4969,
            "mean_cubes": -0.24,
            "own_total_power": 44.74,
        },
        decisions=230_535,
        matches=16_384,
        baseline={
            "win_rate": 0.4545,
            "mean_cubes": -0.09,
            "own_total_power": 47.056,
        },
        pure_model=True,
        block_snap=True,
    )

    assert decision["advance"] is True
    assert decision["profile"] == "pure-no-snap"


def test_pure_no_snap_cube_gate_rejects_power_collapse() -> None:
    decision = stage_decision(
        CurriculumStage.CUBE,
        {
            "win_rate": 0.50,
            "mean_cubes": -0.20,
            "own_total_power": 40.0,
        },
        decisions=230_535,
        matches=16_384,
        baseline={
            "win_rate": 0.45,
            "mean_cubes": -0.09,
            "own_total_power": 47.0,
        },
        pure_model=True,
        block_snap=True,
    )

    assert decision["advance"] is False
    assert "no-Snap total power regressed more than 5%" in decision["blockers"]


def test_train_cli_exposes_curriculum_fresh_init_and_full_pool() -> None:
    args = build_parser().parse_args(
        [
            "train-ppo",
            "--out",
            "runs/test-curriculum",
            "--fresh-init",
            "--curriculum-stage",
            "allocation",
            "--opponent-pool",
            "snapcomplete-meta",
        ]
    )

    assert args.fresh_init is True
    assert args.curriculum_stage == "allocation"
    assert args.opponent_limit == 0


def test_later_stage_cli_requires_a_passed_previous_gate(
    tmp_path: Path,
    capsys,
) -> None:
    import torch

    checkpoint = tmp_path / "power.pt"
    torch.save(
        {
            "config": {
                "curriculum": {"stage": "power"},
            },
            "last_stage_gate": {
                "stage": "power",
                "advance": False,
            },
        },
        checkpoint,
    )
    args = build_parser().parse_args(
        [
            "train-ppo",
            "--out",
            str(tmp_path / "allocation"),
            "--resume",
            str(checkpoint),
            "--curriculum-stage",
            "allocation",
        ]
    )

    assert cmd_train_ppo(args) == 2
    assert "has not passed the power stage gate" in capsys.readouterr().err


def test_generalist_power_gate_accepts_full_card_coverage_near_greedy() -> None:
    decision = generalist_stage_decision(
        CurriculumStage.POWER,
        {
            "own_total_power": 35.7,
            "power_per_energy": 2.03,
        },
        decisions=110_000,
        matches=8_000,
        card_use_coverage=1.0,
        baseline={
            "own_total_power": 35.8,
            "power_per_energy": 1.98,
        },
        location_sampling={"missing_location_ids": [], "uniformity_ok": True},
    )

    assert decision["profile"] == "generalist-bootstrap"
    assert decision["advance"] is True


def test_generalist_cube_gate_rejects_excessive_negative_ev() -> None:
    decision = generalist_stage_decision(
        CurriculumStage.CUBE,
        {
            "win_rate": 0.46,
            "mean_cubes": -0.37,
            "eval_matches": 800,
        },
        decisions=120_000,
        matches=12_000,
        card_use_coverage=1.0,
        location_sampling={"missing_location_ids": [], "uniformity_ok": True},
    )

    assert decision["advance"] is False
    assert "mean cube EV below -0.36" in decision["blockers"]
