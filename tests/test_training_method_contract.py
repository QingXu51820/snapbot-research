from __future__ import annotations

import random
from pathlib import Path
from types import SimpleNamespace

import pytest

from snapbot.agents import GreedyAgent
from snapbot.cards import default_registry
from snapbot.cli import build_parser, cmd_train_ppo
from snapbot.ml.actions import CANDIDATE_COUNT, END_TURN_INDEX, RETREAT_INDEX
from snapbot.ml.curriculum import CurriculumConfig, CurriculumStage
from snapbot.ml.evaluate import (
    _filter_pass_with_play,
    _filter_snaps_for_turn,
    evaluate,
)
from snapbot.ml.evaluation_splits import resolve_exam_seeds
from snapbot.ml.league import League, LeagueConfig
from snapbot.ml.model import ModelConfig, SnapPolicy
from snapbot.ml.opponent_library import OpponentLibrary
from snapbot.ml.policy_agent import _legal_mask_from_actions
from snapbot.ml.ppo import (
    PPOConfig,
    _evaluation_splits_for_run,
    aggregate_opponent_metrics,
    apply_terminal_reward,
    evaluation_seed_blockers,
    opponent_evidence_blockers,
    opponent_quota_blockers,
    pure_action_ownership_audit,
    terminal_cube_target,
    terminal_cube_reward,
    resolve_promotion_seeds,
    resume_curriculum_baseline,
    training_budget_blockers,
    cumulative_samples_per_update,
    evaluation_due,
    matching_rollout_sample_counts,
    training_contract_blockers,
    train_ppo,
)
from snapbot.ml.promotion import (
    paired_benchmark_panel,
    promotion_decision,
)
from snapbot.ml.tensorizer import CardVocab
from snapbot.types import Action, ActionType


def test_policy_mask_uses_the_environment_legal_actions() -> None:
    mask = _legal_mask_from_actions(
        {"hand": [], "pending_choice": None},
        [Action.end_turn()],
        CANDIDATE_COUNT,
    )

    assert mask[END_TURN_INDEX]
    assert not mask[RETREAT_INDEX]


def test_evaluation_filters_pass_when_a_play_is_available() -> None:
    actions = [
        SimpleNamespace(type=ActionType.PLAY),
        Action.end_turn(),
        Action.retreat(),
    ]

    filtered = _filter_pass_with_play(
        actions,
        allow_end_turn_with_play=False,
    )

    assert filtered == [actions[0]]


def test_evaluation_honors_min_snap_turn() -> None:
    filtered = _filter_snaps_for_turn(
        [Action.snap(), Action.retreat()],
        turn=2,
        min_snap_turn=4,
    )

    assert filtered == [Action.retreat()]


def test_stage_evaluation_honors_min_retreat_turn() -> None:
    class RecordingAgent:
        name = "recording"

        def __init__(self) -> None:
            self.legals: list[tuple[int, set[str]]] = []

        def reset(self) -> None:
            return

        def act(self, observation, legal_actions):
            self.legals.append(
                (
                    int(observation.get("turn", 0)),
                    {action.type.value for action in legal_actions},
                )
            )
            play = next(
                (
                    action
                    for action in legal_actions
                    if action.type.value == "play"
                ),
                None,
            )
            return play or next(
                (
                    action
                    for action in legal_actions
                    if action.type.value == "end_turn"
                ),
                legal_actions[0],
            )

    agent = RecordingAgent()
    evaluate(
        agent,
        GreedyAgent(),
        matches=1,
        seed=17,
        min_retreat_turn=6,
    )

    early_legals = [
        legal for turn, legal in agent.legals if turn and turn < 6
    ]
    assert early_legals
    assert all("retreat" not in legal for legal in early_legals)


def test_snap_retreat_training_requires_cube_stage() -> None:
    blockers = training_contract_blockers(
        snap_retreat_only=True,
        curriculum=CurriculumConfig.for_stage(CurriculumStage.POWER),
    )

    assert any("Snap/retreat" in blocker for blocker in blockers)


def test_train_ppo_rejects_snap_retreat_outside_cube_stage(
    tmp_path,
) -> None:
    config = PPOConfig(
        updates=1,
        matches_per_update=1,
        d_model=16,
        layers=1,
        heads=2,
        snap_retreat_only=True,
        curriculum=CurriculumConfig.for_stage(CurriculumStage.POWER),
    )

    with pytest.raises(ValueError, match="Snap/retreat"):
        train_ppo(
            config=config,
            output_dir=tmp_path / "invalid",
        )


def test_cube_training_requires_nonzero_terminal_cube_weight() -> None:
    curriculum = CurriculumConfig(
        stage=CurriculumStage.CUBE,
        power_weight=1.0,
        allocation_weight=1.0,
        cube_weight=0.0,
    )

    blockers = training_contract_blockers(
        snap_retreat_only=False,
        curriculum=curriculum,
    )

    assert any("cube_weight" in blocker for blocker in blockers)


def test_pure_no_snap_cube_rejects_power_and_allocation_weights() -> None:
    curriculum = CurriculumConfig(
        stage=CurriculumStage.CUBE,
        power_weight=0.3,
        allocation_weight=0.4,
        cube_weight=1.0,
    )

    blockers = training_contract_blockers(
        snap_retreat_only=True,
        block_snap=True,
        curriculum=curriculum,
    )

    assert any("power_weight" in blocker for blocker in blockers)
    assert any("allocation_weight" in blocker for blocker in blockers)


def test_pure_no_snap_cube_rejects_active_power_floor() -> None:
    curriculum = CurriculumConfig(
        stage=CurriculumStage.CUBE,
        power_weight=0.0,
        allocation_weight=0.0,
        cube_weight=1.0,
        power_floor=48.0,
        power_floor_weight=0.5,
    )

    blockers = training_contract_blockers(
        snap_retreat_only=True,
        block_snap=True,
        curriculum=curriculum,
    )

    assert any("power_floor" in blocker for blocker in blockers)


def test_pure_action_ownership_audit_accepts_model_only_no_snap() -> None:
    audit, blockers = pure_action_ownership_audit(
        block_snap=True,
        snap_retreat_only=True,
        strategy=None,
    )

    assert blockers == ()
    assert audit == {
        "policy_mode": "model_only_no_snap",
        "runtime_strategy": None,
        "snap_blocked": True,
        "model_owns_play": True,
        "model_owns_lane": True,
        "model_owns_end_turn": True,
    }


def test_action_ownership_allows_full_action_strategy_with_no_snap() -> None:
    audit, blockers = pure_action_ownership_audit(
        block_snap=True,
        snap_retreat_only=False,
        strategy=object(),
    )

    assert blockers == ()
    assert audit["policy_mode"] == "hybrid_no_snap"
    assert audit["snap_blocked"] is True
    assert audit["model_owns_play"] is False


def test_pure_action_ownership_audit_rejects_deck_strategy_control() -> None:
    audit, blockers = pure_action_ownership_audit(
        block_snap=True,
        snap_retreat_only=True,
        strategy=object(),
    )

    assert any("must not use a deck strategy" in blocker for blocker in blockers)
    assert audit["policy_mode"] == "other"
    assert audit["model_owns_play"] is False


def test_train_ppo_rejects_pure_no_snap_with_deck_strategy(
    tmp_path,
) -> None:
    config = PPOConfig(
        updates=1,
        matches_per_update=1,
        d_model=16,
        layers=1,
        heads=2,
        block_snap=True,
        snap_retreat_only=True,
        curriculum=CurriculumConfig.for_stage(CurriculumStage.CUBE),
        minimum_training_samples=1,
    )

    with pytest.raises(ValueError, match="must not use a deck strategy"):
        train_ppo(
            config=config,
            output_dir=tmp_path / "pure-with-strategy",
            strategy=object(),
        )


@pytest.mark.filterwarnings("ignore:enable_nested_tensor is True:UserWarning")
def test_train_ppo_rejects_fixed_opponents_when_quota_required(
    tmp_path,
) -> None:
    config = PPOConfig(
        updates=1,
        matches_per_update=1,
        d_model=16,
        layers=1,
        heads=2,
        actual_quota_required=True,
        curriculum=CurriculumConfig.for_stage(CurriculumStage.CUBE),
    )

    with pytest.raises(ValueError, match="actual league quota"):
        train_ppo(
            config=config,
            output_dir=tmp_path / "quota-required",
            opponent_agents=[object()],
        )


def test_terminal_cube_reward_signs_win_retreat_and_defeat() -> None:
    assert terminal_cube_reward(winner=0, cubes=2, player=0) == 2.0
    assert terminal_cube_reward(winner=0, cubes=1, player=1) == -1.0
    assert terminal_cube_reward(winner=1, cubes=4, player=0) == -4.0
    assert terminal_cube_reward(winner=None, cubes=8, player=0) == 0.0


def test_terminal_cube_target_uses_shared_sign_helper(monkeypatch) -> None:
    import snapbot.ml.ppo as ppo

    calls: list[dict] = []
    monkeypatch.setattr(
        ppo,
        "terminal_cube_reward",
        lambda **kwargs: calls.append(kwargs) or 7.0,
    )
    state = SimpleNamespace(winner=1, cubes=4)

    assert terminal_cube_target(state) == 7.0
    assert calls == [{"winner": 1, "cubes": 4.0, "player": 0}]


def test_apply_terminal_reward_records_exactly_one_terminal_value() -> None:
    state = SimpleNamespace(winner=1, cubes=4)
    session = SimpleNamespace(
        env=SimpleNamespace(state=state),
        rewards=[0.0, 0.0],
        reward_breakdowns=[
            {"power": 0.0, "allocation": 0.0, "cube": 0.0},
            {"power": 0.0, "allocation": 0.0, "cube": 0.0},
        ],
    )

    apply_terminal_reward(session, cube_weight=1.0)

    assert session.rewards == [0.0, -4.0]
    assert session.reward_breakdowns[-1]["cube"] == -4.0
    assert session.reward_breakdowns[-1]["power"] == 0.0
    assert session.reward_breakdowns[-1]["allocation"] == 0.0


def test_apply_terminal_reward_is_idempotent() -> None:
    state = SimpleNamespace(winner=1, cubes=4)
    session = SimpleNamespace(
        env=SimpleNamespace(state=state),
        rewards=[0.0, 0.0],
        reward_breakdowns=[
            {"power": 0.0, "allocation": 0.0, "cube": 0.0},
            {"power": 0.0, "allocation": 0.0, "cube": 0.0},
        ],
    )

    apply_terminal_reward(session, cube_weight=1.0)
    apply_terminal_reward(session, cube_weight=1.0)

    assert session.rewards == [0.0, -4.0]
    assert session.reward_breakdowns[-1]["cube"] == -4.0


def test_apply_terminal_reward_noops_without_learner_decision() -> None:
    session = SimpleNamespace(
        env=SimpleNamespace(state=SimpleNamespace(winner=1, cubes=4)),
        rewards=[],
        reward_breakdowns=[],
    )

    apply_terminal_reward(session, cube_weight=1.0)

    assert session.rewards == []
    assert session.reward_breakdowns == []


def test_small_training_budget_is_identified_as_smoke_only() -> None:
    blockers = training_budget_blockers(
        samples_per_update=7_000,
        updates=4,
        minimum_training_samples=100_000,
    )

    assert len(blockers) == 1
    assert "smoke" in blockers[0].lower()


def test_training_budget_uses_cumulative_sample_rate() -> None:
    history = [
        {"matches": 512, "samples": 7_100},
        {"matches": 128, "samples": 1_751},
        {"matches": 128, "samples": 1_840},
    ]
    samples = matching_rollout_sample_counts(
        history,
        matches_per_update=128,
    )
    samples.append(1_790)

    assert cumulative_samples_per_update(samples) == 1_793
    assert (
        training_budget_blockers(
            samples_per_update=cumulative_samples_per_update(samples),
            updates=5_595,
            minimum_training_samples=10_000_000,
            existing_samples=189_452,
        )
        == ()
    )


def test_evaluation_cadence_uses_global_update_after_resume() -> None:
    assert evaluation_due(update=80, final_update=5_750, eval_every=80)
    assert not evaluation_due(update=20, final_update=5_750, eval_every=80)
    assert evaluation_due(update=5_750, final_update=5_750, eval_every=80)


def test_resume_inherits_curriculum_baseline_from_checkpoint_metadata() -> None:
    payload = {
        "metadata": {
            "curriculum_baseline": {
                "own_total_power": 47.05625,
                "matches": 13_312,
                "label": "not numeric",
            }
        },
        "last_stage_gate": {
            "baseline": {"own_total_power": 1.0}
        },
    }

    assert resume_curriculum_baseline(payload) == {
        "own_total_power": 47.05625,
        "matches": 13312.0,
    }


def test_resume_curriculum_baseline_falls_back_to_stage_gate() -> None:
    payload = {
        "last_stage_gate": {
            "baseline": {
                "own_total_power": 44.87,
                "win_rate": 0.5075,
            }
        }
    }

    assert resume_curriculum_baseline(payload) == {
        "own_total_power": 44.87,
        "win_rate": 0.5075,
    }


def test_resumed_training_counts_prior_decisions_toward_evidence() -> None:
    blockers = training_budget_blockers(
        samples_per_update=14_000,
        updates=1,
        minimum_training_samples=100_000,
        existing_samples=95_000,
    )

    assert blockers == ()


def test_train_ppo_enforces_planned_evidence_budget(
    tmp_path,
    monkeypatch,
) -> None:
    from snapbot.ml import ppo

    monkeypatch.setattr(
        ppo,
        "collect_update",
        lambda *_args, **_kwargs: {
            "samples": 100,
            "matches": [],
            "traces": [],
        },
    )
    config = PPOConfig(
        updates=1,
        matches_per_update=1,
        d_model=16,
        layers=1,
        heads=2,
        separate_critic=False,
        minimum_training_samples=1_000,
    )

    with pytest.raises(ValueError, match="smoke"):
        train_ppo(
            config=config,
            output_dir=tmp_path / "budget",
        )


def test_opponent_metrics_are_reported_by_class() -> None:
    matches = [
        {
            "opponent_class": "self",
            "opponent_key": "latest",
            "winner": 0,
            "cubes": 2,
        },
        {
            "opponent_class": "history",
            "opponent_key": "snapshot-0",
            "winner": 1,
            "cubes": 4,
        },
        {
            "opponent_class": "calibrated",
            "opponent_key": "scripted-greedy",
            "winner": None,
            "cubes": 0,
        },
    ]

    metrics = aggregate_opponent_metrics(matches)

    assert metrics["self"]["matches"] == 1
    assert metrics["self"]["win_rate"] == 1.0
    assert metrics["history"]["mean_cubes"] == -4.0
    assert metrics["calibrated"]["draws"] == 1


def test_league_quota_selects_each_category_before_pfsp(
    monkeypatch,
) -> None:
    registry = default_registry()
    model = SnapPolicy(
        ModelConfig(
            vocab_size=len(CardVocab(registry)),
            d_model=16,
            layers=1,
            heads=2,
        )
    )
    league = League(
        model=model,
        registry=registry,
        config=LeagueConfig(
            latest_weight=0.3,
            history_weight=0.3,
            calibrated_weight=0.4,
        ),
    )
    league.snapshots = [{}]
    league._snapshot_agents = [SimpleNamespace()]
    league._latest_agent = SimpleNamespace()
    monkeypatch.setattr(
        league,
        "_agent_for_snapshot",
        lambda _state, _index: league._snapshot_agents[0],
    )
    rng = random.Random(20261208)
    counts = {"self": 0, "history": 0, "calibrated": 0}

    for _ in range(5_000):
        opponent = league.sample_opponent(rng)
        counts[opponent.category] += 1

    assert counts["self"] / 5_000 == pytest.approx(0.3, abs=0.03)
    assert counts["history"] / 5_000 == pytest.approx(0.3, abs=0.03)
    assert counts["calibrated"] / 5_000 == pytest.approx(0.4, abs=0.03)


def test_league_allocate_categories_matches_exact_30_30_40_quota() -> None:
    league = League(
        model=object(),
        registry=default_registry(),
        config=LeagueConfig(
            latest_weight=0.3,
            history_weight=0.3,
            calibrated_weight=0.4,
            history_size=0,
        ),
    )

    labels = league.allocate_categories(1024, random.Random(7))
    counts = {
        "self": labels.count("self"),
        "history": labels.count("history"),
        "calibrated": labels.count("calibrated"),
    }

    assert len(labels) == 1024
    assert counts == {"self": 307, "history": 307, "calibrated": 410}


def test_fresh_league_seeds_history_snapshot_for_evidence_quota(
    monkeypatch,
) -> None:
    registry = default_registry()
    model = SnapPolicy(
        ModelConfig(
            vocab_size=len(CardVocab(registry)),
            d_model=16,
            layers=1,
            heads=2,
        )
    )
    league = League(
        model=model,
        registry=registry,
        config=LeagueConfig(
            latest_weight=0.0,
            history_weight=1.0,
            calibrated_weight=0.0,
            history_size=1,
        ),
    )

    assert league.snapshots == []
    league.ensure_history_snapshot()
    assert len(league.snapshots) == 1

    league._snapshot_agents = [SimpleNamespace()]
    monkeypatch.setattr(
        league,
        "_agent_for_snapshot",
        lambda _state, _index: league._snapshot_agents[0],
    )
    selection = league.sample_opponent(
        random.Random(7),
        category="history",
    )

    assert selection.category == "history"
    assert selection.is_fallback is False


def test_promotion_panel_uses_each_additional_seed(monkeypatch) -> None:
    seen: list[int] = []

    def fake_play_match(
        agent0,
        agent1,
        *,
        deck0,
        deck1,
        seed,
        registry,
        max_steps=256,
    ):
        seen.append(seed)
        return {
            "seed": seed,
            "winner": 0,
            "cubes": 2,
            "retreat_player": None,
            "turns": 6,
            "steps": 10,
        }

    monkeypatch.setattr("snapbot.ml.promotion.play_match", fake_play_match)
    deck = ["AntMan"] * 12
    report = paired_benchmark_panel(
        candidate_factory=lambda: SimpleNamespace(name="candidate"),
        champion_factory=lambda: SimpleNamespace(name="champion"),
        benchmarks=[("greedy", lambda: SimpleNamespace(name="greedy"))],
        matches=4,
        seed=2,
        additional_seeds=(3, 4),
        deck=deck,
        opponent_decks=[deck],
    )

    assert report["seeds"] == [2, 3, 4]
    assert report["matches_per_seed"] == 4
    assert report["matches"] == 12
    assert len(seen) == 24
    assert len(set(seen)) == 12


def test_pure_no_snap_must_reach_absolute_floor_not_only_beat_predecessor() -> None:
    report = {
        "candidate_win_rate": 0.512,
        "champion_win_rate": 0.117,
        "candidate_mean_cubes": -0.196,
        "champion_mean_cubes": -0.787,
        "gain": 0.395,
        "gain_ci95": [0.377, 0.413],
        "groups": {"greedy": {"gain": 0.395}},
    }

    decision = promotion_decision(
        report,
        pure_no_snap=True,
        production_floor={
            "candidate_win_rate": 0.76,
            "candidate_mean_cubes": 0.45,
        },
    )

    assert decision["accepted"] is False
    assert decision["reason"] == "below_production_floor"


def test_production_floor_rejects_negative_subgroup_gain() -> None:
    report = {
        "candidate_win_rate": 0.82,
        "champion_win_rate": 0.10,
        "candidate_mean_cubes": 0.6,
        "champion_mean_cubes": -0.8,
        "gain": 0.72,
        "gain_ci95": [0.6, 0.8],
        "groups": {
            "greedy": {"gain": 0.8},
            "hostile-location": {"gain": -0.01},
        },
    }

    decision = promotion_decision(
        report,
        pure_no_snap=True,
        production_floor={
            "candidate_win_rate": 0.76,
            "candidate_mean_cubes": 0.45,
        },
    )

    assert decision["accepted"] is False
    assert decision["reason"] == "below_production_floor"


def test_promotion_rejects_partial_production_floor_mapping() -> None:
    report = {
        "candidate_win_rate": 0.82,
        "champion_win_rate": 0.10,
        "candidate_mean_cubes": 0.6,
        "champion_mean_cubes": -0.8,
        "gain": 0.72,
        "gain_ci95": [0.6, 0.8],
        "groups": {},
    }

    with pytest.raises(
        ValueError,
        match="production floor is missing candidate_mean_cubes",
    ):
        promotion_decision(
            report,
            pure_no_snap=True,
            production_floor={"candidate_win_rate": 0.76},
        )


def test_promotion_rejects_non_finite_production_floor_cube() -> None:
    report = {
        "candidate_win_rate": 0.82,
        "champion_win_rate": 0.10,
        "candidate_mean_cubes": 0.6,
        "champion_mean_cubes": -0.8,
        "gain": 0.72,
        "gain_ci95": [0.6, 0.8],
        "groups": {},
    }

    with pytest.raises(ValueError, match="candidate_mean_cubes must be finite"):
        promotion_decision(
            report,
            pure_no_snap=True,
            production_floor={
                "candidate_win_rate": 0.76,
                "candidate_mean_cubes": float("nan"),
            },
        )


def test_promotion_rejects_negative_production_group_min_gain() -> None:
    report = {
        "candidate_win_rate": 0.82,
        "champion_win_rate": 0.10,
        "candidate_mean_cubes": 0.6,
        "champion_mean_cubes": -0.8,
        "gain": 0.72,
        "gain_ci95": [0.6, 0.8],
        "groups": {},
    }

    with pytest.raises(ValueError, match="group_min_gain must be non-negative"):
        promotion_decision(
            report,
            pure_no_snap=True,
            production_floor={
                "candidate_win_rate": 0.76,
                "candidate_mean_cubes": 0.45,
                "group_min_gain": -0.1,
            },
        )


def test_promotion_seed_must_differ_from_validation_seed() -> None:
    blockers = evaluation_seed_blockers(
        validation_seed=7,
        promotion_seeds=(7, 8, 9),
    )

    assert any("validation" in blocker for blocker in blockers)


def test_exam_seed_must_differ_from_promotion_and_validation() -> None:
    blockers = evaluation_seed_blockers(
        validation_seed=7,
        promotion_seeds=(8, 9, 10),
        exam_seeds=(10, 11, 12, 13),
    )

    assert "exam seed also appears in promotion: 10" in blockers


def test_evaluation_requires_four_promotion_and_exam_seeds() -> None:
    promotion_blockers = evaluation_seed_blockers(
        validation_seed=7,
        promotion_seeds=(8, 9, 10),
        exam_seeds=(11, 12, 13, 14),
    )
    exam_blockers = evaluation_seed_blockers(
        validation_seed=7,
        promotion_seeds=(8, 9, 10, 11),
        exam_seeds=(12, 13, 14),
    )

    assert "exactly four promotion seeds are required" in promotion_blockers
    assert "exactly four exam seeds are required" in exam_blockers


def test_train_cli_parses_exam_seeds() -> None:
    args = build_parser().parse_args(
        [
            "train-ppo",
            "--out",
            "runs/test",
            "--fresh-init",
            "--deck",
            "runs/strong-guy.deck.json",
            "--curriculum-stage",
            "power",
            "--exam-seeds",
            "11,12,13,14",
        ]
    )

    assert args.exam_seeds == "11,12,13,14"


def test_train_cli_accepts_reset_history_for_new_experiment() -> None:
    args = build_parser().parse_args(
        [
            "train-ppo",
            "--out",
            "runs/new-experiment",
            "--reset-history",
        ]
    )

    assert args.reset_history is True


def test_train_cli_accepts_phase_log() -> None:
    args = build_parser().parse_args(
        [
            "train-ppo",
            "--out",
            "runs/phase-log",
            "--phase-log",
        ]
    )

    assert args.phase_log is True


def test_ppo_evaluation_splits_use_opponent_library(tmp_path) -> None:
    library = OpponentLibrary.load(
        Path("configs/opponent-libraries/active-models-v1.json")
    )

    splits = _evaluation_splits_for_run(
        opponent_library=library,
        validation_seed=7,
        promotion_seeds=(8, 9, 10),
        exam_seeds=(11, 12, 13, 14),
        training_locations=("Knowhere",),
    )

    assert splits["training"].opponent_keys
    assert splits["validation"].opponent_keys
    assert splits["exam"].seeds == (11, 12, 13, 14)
    assert splits["exam"].opponent_keys
    assert set(splits["training"].decks).isdisjoint(splits["exam"].decks)


def test_pure_no_snap_promotion_uses_paired_win_improvement() -> None:
    decision = promotion_decision(
        {
            "gain": 0.04,
            "gain_ci95": [0.01, 0.07],
            "candidate_win_rate": 0.495,
            "champion_win_rate": 0.455,
            "candidate_mean_cubes": -0.20,
            "champion_mean_cubes": -0.09,
            "groups": {"greedy": {"gain": 0.04}},
        },
        pure_no_snap=True,
    )

    assert decision["accepted"] is True
    assert decision["reason"] == "pure_no_snap_improvement"


def test_pure_no_snap_promotion_rejects_excess_cube_regression() -> None:
    decision = promotion_decision(
        {
            "gain": 0.04,
            "gain_ci95": [0.01, 0.07],
            "candidate_win_rate": 0.495,
            "champion_win_rate": 0.455,
            "candidate_mean_cubes": -0.40,
            "champion_mean_cubes": -0.09,
            "groups": {"greedy": {"gain": 0.04}},
        },
        pure_no_snap=True,
    )

    assert decision["accepted"] is False


def test_empty_promotion_seed_config_derives_four_distinct_seeds() -> None:
    seeds = resolve_promotion_seeds(
        validation_seed=11,
        configured=(),
    )

    assert seeds == (12, 13, 14, 15)


def test_train_cli_defaults_to_evidence_budget_without_implicit_bc() -> None:
    args = build_parser().parse_args(
        [
            "train-ppo",
            "--out",
            "runs/evidence",
            "--curriculum-stage",
            "cube",
            "--curriculum-cube-weight",
            "1.0",
        ]
    )

    assert args.bc_coef == 0.0
    assert args.experiment_budget == "evidence"
    assert args.min_training_samples == 100_000
    assert args.curriculum_cube_weight == 1.0
    assert args.gate_seeds is None


def test_snap_retreat_cli_rejects_power_stage(tmp_path, capsys) -> None:
    args = build_parser().parse_args(
        [
            "train-ppo",
            "--out",
            str(tmp_path / "invalid"),
            "--curriculum-stage",
            "power",
            "--snap-retreat-only",
        ]
    )

    assert cmd_train_ppo(args) == 2
    assert "Snap/retreat training requires" in capsys.readouterr().err


def test_train_cli_rejects_invalid_opponent_quota(
    tmp_path,
    capsys,
) -> None:
    args = build_parser().parse_args(
        [
            "train-ppo",
            "--out",
            str(tmp_path / "weights"),
            "--opponent-self-weight",
            "0.8",
            "--opponent-history-weight",
            "0.8",
            "--opponent-calibrated-weight",
            "0.8",
            "--experiment-budget",
            "smoke",
        ]
    )

    assert cmd_train_ppo(args) == 2
    assert "must sum to 1.0" in capsys.readouterr().err


def test_train_cli_derives_four_exam_seeds_when_omitted(tmp_path) -> None:
    args = build_parser().parse_args(
        [
            "train-ppo",
            "--out",
            str(tmp_path / "weights"),
            "--deck",
            "runs/strong-guy.deck.json",
            "--opponent-library",
            "configs/opponent-libraries/active-models-v1.json",
            "--seed",
            "7",
            "--gate-matches",
            "10",
        ]
    )

    assert args.exam_seeds is None
    validation_seed = args.seed + 1
    promotion_seeds = tuple(validation_seed + offset for offset in (1, 2, 3, 4))
    exam_seeds = resolve_exam_seeds(
        validation_seed=validation_seed,
        promotion_seeds=promotion_seeds,
    )

    assert len(exam_seeds) == 4
    assert not set(exam_seeds) & {args.seed, validation_seed, *promotion_seeds}


def test_train_cli_reports_training_contract_error(
    tmp_path,
    capsys,
    monkeypatch,
) -> None:
    from snapbot.ml import ppo

    def reject(*_args, **_kwargs):
        raise ValueError("planned training budget is below the evidence threshold")

    monkeypatch.setattr(ppo, "train_ppo", reject)
    args = build_parser().parse_args(
        [
            "train-ppo",
            "--out",
            str(tmp_path / "reject"),
            "--experiment-budget",
            "smoke",
        ]
    )

    assert cmd_train_ppo(args) == 2
    assert "evidence threshold" in capsys.readouterr().err


def test_evidence_budget_requires_a_positive_sample_threshold(
    tmp_path,
    capsys,
) -> None:
    args = build_parser().parse_args(
        [
            "train-ppo",
            "--out",
            str(tmp_path / "threshold"),
            "--experiment-budget",
            "evidence",
            "--min-training-samples",
            "0",
        ]
    )

    assert cmd_train_ppo(args) == 2
    assert "--min-training-samples must be positive" in capsys.readouterr().err


def test_fixed_opponent_run_cannot_be_evidence() -> None:
    blockers = opponent_evidence_blockers(
        {
            "opponent_metrics": {"fixed": {"matches": 1024}},
            "opponent_fallback_matches": 0,
        },
        minimum_categories={"self", "history", "calibrated"},
    )

    assert "fixed-only opponent run is not evidence" in blockers


def test_evidence_blocks_scripted_calibrated_fallback() -> None:
    blockers = opponent_evidence_blockers(
        {
            "opponent_metrics": {
                "self": {"matches": 307},
                "history": {"matches": 307},
                "calibrated": {"matches": 410},
            },
            "opponent_fallback_matches": 410,
        },
        minimum_categories={"self", "history", "calibrated"},
    )

    assert "calibrated category used scripted fallback" in blockers


def test_opponent_quota_mismatch_is_a_blocker() -> None:
    blockers = opponent_quota_blockers(
        requested={"self": 307, "history": 307, "calibrated": 410},
        actual={"self": 307, "history": 306, "calibrated": 411},
    )

    assert blockers == [
        "opponent quota mismatch for calibrated: requested 410, actual 411",
        "opponent quota mismatch for history: requested 307, actual 306",
    ]


def test_train_cli_evidence_rejects_fixed_opponent(
    tmp_path,
    capsys,
) -> None:
    args = build_parser().parse_args(
        [
            "train-ppo",
            "--out",
            str(tmp_path / "evidence-fixed"),
            "--experiment-budget",
            "evidence",
            "--training-opponent",
            "greedy",
        ]
    )

    assert cmd_train_ppo(args) == 2
    assert "evidence runs require league opponents" in capsys.readouterr().err
