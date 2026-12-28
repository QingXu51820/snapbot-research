from __future__ import annotations

from types import SimpleNamespace

import pytest

from snapbot.cli import build_parser
from snapbot.ml.policy_diagnostics import (
    aggregate_policy_diagnostics,
    policy_diagnostics_for_match,
    policy_regression_blockers,
)
from snapbot.ml.promotion import paired_benchmark_panel, promotion_decision
from snapbot.ml.ppo import (
    PPOConfig,
    CurriculumConfig,
    CurriculumStage,
    _merge_resume_metadata,
    gate_panel_seeds,
    pure_action_ownership_audit,
    train_ppo,
    training_contract_blockers,
)
from snapbot.cards import default_registry
from snapbot.engine.env import default_deck


def test_generic_policy_diagnostics_are_deck_independent_and_count_per_match() -> None:
    row = {
        "opponent_class": "greedy",
        "policy_diagnostics": policy_diagnostics_for_match(
            {
                "end_turn_with_play": 2,
                "unspent_energy_with_play": 1,
                "illegal_actions": 0,
                "rejected_actions": 0,
            }
        ),
    }

    report = aggregate_policy_diagnostics([row])

    assert report["overall"] == {
        "matches": 1,
        "end_turn_with_play_rate": 2.0,
        "unspent_energy_with_play_rate": 1.0,
        "illegal_action_rate": 0.0,
        "rejected_action_rate": 0.0,
    }
    assert "strong_guy_buff_rate" not in report["overall"]
    assert policy_regression_blockers(
        report["overall"],
        {**report["overall"], "end_turn_with_play_rate": 9.0},
    ) == []


def test_full_action_pure_model_owns_every_decision_without_strategy() -> None:
    audit, blockers = pure_action_ownership_audit(
        block_snap=False,
        snap_retreat_only=False,
        strategy=None,
    )

    assert blockers == ()
    assert audit == {
        "policy_mode": "model_only_full_action",
        "runtime_strategy": None,
        "snap_blocked": False,
        "model_owns_play": True,
        "model_owns_lane": True,
        "model_owns_end_turn": True,
    }


def test_full_action_pure_model_owns_all_actions_even_when_snap_is_blocked() -> None:
    audit, blockers = pure_action_ownership_audit(
        block_snap=True,
        snap_retreat_only=False,
        strategy=None,
    )

    assert blockers == ()
    assert audit["policy_mode"] == "model_only_full_action"
    assert audit["snap_blocked"] is True
    assert audit["model_owns_play"] is True


def test_external_uniform_exploration_is_rejected_for_on_policy_ppo() -> None:
    blockers = training_contract_blockers(
        snap_retreat_only=False,
        curriculum=CurriculumConfig.for_stage(CurriculumStage.CUBE),
        exploration=0.15,
    )

    assert any("external exploration" in blocker for blocker in blockers)


def test_cube_promotion_uses_paired_cube_gain_not_win_rate_gain() -> None:
    report = {
        "candidate_win_rate": 0.62,
        "champion_win_rate": 0.70,
        "candidate_mean_cubes": 0.84,
        "champion_mean_cubes": 0.75,
        "gain": -0.08,
        "gain_ci95": [-0.12, -0.04],
        "cube_gain": 0.09,
        "cube_gain_ci95": [0.02, 0.16],
        "groups": {
            "greedy": {
                "gain": -0.08,
                "cube_gain": 0.09,
            }
        },
    }

    decision = promotion_decision(
        report,
        objective="cube_ev",
        min_gain=0.03,
    )

    assert decision["accepted"] is True
    assert decision["reason"] == "cube_ev_improvement"
    assert decision["objective"] == "cube_ev"


def test_policy_diagnostics_block_illegal_actions_but_allow_legal_passes() -> None:
    report = {
        "candidate_win_rate": 0.70,
        "champion_win_rate": 0.70,
        "candidate_mean_cubes": 0.80,
        "champion_mean_cubes": 0.70,
        "gain": 0.0,
        "gain_ci95": [-0.02, 0.02],
        "cube_gain": 0.10,
        "cube_gain_ci95": [0.04, 0.16],
        "groups": {"greedy": {"gain": 0.0, "cube_gain": 0.10}},
        "candidate_policy_diagnostics": {
            "overall": {
                "end_turn_with_play_rate": 1.5,
                "unspent_energy_with_play_rate": 1.2,
                "illegal_action_rate": 0.0,
                "rejected_action_rate": 0.0,
            }
        },
        "champion_policy_diagnostics": {
            "overall": {
                "end_turn_with_play_rate": 0.2,
                "unspent_energy_with_play_rate": 0.1,
                "illegal_action_rate": 0.0,
                "rejected_action_rate": 0.0,
            }
        },
    }

    decision = promotion_decision(report, objective="cube_ev")

    assert decision["accepted"] is True
    assert decision["behavior_blockers"] == []

    report["candidate_policy_diagnostics"]["overall"]["illegal_action_rate"] = 0.01
    blocked = promotion_decision(report, objective="cube_ev")

    assert blocked["accepted"] is False
    assert blocked["reason"] == "behavior_regression"


def test_paired_panel_computes_cube_gain_and_uses_each_agents_seat_diagnostics(
    monkeypatch,
) -> None:
    calls: list[tuple[tuple[str, int], tuple[str, int]]] = []

    def fake_play_match(agent0, agent1, *, seed, **_kwargs):
        calls.append(((agent0.name, agent0.seat), (agent1.name, agent1.seat)))
        return {
            "seed": seed,
            "winner": 0 if agent0.name == "candidate" else 1,
            "cubes": 2,
            "retreat_player": None,
            "turns": 6,
            "steps": 10,
            "policy_diagnostics_by_player": [
                {
                    "end_turn_with_play": 9 if agent0.name == "candidate" else 1,
                    "unspent_energy_with_play": 0,
                    "illegal_actions": 0,
                    "rejected_actions": 0,
                },
                {
                    "end_turn_with_play": 9 if agent1.name == "candidate" else 1,
                    "unspent_energy_with_play": 0,
                    "illegal_actions": 0,
                    "rejected_actions": 0,
                },
            ],
        }

    monkeypatch.setattr("snapbot.ml.promotion.play_match", fake_play_match)
    deck = ["AntMan"] * 12
    report = paired_benchmark_panel(
        candidate_factory=lambda: SimpleNamespace(name="candidate", seat=0),
        champion_factory=lambda: SimpleNamespace(name="champion", seat=0),
        benchmarks=[
            (
                "greedy",
                lambda: SimpleNamespace(name="greedy", seat=0),
            )
        ],
        matches=20,
        seed=7,
        deck=deck,
        opponent_decks=[deck],
    )

    assert len(calls) == 40
    assert report["matches"] == 20
    assert report["cube_gain"] == pytest.approx(2.0)
    assert report["cube_gain_ci95"][0] > 0.0
    assert (
        report["candidate_policy_diagnostics"]["overall"][
            "end_turn_with_play_rate"
        ]
        == pytest.approx(9.0)
    )


def test_intermediate_gate_uses_update_specific_seed_and_final_uses_promotion_seeds() -> None:
    intermediate = gate_panel_seeds(
        validation_seed=20261217,
        promotion_seeds=(20261218, 20261219, 20261220, 20261221),
        update=1600,
        final_update=8000,
    )
    final = gate_panel_seeds(
        validation_seed=20261217,
        promotion_seeds=(20261218, 20261219, 20261220, 20261221),
        update=8000,
        final_update=8000,
    )

    assert len(intermediate) == 1
    assert intermediate != (20261217,)
    assert final == (20261218, 20261219, 20261220, 20261221)


def test_resume_keeps_current_metadata_and_fills_only_missing_legacy_keys() -> None:
    merged = _merge_resume_metadata(
        {
            "catalogue_version": "current-ota",
            "policy_ownership": {"policy_mode": "model_only_full_action"},
        },
        {
            "catalogue_version": "old-ota",
            "policy_ownership": {"policy_mode": "hybrid_no_snap"},
            "deck": ["OldCard"],
        },
    )

    assert merged["catalogue_version"] == "current-ota"
    assert merged["policy_ownership"]["policy_mode"] == "model_only_full_action"
    assert merged["deck"] == ["OldCard"]


def test_train_ppo_defaults_are_full_action_cube_training_without_strategy() -> None:
    args = build_parser().parse_args(
        ["train-ppo", "--out", "runs/future-deck", "--deck", "deck.json"]
    )

    assert args.deck_strategy is None
    assert args.block_snap is False
    assert args.min_retreat_turn == 0
    assert args.min_snap_turn == 0
    assert args.exploration == pytest.approx(0.0)
    assert args.learner_temperature == pytest.approx(1.0)
    assert args.learner_mix == pytest.approx(0.0)
    assert args.curriculum_stage == "cube"
    assert args.gate_objective == "cube_ev"
    assert args.min_lr == pytest.approx(1e-6)
    assert PPOConfig().gate_objective == "cube_ev"
    assert PPOConfig().min_lr == pytest.approx(1e-6)
    assert args.screening_every == 20
    assert args.screening_matches == 200
    assert args.screening_top_k == 4
    assert args.screening_final_matches == 400
    assert PPOConfig().screening_every == 20
    assert args.evaluation_patience == 5
    assert PPOConfig().evaluation_patience == 5


@pytest.mark.filterwarnings("ignore:enable_nested_tensor is True:UserWarning")
def test_smoke_training_uses_pure_full_action_cube_gate_and_incremental_metrics(
    tmp_path,
) -> None:
    registry = default_registry()
    deck = list(default_deck(registry))
    result = train_ppo(
        config=PPOConfig(
            updates=1,
            matches_per_update=1,
            parallel_envs=1,
            epochs=1,
            minibatch=8,
            eval_every=1,
            eval_matches=2,
            d_model=16,
            layers=1,
            heads=2,
            separate_critic=False,
            gate_matches=2,
            curriculum=CurriculumConfig.for_stage(CurriculumStage.CUBE),
        ),
        output_dir=tmp_path,
        registry=registry,
        deck=deck,
        opponent_decks=[deck],
    )

    row = result["history"][-1]
    assert row["gate"]["pure"]["decision"]["objective"] == "cube_ev"
    assert "candidate_policy_diagnostics" in row["gate"]["pure"]["report"]
    assert "strong_guy_diagnostics" not in row
    assert "policy_diagnostics" in row
    assert result["experiment"]["learner_decisions"] >= 1
    assert len(
        (tmp_path / "metrics-history.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ) == 1
    assert (tmp_path / "metrics.json").is_file()
