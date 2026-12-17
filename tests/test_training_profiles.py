from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from snapbot.cli import build_parser
from snapbot.ml.training_profiles import (
    ScalingPoint,
    apply_training_profile,
    load_training_profile,
    profile_budget_blockers,
    profile_requirement_blockers,
    profile_argument_overrides,
    summarize_scaling_curve,
)
from snapbot.ml.ppo import effective_evidence_eligible


def test_evidence_profile_requires_ten_million_decisions() -> None:
    profile = load_training_profile("evidence")

    assert profile.minimum_training_samples >= 10_000_000
    assert profile.evidence_eligible is True
    assert profile.actual_quota_required is True
    assert profile.matches_per_update == 512
    assert profile.updates == 1422
    assert profile_budget_blockers(profile) == []


def test_smoke_profile_is_never_evidence() -> None:
    profile = load_training_profile("smoke")

    assert profile.evidence_eligible is False
    assert profile.actual_quota_required is False


def test_production_profile_requires_production_floor() -> None:
    profile = load_training_profile("production")

    assert profile.minimum_training_samples >= 30_000_000
    assert profile.matches_per_update == 512
    assert profile.updates == 4300
    assert profile_budget_blockers(profile) == []
    assert profile.requires_production_floor is True
    assert profile.evidence_eligible is True


def test_production_profile_rejects_missing_floor() -> None:
    profile = load_training_profile("production")

    assert profile_requirement_blockers(
        profile,
        production_floor_provided=False,
    ) == ["production training profile requires --production-floor"]
    assert profile_requirement_blockers(
        profile,
        production_floor_provided=True,
    ) == []


def test_profiles_keep_stable_ppo_controls() -> None:
    for name in ("smoke", "pilot", "evidence", "production"):
        profile = load_training_profile(name)
        assert profile.gamma == 1.0
        assert profile.clip == 0.2
        assert profile.max_grad_norm == 1.0
        assert 0.02 <= profile.target_kl <= 0.03


def test_pilot_profile_plans_at_least_one_million_decisions() -> None:
    profile = load_training_profile("pilot")

    assert profile.updates == 148
    assert profile.matches_per_update == 512
    assert profile_budget_blockers(profile) == []


def test_profile_budget_blocker_rejects_unreachable_minimum() -> None:
    profile = load_training_profile("pilot")
    blocked = type(profile)(
        **{
            **profile.__dict__,
            "updates": 1,
            "matches_per_update": 1,
        }
    )

    blockers = profile_budget_blockers(blocked)

    assert blockers
    assert "below minimum" in blockers[0]


def test_profile_booleans_reject_non_boolean_values(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(
        '{"name":"bad","experiment_budget":"smoke",'
        '"evidence_eligible":"false","requires_production_floor":false,'
        '"actual_quota_required":false,"updates":1,"matches_per_update":1,'
        '"parallel_envs":1,"minibatch":1,"epochs":1,"eval_every":1,'
        '"eval_matches":1,"minimum_training_samples":0,"gamma":1.0,'
        '"clip":0.2,"max_grad_norm":1.0,"target_kl":0.03}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="must be a boolean"):
        import snapbot.ml.training_profiles as profiles

        original = profiles._profile_path
        profiles._profile_path = lambda name: path
        try:
            load_training_profile("bad")
        finally:
            profiles._profile_path = original


def test_apply_training_profile_preserves_explicit_overrides() -> None:
    profile = load_training_profile("pilot")
    args = argparse.Namespace(updates=999)

    applied = apply_training_profile(
        args,
        profile,
        explicit_overrides={"--updates"},
    )

    assert "updates" not in applied
    assert args.updates == 999


def test_profile_argument_overrides_returns_cli_keys() -> None:
    overrides = profile_argument_overrides(load_training_profile("smoke"))

    assert overrides["--updates"] == 2
    assert overrides["--matches"] == 1024
    assert overrides["--eval-matches"] == 200
    assert overrides["--gamma"] == 1.0
    assert overrides["--clip"] == 0.2
    assert overrides["--max-grad-norm"] == 1.0


def test_train_ppo_training_profile_populates_parser_defaults() -> None:
    args = build_parser().parse_args(
        [
            "train-ppo",
            "--out",
            "runs/profile-smoke",
            "--training-profile",
            "smoke",
        ]
    )
    apply_training_profile(args, load_training_profile("smoke"))

    assert args.updates == 2
    assert args.matches == 1024
    assert args.experiment_budget == "smoke"
    assert args.eval_matches == 200


def test_scaling_curve_rising() -> None:
    points = [
        ScalingPoint(decisions=1_000_000, win_rate=0.50, cube_ev=-0.1),
        ScalingPoint(decisions=3_000_000, win_rate=0.52, cube_ev=-0.05),
        ScalingPoint(decisions=10_000_000, win_rate=0.55, cube_ev=0.0),
        ScalingPoint(decisions=20_000_000, win_rate=0.57, cube_ev=0.05),
        ScalingPoint(decisions=30_000_000, win_rate=0.59, cube_ev=0.1),
    ]

    assert summarize_scaling_curve(points)["status"] == "rising"


def test_scaling_curve_incomplete() -> None:
    points = [
        ScalingPoint(decisions=1_000_000, win_rate=0.50, cube_ev=-0.1),
        ScalingPoint(decisions=3_000_000, win_rate=0.52, cube_ev=-0.05),
    ]

    assert summarize_scaling_curve(points)["status"] == "incomplete"


def test_scaling_curve_flat() -> None:
    points = [
        ScalingPoint(decisions=1_000_000, win_rate=0.50, cube_ev=-0.1),
        ScalingPoint(decisions=3_000_000, win_rate=0.50, cube_ev=-0.1),
        ScalingPoint(decisions=10_000_000, win_rate=0.50, cube_ev=-0.1),
        ScalingPoint(decisions=20_000_000, win_rate=0.50, cube_ev=-0.1),
        ScalingPoint(decisions=30_000_000, win_rate=0.50, cube_ev=-0.1),
    ]

    assert summarize_scaling_curve(points)["status"] == "flat"


def test_scaling_curve_regression() -> None:
    points = [
        ScalingPoint(decisions=1_000_000, win_rate=0.59, cube_ev=0.1),
        ScalingPoint(decisions=3_000_000, win_rate=0.57, cube_ev=0.05),
        ScalingPoint(decisions=10_000_000, win_rate=0.55, cube_ev=0.0),
        ScalingPoint(decisions=20_000_000, win_rate=0.52, cube_ev=-0.05),
        ScalingPoint(decisions=30_000_000, win_rate=0.50, cube_ev=-0.1),
    ]

    assert summarize_scaling_curve(points)["status"] == "regression"


def test_profile_false_evidence_overrides_computed_true() -> None:
    assert effective_evidence_eligible(
        True,
        profile_evidence_eligible=False,
    ) is False


def test_profile_false_evidence_turns_unknown_into_false() -> None:
    assert effective_evidence_eligible(
        None,
        profile_evidence_eligible=False,
    ) is False
