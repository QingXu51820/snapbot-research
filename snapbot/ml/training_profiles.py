"""Predefined training budgets and the scaling curve that gates them."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping


_REQUIRED_SCALING_DECISIONS = (
    1_000_000,
    3_000_000,
    10_000_000,
    20_000_000,
    30_000_000,
)
CONSERVATIVE_DECISIONS_PER_MATCH = 14

_ATTRIBUTE_MAP = {
    "updates": "--updates",
    "matches": "--matches",
    "parallel_envs": "--parallel-envs",
    "minibatch": "--minibatch",
    "epochs": "--epochs",
    "eval_every": "--eval-every",
    "eval_matches": "--eval-matches",
    "gamma": "--gamma",
    "clip": "--clip",
    "max_grad_norm": "--max-grad-norm",
    "target_kl": "--target-kl",
    "experiment_budget": "--experiment-budget",
    "min_training_samples": "--min-training-samples",
    "lam": "--lam",
    "lr": "--lr",
    "entropy_coef": "--entropy-coef",
}


def _strict_bool(value: object, *, label: str) -> bool:
    if isinstance(value, bool):
        return value
    raise ValueError(f"training profile {label} must be a boolean")


@dataclass(frozen=True)
class TrainingProfile:
    name: str
    experiment_budget: str
    evidence_eligible: bool
    requires_production_floor: bool
    actual_quota_required: bool
    updates: int
    matches_per_update: int
    parallel_envs: int
    minibatch: int
    epochs: int
    eval_every: int
    eval_matches: int
    minimum_training_samples: int
    gamma: float
    clip: float
    max_grad_norm: float
    target_kl: float
    lam: float | None = None
    lr: float | None = None
    entropy_coef: float | None = None


@dataclass(frozen=True)
class ScalingPoint:
    decisions: int
    win_rate: float
    cube_ev: float


def _profile_path(name: str) -> Path:
    root = Path(__file__).resolve().parents[2]
    return root / "configs" / "training" / f"{name}.json"


def load_training_profile(name: str) -> TrainingProfile:
    path = _profile_path(name)
    if not path.is_file():
        raise FileNotFoundError(f"training profile not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    try:
        profile = TrainingProfile(
            name=str(payload["name"]),
            experiment_budget=str(payload["experiment_budget"]),
            evidence_eligible=_strict_bool(
                payload["evidence_eligible"],
                label="evidence_eligible",
            ),
            requires_production_floor=_strict_bool(
                payload["requires_production_floor"],
                label="requires_production_floor",
            ),
            actual_quota_required=_strict_bool(
                payload["actual_quota_required"],
                label="actual_quota_required",
            ),
            updates=int(payload["updates"]),
            matches_per_update=int(payload["matches_per_update"]),
            parallel_envs=int(payload["parallel_envs"]),
            minibatch=int(payload["minibatch"]),
            epochs=int(payload["epochs"]),
            eval_every=int(payload["eval_every"]),
            eval_matches=int(payload["eval_matches"]),
            minimum_training_samples=int(
                payload["minimum_training_samples"]
            ),
            gamma=float(payload["gamma"]),
            clip=float(payload["clip"]),
            max_grad_norm=float(payload["max_grad_norm"]),
            target_kl=float(payload["target_kl"]),
            lam=(
                float(payload["lam"])
                if payload.get("lam") is not None
                else None
            ),
            lr=(
                float(payload["lr"])
                if payload.get("lr") is not None
                else None
            ),
            entropy_coef=(
                float(payload["entropy_coef"])
                if payload.get("entropy_coef") is not None
                else None
            ),
        )
        blockers = profile_budget_blockers(profile)
        if blockers:
            raise ValueError("; ".join(blockers))
        return profile
    except KeyError as error:
        raise ValueError(
            f"training profile {name} is missing {error.args[0]}"
        ) from error


def profile_budget_blockers(
    profile: TrainingProfile,
    *,
    decisions_per_match: int = CONSERVATIVE_DECISIONS_PER_MATCH,
) -> list[str]:
    if profile.minimum_training_samples <= 0:
        return []
    planned_decisions = (
        max(0, profile.updates)
        * max(0, profile.matches_per_update)
        * max(0, decisions_per_match)
    )
    if planned_decisions >= profile.minimum_training_samples:
        return []
    return [
        (
            f"training profile {profile.name} plans {planned_decisions} "
            f"learner decisions below minimum "
            f"{profile.minimum_training_samples}"
        )
    ]


def profile_argument_overrides(
    profile: TrainingProfile,
) -> dict[str, Any]:
    values = {
        "updates": profile.updates,
        "matches": profile.matches_per_update,
        "parallel_envs": profile.parallel_envs,
        "minibatch": profile.minibatch,
        "epochs": profile.epochs,
        "eval_every": profile.eval_every,
        "eval_matches": profile.eval_matches,
        "gamma": profile.gamma,
        "clip": profile.clip,
        "max_grad_norm": profile.max_grad_norm,
        "target_kl": profile.target_kl,
        "experiment_budget": profile.experiment_budget,
        "min_training_samples": profile.minimum_training_samples,
    }
    if profile.lam is not None:
        values["lam"] = profile.lam
    if profile.lr is not None:
        values["lr"] = profile.lr
    if profile.entropy_coef is not None:
        values["entropy_coef"] = profile.entropy_coef
    return {_ATTRIBUTE_MAP[key]: value for key, value in values.items()}


def apply_training_profile(
    args: Any,
    profile: TrainingProfile,
    *,
    explicit_overrides: Iterable[str] = (),
) -> list[str]:
    overrides = profile_argument_overrides(profile)
    explicit = set(explicit_overrides)
    applied: list[str] = []
    for option, value in overrides.items():
        if option in explicit:
            continue
        attribute = option.removeprefix("--").replace("-", "_")
        setattr(args, attribute, value)
        applied.append(attribute)
    return applied


def profile_requirement_blockers(
    profile: TrainingProfile,
    *,
    production_floor_provided: bool,
) -> list[str]:
    blockers: list[str] = []
    if profile.requires_production_floor and not production_floor_provided:
        blockers.append(
            "production training profile requires --production-floor"
        )
    return blockers


def summarize_scaling_curve(
    points: Iterable[ScalingPoint],
) -> Mapping[str, Any]:
    by_decisions = {point.decisions: point for point in points}
    missing = [
        decisions
        for decisions in _REQUIRED_SCALING_DECISIONS
        if decisions not in by_decisions
    ]
    if missing:
        return {
            "status": "incomplete",
            "missing_decisions": missing,
            "first": None,
            "last": None,
        }
    ordered = [
        by_decisions[decisions] for decisions in _REQUIRED_SCALING_DECISIONS
    ]
    first = ordered[0]
    last = ordered[-1]
    win_gain = last.win_rate - first.win_rate
    cube_gain = last.cube_ev - first.cube_ev
    no_step_regression = all(
        after.win_rate + 1e-9 >= before.win_rate
        and after.cube_ev + 1e-9 >= before.cube_ev
        for before, after in zip(ordered, ordered[1:])
    )
    if no_step_regression and win_gain > 1e-9 and cube_gain > 1e-9:
        status = "rising"
    elif no_step_regression and abs(win_gain) <= 1e-9 and abs(cube_gain) <= 1e-9:
        status = "flat"
    else:
        status = "regression"
    return {
        "status": status,
        "missing_decisions": [],
        "first": first,
        "last": last,
        "win_gain": win_gain,
        "cube_gain": cube_gain,
    }
