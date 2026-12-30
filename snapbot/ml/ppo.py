"""PPO self-play against a league of past checkpoints and scripted bots."""

from __future__ import annotations

import json
import math
import os
import random
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from snapbot.agents import ComboAgent, GreedyAgent
from snapbot.cards import Registry, default_registry
from snapbot.engine.env import MatchConfig, SnapEnv, default_deck
from snapbot.knowledge.strategy_profiles import StrategyProfiles
from snapbot.ml.action_preview import ACTION_PREVIEW_FEATURES
from snapbot.ml.actions import (
    RETREAT_INDEX,
    SNAP_INDEX,
    index_to_action,
)
from snapbot.ml.critic import (
    SnapCritic,
    critic_batch_from_arrays,
    encode_private_state,
    explained_variance,
    stack_critic_samples,
)
from snapbot.ml.curriculum import (
    CurriculumConfig,
    CurriculumStage,
    allocation_potential,
    aggregate_strategy_metrics,
    generalist_stage_decision,
    location_sampling_report,
    match_strategy_metrics,
    stage_decision,
)
from snapbot.ml.dataset import KEYS, SampleSet, stack_sample_arrays
from snapbot.ml.evaluate import evaluate, evaluate_deck_panel
from snapbot.ml.evaluation_splits import (
    BenchmarkSplit,
    benchmark_split_blockers,
    resolve_exam_seeds,
    write_split_manifests,
)
from snapbot.ml.hybrid import ConfidenceHybridAgent
from snapbot.ml.league import League, LeagueConfig, opponent_category
from snapbot.ml.model import (
    ModelConfig,
    SnapPolicy,
    TORCH_AVAILABLE,
    batch_from_samples,
    load_compatible_state_dict,
    resolve_device,
)
from snapbot.ml.policy_agent import (
    ModelContinuationAgent,
    PolicyAgent,
    SnapRetreatAgent,
)
from snapbot.ml.promotion import (
    paired_benchmark_panel,
    promotion_decision,
)
from snapbot.ml.policy_diagnostics import (
    aggregate_policy_diagnostics,
    policy_diagnostics_for_match,
)
from snapbot.ml.tensorizer import CardVocab, encode_observation
from snapbot.types import ActionType

if TORCH_AVAILABLE:  # pragma: no branch
    import torch


_UNSET = object()
MAX_PARALLEL_ROLLOUT_WORKERS = 4


@dataclass
class PPOConfig:
    updates: int = 100
    matches_per_update: int = 512
    parallel_envs: int = 16
    parallel_rollout_workers: int = MAX_PARALLEL_ROLLOUT_WORKERS
    epochs: int = 4
    minibatch: int = 128
    gamma: float = 1.0
    lam: float = 0.95
    clip: float = 0.2
    target_kl: float = 0.03
    lr: float = 1e-4
    min_lr: float = 1e-6
    lr_decay: float = 0.7
    reset_learning_rate: bool = False
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 1.0
    device: str = "cpu"
    opponent_device: str | None = None
    seed: int = 0
    validation_seed: int | None = None
    promotion_seeds: tuple[int, ...] = ()
    exam_seeds: tuple[int, ...] = ()
    minimum_training_samples: int = 0
    snapshot_every: int = 0
    screening_every: int = 20
    screening_matches: int = 200
    screening_top_k: int = 4
    screening_final_matches: int = 400
    eval_every: int = 20
    eval_matches: int = 40
    d_model: int = 128
    layers: int = 4
    heads: int = 4
    preview_mode: str = "legacy"
    simulation_scenarios: int = 1
    simulation_seed: int = 0
    feature_mode: str = "auto"
    league: LeagueConfig = field(default_factory=LeagueConfig)
    alternate_decks: bool = False
    trace_matches: bool = False
    min_retreat_turn: int = 0
    min_snap_turn: int = 0
    allow_end_turn_with_play: bool = True
    snap_retreat_only: bool = False
    block_snap: bool = False
    exploration: float = 0.0
    learner_temperature: float = 1.0
    learner_mix: float = 0.0
    bc_coef: float = 0.0
    bc_batch: int = 128
    bc_steps_per_update: int = 1
    bc_snap_negative_multiplier: float = 1.0
    bc_retreat_negative_multiplier: float = 1.0
    separate_critic: bool = True
    critic_warmup: int = 5000
    critic_epochs: int = 2
    critic_lr: float = 1e-4
    critic_device: str = "auto"
    pfsp_floor: float = 0.05
    hard_deck_threshold: float = 0.55
    gate_matches: int = 1000
    gate_min_gain: float = 0.03
    gate_min_champion_rate: float = 0.55
    gate_objective: str = "cube_ev"
    evaluation_patience: int = 5
    evaluation_patience_start_update: int = 0
    production_floor: dict[str, float] | None = None
    profile_evidence_eligible: bool | None = None
    actual_quota_required: bool | None = None
    hybrid_margin: float = 0.5
    long_horizon_coef: float = 0.2
    curriculum: CurriculumConfig = field(default_factory=CurriculumConfig)
    curriculum_baseline: dict[str, float] = field(default_factory=dict)
    generalist_base_model: bool = False
    training_locations: tuple[str, ...] | None = None
    reset_history: bool = False
    reset_best_score: bool = False
    phase_log: bool = False


def resume_curriculum_baseline(
    payload: Mapping[str, Any] | None,
) -> dict[str, float]:
    """Recover the stage baseline stored by a resumed checkpoint."""

    if not isinstance(payload, Mapping):
        return {}
    metadata = payload.get("metadata")
    if isinstance(metadata, Mapping):
        candidate = metadata.get("curriculum_baseline")
        if isinstance(candidate, Mapping):
            return {
                str(key): float(value)
                for key, value in candidate.items()
                if isinstance(value, (int, float))
                and not isinstance(value, bool)
            }
    last_gate = payload.get("last_stage_gate")
    if isinstance(last_gate, Mapping):
        baseline = last_gate.get("baseline")
        if isinstance(baseline, Mapping):
            return {
                str(key): float(value)
                for key, value in baseline.items()
                if isinstance(value, (int, float))
                and not isinstance(value, bool)
            }
    return {}


def training_contract_blockers(
    *,
    snap_retreat_only: bool,
    block_snap: bool = False,
    curriculum: CurriculumConfig,
    exploration: float = 0.0,
) -> tuple[str, ...]:
    blockers: list[str] = []
    if (
        snap_retreat_only
        and curriculum.stage is not CurriculumStage.CUBE
    ):
        blockers.append(
            "Snap/retreat training requires the cube curriculum stage"
        )
    if (
        curriculum.stage is CurriculumStage.CUBE
        and curriculum.cube_weight <= 0
    ):
        blockers.append(
            "cube curriculum training requires cube_weight > 0"
        )
    if (
        block_snap
        and curriculum.stage is CurriculumStage.CUBE
    ):
        if curriculum.power_weight != 0:
            blockers.append(
                "pure no-Snap cube training requires power_weight == 0"
            )
        if curriculum.allocation_weight != 0:
            blockers.append(
                "pure no-Snap cube training requires allocation_weight == 0"
            )
        if (
            curriculum.power_floor is not None
            and curriculum.power_floor_weight != 0
        ):
            blockers.append(
                "pure no-Snap cube training requires no active power_floor reward"
            )
    if exploration > 0.0:
        blockers.append(
            "external exploration is off-policy for pure-model PPO; "
            "sample from the learner distribution instead"
        )
    return tuple(blockers)


def pure_action_ownership_audit(
    *,
    block_snap: bool,
    snap_retreat_only: bool,
    strategy: Any,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    model_only_full_action = bool(
        not snap_retreat_only and strategy is None
    )
    model_only_no_snap = bool(
        block_snap and snap_retreat_only and strategy is None
    )
    model_only = model_only_full_action or model_only_no_snap
    hybrid_no_snap = bool(
        block_snap and not snap_retreat_only and strategy is not None
    )
    audit = {
        "policy_mode": (
            "model_only_full_action"
            if model_only_full_action
            else "model_only_no_snap"
            if model_only_no_snap
            else "hybrid_no_snap"
            if hybrid_no_snap
            else "other"
        ),
        "runtime_strategy": None,
        "snap_blocked": bool(block_snap),
        "model_owns_play": model_only,
        "model_owns_lane": model_only,
        "model_owns_end_turn": model_only,
    }
    blockers: list[str] = []
    if block_snap and snap_retreat_only and strategy is not None:
        blockers.append(
            "pure no-Snap model must not use a deck strategy for learner actions"
        )
    return audit, tuple(blockers)


def terminal_cube_reward(
    *,
    winner: int | None,
    cubes: float,
    player: int = 0,
) -> float:
    if winner is None:
        return 0.0
    return float(cubes if winner == player else -cubes)


def terminal_cube_target(state, *, player: int = 0) -> float:
    """Shared terminal value target, sign-owned by terminal_cube_reward."""

    if state is None:
        return 0.0
    return terminal_cube_reward(
        winner=getattr(state, "winner", None),
        cubes=float(getattr(state, "cubes", 0.0)),
        player=player,
    )


def write_gpu_memory_profile(output_dir: Path, *, device: str) -> Path | None:
    """Persist process-owned CUDA peaks without counting other GPU users."""

    if (
        not TORCH_AVAILABLE
        or not str(device).startswith("cuda")
        or not torch.cuda.is_available()
    ):
        return None
    path = output_dir / "gpu-memory.json"
    previous_allocated = 0.0
    previous_reserved = 0.0
    if path.is_file():
        try:
            previous = json.loads(path.read_text(encoding="utf-8"))
            previous_allocated = float(
                previous.get("max_allocated_mb", 0.0)
            )
            previous_reserved = float(
                previous.get("max_reserved_mb", 0.0)
            )
        except (OSError, ValueError, TypeError):
            pass
    process_allocated = (
        torch.cuda.max_memory_allocated(device=device)
        / (1024 * 1024)
    )
    process_reserved = (
        torch.cuda.max_memory_reserved(device=device)
        / (1024 * 1024)
    )
    path.write_text(
        json.dumps(
            {
                "device": str(device),
                "process_max_allocated_mb": process_allocated,
                "process_max_reserved_mb": process_reserved,
                "max_allocated_mb": max(
                    previous_allocated,
                    process_allocated,
                ),
                "max_reserved_mb": max(
                    previous_reserved,
                    process_reserved,
                ),
                "source": "torch.cuda",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return path


def atomic_torch_save(payload: Any, path: Path) -> None:
    """Replace a checkpoint only after a complete, flushed write."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _replace_with_retry(
    source: Path,
    target: Path,
    *,
    timeout_seconds: float,
    retry_delay: float,
) -> None:
    deadline = time.monotonic() + max(0.0, timeout_seconds)
    while True:
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(min(max(0.0, retry_delay), max(0.0, deadline - time.monotonic())))


def atomic_write_text(
    path: Path,
    text: str,
    *,
    replace_timeout_seconds: float = 120.0,
    replace_retry_delay: float = 0.25,
) -> None:
    """Replace a text artifact only after a complete, flushed write."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        _replace_with_retry(
            temporary,
            path,
            timeout_seconds=replace_timeout_seconds,
            retry_delay=replace_retry_delay,
        )
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


_MONITOR_ROW_FIELDS = (
    "update",
    "matches",
    "samples",
    "policy_loss",
    "value_loss",
    "entropy",
    "gradient_norm",
    "approx_kl",
    "clip_frac",
    "learning_rate",
    "train_win_rate",
    "train_cube_ev",
    "train_snaps",
    "train_snap_rate",
    "train_retreats",
)


def _formal_evaluation_snapshot(gate: Mapping[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "update": gate.get("update"),
        "promoted": bool(gate.get("promoted", False)),
    }
    for name in ("pure", "package"):
        payload = gate.get(name)
        if not isinstance(payload, Mapping):
            continue
        report = payload.get("report")
        decision = payload.get("decision")
        report = report if isinstance(report, Mapping) else {}
        decision = decision if isinstance(decision, Mapping) else {}
        summary[name] = {
            "accepted": bool(decision.get("accepted", False)),
            "reason": decision.get("reason"),
            "matches": report.get("matches"),
            "candidate_win_rate": report.get("candidate_win_rate"),
            "candidate_mean_cubes": report.get("candidate_mean_cubes"),
            "champion_win_rate": report.get("champion_win_rate"),
            "champion_mean_cubes": report.get("champion_mean_cubes"),
            "gain": report.get("gain"),
            "gain_ci95": list(report.get("gain_ci95") or ()),
            "behavior_blockers": len(
                decision.get("behavior_blockers") or ()
            ),
        }
        for key in (
            "candidate_snaps",
            "champion_snaps",
            "candidate_snap_rate",
            "champion_snap_rate",
        ):
            if key in report:
                summary[name][key] = report[key]
    return summary


def build_metrics_monitor_snapshot(
    history: Sequence[Mapping[str, Any]],
    *,
    seconds: float,
) -> dict[str, Any]:
    """Build the small, lock-friendly status file used by live monitors."""

    rows = list(history)
    recent = [
        {
            field: item.get(field)
            for field in _MONITOR_ROW_FIELDS
            if field in item
        }
        for item in rows[-5:]
    ]
    evaluation = None
    for item in reversed(rows):
        gate = item.get("gate")
        if isinstance(gate, Mapping):
            evaluation = _formal_evaluation_snapshot(gate)
            break
    return {
        "updates": len(rows),
        "matches": sum(int(item.get("matches") or 0) for item in rows),
        "learner_decisions": sum(
            int(item.get("samples") or 0) for item in rows
        ),
        "seconds": round(float(seconds), 2),
        "recent": recent,
        "last_evaluation": evaluation,
    }


def _write_metrics_monitor_snapshot(
    output_dir: Path,
    history: Sequence[Mapping[str, Any]],
    *,
    seconds: float,
) -> None:
    atomic_write_text(
        output_dir / "metrics-summary.json",
        json.dumps(
            build_metrics_monitor_snapshot(history, seconds=seconds),
            indent=2,
        ),
    )


def _append_metrics_history(
    path: Path,
    metrics: Mapping[str, Any],
) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(metrics, separators=(",", ":")))
        handle.write("\n")


def _restored_best_score(
    payload: Mapping[str, Any],
    *,
    reset_history: bool,
    history_start_update: int = 0,
) -> tuple[float, float, float] | None:
    if reset_history:
        return None
    best_value = payload.get("best_score")
    best = tuple(best_value) if best_value else None
    for item in payload.get("history") or ():
        if int(item.get("update", 0) or 0) < int(history_start_update):
            continue
        evaluation = item.get("eval_vs_greedy")
        if not isinstance(evaluation, Mapping):
            continue
        score = (
            float(evaluation["mean_cubes"]),
            float(evaluation["win_rate"]),
            -float(evaluation["retreats"]),
        )
        if _is_better_score(score, best):
            best = score
    return best


def _merge_resume_metadata(
    current: Mapping[str, Any],
    previous: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Keep current provenance while retaining older keys the resume still needs."""

    merged = dict(current)
    for key, value in (previous or {}).items():
        merged.setdefault(key, value)
    return merged


def _is_better_score(
    score: tuple[float, float, float],
    current: tuple[float, float, float] | None,
) -> bool:
    return current is None or score > current


def apply_terminal_reward(session, *, cube_weight: float) -> None:
    """Record the terminal cube reward exactly once on the final decision."""

    if not session.rewards or getattr(
        session,
        "terminal_reward_applied",
        False,
    ):
        return
    state = getattr(session.env, "state", None)
    terminal = terminal_cube_reward(
        winner=state.winner if state is not None else None,
        cubes=float(state.cubes) if state is not None else 0.0,
        player=0,
    )
    session.rewards[-1] += cube_weight * terminal
    session.reward_breakdowns[-1]["cube"] += cube_weight * terminal
    session.terminal_reward_applied = True


def training_budget_blockers(
    *,
    samples_per_update: int,
    updates: int,
    minimum_training_samples: int,
    existing_samples: int = 0,
) -> tuple[str, ...]:
    if minimum_training_samples <= 0:
        return ()
    estimated = max(0, existing_samples) + (
        max(0, samples_per_update) * max(0, updates)
    )
    if estimated >= minimum_training_samples:
        return ()
    return (
        "planned training budget is below the evidence threshold "
        f"({estimated} < {minimum_training_samples}); "
        "use --experiment-budget smoke for an exploratory run",
    )


def cumulative_samples_per_update(samples: list[int]) -> int:
    """Use the stable running rate instead of projecting from one update."""

    if not samples:
        return 0
    return sum(max(0, int(sample)) for sample in samples) // len(samples)


def evaluation_due(
    *,
    update: int,
    final_update: int,
    eval_every: int,
) -> bool:
    """Check evaluation cadence against the durable experiment update."""

    return update == final_update or (
        eval_every > 0 and update % eval_every == 0
    )


def screening_panel_seed(*, validation_seed: int, update: int) -> int:
    """Use a fresh deterministic panel for each intermediate screening point."""

    return validation_seed * 1_000_003 + int(update) * 97 + 17


def _restored_non_promotions(
    payload: Mapping[str, Any],
    *,
    reset_history: bool,
) -> int:
    if reset_history:
        return 0
    stored = payload.get("consecutive_non_promotions")
    if isinstance(stored, int) and stored >= 0:
        return stored
    count = 0
    for gate in reversed(payload.get("gates") or ()):
        if bool(gate.get("promoted", False)):
            break
        count += 1
    return count


def _next_non_promotions(current: int, *, promoted: bool) -> int:
    return 0 if promoted else max(0, int(current)) + 1


def _patience_active(*, update: int, start_update: int) -> bool:
    return start_update <= 0 or int(update) >= int(start_update)


def _retain_screening_candidates(
    existing: Sequence[Mapping[str, Any]],
    candidate: Mapping[str, Any],
    *,
    top_k: int,
) -> list[dict[str, Any]]:
    rows = [dict(row) for row in (*existing, candidate)]
    rows.sort(
        key=lambda row: (
            float(row.get("cube_gain", float("-inf"))),
            float(row.get("candidate_mean_cubes", float("-inf"))),
            float(row.get("candidate_win_rate", float("-inf"))),
            int(row.get("update", 0)),
        ),
        reverse=True,
    )
    return rows[: max(1, int(top_k))]


def matching_rollout_sample_counts(
    history: list[dict[str, Any]],
    *,
    matches_per_update: int,
) -> list[int]:
    """Carry the measured rate across compatible resumed updates."""

    return [
        int(item.get("samples", 0))
        for item in history
        if int(item.get("matches", 0)) == matches_per_update
        and int(item.get("samples", 0)) > 0
    ]


def evaluation_seed_blockers(
    *,
    validation_seed: int,
    promotion_seeds: tuple[int, ...],
    exam_seeds: tuple[int, ...] = (),
) -> tuple[str, ...]:
    if not promotion_seeds:
        return ("promotion seeds are empty",)
    if len(set(promotion_seeds)) != len(promotion_seeds):
        return ("promotion seeds must be unique",)
    if validation_seed in promotion_seeds:
        return (
            "promotion seeds must differ from the validation seed",
        )
    exam_set = set(exam_seeds)
    if len(exam_set) != len(exam_seeds):
        return ("exam seeds must be unique",)
    if exam_set & set(promotion_seeds):
        overlap = sorted(exam_set & set(promotion_seeds))[0]
        return (f"exam seed also appears in promotion: {overlap}",)
    if validation_seed in exam_set:
        return (
            "exam seeds must differ from the validation seed",
        )
    if len(promotion_seeds) != 4:
        return ("exactly four promotion seeds are required",)
    if len(exam_seeds) != 4:
        return ("exactly four exam seeds are required",)
    return ()


def resolve_promotion_seeds(
    *,
    validation_seed: int,
    configured: tuple[int, ...],
) -> tuple[int, ...]:
    if configured:
        return configured
    return tuple(
        validation_seed + offset
    for offset in (1, 2, 3, 4)
    )


def gate_panel_seeds(
    *,
    validation_seed: int,
    promotion_seeds: tuple[int, ...],
    update: int,
    final_update: int,
) -> tuple[int, ...]:
    """Use fresh reproducible seeds for interim gates and held-out seeds at the end."""

    if update >= final_update:
        return tuple(promotion_seeds)
    return (validation_seed * 1_000_003 + int(update),)


def _evaluation_splits_for_run(
    *,
    opponent_library,
    validation_seed: int,
    promotion_seeds: tuple[int, ...],
    exam_seeds: tuple[int, ...],
    training_locations: tuple[str, ...] | None,
    training_seed: int | None = None,
) -> dict[str, BenchmarkSplit]:
    def split_from_library(name: str, split_name: str) -> BenchmarkSplit:
        entries = (
            opponent_library.by_split(split_name)
            if opponent_library is not None
            else ()
        )
        return BenchmarkSplit(
            name=name,
            opponent_keys=tuple(entry.key for entry in entries),
            decks=tuple(entry.deck for entry in entries),
        )

    training = split_from_library("training", "train")
    validation = split_from_library("validation", "validation")
    exam = split_from_library("exam", "exam")
    training = BenchmarkSplit(
        name=training.name,
        seeds=() if training_seed is None else (training_seed,),
        opponent_keys=training.opponent_keys,
        decks=training.decks,
    )
    validation = BenchmarkSplit(
        name=validation.name,
        seeds=(validation_seed,),
        opponent_keys=validation.opponent_keys,
        decks=validation.decks,
    )
    exam = BenchmarkSplit(
        name=exam.name,
        seeds=exam_seeds,
        opponent_keys=exam.opponent_keys,
        decks=exam.decks,
        location_holdout_claimed=bool(exam.location_cohorts),
    )
    promotion = BenchmarkSplit(
        name="promotion",
        seeds=promotion_seeds,
        opponent_keys=validation.opponent_keys,
        decks=validation.decks,
    )
    return {
        "training": training,
        "validation": validation,
        "promotion": promotion,
        "exam": exam,
    }


def aggregate_opponent_metrics(
    matches: list[dict[str, Any]],
) -> dict[str, dict[str, float | int]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for match in matches:
        opponent_class = str(
            match.get("opponent_class") or "calibrated"
        )
        grouped.setdefault(opponent_class, []).append(match)
    result: dict[str, dict[str, float | int]] = {}
    for opponent_class, rows in sorted(grouped.items()):
        wins = sum(row.get("winner") == 0 for row in rows)
        losses = sum(row.get("winner") == 1 for row in rows)
        draws = len(rows) - wins - losses
        cubes = sum(
            (
                float(row.get("cubes", 0))
                if row.get("winner") == 0
                else -float(row.get("cubes", 0))
                if row.get("winner") == 1
                else 0.0
            )
            for row in rows
        )
        result[opponent_class] = {
            "matches": len(rows),
            "wins": wins,
            "losses": losses,
            "draws": draws,
            "win_rate": wins / max(1, wins + losses),
            "mean_cubes": cubes / max(1, len(rows)),
        }
    return result


def opponent_evidence_blockers(
    metrics: dict[str, Any],
    *,
    minimum_categories: set[str],
) -> list[str]:
    actual = set((metrics.get("opponent_metrics") or {}).keys())
    blockers: list[str] = []
    if actual == {"fixed"}:
        blockers.append("fixed-only opponent run is not evidence")
    for name in sorted(minimum_categories - actual):
        blockers.append(f"missing opponent category: {name}")
    if int(metrics.get("opponent_fallback_matches", 0)) > 0:
        blockers.append("calibrated category used scripted fallback")
    return blockers


def opponent_quota_blockers(
    *,
    requested: dict[str, int],
    actual: dict[str, int],
) -> list[str]:
    blockers: list[str] = []
    for name in sorted(set(requested) | set(actual)):
        wanted = int(requested.get(name, 0))
        observed = int(actual.get(name, 0))
        if wanted != observed:
            blockers.append(
                f"opponent quota mismatch for {name}: "
                f"requested {wanted}, actual {observed}"
            )
    return blockers


def effective_evidence_eligible(
    computed: bool | None,
    *,
    profile_evidence_eligible: bool | None,
) -> bool | None:
    """Reconcile computed evidence eligibility with a training profile."""

    if profile_evidence_eligible is False:
        return False
    if computed is None:
        return None
    return computed


def _model_for(vocab_size: int, config: PPOConfig) -> "SnapPolicy":
    return SnapPolicy(
        ModelConfig(
            vocab_size=vocab_size,
            d_model=config.d_model,
            layers=config.layers,
            heads=config.heads,
            preview_mode=config.preview_mode,
            simulation_scenarios=config.simulation_scenarios,
            simulation_seed=config.simulation_seed,
            feature_mode=(
                "pure"
                if config.preview_mode != "legacy"
                and config.feature_mode == "auto"
                else config.feature_mode
            ),
        )
    ).to(config.device)


def training_legal_actions(
    actions,
    *,
    turn: int,
    min_retreat_turn: int,
    min_snap_turn: int = 0,
    allow_end_turn_with_play: bool = False,
    block_snap: bool = False,
    strategy: Any = None,
    observation: Mapping[str, Any] | None = None,
    registry: Registry | None = None,
):
    filtered = [
        action
        for action in actions
        if turn >= min_retreat_turn
        or action.type is not ActionType.RETREAT
    ]
    if min_snap_turn > 0 and turn < min_snap_turn:
        filtered = [
            action
            for action in filtered
            if action.type is not ActionType.SNAP
        ]
    if strategy is not None and observation is not None and registry is not None:
        filtered = strategy.admissible_actions(
            observation,
            filtered,
            registry=registry,
        )
    if (
        not allow_end_turn_with_play
        and any(action.type is ActionType.PLAY for action in filtered)
    ):
        filtered = [
            action
            for action in filtered
            if action.type not in {ActionType.END_TURN, ActionType.RETREAT}
        ]
    if block_snap:
        filtered = [
            action
            for action in filtered
            if action.type is not ActionType.SNAP
        ]
    return filtered


def rollout_worker_count(
    config: PPOConfig,
    *,
    strategy: Any,
    opponent_agents: Any,
) -> int:
    """Return the configured process count for quota-required rollouts."""

    if (
        not config.actual_quota_required
        or strategy is not None
        or opponent_agents
    ):
        return 0
    return max(
        0,
        min(
            int(config.parallel_envs),
            int(config.parallel_rollout_workers),
            MAX_PARALLEL_ROLLOUT_WORKERS,
        ),
    )


def opponent_agent_device(config: PPOConfig) -> str:
    """Resolve the device used by frozen or scripted opponent agents."""

    return str(config.opponent_device or config.device)


def snap_retreat_candidates(
    legal_actions,
    continue_action,
):
    """Keep the expert continuation plus legal Snap and retreat choices."""

    result = [continue_action]
    for action in legal_actions:
        if (
            action.type in {ActionType.SNAP, ActionType.RETREAT}
            and action not in result
        ):
            result.append(action)
    return result


def model_training_action(
    model,
    batch,
    observation,
    legal_actions,
    *,
    registry: Registry,
    strategy=None,
    rng: random.Random | None = None,
    exploration: float = 0.0,
    temperature: float = 1.0,
    mix: float = 0.0,
):
    """Choose a training action after deterministic deck-prior constraints."""

    legal = list(legal_actions)
    sampled_index = None
    log_prob = None
    value = None
    if rng is not None and rng.random() < exploration:
        choices = [
            candidate
            for candidate in legal
            if candidate.type is ActionType.PLAY
        ]
        if not choices:
            choices = [
                candidate
                for candidate in legal
                if candidate.type is ActionType.END_TURN
            ]
        if not choices:
            choices = [
                candidate
                for candidate in legal
                if candidate.type is not ActionType.RETREAT
            ]
        if not choices:
            choices = legal
        action = rng.choice(choices)
        chosen = _canonical_index(action, observation)
        if chosen is None:
            raise ValueError("exploration action has no canonical index")
    else:
        act_kwargs = {"deterministic": False}
        if temperature != 1.0 or mix != 0.0:
            act_kwargs.update(
                temperature=temperature,
                mix=mix,
            )
        sampled_index, log_prob, value = model.act(batch, **act_kwargs)
        chosen = int(sampled_index.item())
        action = index_to_action(observation, chosen)
    if action is None or action not in set(legal):
        action = legal[0]
        chosen = _canonical_index(action, observation)
        if chosen is None:
            raise ValueError("legal training action has no canonical index")
    adjusted_chosen = chosen
    if strategy is not None:
        adjusted = strategy.adjust(
            observation,
            legal,
            action,
            registry=registry,
        )
        if adjusted in set(legal):
            candidate = _canonical_index(adjusted, observation)
            if candidate is not None:
                action = adjusted
                adjusted_chosen = candidate
    if sampled_index is None or adjusted_chosen != int(sampled_index.item()):
        with torch.no_grad():
            parameters = list(getattr(model, "parameters", lambda: ())())
            action_device = (
                parameters[0].device if parameters else torch.device("cpu")
            )
            evaluate_kwargs = {}
            if temperature != 1.0 or mix != 0.0:
                evaluate_kwargs.update(
                    temperature=temperature,
                    mix=mix,
                )
            adjusted_log_prob, _entropy, adjusted_value = (
                model.evaluate_actions(
                    batch,
                    torch.as_tensor(
                        [adjusted_chosen],
                        dtype=torch.long,
                        device=action_device,
                    ),
                    **evaluate_kwargs,
                )
            )
        log_prob = adjusted_log_prob
        value = adjusted_value
    return (
        adjusted_chosen,
        float(log_prob.item()),
        float(value.item()),
        action,
    )


@dataclass
class _MatchSession:
    env: Any
    observation: dict[str, Any]
    opponent: Any
    action_expert: Any | None
    seed: int
    training_deck: list[str]
    opponent_deck: list[str]
    location_triplet: tuple[str, str, str]
    trajectory: list[dict[str, np.ndarray]] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    dones: list[float] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    log_probs: list[float] = field(default_factory=list)
    actions: list[int] = field(default_factory=list)
    critic_samples: list[dict[str, np.ndarray]] = field(default_factory=list)
    reward_breakdowns: list[dict[str, float]] = field(default_factory=list)
    post_play_power_targets: list[float] = field(default_factory=list)
    post_play_power_masks: list[float] = field(default_factory=list)
    post_play_allocation_targets: list[float] = field(default_factory=list)
    post_play_allocation_masks: list[float] = field(default_factory=list)
    decision_debug: list[dict[str, Any]] = field(default_factory=list)
    trace_steps: list[dict[str, Any]] = field(default_factory=list)
    end_turn_with_play: int = 0
    unspent_energy_with_play: int = 0
    step: int = 0
    finished: bool = False
    energy_spent: int = 0
    terminal_reward_applied: bool = False
    finalized: dict[str, Any] | None = None


def _random_training_action(rng: random.Random, legal_actions):
    choices = [
        action
        for action in legal_actions
        if action.type is ActionType.PLAY
    ]
    if not choices:
        choices = [
            action
            for action in legal_actions
            if action.type is ActionType.END_TURN
        ]
    if not choices:
        choices = [
            action
            for action in legal_actions
            if action.type is not ActionType.RETREAT
        ]
    return rng.choice(choices or list(legal_actions))


def _compact_observation(
    sample: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Store rollout observations compactly and cast back in batch builders."""

    return {
        "token_ids": np.asarray(sample["token_ids"], dtype=np.int32),
        "token_features": np.asarray(
            sample["token_features"],
            dtype=np.float16,
        ),
        "token_mask": np.asarray(sample["token_mask"], dtype=np.bool_),
        "global_features": np.asarray(
            sample["global_features"],
            dtype=np.float16,
        ),
        "candidate_ids": np.asarray(
            sample["candidate_ids"],
            dtype=np.int32,
        ),
        "candidate_features": np.asarray(
            sample["candidate_features"],
            dtype=np.float16,
        ),
        "preview_features": np.asarray(
            sample.get(
                "preview_features",
                np.zeros(
                    (
                        len(sample["candidate_ids"]),
                        ACTION_PREVIEW_FEATURES,
                    ),
                    dtype=np.float16,
                ),
            ),
            dtype=np.float16,
        ),
        "legal_mask": np.asarray(sample["legal_mask"], dtype=np.bool_),
    }


def _compact_critic_sample(
    sample: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    return {
        "critic_card_ids": np.asarray(
            sample["critic_card_ids"],
            dtype=np.int32,
        ),
        "critic_card_features": np.asarray(
            sample["critic_card_features"],
            dtype=np.float16,
        ),
        "critic_global_features": np.asarray(
            sample["critic_global_features"],
            dtype=np.float16,
        ),
    }


def _trace_action(action, raw_state_before) -> dict[str, Any]:
    card_def_id = action.card_def_id
    if (
        card_def_id is None
        and action.card_eid is not None
        and raw_state_before is not None
        and action.card_eid in raw_state_before.cards
    ):
        card_def_id = raw_state_before.cards[action.card_eid].def_id
    return {
        "type": action.type.value,
        "card_eid": action.card_eid,
        "card_def_id": card_def_id,
        "location": action.location,
    }


def _finalize_match_session(session: _MatchSession) -> dict[str, Any]:
    """Extract retained match evidence and release the heavyweight environment."""

    state = session.env.state
    card_uses: dict[str, int] = {}
    if state is not None:
        for event in state.log:
            if (
                event.get("event") != "play"
                or event.get("player") != 0
            ):
                continue
            eid = int(event.get("eid", -1))
            card = state.cards.get(eid)
            if card is None:
                continue
            card_uses[card.def_id] = card_uses.get(card.def_id, 0) + 1
    strategy = (
        match_strategy_metrics(
            state,
            player=0,
            energy_spent=session.energy_spent,
        )
        if state is not None
        else {}
    )
    diagnostics = policy_diagnostics_for_match(
        {
            "end_turn_with_play": session.end_turn_with_play,
            "unspent_energy_with_play": session.unspent_energy_with_play,
            "illegal_actions": 0,
            "rejected_actions": sum(
                1
                for item in session.decision_debug
                if not item.get("accepted", True)
            ),
        }
    )
    terminal = terminal_cube_target(state)
    win = (
        float(state.winner == 0)
        if state is not None and state.winner is not None
        else 0.5
    )
    final_power = (
        float(state.total_power(0)) if state is not None else 0.0
    )
    final_allocation = float(strategy.get("allocation_potential", 0.0))
    match = {
        "winner": state.winner if state else None,
        "cubes": state.cubes if state else 0,
        "finished": session.finished,
        "retreat_player": state.retreat_player if state else None,
        "snaps": (
            [int(player.snaps) for player in state.players]
            if state is not None
            else [0, 0]
        ),
        "deck": list(session.opponent_deck),
        "training_deck": list(session.training_deck),
        "opponent_deck": list(session.opponent_deck),
        "opponent_key": getattr(
            session.opponent,
            "_league_key",
            None,
        ),
        "opponent_class": getattr(
            session.opponent,
            "_league_class",
            "calibrated",
        ),
        "opponent_is_fallback": bool(
            getattr(
                session.opponent,
                "_league_is_fallback",
                False,
            )
        ),
        "location_triplet": list(session.location_triplet),
        "strategy": strategy,
        "card_uses": card_uses,
        "policy_diagnostics": diagnostics,
    }
    finalized = {
        "match": match,
        "terminal": terminal,
        "win": win,
        "power": float(strategy.get("power_potential", 0.0)),
        "allocation": final_allocation,
        "final_power": final_power,
        "final_allocation": final_allocation,
    }
    session.env = None
    session.observation = {}
    session.opponent = None
    session.action_expert = None
    return finalized


def collect_update(
    model,
    *,
    registry: Registry,
    vocab: CardVocab,
    league: League,
    rng: random.Random,
    config: PPOConfig,
    deck: list[str],
    training_decks: list[list[str]] | None = None,
    training_deck_weights: list[float] | None = None,
    opponent_decks: list[list[str]] | None = None,
    opponent_deck_weights: list[float] | None = None,
    strategy=None,
    opponent_agents=None,
    profiles: StrategyProfiles | None = None,
    parallel_workers: int = 0,
    match_specs: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Collect several matches with batched actor inference.

    Up to ``parallel_envs`` games advance in lockstep. Opponent turns are
    resolved first, then every pending learner decision in the group is sent to
    the model in one batch. When ``parallel_workers`` is greater than one,
    quota-required model-only training uses process workers for scheduled
    match chunks while preserving the chunk boundary and league result order.
    """

    if parallel_workers > 1:
        from snapbot.ml.parallel_rollout import collect_update_parallel

        return collect_update_parallel(
            model,
            registry=registry,
            vocab=vocab,
            league=league,
            rng=rng,
            config=config,
            deck=deck,
            training_decks=training_decks,
            training_deck_weights=training_deck_weights,
            opponent_decks=opponent_decks,
            opponent_deck_weights=opponent_deck_weights,
            strategy=strategy,
            opponent_agents=opponent_agents,
            profiles=profiles,
            parallel_workers=parallel_workers,
        )

    samples: list[dict[str, np.ndarray]] = []
    critic_samples: list[dict[str, np.ndarray]] = []
    match_stats: list[dict[str, Any]] = []
    match_traces: list[dict[str, Any]] = []
    all_sessions: list[_MatchSession] = []
    was_training = bool(getattr(model, "training", False))
    if hasattr(model, "eval"):
        model.eval()

    def trace(
        session: _MatchSession,
        action,
        player: int,
        state_before,
        turn: int | None,
    ) -> None:
        if not config.trace_matches:
            return
        rendered_before = _trace_state(state_before)
        session.trace_steps.append(
            {
                "step": session.step + 1,
                "player": player,
                "turn": turn,
                "action": _trace_action(action, state_before),
                "locations": rendered_before.get("locations", []),
                "state_before": rendered_before,
                "state_after": _trace_state(session.env.state),
            }
        )

    def finish_if_needed(session: _MatchSession) -> None:
        if not session.finished:
            return
        state = session.env.state
        if session.rewards:
            session.dones[-1] = 1.0
        key = getattr(session.opponent, "_league_key", None)
        outcome = (
            0.5
            if state is None or state.winner is None
            else 1.0
            if state.winner == 0
            else 0.0
        )
        league.record_result(key, outcome)

    if match_specs is not None:
        if len(match_specs) != config.matches_per_update:
            raise ValueError(
                "match_specs must contain exactly matches_per_update entries"
            )
        category_plan = [
            str(spec.get("opponent_class", "calibrated"))
            for spec in match_specs
        ]
    else:
        category_plan = (
            league.allocate_categories(config.matches_per_update, rng)
            if not opponent_agents
            and hasattr(league, "allocate_categories")
            else None
        )
    quota_requested = (
        dict(Counter(category_plan))
        if category_plan is not None
        else None
    )
    for chunk_start in range(
        0,
        config.matches_per_update,
        max(1, config.parallel_envs),
    ):
        sessions: list[_MatchSession] = []
        chunk_size = min(
            max(1, config.parallel_envs),
            config.matches_per_update - chunk_start,
        )
        for offset in range(chunk_size):
            match_index = chunk_start + offset
            spec = (
                match_specs[match_index]
                if match_specs is not None
                else None
            )
            if spec is not None:
                seed = int(spec["seed"])
                training_deck = list(spec["training_deck"])
                opponent_deck = list(spec["opponent_deck"])
                opponent = spec["opponent"]
                key = str(spec["opponent_key"])
                category = str(spec["opponent_class"])
                is_fallback = bool(
                    spec.get("opponent_is_fallback", False)
                )
            else:
                seed = rng.randrange(1 << 30)
            league_opponent = None
            if spec is None:
                if training_decks:
                    training_deck = list(
                        rng.choices(
                            training_decks,
                            weights=training_deck_weights,
                            k=1,
                        )[0]
                    )
                else:
                    training_deck = list(deck)
                if opponent_decks:
                    opponent_deck = list(
                        rng.choices(
                            opponent_decks,
                            weights=opponent_deck_weights,
                            k=1,
                        )[0]
                    )
                else:
                    opponent_deck = list(deck)
                if not opponent_agents:
                    if category_plan is not None:
                        league_opponent = league.sample_opponent(
                            rng,
                            category=category_plan[match_index],
                        )
                    else:
                        league_opponent = league.sample_opponent(rng)
                    league_deck = getattr(league_opponent, "deck", ())
                    if league_deck:
                        opponent_deck = list(league_deck)
            if config.alternate_decks and match_index % 2 == 1:
                training_deck, opponent_deck = (
                    opponent_deck,
                    training_deck,
                )
            env = SnapEnv(
                MatchConfig(
                    deck0=tuple(training_deck),
                    deck1=tuple(opponent_deck),
                    seed=seed,
                    registry=registry,
                    location_pool=config.training_locations,
                )
            )
            observation = env.reset()
            if spec is not None:
                setattr(opponent, "_league_key", key)
                setattr(opponent, "_league_class", category)
                setattr(
                    opponent,
                    "_league_is_fallback",
                    is_fallback,
                )
            elif opponent_agents:
                opponent = rng.choice(opponent_agents)
                key = getattr(
                    opponent,
                    "_league_key",
                    f"fixed-{id(opponent)}",
                )
                setattr(opponent, "_league_key", key)
                setattr(
                    opponent,
                    "_league_class",
                    opponent_category(key),
                )
            elif league_opponent is not None:
                opponent = getattr(league_opponent, "agent", league_opponent)
                key = getattr(
                    league_opponent,
                    "key",
                    getattr(opponent, "_league_key", None),
                )
                category = getattr(
                    league_opponent,
                    "category",
                    opponent_category(key),
                )
                try:
                    setattr(opponent, "_league_key", key)
                    setattr(opponent, "_league_class", category)
                    setattr(
                        opponent,
                        "_league_is_fallback",
                        bool(getattr(league_opponent, "is_fallback", False)),
                    )
                except (AttributeError, TypeError):
                    pass
            if hasattr(opponent, "reset"):
                opponent.reset()
            action_expert = (
                ComboAgent(
                    strategy,
                    registry=registry,
                    profiles=profiles,
                )
                if config.snap_retreat_only and strategy is not None
                else ModelContinuationAgent(
                    model,
                    registry=registry,
                    device=config.device,
                    profiles=profiles,
                )
                if config.snap_retreat_only
                else None
            )
            if action_expert is not None:
                action_expert.reset()
            env_state = getattr(env, "state", None)
            location_triplet = (
                tuple(
                    str(def_id)
                    for def_id in env_state.flags.get(
                        "initial_location_def_ids",
                        (),
                    )
                )
                if env_state is not None
                and env_state.flags.get("initial_location_def_ids")
                else tuple(
                    str(location.get("def_id", ""))
                    for location in observation.get(
                        "locations",
                        (),
                    )
                )
            )
            sessions.append(
                _MatchSession(
                    env=env,
                    observation=observation,
                    opponent=opponent,
                    action_expert=action_expert,
                    seed=seed,
                    training_deck=training_deck,
                    opponent_deck=opponent_deck,
                    location_triplet=location_triplet,
                )
            )

        while True:
            active = [
                session
                for session in sessions
                if not session.finished and session.step < 256
            ]
            if not active:
                break

            # Resolve every opponent turn that can advance without the learner.
            opponent_advanced = False
            opponent_moves: list[
                tuple[_MatchSession, list[Any], Any]
            ] = []
            policy_groups: dict[
                tuple[int, str],
                list[
                    tuple[
                        _MatchSession,
                        list[Any],
                        dict[str, np.ndarray],
                        PolicyAgent,
                    ]
                ],
            ] = {}
            for session in active:
                player = int(
                    getattr(session.env, "current_player", 0)
                )
                if player == 0:
                    continue
                legal = training_legal_actions(
                    session.env.legal_actions(),
                    turn=int(session.observation.get("turn", 0)),
                    min_retreat_turn=config.min_retreat_turn,
                    min_snap_turn=config.min_snap_turn,
                    allow_end_turn_with_play=(
                        config.allow_end_turn_with_play
                    ),
                )
                legal = config.curriculum.allowed_actions(legal)
                if not legal:
                    session.finished = True
                    continue
                if isinstance(session.opponent, PolicyAgent):
                    opponent = session.opponent
                    encoded = encode_observation(
                        session.observation,
                        vocab=opponent.vocab,
                        registry=registry,
                        profiles=opponent.profiles,
                        preview_mode=getattr(
                            opponent.model.config,
                            "preview_mode",
                            "legacy",
                        ),
                        simulation_scenarios=config.simulation_scenarios,
                        simulation_seed=config.simulation_seed,
                        feature_mode=(
                            opponent.model.config.resolved_feature_mode()
                            if hasattr(
                                opponent.model.config,
                                "resolved_feature_mode",
                            )
                            else "legacy"
                        ),
                    )
                    encoded["legal_mask"] = _encoded_legal_mask(
                        encoded,
                        session.observation,
                        legal,
                    )
                    policy_groups.setdefault(
                        (id(opponent.model), opponent.device),
                        [],
                    ).append(
                        (session, legal, encoded, opponent)
                    )
                else:
                    action = session.opponent.act(
                        session.observation,
                        legal,
                    )
                    if action not in set(legal):
                        action = legal[0]
                    opponent_moves.append((session, legal, action))

            for group in policy_groups.values():
                opponent = group[0][3]
                batch = batch_from_samples(
                    [item[2] for item in group],
                    device=opponent.device,
                )
                with torch.no_grad():
                    sampled, _log_prob, _value = opponent.model.act(
                        batch,
                        deterministic=opponent.deterministic,
                    )
                for (session, legal, _encoded, item), sampled_item in zip(
                    group,
                    sampled.tolist(),
                ):
                    action = index_to_action(
                        session.observation,
                        int(sampled_item),
                    )
                    if action is None or action not in set(legal):
                        action = legal[0]
                    if item.strategy is not None:
                        adjusted = item.strategy.adjust(
                            session.observation,
                            legal,
                            action,
                            registry=registry,
                        )
                        if adjusted in set(legal):
                            action = adjusted
                    opponent_moves.append((session, legal, action))

            for session, legal, action in opponent_moves:
                player = int(
                    getattr(session.env, "current_player", 0)
                )
                state_before = session.env.state
                turn_before = session.observation.get("turn")
                result = session.env.step(action, known_legal=legal)
                session.observation = result.observation
                session.step += 1
                session.finished = result.done
                trace(
                    session,
                    action,
                    player,
                    state_before,
                    turn_before,
                )
                if result.done and session.rewards:
                    apply_terminal_reward(
                        session,
                        cube_weight=config.curriculum.cube_weight,
                    )
                finish_if_needed(session)
                opponent_advanced = True

            pending = [
                session
                for session in sessions
                if not session.finished and session.step < 256
            ]
            decisions: list[
                tuple[_MatchSession, list[dict[str, np.ndarray]]]
            ] = []
            for session in pending:
                legal = training_legal_actions(
                    session.env.legal_actions(),
                    turn=int(session.observation.get("turn", 0)),
                    min_retreat_turn=config.min_retreat_turn,
                    min_snap_turn=config.min_snap_turn,
                    allow_end_turn_with_play=(
                        config.allow_end_turn_with_play
                    ),
                    block_snap=config.block_snap,
                    strategy=strategy,
                    observation=session.observation,
                    registry=registry,
                )
                if not legal:
                    session.finished = True
                    continue
                legal = config.curriculum.allowed_actions(legal)
                if not legal:
                    session.finished = True
                    continue
                if int(
                    getattr(session.env, "current_player", 0)
                ) != 0:
                    continue
                if session.action_expert is not None:
                    continue_action = session.action_expert.act(
                        session.observation,
                        legal,
                    )
                    legal = snap_retreat_candidates(
                        legal,
                        continue_action,
                    )
                encoded = encode_observation(
                    session.observation,
                    vocab=vocab,
                    registry=registry,
                    profiles=profiles,
                    preview_mode=getattr(
                        model.config,
                        "preview_mode",
                        "legacy",
                    ),
                    feature_mode=(
                        model.config.resolved_feature_mode()
                        if hasattr(model.config, "resolved_feature_mode")
                        else "legacy"
                    ),
                    simulation_scenarios=config.simulation_scenarios,
                    simulation_seed=config.simulation_seed,
                )
                encoded["legal_mask"] = _encoded_legal_mask(
                    encoded,
                    session.observation,
                    legal,
                )
                decisions.append((session, [encoded, legal]))

            if not decisions:
                if opponent_advanced:
                    continue
                break

            encoded_batch = [item[1][0] for item in decisions]
            batch = batch_from_samples(encoded_batch, device=config.device)
            with torch.no_grad():
                sampled, sampled_log_prob, sampled_value = model.act(
                    batch,
                    deterministic=False,
                    temperature=config.learner_temperature,
                    mix=config.learner_mix,
                )
            final_indices: list[int] = []
            final_actions = []
            final_log_probs = sampled_log_prob.float().cpu().tolist()
            final_values = sampled_value.float().cpu().tolist()
            reevaluate: list[int] = []
            for offset, ((session, (encoded, legal)), sampled_item) in enumerate(
                zip(decisions, sampled.tolist())
            ):
                forced = rng.random() < config.exploration
                if forced:
                    action = _random_training_action(rng, legal)
                else:
                    action = index_to_action(session.observation, int(sampled_item))
                if action is None or action not in set(legal):
                    action = legal[0]
                if strategy is not None:
                    adjusted = strategy.adjust(
                        session.observation,
                        legal,
                        action,
                        registry=registry,
                    )
                    if adjusted in set(legal):
                        action = adjusted
                index = _canonical_index(action, session.observation)
                if index is None:
                    raise ValueError(
                        "legal training action has no canonical index"
                    )
                if forced or index != int(sampled_item):
                    reevaluate.append(offset)
                final_indices.append(index)
                final_actions.append(action)

            if reevaluate:
                reevaluate_batch = batch_from_samples(
                    [encoded_batch[index] for index in reevaluate],
                    device=config.device,
                )
                action_tensor = torch.as_tensor(
                    [final_indices[index] for index in reevaluate],
                    dtype=torch.long,
                    device=config.device,
                )
                with torch.no_grad():
                    adjusted_log_probs, _entropy, adjusted_values = (
                        model.evaluate_actions(
                            reevaluate_batch,
                            action_tensor,
                            temperature=config.learner_temperature,
                            mix=config.learner_mix,
                        )
                    )
                for row, position in enumerate(reevaluate):
                    final_log_probs[position] = float(
                        adjusted_log_probs[row].item()
                    )
                    final_values[position] = float(
                        adjusted_values[row].item()
                    )

            for item_index, (session, (encoded, legal)) in enumerate(decisions):
                action = final_actions[item_index]
                raw_state_before = session.env.state
                turn_before = session.observation.get("turn")
                session.trajectory.append(_compact_observation(encoded))
                session.actions.append(final_indices[item_index])
                session.log_probs.append(final_log_probs[item_index])
                legal_mask = np.asarray(encoded["legal_mask"], dtype=np.bool_)
                selected_index = final_indices[item_index]
                session.decision_debug.append(
                    {
                        "turn": turn_before,
                        "action": action.to_json(),
                        "index": selected_index,
                        "legal_count": int(legal_mask.sum()),
                        "candidate_count": int(len(legal_mask)),
                        "selected_legal": bool(
                            0 <= selected_index < len(legal_mask)
                            and legal_mask[selected_index]
                        ),
                        "log_prob": final_log_probs[item_index],
                        "available_moves": len(
                            encoded.get("available_moves", ())
                        ),
                        "available_activates": len(
                            encoded.get("available_activates", ())
                        ),
                    }
                )
                session.values.append(final_values[item_index])
                session.rewards.append(0.0)
                session.reward_breakdowns.append(
                    {"power": 0.0, "allocation": 0.0, "cube": 0.0}
                )
                session.post_play_power_targets.append(0.0)
                session.post_play_power_masks.append(0.0)
                session.post_play_allocation_targets.append(0.0)
                session.post_play_allocation_masks.append(0.0)
                session.dones.append(0.0)
                session.critic_samples.append(
                    _compact_critic_sample(
                        encode_private_state(
                            raw_state_before,
                            player=0,
                            vocab=vocab,
                        )
                    )
                )
                has_play = any(
                    candidate.type is ActionType.PLAY
                    for candidate in legal
                )
                if action.type is ActionType.END_TURN and has_play:
                    session.end_turn_with_play += 1
                    if int(session.observation.get("energy", 0)) > 0:
                        session.unspent_energy_with_play += 1
                result = session.env.step(action, known_legal=legal)
                if (
                    result.done
                    and session.env.state is not None
                    and session.env.state.winner is not None
                ):
                    terminal = terminal_cube_target(session.env.state)
                else:
                    terminal = 0.0
                reward, breakdown = config.curriculum.match_reward(
                    state_before=raw_state_before,
                    state_after=session.env.state,
                    terminal=terminal,
                    player=0,
                    done=result.done,
                )
                session.rewards[-1] = reward
                session.reward_breakdowns[-1] = breakdown
                if (
                    action.type is ActionType.PLAY
                    and session.env.state is not None
                ):
                    session.post_play_power_targets[-1] = float(
                        session.env.state.total_power(0)
                    )
                    session.post_play_power_masks[-1] = 1.0
                    session.post_play_allocation_targets[-1] = float(
                        allocation_potential(session.env.state, 0)
                    )
                    session.post_play_allocation_masks[-1] = 1.0
                if action.type is ActionType.PLAY:
                    for card in session.observation.get("hand", ()):
                        if card.get("eid") == action.card_eid:
                            session.energy_spent += int(
                                card.get("cost", 0) or 0
                            )
                            break
                session.observation = result.observation
                session.step += 1
                session.finished = result.done
                trace(
                    session,
                    action,
                    0,
                    raw_state_before,
                    turn_before,
                )
                finish_if_needed(session)

        for session in sessions:
            finalized = _finalize_match_session(session)
            session.finalized = finalized
            all_sessions.append(session)
            samples.extend(session.trajectory)
            critic_samples.extend(session.critic_samples)
            match = finalized["match"]
            match_stats.append(match)
            if config.trace_matches:
                match_traces.append(
                    {
                        "seed": session.seed,
                        "deck0": list(session.training_deck),
                        "deck1": list(session.opponent_deck),
                        "steps": session.trace_steps,
                        "result": match,
                    }
                )

    if not samples:
        if was_training and hasattr(model, "train"):
            model.train()
        return {
            "samples": 0,
            "matches": match_stats,
            "traces": match_traces,
            "opponent_quota_requested": quota_requested,
        }

    returns: list[float] = []
    advantages: list[float] = []
    for session in all_sessions:
        session_returns = [0.0] * len(session.rewards)
        session_advantages = [0.0] * len(session.rewards)
        last_gae = 0.0
        next_value = 0.0
        for index in range(len(session.rewards) - 1, -1, -1):
            non_terminal = 1.0 - session.dones[index]
            delta = (
                session.rewards[index]
                + config.gamma * next_value * non_terminal
                - session.values[index]
            )
            last_gae = (
                delta
                + config.gamma * config.lam * non_terminal * last_gae
            )
            session_advantages[index] = last_gae
            session_returns[index] = last_gae + session.values[index]
            next_value = session.values[index]
        returns.extend(session_returns)
        advantages.extend(session_advantages)

    arrays = stack_sample_arrays(samples)
    arrays.update(stack_critic_samples(critic_samples))
    arrays["actions"] = np.asarray(
        [
            action
            for session in all_sessions
            for action in session.actions
        ],
        dtype=np.int64,
    )
    arrays["log_probs"] = np.asarray(
        [
            value
            for session in all_sessions
            for value in session.log_probs
        ],
        dtype=np.float32,
    )
    bad_log_probs = np.flatnonzero(
        ~np.isfinite(arrays["log_probs"])
    )
    if len(bad_log_probs):
        flat_debug = [
            item
            for session in all_sessions
            for item in session.decision_debug
        ]
        details = [
            flat_debug[int(index)]
            for index in bad_log_probs[:20]
        ]
        raise RuntimeError(
            f"non-finite collected log probabilities: {details}"
        )
    arrays["values"] = np.asarray(
        [
            value
            for session in all_sessions
            for value in session.values
        ],
        dtype=np.float32,
    )
    arrays["rewards"] = np.asarray(
        [
            reward
            for session in all_sessions
            for reward in session.rewards
        ],
        dtype=np.float32,
    )
    arrays["dones"] = np.asarray(
        [
            done
            for session in all_sessions
            for done in session.dones
        ],
        dtype=np.float32,
    )
    arrays["post_play_power_targets"] = np.asarray(
        [
            target
            for session in all_sessions
            for target in session.post_play_power_targets
        ],
        dtype=np.float32,
    )
    arrays["post_play_power_masks"] = np.asarray(
        [
            mask
            for session in all_sessions
            for mask in session.post_play_power_masks
        ],
        dtype=np.float32,
    )
    arrays["post_play_allocation_targets"] = np.asarray(
        [
            target
            for session in all_sessions
            for target in session.post_play_allocation_targets
        ],
        dtype=np.float32,
    )
    arrays["post_play_allocation_masks"] = np.asarray(
        [
            mask
            for session in all_sessions
            for mask in session.post_play_allocation_masks
        ],
        dtype=np.float32,
    )
    arrays["reward_stage"] = np.asarray(
        [config.curriculum.stage.value] * len(samples),
        dtype=str,
    )
    arrays["stage"] = arrays["reward_stage"]
    arrays["location_triplet"] = np.asarray(
        [
            session.location_triplet
            for session in all_sessions
            for _ in session.rewards
        ],
        dtype=str,
    )
    for component in ("power", "allocation", "cube"):
        arrays[f"reward_{component}"] = np.asarray(
            [
                breakdown.get(component, 0.0)
                for session in all_sessions
                for breakdown in session.reward_breakdowns
            ],
            dtype=np.float32,
        )
    arrays["reward_breakdown"] = np.stack(
        [
            arrays["reward_power"],
            arrays["reward_allocation"],
            arrays["reward_cube"],
        ],
        axis=-1,
    )
    arrays["episode_lengths"] = np.asarray(
        [
            len(session.rewards)
            for session in all_sessions
            if session.rewards
        ],
        dtype=np.int64,
    )
    terminal_targets: list[float] = []
    win_targets: list[float] = []
    power_targets: list[float] = []
    allocation_targets: list[float] = []
    candidate_final_power_targets: list[float] = []
    candidate_final_allocation_targets: list[float] = []
    candidate_terminal_cube_targets: list[float] = []
    for session in all_sessions:
        if not session.rewards:
            continue
        if session.finalized is None:  # pragma: no cover - internal invariant
            raise RuntimeError("match session was not finalized")
        finalized = session.finalized
        terminal = float(finalized["terminal"])
        win = float(finalized["win"])
        terminal_targets.extend([terminal] * len(session.rewards))
        win_targets.extend([win] * len(session.rewards))
        power_targets.extend(
            [float(finalized["power"])] * len(session.rewards)
        )
        allocation_targets.extend(
            [float(finalized["allocation"])] * len(session.rewards)
        )
        candidate_final_power_targets.extend(
            [float(finalized["final_power"])] * len(session.rewards)
        )
        candidate_final_allocation_targets.extend(
            [float(finalized["final_allocation"])]
            * len(session.rewards)
        )
        candidate_terminal_cube_targets.extend(
            [terminal] * len(session.rewards)
        )
    arrays["terminal_targets"] = np.asarray(
        terminal_targets,
        dtype=np.float32,
    )
    arrays["win_targets"] = np.asarray(win_targets, dtype=np.float32)
    arrays["power_targets"] = np.asarray(
        power_targets,
        dtype=np.float32,
    )
    arrays["power_target"] = arrays["power_targets"]
    arrays["allocation_targets"] = np.asarray(
        allocation_targets,
        dtype=np.float32,
    )
    arrays["allocation_target"] = arrays["allocation_targets"]
    arrays["candidate_final_power_targets"] = np.asarray(
        candidate_final_power_targets,
        dtype=np.float32,
    )
    arrays["candidate_final_power_masks"] = np.ones(
        len(candidate_final_power_targets),
        dtype=np.float32,
    )
    arrays["candidate_final_allocation_targets"] = np.asarray(
        candidate_final_allocation_targets,
        dtype=np.float32,
    )
    arrays["candidate_final_allocation_masks"] = np.ones(
        len(candidate_final_allocation_targets),
        dtype=np.float32,
    )
    arrays["candidate_terminal_cube_targets"] = np.asarray(
        candidate_terminal_cube_targets,
        dtype=np.float32,
    )
    arrays["candidate_terminal_cube_masks"] = np.ones(
        len(candidate_terminal_cube_targets),
        dtype=np.float32,
    )
    arrays["returns"] = np.asarray(returns, dtype=np.float32)
    arrays["advantages"] = np.asarray(advantages, dtype=np.float32)
    if was_training and hasattr(model, "train"):
        model.train()
    return {
        "samples": len(samples),
        "arrays": arrays,
        "matches": match_stats,
        "traces": match_traces,
        "opponent_quota_requested": quota_requested,
        "strategy_metrics": aggregate_strategy_metrics(
            [match["strategy"] for match in match_stats]
        ),
    }


def _canonical_index(action, observation) -> int | None:
    from snapbot.ml.actions import action_index

    return action_index(observation, action)


def _encoded_legal_mask(
    encoded: dict[str, np.ndarray],
    observation: dict[str, Any],
    legal_actions,
) -> np.ndarray:
    mask = np.zeros(len(encoded["candidate_ids"]), dtype=np.bool_)
    for action in legal_actions:
        index = _canonical_index(action, observation)
        if index is not None and 0 <= index < len(mask):
            mask[index] = True
    if not mask.any():
        raise RuntimeError(
            "legal actions produced an empty encoded mask: "
            f"legal={[action.to_json() for action in legal_actions]} "
            f"candidate_count={len(mask)} "
            f"hand={observation.get('hand', ())} "
            f"pending={observation.get('pending_choice')} "
            f"moves={observation.get('available_moves')} "
            f"activates={observation.get('available_activates')}"
        )
    return mask


def _trace_state(state) -> dict[str, Any]:
    if state is None:
        return {}
    return {
        "turn": state.turn,
        "energy": [player.energy for player in state.players],
        "max_energy": [player.max_energy for player in state.players],
        "snaps": [player.snaps for player in state.players],
        "stake": state.current_stake(),
        "locations": [
            {
                "def_id": location.def_id,
                "revealed": location.revealed,
            }
            for location in state.locations
        ],
        "lanes": [
            [
                [
                    {
                        "eid": eid,
                        "def_id": state.cards[eid].def_id,
                        "power": state.card_power(eid),
                        "revealed": state.cards[eid].revealed,
                    }
                    for eid in lane
                ]
                for lane in player.lanes
            ]
            for player in state.players
        ],
    }


def ppo_update(
    model,
    arrays: dict[str, np.ndarray],
    optimiser,
    config: PPOConfig,
    *,
    train_value: bool = True,
) -> dict[str, float]:
    model.train()
    for key in ("advantages", "returns", "values", "log_probs"):
        if not np.isfinite(arrays[key]).all():
            bad = np.flatnonzero(~np.isfinite(arrays[key]))[:20].tolist()
            raise ValueError(
                f"non-finite PPO target: {key}; indices={bad}"
            )
    total = arrays["actions"].shape[0]
    indices = np.arange(total)
    np.random.shuffle(indices)
    policy_losses, value_losses, entropies = [], [], []
    objective_losses: list[float] = []
    long_horizon_losses: list[float] = []
    gradients, approximate_kl, clip_fractions = [], [], []
    early_stop = False
    advantages = arrays["advantages"]
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    for start in range(0, total, config.minibatch):
        batch_idx = indices[start : start + config.minibatch]
        batch_samples = [
            {key: arrays[key][index] for key in KEYS}
            for index in batch_idx
        ]
        batch = batch_from_samples(batch_samples, device=config.device)
        actions = torch.as_tensor(arrays["actions"][batch_idx], device=config.device)
        old_log_probs = torch.as_tensor(arrays["log_probs"][batch_idx], device=config.device)
        returns = torch.as_tensor(arrays["returns"][batch_idx], device=config.device)
        adv = torch.as_tensor(advantages[batch_idx], device=config.device)
        for _ in range(config.epochs):
            log_probs, entropy, values = model.evaluate_actions(
                batch,
                actions,
                temperature=config.learner_temperature,
                mix=config.learner_mix,
            )
            log_ratio = (log_probs - old_log_probs).clamp(-20.0, 20.0)
            raw_ratio = log_ratio.exp()
            ratio = raw_ratio.clamp(max=20.0)
            batch_kl = float(
                ((raw_ratio - 1.0) - log_ratio).mean().item()
            )
            batch_clip_fraction = float(
                ((ratio - 1.0).abs() > config.clip).float().mean().item()
            )
            if (
                not math.isfinite(batch_kl)
                or batch_kl > config.target_kl
            ):
                approximate_kl.append(batch_kl)
                clip_fractions.append(batch_clip_fraction)
                early_stop = True
                break
            unclipped = ratio * adv
            clipped_objective = (
                torch.clamp(
                    ratio,
                    1.0 - config.clip,
                    1.0 + config.clip,
                )
                * adv
            )
            policy_loss = -torch.min(
                unclipped,
                clipped_objective,
            ).mean()
            value_loss = (
                torch.nn.functional.mse_loss(values, returns)
                if train_value
                else values.new_zeros(())
            )
            entropy_bonus = entropy.mean()
            predicted_power, predicted_allocation = (
                model.predict_objectives(batch)
            )
            power_targets = arrays.get("power_targets")
            allocation_targets = arrays.get("allocation_targets")
            if power_targets is not None:
                power_loss = torch.nn.functional.mse_loss(
                    predicted_power,
                    torch.as_tensor(
                        power_targets[batch_idx],
                        dtype=torch.float32,
                        device=config.device,
                    ),
                )
            else:
                power_loss = predicted_power.new_zeros(())
            if allocation_targets is not None:
                allocation_loss = torch.nn.functional.mse_loss(
                    predicted_allocation,
                    torch.as_tensor(
                        allocation_targets[batch_idx],
                        dtype=torch.float32,
                        device=config.device,
                    ),
                )
            else:
                allocation_loss = predicted_allocation.new_zeros(())
            post_play_targets = arrays.get("post_play_power_targets")
            post_play_masks = arrays.get("post_play_power_masks")
            if (
                post_play_targets is not None
                and post_play_masks is not None
            ):
                post_play_mask = torch.as_tensor(
                    post_play_masks[batch_idx],
                    dtype=torch.float32,
                    device=config.device,
                )
                if bool((post_play_mask > 0).any()):
                    selected_log_power = (
                        model.predict_candidate_log_power(batch)
                        .gather(
                            -1,
                            actions.unsqueeze(-1),
                        )
                        .squeeze(-1)
                    )
                    post_play_target_log = torch.log1p(
                        torch.as_tensor(
                            post_play_targets[batch_idx],
                            dtype=torch.float32,
                            device=config.device,
                        ).clamp_min(0.0)
                    )
                    squared = (
                        selected_log_power - post_play_target_log
                    ).pow(2)
                    post_play_power_loss = (
                        squared * post_play_mask
                    ).sum() / post_play_mask.sum().clamp_min(1.0)
                else:
                    post_play_power_loss = values.new_zeros(())
            else:
                post_play_power_loss = values.new_zeros(())
            post_play_allocation_targets = arrays.get(
                "post_play_allocation_targets"
            )
            post_play_allocation_masks = arrays.get(
                "post_play_allocation_masks"
            )
            if (
                post_play_allocation_targets is not None
                and post_play_allocation_masks is not None
            ):
                allocation_mask = torch.as_tensor(
                    post_play_allocation_masks[batch_idx],
                    dtype=torch.float32,
                    device=config.device,
                )
                if bool((allocation_mask > 0).any()):
                    selected_allocation = (
                        model.predict_candidate_allocation(batch)
                        .gather(-1, actions.unsqueeze(-1))
                        .squeeze(-1)
                    )
                    allocation_target = torch.as_tensor(
                        post_play_allocation_targets[batch_idx],
                        dtype=torch.float32,
                        device=config.device,
                    )
                    allocation_loss_candidate = (
                        selected_allocation - allocation_target
                    ).pow(2)
                    post_play_allocation_loss = (
                        allocation_loss_candidate * allocation_mask
                    ).sum() / allocation_mask.sum().clamp_min(1.0)
                else:
                    post_play_allocation_loss = values.new_zeros(())
            else:
                post_play_allocation_loss = values.new_zeros(())
            final_log_power, final_allocation, final_cube = (
                model.predict_candidate_long_horizon(batch)
            )

            def masked_long_horizon_loss(
                prediction,
                target_key: str,
                mask_key: str,
                *,
                log_target: bool = False,
            ):
                targets = arrays.get(target_key)
                masks = arrays.get(mask_key)
                if targets is None or masks is None:
                    return prediction.new_zeros(())
                mask = torch.as_tensor(
                    masks[batch_idx],
                    dtype=torch.float32,
                    device=config.device,
                )
                if not bool((mask > 0).any()):
                    return prediction.new_zeros(())
                target = torch.as_tensor(
                    targets[batch_idx],
                    dtype=torch.float32,
                    device=config.device,
                )
                if log_target:
                    target = torch.log1p(target.clamp_min(0.0))
                squared = (prediction - target).pow(2)
                return (squared * mask).sum() / mask.sum().clamp_min(1.0)

            selected_final_log_power = final_log_power.gather(
                -1,
                actions.unsqueeze(-1),
            ).squeeze(-1)
            selected_final_allocation = final_allocation.gather(
                -1,
                actions.unsqueeze(-1),
            ).squeeze(-1)
            selected_final_cube = final_cube.gather(
                -1,
                actions.unsqueeze(-1),
            ).squeeze(-1)
            long_horizon_loss = (
                masked_long_horizon_loss(
                    selected_final_log_power,
                    "candidate_final_power_targets",
                    "candidate_final_power_masks",
                    log_target=True,
                )
                + masked_long_horizon_loss(
                    selected_final_allocation,
                    "candidate_final_allocation_targets",
                    "candidate_final_allocation_masks",
                )
                + masked_long_horizon_loss(
                    selected_final_cube,
                    "candidate_terminal_cube_targets",
                    "candidate_terminal_cube_masks",
                )
            )
            objective_loss = (
                power_loss
                + allocation_loss
                + post_play_power_loss
                + post_play_allocation_loss
            )
            loss = (
                policy_loss
                - config.entropy_coef * entropy_bonus
                + (
                    config.value_coef * value_loss
                    if train_value
                    else values.new_zeros(())
                )
                + config.curriculum.auxiliary_coef * objective_loss
                + config.long_horizon_coef * long_horizon_loss
            )
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                config.max_grad_norm,
            )
            finite = bool(
                torch.isfinite(loss)
                and torch.isfinite(gradient)
            )
            if finite:
                optimiser.step()
            policy_losses.append(float(policy_loss.item()))
            value_losses.append(float(value_loss.item()))
            entropies.append(float(entropy_bonus.item()))
            objective_losses.append(float(objective_loss.item()))
            long_horizon_losses.append(float(long_horizon_loss.item()))
            gradients.append(float(gradient.item()))
            approximate_kl.append(batch_kl)
            clip_fractions.append(batch_clip_fraction)
            if approximate_kl[-1] > config.target_kl:
                early_stop = True
                break
        if early_stop:
            break
    post_play_power_samples = 0
    post_play_power_mae = 0.0
    post_play_power_ev = 0.0
    if (
        arrays.get("post_play_power_targets") is not None
        and arrays.get("post_play_power_masks") is not None
    ):
        valid = arrays["post_play_power_masks"] > 0
        post_play_power_samples = int(valid.sum())
        if post_play_power_samples:
            predictions: list[np.ndarray] = []
            positions = np.flatnonzero(valid)
            with torch.no_grad():
                for start in range(0, len(positions), config.minibatch):
                    batch_idx = positions[
                        start : start + config.minibatch
                    ]
                    batch_samples = [
                        {key: arrays[key][index] for key in KEYS}
                        for index in batch_idx
                    ]
                    batch = batch_from_samples(
                        batch_samples,
                        device=config.device,
                    )
                    action_tensor = torch.as_tensor(
                        arrays["actions"][batch_idx],
                        dtype=torch.long,
                        device=config.device,
                    )
                    predicted = (
                        model.predict_candidate_power(batch)
                        .gather(-1, action_tensor.unsqueeze(-1))
                        .squeeze(-1)
                    )
                    predictions.append(
                        predicted.float().cpu().numpy()
                    )
            predicted_power = np.concatenate(predictions)
            target_power = arrays["post_play_power_targets"][valid]
            post_play_power_mae = float(
                np.mean(np.abs(predicted_power - target_power))
            )
            post_play_power_ev = explained_variance(
                target_power,
                predicted_power,
            )
    post_play_allocation_samples = 0
    post_play_allocation_mae = 0.0
    post_play_allocation_ev = 0.0
    if (
        arrays.get("post_play_allocation_targets") is not None
        and arrays.get("post_play_allocation_masks") is not None
    ):
        valid_allocation = arrays["post_play_allocation_masks"] > 0
        post_play_allocation_samples = int(valid_allocation.sum())
        if post_play_allocation_samples:
            predictions = []
            positions = np.flatnonzero(valid_allocation)
            with torch.no_grad():
                for start in range(0, len(positions), config.minibatch):
                    batch_idx = positions[
                        start : start + config.minibatch
                    ]
                    batch = batch_from_samples(
                        [
                            {key: arrays[key][index] for key in KEYS}
                            for index in batch_idx
                        ],
                        device=config.device,
                    )
                    action_tensor = torch.as_tensor(
                        arrays["actions"][batch_idx],
                        dtype=torch.long,
                        device=config.device,
                    )
                    predicted = (
                        model.predict_candidate_allocation(batch)
                        .gather(-1, action_tensor.unsqueeze(-1))
                        .squeeze(-1)
                    )
                    predictions.append(
                        predicted.float().cpu().numpy()
                    )
            predicted_allocation = np.concatenate(predictions)
            target_allocation = arrays[
                "post_play_allocation_targets"
            ][valid_allocation]
            post_play_allocation_mae = float(
                np.mean(
                    np.abs(predicted_allocation - target_allocation)
                )
            )
            post_play_allocation_ev = explained_variance(
                target_allocation,
                predicted_allocation,
            )

    def long_horizon_metrics(
        *,
        target_key: str,
        mask_key: str,
        head_index: int,
        powered: bool = False,
    ) -> tuple[int, float, float]:
        targets = arrays.get(target_key)
        masks = arrays.get(mask_key)
        if targets is None or masks is None:
            return 0, 0.0, 0.0
        valid = masks > 0
        samples = int(valid.sum())
        if not samples:
            return 0, 0.0, 0.0
        predictions = []
        positions = np.flatnonzero(valid)
        with torch.no_grad():
            for start in range(0, len(positions), config.minibatch):
                batch_idx = positions[start : start + config.minibatch]
                batch = batch_from_samples(
                    [
                        {key: arrays[key][index] for key in KEYS}
                        for index in batch_idx
                    ],
                    device=config.device,
                )
                action_tensor = torch.as_tensor(
                    arrays["actions"][batch_idx],
                    dtype=torch.long,
                    device=config.device,
                )
                heads = model.predict_candidate_long_horizon(batch)
                head = heads[head_index]
                if powered:
                    head = torch.expm1(torch.nn.functional.softplus(head))
                predicted = head.gather(
                    -1,
                    action_tensor.unsqueeze(-1),
                ).squeeze(-1)
                predictions.append(predicted.float().cpu().numpy())
        predicted_values = np.concatenate(predictions)
        target_values = targets[valid]
        return (
            samples,
            float(np.mean(np.abs(predicted_values - target_values))),
            explained_variance(target_values, predicted_values),
        )

    (
        candidate_final_power_samples,
        candidate_final_power_mae,
        candidate_final_power_ev,
    ) = long_horizon_metrics(
        target_key="candidate_final_power_targets",
        mask_key="candidate_final_power_masks",
        head_index=0,
        powered=True,
    )
    (
        candidate_final_allocation_samples,
        candidate_final_allocation_mae,
        candidate_final_allocation_ev,
    ) = long_horizon_metrics(
        target_key="candidate_final_allocation_targets",
        mask_key="candidate_final_allocation_masks",
        head_index=1,
    )
    (
        candidate_terminal_cube_samples,
        candidate_terminal_cube_mae,
        candidate_terminal_cube_ev,
    ) = long_horizon_metrics(
        target_key="candidate_terminal_cube_targets",
        mask_key="candidate_terminal_cube_masks",
        head_index=2,
    )
    return {
        "policy_loss": float(np.mean(policy_losses)) if policy_losses else 0.0,
        "value_loss": float(np.mean(value_losses)) if value_losses else 0.0,
        "entropy": float(np.mean(entropies)) if entropies else 0.0,
        "objective_loss": (
            float(np.mean(objective_losses))
            if objective_losses
            else 0.0
        ),
        "gradient_norm": float(np.mean(gradients)) if gradients else 0.0,
        "approx_kl": float(np.mean(approximate_kl)) if approximate_kl else 0.0,
        "max_approx_kl": (
            float(np.max(approximate_kl)) if approximate_kl else 0.0
        ),
        "clip_frac": (
            float(np.mean(clip_fractions))
            if clip_fractions
            else 0.0
        ),
        "early_stop": early_stop,
        "post_play_power_samples": post_play_power_samples,
        "post_play_power_mae": post_play_power_mae,
        "post_play_power_ev": post_play_power_ev,
        "post_play_allocation_samples": post_play_allocation_samples,
        "post_play_allocation_mae": post_play_allocation_mae,
        "post_play_allocation_ev": post_play_allocation_ev,
        "long_horizon_loss": (
            float(np.mean(long_horizon_losses))
            if long_horizon_losses
            else 0.0
        ),
        "candidate_final_power_samples": candidate_final_power_samples,
        "candidate_final_power_mae": candidate_final_power_mae,
        "candidate_final_power_ev": candidate_final_power_ev,
        "candidate_final_allocation_samples": (
            candidate_final_allocation_samples
        ),
        "candidate_final_allocation_mae": candidate_final_allocation_mae,
        "candidate_final_allocation_ev": candidate_final_allocation_ev,
        "candidate_terminal_cube_samples": candidate_terminal_cube_samples,
        "candidate_terminal_cube_mae": candidate_terminal_cube_mae,
        "candidate_terminal_cube_ev": candidate_terminal_cube_ev,
    }


def actor_batch(
    arrays: dict[str, np.ndarray],
    indices: np.ndarray,
    *,
    device: str,
) -> dict[str, Any]:
    return batch_from_samples(
        [
            {key: arrays[key][index] for key in KEYS}
            for index in indices
        ],
        device=device,
    )


def predict_critic(
    critic,
    arrays: dict[str, np.ndarray],
    *,
    config: PPOConfig,
) -> tuple[np.ndarray, np.ndarray]:
    critic.eval()
    cube_values: list[np.ndarray] = []
    win_probs: list[np.ndarray] = []
    total = arrays["actions"].shape[0]
    with torch.no_grad():
        for start in range(0, total, max(1, config.minibatch)):
            indices = np.arange(
                start,
                min(total, start + max(1, config.minibatch)),
            )
            batch = actor_batch(
                arrays,
                indices,
                device=config.critic_device,
            )
            private = critic_batch_from_arrays(
                arrays,
                indices,
                device=config.critic_device,
            )
            win_logits, cube_values_tensor = critic(batch, private)
            cube_values.append(cube_values_tensor.float().cpu().numpy())
            win_probs.append(
                torch.sigmoid(win_logits).float().cpu().numpy()
            )
    return np.concatenate(cube_values), np.concatenate(win_probs)


def adapt_learning_rate(
    optimiser,
    config: PPOConfig,
    metrics: Mapping[str, Any],
) -> dict[str, float | str | bool]:
    """Decay actor LR automatically when an update shows KL/clip stress."""

    before = float(optimiser.param_groups[0]["lr"])
    after = before
    reason = "hold"
    approx_kl = float(metrics.get("approx_kl", 0.0) or 0.0)
    max_approx_kl = float(
        metrics.get("max_approx_kl", approx_kl) or approx_kl
    )
    clip_fraction = float(metrics.get("clip_frac", 0.0) or 0.0)
    finite = all(
        math.isfinite(value)
        for value in (approx_kl, max_approx_kl, clip_fraction)
    )
    hard_stress = (
        not finite
        or bool(metrics.get("early_stop", False))
        or max_approx_kl >= config.target_kl
        or approx_kl >= config.target_kl * 0.67
    )
    soft_stress = (
        approx_kl >= config.target_kl * 0.45
        or clip_fraction >= 0.08
    )
    if hard_stress:
        after = max(config.min_lr, before * config.lr_decay)
        reason = "kl_or_nonfinite"
    elif soft_stress:
        after = max(config.min_lr, before * math.sqrt(config.lr_decay))
        reason = "kl_or_clip_elevated"
    if after != before:
        for group in optimiser.param_groups:
            group["lr"] = after
        config.lr = after
    return {
        "learning_rate": after,
        "learning_rate_before": before,
        "learning_rate_changed": after != before,
        "learning_rate_reason": reason,
    }


class _SplitActorOptimizer:
    """Step the existing actor optimizer and the isolated preview optimizer."""

    def __init__(self, main, preview):
        self.main = main
        self.preview = preview

    @property
    def param_groups(self):
        return [*self.main.param_groups, *self.preview.param_groups]

    def zero_grad(self, *args, **kwargs):
        self.main.zero_grad(*args, **kwargs)
        self.preview.zero_grad(*args, **kwargs)

    def step(self, *args, **kwargs):
        self.main.step(*args, **kwargs)
        self.preview.step(*args, **kwargs)


def _optimizer_state_compatible(optimizer, payload: Mapping[str, Any]) -> bool:
    """Check tensor moments against current parameter shapes before loading."""

    if not isinstance(payload, Mapping):
        return False
    saved_groups = payload.get("param_groups") or ()
    current_groups = optimizer.param_groups
    if len(saved_groups) != len(current_groups):
        return False
    state = payload.get("state") or {}
    for current, saved_group in zip(current_groups, saved_groups):
        current_ids = list(current.get("params", ()))
        saved_ids = list(saved_group.get("params", ()))
        if len(current_ids) != len(saved_ids):
            return False
        for current_id, saved_id in zip(current_ids, saved_ids):
            saved = state.get(saved_id) or state.get(str(saved_id)) or {}
            parameter = current_id
            for value in saved.values():
                if (
                    hasattr(value, "shape")
                    and len(value.shape) > 0
                    and tuple(value.shape) != tuple(parameter.shape)
                ):
                    return False
    return True


def train_critic(
    critic,
    optimizer,
    arrays: dict[str, np.ndarray],
    *,
    config: PPOConfig,
) -> dict[str, float]:
    critic.train()
    total = arrays["actions"].shape[0]
    indices = np.arange(total)
    loss_rows: list[float] = []
    for _ in range(max(1, config.critic_epochs)):
        np.random.shuffle(indices)
        for start in range(0, total, max(1, config.minibatch)):
            batch_idx = indices[start : start + max(1, config.minibatch)]
            batch = actor_batch(
                arrays,
                batch_idx,
                device=config.critic_device,
            )
            private = critic_batch_from_arrays(
                arrays,
                batch_idx,
                device=config.critic_device,
            )
            win_logits, cube_values = critic(batch, private)
            win_targets = torch.as_tensor(
                arrays["win_targets"][batch_idx],
                dtype=torch.float32,
                device=config.critic_device,
            )
            cube_targets = torch.as_tensor(
                arrays["terminal_targets"][batch_idx],
                dtype=torch.float32,
                device=config.critic_device,
            )
            win_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                win_logits,
                win_targets,
            )
            cube_loss = torch.nn.functional.mse_loss(
                cube_values,
                cube_targets,
            )
            loss = win_loss + cube_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                critic.parameters(),
                config.max_grad_norm,
            )
            optimizer.step()
            loss_rows.append(float(loss.item()))
    cube_values, win_probs = predict_critic(
        critic,
        arrays,
        config=config,
    )
    win_targets = arrays["win_targets"]
    brier = float(np.mean((win_probs - win_targets) ** 2))
    return {
        "loss": float(np.mean(loss_rows)) if loss_rows else 0.0,
        "win_brier": brier,
        "win_ev": explained_variance(win_targets, win_probs),
        "cube_ev": explained_variance(
            arrays["terminal_targets"],
            cube_values,
        ),
    }


def recompute_gae_from_values(
    arrays: dict[str, np.ndarray],
    values: np.ndarray,
    *,
    config: PPOConfig,
) -> None:
    returns = np.zeros_like(values, dtype=np.float32)
    advantages = np.zeros_like(values, dtype=np.float32)
    offset = 0
    for raw_length in arrays["episode_lengths"].tolist():
        length = int(raw_length)
        last_gae = 0.0
        next_value = 0.0
        for local in range(length - 1, -1, -1):
            index = offset + local
            non_terminal = 1.0 - float(arrays["dones"][index])
            delta = (
                float(arrays["rewards"][index])
                + config.gamma * next_value * non_terminal
                - float(values[index])
            )
            last_gae = (
                delta
                + config.gamma * config.lam * non_terminal * last_gae
            )
            advantages[index] = last_gae
            returns[index] = last_gae + values[index]
            next_value = values[index]
        offset += length
    arrays["values"] = np.asarray(values, dtype=np.float32)
    arrays["returns"] = returns
    arrays["advantages"] = advantages


def behaviour_clone_weights(
    actions,
    legal_mask,
    *,
    snap_negative_multiplier: float,
    retreat_negative_multiplier: float,
):
    """Upweight expert examples that waited while Snap/retreat was legal."""

    actions = np.asarray(actions, dtype=np.int64)
    legal_mask = np.asarray(legal_mask, dtype=bool)
    weights = np.ones(len(actions), dtype=np.float64)
    if (
        snap_negative_multiplier != 1.0
        and legal_mask.shape[1] > SNAP_INDEX
    ):
        waiting = (
            legal_mask[:, SNAP_INDEX]
            & (actions != SNAP_INDEX)
        )
        weights[waiting] *= snap_negative_multiplier
    if (
        retreat_negative_multiplier != 1.0
        and legal_mask.shape[1] > RETREAT_INDEX
    ):
        holding = (
            legal_mask[:, RETREAT_INDEX]
            & (actions != RETREAT_INDEX)
        )
        weights[holding] *= retreat_negative_multiplier
    return weights


def behaviour_clone_step(
    model,
    dataset: SampleSet,
    optimizer,
    *,
    rng: np.random.Generator,
    config: PPOConfig,
) -> dict[str, float]:
    total = len(dataset)
    if total <= 0 or config.bc_coef <= 0:
        return {"bc_loss": 0.0, "bc_samples": 0.0}
    actions = dataset.actions
    legal_mask = np.asarray(
        dataset.arrays["legal_mask"],
        dtype=bool,
    ).copy()
    if config.block_snap and legal_mask.shape[1] > SNAP_INDEX:
        legal_mask[:, SNAP_INDEX] = False
    candidate_width = legal_mask.shape[1]
    bounded_actions = np.clip(actions, 0, max(0, candidate_width - 1))
    valid = (
        (actions >= 0)
        & (actions < candidate_width)
        & legal_mask[np.arange(total), bounded_actions]
    )
    valid_indices = np.flatnonzero(valid)
    if not len(valid_indices):
        return {"bc_loss": 0.0, "bc_samples": 0.0}
    count = min(max(1, config.bc_batch), len(valid_indices))
    weights = behaviour_clone_weights(
        actions,
        legal_mask,
        snap_negative_multiplier=(
            config.bc_snap_negative_multiplier
        ),
        retreat_negative_multiplier=(
            config.bc_retreat_negative_multiplier
        ),
    )[valid_indices]
    if weights.sum() <= 0:
        return {"bc_loss": 0.0, "bc_samples": 0.0}
    indices = rng.choice(
        valid_indices,
        size=count,
        replace=False,
        p=weights / weights.sum(),
    )
    batch = {
        key: torch.as_tensor(
            dataset.arrays[key][indices],
            device=config.device,
        )
        for key in KEYS
    }
    actions = torch.as_tensor(
        dataset.actions[indices],
        dtype=torch.long,
        device=config.device,
    )
    logits, _value = model(batch)
    log_probs = torch.nn.functional.log_softmax(
        logits.masked_fill(~batch["legal_mask"].bool(), float("-inf")),
        dim=-1,
    )
    loss = -log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1).mean()
    optimizer.zero_grad(set_to_none=True)
    (config.bc_coef * loss).backward()
    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        config.max_grad_norm,
    )
    optimizer.step()
    return {
        "bc_loss": float(loss.item()),
        "bc_samples": float(count),
    }


def train_ppo(
    *,
    config: PPOConfig | None = None,
    output_dir: Path,
    resume: Path | None = None,
    warm_start: Path | None = None,
    registry: Registry | None = None,
    deck: list[str] | None = None,
    training_decks: list[list[str]] | None = None,
    training_deck_weights: list[float] | None = None,
    opponent_decks: list[list[str]] | None = None,
    evaluation_decks: list[list[str]] | None = None,
    strategy=None,
    opponent_agents=None,
    bc_dataset: SampleSet | None = None,
    metadata: dict[str, Any] | None = None,
    opponent_library=None,
) -> dict[str, Any]:
    if not TORCH_AVAILABLE:  # pragma: no cover
        raise RuntimeError("torch is not installed; install torch to train")
    config = config or PPOConfig()
    contract_blockers = training_contract_blockers(
        snap_retreat_only=config.snap_retreat_only,
        block_snap=config.block_snap,
        curriculum=config.curriculum,
        exploration=config.exploration,
    )
    if contract_blockers:
        raise ValueError("; ".join(contract_blockers))
    if config.gate_objective not in {"cube_ev", "win_rate"}:
        raise ValueError("gate_objective must be cube_ev or win_rate")
    if config.evaluation_patience < 0:
        raise ValueError("evaluation_patience cannot be negative")
    if config.evaluation_patience_start_update < 0:
        raise ValueError(
            "evaluation_patience_start_update cannot be negative"
        )
    ownership_audit, ownership_blockers = pure_action_ownership_audit(
        block_snap=config.block_snap,
        snap_retreat_only=config.snap_retreat_only,
        strategy=strategy,
    )
    if ownership_blockers and config.minimum_training_samples > 0:
        raise ValueError("; ".join(ownership_blockers))
    validation_seed = (
        config.seed + 1
        if config.validation_seed is None
        else config.validation_seed
    )
    promotion_seeds = resolve_promotion_seeds(
        validation_seed=validation_seed,
        configured=config.promotion_seeds,
    )
    exam_seeds = resolve_exam_seeds(
        validation_seed=validation_seed,
        promotion_seeds=promotion_seeds,
        configured=config.exam_seeds,
    )
    if config.gate_matches >= 2:
        seed_blockers = evaluation_seed_blockers(
            validation_seed=validation_seed,
            promotion_seeds=promotion_seeds,
            exam_seeds=exam_seeds,
        )
        if seed_blockers:
            raise ValueError("; ".join(seed_blockers))
    config.device = resolve_device(config.device)
    config.critic_device = resolve_device(config.critic_device)
    if config.parallel_envs < 1:
        raise ValueError("parallel_envs must be positive")
    if not 0.0 <= config.exploration <= 1.0:
        raise ValueError("exploration must be between 0 and 1")
    if not 0.0 <= config.learner_mix <= 1.0:
        raise ValueError("learner_mix must be between 0 and 1")
    if config.bc_snap_negative_multiplier < 0:
        raise ValueError(
            "bc_snap_negative_multiplier must be non-negative"
        )
    if config.bc_retreat_negative_multiplier < 0:
        raise ValueError(
            "bc_retreat_negative_multiplier must be non-negative"
        )
    if config.bc_steps_per_update < 1:
        raise ValueError("bc_steps_per_update must be positive")
    if config.snapshot_every < 0:
        raise ValueError("snapshot_every cannot be negative")
    if config.screening_every < 0:
        raise ValueError("screening_every cannot be negative")
    if config.screening_every > 0 and config.screening_matches < 2:
        raise ValueError("screening_matches must be at least 2")
    if config.screening_top_k < 1:
        raise ValueError("screening_top_k must be positive")
    if (
        config.screening_every > 0
        and config.screening_final_matches < 2
    ):
        raise ValueError("screening_final_matches must be at least 2")
    registry = registry or default_registry()
    resume_payload = (
        torch.load(
            resume,
            map_location=config.device,
            weights_only=False,
        )
        if resume is not None
        else None
    )
    warm_payload = (
        torch.load(
            warm_start,
            map_location=config.device,
            weights_only=False,
        )
        if warm_start is not None
        else None
    )
    if resume_payload is not None:
        saved_preview_mode = (
            (resume_payload.get("model_config") or {}).get(
                "preview_mode",
                "legacy",
            )
        )
        if saved_preview_mode != config.preview_mode:
            raise ValueError(
                "cannot resume across preview modes: "
                f"checkpoint={saved_preview_mode!r}, "
                f"requested={config.preview_mode!r}"
            )
    if resume_payload is not None and not config.curriculum_baseline:
        inherited_baseline = resume_curriculum_baseline(resume_payload)
        if inherited_baseline:
            config.curriculum_baseline = inherited_baseline
    vocabulary_metadata = next(
        (
            payload["vocabulary"]
            for payload in (resume_payload, warm_payload)
            if isinstance(payload, dict)
            and isinstance(payload.get("vocabulary"), dict)
        ),
        None,
    )
    vocab = (
        CardVocab.from_metadata(vocabulary_metadata)
        if vocabulary_metadata is not None
        else CardVocab(registry)
    )
    profiles = StrategyProfiles.build(registry)
    profile_errors = profiles.validate()
    if profile_errors:
        raise ValueError(
            "strategy profile coverage is incomplete: "
            + "; ".join(profile_errors[:20])
        )
    profile_manifest = profiles.manifest()
    rng = random.Random(config.seed)
    bc_rng = np.random.default_rng(config.seed)
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    model = _model_for(len(vocab), config)
    model.bind_vocabulary(vocab)
    if warm_payload is not None:
        load_compatible_state_dict(
            model,
            warm_payload["state_dict"],
        )
    main_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if not name.startswith("preview_proj.")
    ]
    preview_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if name.startswith("preview_proj.")
    ]
    main_optimiser = torch.optim.AdamW(
        main_parameters,
        lr=config.lr,
        weight_decay=1e-4,
    )
    preview_optimiser = torch.optim.AdamW(
        preview_parameters,
        lr=config.lr,
        weight_decay=1e-4,
    )
    optimiser = _SplitActorOptimizer(
        main_optimiser,
        preview_optimiser,
    )
    config.league.pfsp_floor = config.pfsp_floor
    league = League(
        model=model,
        registry=registry,
        device=config.device,
        opponent_device=opponent_agent_device(config),
        config=config.league,
        profiles=profiles,
    )
    if opponent_library is not None:
        league.register_library(
            opponent_library,
            registry=registry,
            device=opponent_agent_device(config),
            profiles=profiles,
        )
    deck = list(deck or default_deck(registry))
    if len(deck) != 12 or len(set(deck)) != 12:
        raise ValueError("training deck must contain 12 unique card def ids")
    if training_decks is not None:
        training_decks = [list(candidate) for candidate in training_decks]
        if not training_decks:
            raise ValueError("training deck pool cannot be empty")
        for candidate in training_decks:
            if len(candidate) != 12 or len(set(candidate)) != 12:
                raise ValueError(
                    "every training deck must contain 12 unique card def ids"
                )
        if training_deck_weights is None:
            training_deck_weights = [1.0] * len(training_decks)
        training_weight_count = len(training_deck_weights)
        if training_weight_count != len(training_decks):
            raise ValueError(
                "training deck weights must match the training deck pool"
            )
        if any(weight <= 0 for weight in training_deck_weights):
            raise ValueError("training deck weights must be positive")
    if opponent_decks is not None:
        opponent_decks = [list(candidate) for candidate in opponent_decks]
        if not opponent_decks:
            raise ValueError("opponent deck pool cannot be empty")
        for candidate in opponent_decks:
            if len(candidate) != 12 or len(set(candidate)) != 12:
                raise ValueError("every opponent deck must contain 12 unique card def ids")
    if evaluation_decks is not None:
        evaluation_decks = [list(candidate) for candidate in evaluation_decks]
        if not evaluation_decks:
            raise ValueError("evaluation deck pool cannot be empty")
        for candidate in evaluation_decks:
            if len(candidate) != 12 or len(set(candidate)) != 12:
                raise ValueError(
                    "every evaluation deck must contain 12 unique card def ids"
                )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    evaluation_splits = _evaluation_splits_for_run(
        opponent_library=opponent_library,
        validation_seed=validation_seed,
        promotion_seeds=promotion_seeds,
        exam_seeds=exam_seeds,
        training_locations=config.training_locations,
        training_seed=config.seed,
    )
    split_blockers = benchmark_split_blockers(
        training_keys=evaluation_splits["training"].opponent_keys,
        validation_keys=evaluation_splits["validation"].opponent_keys,
        promotion_keys=evaluation_splits["promotion"].opponent_keys,
        exam_keys=evaluation_splits["exam"].opponent_keys,
        training_decks=evaluation_splits["training"].decks,
        validation_decks=evaluation_splits["validation"].decks,
        promotion_decks=evaluation_splits["promotion"].decks,
        exam_decks=evaluation_splits["exam"].decks,
        training_seeds=(config.seed,),
        validation_seeds=(validation_seed,),
        promotion_seeds=promotion_seeds,
        exam_seeds=exam_seeds,
        training_location_cohorts=evaluation_splits["training"].location_cohorts,
        exam_location_cohorts=evaluation_splits["exam"].location_cohorts,
    )
    if split_blockers:
        raise ValueError("; ".join(split_blockers))
    split_paths = write_split_manifests(output_dir, evaluation_splits)
    split_manifest_metadata = {
        key: str(path) for key, path in split_paths.items()
    }

    history: list[dict[str, Any]] = []
    completed_updates = 0
    best_score: tuple[float, float, float] | None = None
    run_best_score: tuple[float, float, float] | None = None
    best_score_history_start_update = 0
    gates: list[dict[str, Any]] = []
    screening_candidates: list[dict[str, Any]] = []
    consecutive_non_promotions = 0
    critic_samples_seen = 0
    critic_active = False
    deck_stats: dict[str, dict[str, list[float]]] = {}
    last_stage_gate: dict[str, Any] | None = None
    sampled_location_ids = [
        str(def_id)
        for def_id in (
            config.training_locations
            or sorted(spec.def_id for spec in registry.locations.values())
        )
    ]
    stage_location_counts = {
        def_id: 0 for def_id in sampled_location_ids
    }
    stage_location_performance = {
        def_id: {"matches": 0, "outcome": 0.0, "cubes": 0.0}
        for def_id in sampled_location_ids
    }
    training_card_ids = sorted(
        {
            card
            for candidate in (training_decks or [deck])
            for card in candidate
        }
    )
    training_metadata = dict(metadata or {})
    if (
        not training_metadata.get("curriculum_baseline")
        and config.curriculum_baseline
    ):
        training_metadata["curriculum_baseline"] = dict(
            config.curriculum_baseline
        )
    training_metadata["policy_ownership"] = ownership_audit
    training_metadata["feature_mode"] = model.config.resolved_feature_mode()
    training_metadata["strategy_profile_features_enabled"] = (
        model.config.resolved_feature_mode() != "pure"
    )
    training_metadata["validation_seed"] = validation_seed
    training_metadata["promotion_seeds"] = list(promotion_seeds)
    training_metadata["exam_seeds"] = list(exam_seeds)
    training_metadata["split_manifests"] = split_manifest_metadata
    training_metadata.update(
        {
            "deck": list(deck),
            "deck_sha256": sha256(
                json.dumps(
                    list(deck),
                    separators=(",", ":"),
                ).encode()
            ).hexdigest(),
            "strategy_profile_sha256": profile_manifest[
                "profile_sha256"
            ],
            "strategy_catalogue_sha256": profile_manifest[
                "catalogue_sha256"
            ],
            "training_deck_count": len(training_decks or [deck]),
            "training_card_count": len(training_card_ids),
            "evaluation_deck_count": len(
                evaluation_decks or [deck]
            ),
            "generalist": bool(
                training_decks is not None
                or len(evaluation_decks or ()) > 1
            ),
        }
    )
    critic = (
        SnapCritic(model.config).to(config.critic_device)
        if config.separate_critic
        else None
    )
    if critic is not None:
        critic.copy_actor_encoder(model)
    critic_optimizer = (
        torch.optim.AdamW(
            critic.parameters(),
            lr=config.critic_lr,
            weight_decay=1e-4,
        )
        if critic is not None
        else None
    )
    champion = SnapPolicy(model.config).to(config.device)
    champion.bind_vocabulary(vocab)
    champion.load_state_dict(model.state_dict())
    champion.eval()

    if resume is not None:
        payload = resume_payload
        assert payload is not None
        previous_state = payload["state_dict"]
        added_parameters = [
            key for key in model.state_dict() if key not in previous_state
        ]
        added_main_parameters = [
            key
            for key in added_parameters
            if not key.startswith("preview_proj.")
        ]
        load_compatible_state_dict(model, previous_state)
        preview_shape_changed = any(
            key.startswith("preview_proj.")
            and key in previous_state
            and tuple(previous_state[key].shape)
            != tuple(model.state_dict()[key].shape)
            for key in model.state_dict()
        )
        main_optimizer_restored = bool(
            payload.get("optimizer")
            and not added_main_parameters
            and _optimizer_state_compatible(
                main_optimiser,
                payload["optimizer"],
            )
        )
        if main_optimizer_restored:
            main_optimiser.load_state_dict(payload["optimizer"])
        preview_optimizer_restored = False
        if (
            payload.get("preview_optimizer")
            and _optimizer_state_compatible(
                preview_optimiser,
                payload["preview_optimizer"],
            )
        ):
            try:
                preview_optimiser.load_state_dict(
                    payload["preview_optimizer"]
                )
                preview_optimizer_restored = True
            except ValueError:
                # Input-width expansion pads old weights with zeros, while
                # Adam moments depend on the old width. Start only the small
                # preview optimizer fresh and preserve the main actor state.
                preview_optimiser = torch.optim.AdamW(
                    preview_parameters,
                    lr=config.lr,
                    weight_decay=1e-4,
                )
                optimiser.preview = preview_optimiser
        if config.reset_learning_rate:
            for group in optimiser.param_groups:
                group["lr"] = config.lr
        elif optimiser.param_groups:
            config.lr = float(optimiser.param_groups[0]["lr"])
        if (
            not preview_optimizer_restored
            and preview_optimiser.param_groups
        ):
            preview_optimiser.param_groups[0]["lr"] = config.lr
        training_metadata["resume_added_parameters"] = added_parameters
        training_metadata[
            "main_optimizer_restored"
        ] = main_optimizer_restored
        training_metadata["optimizer_reset_for_new_parameters"] = bool(
            added_main_parameters or not main_optimizer_restored
        )
        training_metadata[
            "preview_optimizer_restored"
        ] = preview_optimizer_restored
        training_metadata[
            "preview_input_width_changed"
        ] = bool(preview_shape_changed)
        if critic is not None and payload.get("critic_state_dict"):
            load_compatible_state_dict(
                critic,
                payload["critic_state_dict"],
            )
        if critic_optimizer is not None and payload.get(
            "critic_optimizer"
        ):
            critic_optimizer.load_state_dict(payload["critic_optimizer"])
        if payload.get("league") and not config.reset_history:
            league.load_state_dict(payload["league"])
        if payload.get("champion_state_dict"):
            load_compatible_state_dict(
                champion,
                payload["champion_state_dict"],
            )
        else:
            load_compatible_state_dict(
                champion,
                model.state_dict(),
            )
        champion.eval()
        history = list(payload.get("history", ()))
        completed_updates = max(
            (
                int(item.get("update", 0))
                for item in history
            ),
            default=0,
        )
        best_score_history_start_update = int(
            payload.get("best_score_history_start_update", 0) or 0
        )
        best_score = _restored_best_score(
            payload,
            reset_history=config.reset_history,
            history_start_update=best_score_history_start_update,
        )
        run_best_score = best_score
        gates = list(payload.get("gates", ()))
        screening_candidates = list(
            payload.get("screening_candidates", ())
        )
        consecutive_non_promotions = _restored_non_promotions(
            payload,
            reset_history=config.reset_history,
        )
        if (
            config.evaluation_patience_start_update > 0
            and completed_updates
            < config.evaluation_patience_start_update
        ):
            consecutive_non_promotions = 0
        critic_samples_seen = int(payload.get("critic_samples_seen", 0))
        critic_active = bool(payload.get("critic_active", False))
        deck_stats = {
            str(key): {
                name: [float(value) for value in values]
                for name, values in stats.items()
            }
            for key, stats in (payload.get("deck_stats") or {}).items()
        }
        last_stage_gate = payload.get("last_stage_gate")
        for def_id, count in (
            payload.get("stage_location_counts") or {}
        ).items():
            if str(def_id) in stage_location_counts:
                stage_location_counts[str(def_id)] = int(count)
        for def_id, stats in (
            payload.get("stage_location_performance") or {}
        ).items():
            if str(def_id) not in stage_location_performance:
                continue
            if not isinstance(stats, Mapping):
                continue
            stage_location_performance[str(def_id)] = {
                "matches": int(stats.get("matches", 0) or 0),
                "outcome": float(stats.get("outcome", 0.0) or 0.0),
                "cubes": float(stats.get("cubes", 0.0) or 0.0),
            }
        training_metadata = _merge_resume_metadata(
            training_metadata,
            payload.get("metadata"),
        )
        if config.reset_history:
            training_metadata["reset_history"] = True
            training_metadata["reset_history_source"] = {
                "updates": len(history),
                "decisions": sum(
                    int(item.get("samples", 0))
                    for item in history
                ),
            }
            history = []
            completed_updates = 0
            best_score = None
            run_best_score = None
            gates = []
            screening_candidates = []
            consecutive_non_promotions = 0
            critic_samples_seen = 0
            critic_active = False
            deck_stats = {}
            last_stage_gate = None
            stage_location_counts = {
                def_id: 0 for def_id in sampled_location_ids
            }
            stage_location_performance = {
                def_id: {"matches": 0, "outcome": 0.0, "cubes": 0.0}
                for def_id in sampled_location_ids
            }
        previous_stage_config = (
            (payload.get("config") or {}).get("curriculum") or {}
        )
        previous_training_locations = (
            payload.get("metadata") or {}
        ).get("training_locations", _UNSET)
        previous_stage_value = previous_stage_config.get("stage")
        previous_stage = str(
            getattr(
                previous_stage_value,
                "value",
                previous_stage_value,
            )
        )
        if (
            previous_stage
            and previous_stage != config.curriculum.stage.value
        ):
            training_metadata["previous_stage_history"] = {
                "stage": previous_stage,
                "updates": len(history),
                "decisions": sum(
                    int(item.get("samples", 0))
                    for item in history
                ),
            }
            history = []
            completed_updates = 0
            best_score = None
            gates = []
            stage_location_counts = {
                def_id: 0 for def_id in sampled_location_ids
            }
            stage_location_performance = {
                def_id: {"matches": 0, "outcome": 0.0, "cubes": 0.0}
                for def_id in sampled_location_ids
            }
        if config.reset_best_score:
            prior_best = best_score
            best_score_history_start_update = completed_updates + 1
            best_score = None
            run_best_score = None
            training_metadata["best_score_reset"] = {
                "source_update": completed_updates,
                "history_start_update": best_score_history_start_update,
                "previous_best_score": (
                    list(prior_best) if prior_best is not None else None
                ),
                "new_best_checkpoint": "best.pt",
            }
            # One-shot CLI action: later automatic resumes must retain the
            # newly established best-tracking lineage.
            config.reset_best_score = False
        current_location_pool = (
            None
            if config.training_locations is None
            else tuple(sorted(set(config.training_locations)))
        )
        previous_location_pool = (
            None
            if previous_training_locations is None
            else tuple(sorted(set(previous_training_locations)))
            if previous_training_locations is not _UNSET
            else None
        )
        location_pool_changed = (
            previous_training_locations is _UNSET
            or previous_location_pool != current_location_pool
        )
        if location_pool_changed and stage_location_counts:
            stage_location_counts = {
                def_id: 0 for def_id in sampled_location_ids
            }
            stage_location_performance = {
                def_id: {"matches": 0, "outcome": 0.0, "cubes": 0.0}
                for def_id in sampled_location_ids
            }
            training_metadata["resume_location_pool_changed"] = True
        if payload.get("rng_state") and not config.reset_history:
            rng.setstate(payload["rng_state"])
        if payload.get("numpy_rng_state") and not config.reset_history:
            np.random.set_state(payload["numpy_rng_state"])
        if (
            payload.get("torch_rng_state") is not None
            and not config.reset_history
        ):
            torch.set_rng_state(
                payload["torch_rng_state"].detach().cpu()
            )
        if (
            payload.get("torch_cuda_rng_state") is not None
            and torch.cuda.is_available()
            and not config.reset_history
        ):
            torch.cuda.set_rng_state_all(
                [
                    state.detach().cpu().to(torch.uint8)
                    for state in payload["torch_cuda_rng_state"]
                ]
            )
        if warm_payload is not None:
            load_compatible_state_dict(
                model,
                warm_payload["state_dict"],
            )
            if critic is not None:
                critic.copy_actor_encoder(model)
            champion.load_state_dict(model.state_dict())
            champion.eval()
    league.ensure_history_snapshot()
    training_metadata["warm_start"] = (
        str(warm_start) if warm_start is not None else None
    )
    training_metadata["training_locations"] = (
        list(config.training_locations)
        if config.training_locations is not None
        else None
    )
    training_metadata["validation_seed"] = validation_seed
    training_metadata["promotion_seeds"] = list(promotion_seeds)
    training_metadata["exam_seeds"] = list(exam_seeds)

    def save_checkpoint(path: Path) -> None:
        payload = {
            "schema_version": 2,
            "config": asdict(config),
            "model_config": model.config.__dict__,
            "state_dict": model.state_dict(),
            "vocabulary": model.vocabulary_metadata(),
            "optimizer": main_optimiser.state_dict(),
            "preview_optimizer": preview_optimiser.state_dict(),
            "critic_config": (
                model.config.__dict__ if critic is not None else None
            ),
            "critic_state_dict": (
                critic.state_dict() if critic is not None else None
            ),
            "critic_optimizer": (
                critic_optimizer.state_dict()
                if critic_optimizer is not None
                else None
            ),
            "champion_state_dict": champion.state_dict(),
            "league": league.state_dict(),
            "history": history,
            "gates": gates,
            "screening_candidates": screening_candidates,
            "consecutive_non_promotions": consecutive_non_promotions,
            "best_score": best_score,
            "best_score_history_start_update": (
                best_score_history_start_update
            ),
            "critic_samples_seen": critic_samples_seen,
            "critic_active": critic_active,
            "deck_stats": deck_stats,
            "last_stage_gate": last_stage_gate,
            "stage_location_counts": stage_location_counts,
            "stage_location_performance": stage_location_performance,
            "metadata": training_metadata,
            "rng_state": rng.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "torch_cuda_rng_state": (
                torch.cuda.get_rng_state_all()
                if torch.cuda.is_available()
                else None
            ),
        }
        atomic_torch_save(payload, path)

    def write_stage_artifacts() -> dict[str, Any]:
        nonlocal last_stage_gate
        decisions = sum(
            int(item.get("samples", 0))
            for item in history
        )
        matches = sum(
            int(item.get("matches", 0))
            for item in history
        )
        metric_keys = (
            "own_total_power",
            "power_per_energy",
            "energy_spent",
            "two_lane_win",
            "second_lane_margin",
            "overkill",
            "allocation_potential",
            "power_potential",
        )
        totals = {key: 0.0 for key in metric_keys}
        weighted_matches = 0
        for item in history:
            values = item.get("strategy_metrics") or {}
            count = int(item.get("matches", 0))
            if not values or count <= 0:
                continue
            for key in metric_keys:
                totals[key] += float(values.get(key, 0.0)) * count
            weighted_matches += count
        stage_metrics = {
            key: totals[key] / max(1, weighted_matches)
            for key in metric_keys
        }
        stage_metrics.update(
            {
                "decisions": decisions,
                "matches": matches,
            }
        )
        card_use_counts: dict[str, int] = {}
        for item in history:
            for def_id, count in (
                item.get("card_use_counts") or {}
            ).items():
                card_use_counts[str(def_id)] = (
                    card_use_counts.get(str(def_id), 0)
                    + int(count)
                )
        stage_metrics["card_use_coverage"] = (
            len(
                [
                    def_id
                    for def_id in training_card_ids
                    if card_use_counts.get(def_id, 0) > 0
                ]
            )
            / max(1, len(training_card_ids))
        )
        stage_metrics["card_use_counts"] = card_use_counts
        evaluations = [
            item["eval_vs_greedy"]
            for item in history
            if "eval_vs_greedy" in item
        ]
        if evaluations:
            evaluation = evaluations[-1]
            evaluation_strategy = (
                evaluation.get("strategy_metrics") or {}
            )
            for key in metric_keys:
                if key in evaluation_strategy:
                    stage_metrics[key] = float(
                        evaluation_strategy[key]
                    )
            stage_metrics.update(
                {
                    "win_rate": float(evaluation["win_rate"]),
                    "mean_cubes": float(evaluation["mean_cubes"]),
                    "eval_matches": int(evaluation["matches"]),
                }
            )
        sampling = location_sampling_report(
            stage_location_counts,
            sampled_location_ids,
        )
        if config.generalist_base_model:
            gate = generalist_stage_decision(
                config.curriculum,
                stage_metrics,
                decisions=decisions,
                matches=matches,
                card_use_coverage=stage_metrics["card_use_coverage"],
                baseline=config.curriculum_baseline,
                location_sampling=sampling,
            )
        else:
            gate = stage_decision(
                config.curriculum,
                stage_metrics,
                decisions=decisions,
                matches=matches,
                baseline=config.curriculum_baseline,
                location_sampling=sampling,
                pure_model=strategy is None,
                block_snap=config.block_snap,
            )
        stage = config.curriculum.stage.value
        (output_dir / f"{stage}_metrics.json").write_text(
            json.dumps(stage_metrics, indent=2),
            encoding="utf-8",
        )
        (output_dir / "location_sampling.json").write_text(
            json.dumps(sampling, indent=2),
            encoding="utf-8",
        )
        (output_dir / "stage_gate.json").write_text(
            json.dumps(gate, indent=2),
            encoding="utf-8",
        )
        last_stage_gate = gate
        return gate

    def candidate_factory(package_strategy=None, candidate_model=None):
        candidate_model = candidate_model or model
        if config.snap_retreat_only and package_strategy is None:
            return lambda: SnapRetreatAgent(
                candidate_model,
                registry=registry,
                device=config.device,
                deterministic=True,
                profiles=profiles,
                block_snap=config.block_snap,
            )
        if package_strategy is not None:
            return lambda: ConfidenceHybridAgent(
                candidate_model,
                registry=registry,
                strategy=package_strategy,
                device=config.device,
                margin=config.hybrid_margin,
            block_snap=config.block_snap,
                profiles=profiles,
            )
        return lambda: PolicyAgent(
            candidate_model,
            registry=registry,
            device=config.device,
            deterministic=True,
            name="candidate",
            strategy=package_strategy,
            profiles=profiles,
            block_snap=config.block_snap,
        )

    def champion_factory(package_strategy=None):
        if config.snap_retreat_only and package_strategy is None:
            return lambda: SnapRetreatAgent(
                champion,
                registry=registry,
                device=config.device,
                deterministic=True,
                profiles=profiles,
                block_snap=config.block_snap,
            )
        if package_strategy is not None:
            return lambda: ConfidenceHybridAgent(
                champion,
                registry=registry,
                strategy=package_strategy,
                device=config.device,
                margin=config.hybrid_margin,
                profiles=profiles,
            )
        return lambda: PolicyAgent(
            champion,
            registry=registry,
            device=config.device,
            deterministic=True,
            name="champion",
            strategy=package_strategy,
            profiles=profiles,
        )

    def benchmark_factories():
        result = [
            (
                "greedy",
                lambda: GreedyAgent(
                    registry=registry,
                    profiles=profiles,
                ),
            )
        ]
        if strategy is not None:
            result.append(
                (
                    "combo",
                    lambda: ComboAgent(strategy, registry=registry),
                )
            )
        return result

    def gate_panel_inputs():
        materialized = (
            league.materialize_library_split(
                opponent_library,
                "validation",
                registry=registry,
                device=opponent_agent_device(config),
                profiles=profiles,
            )
            if opponent_library is not None
            else []
        )
        if materialized:
            return (
                [
                    (entry.key, lambda agent=agent: agent)
                    for entry, agent in materialized
                ],
                [entry.deck for entry, _agent in materialized],
            )
        return benchmark_factories(), opponent_decks or [deck]

    def record_screening_candidate(
        update: int,
        report: Mapping[str, Any],
    ) -> dict[str, Any]:
        nonlocal screening_candidates
        compact_report = {
            "matches": int(report.get("matches", 0)),
            "seeds": list(report.get("seeds") or ()),
            "candidate_win_rate": float(
                report.get("candidate_win_rate", 0.0)
            ),
            "champion_win_rate": float(
                report.get("champion_win_rate", 0.0)
            ),
            "candidate_mean_cubes": float(
                report.get("candidate_mean_cubes", 0.0)
            ),
            "champion_mean_cubes": float(
                report.get("champion_mean_cubes", 0.0)
            ),
            "cube_gain": float(report.get("cube_gain", 0.0)),
            "cube_gain_ci95": list(
                report.get("cube_gain_ci95") or (0.0, 0.0)
            ),
        }
        snapshot_path = output_dir / f"screening-{update:06d}.pt"
        candidate_row = {
            "update": int(update),
            "path": str(snapshot_path),
            **compact_report,
        }
        previous_paths = {
            str(Path(row["path"]).resolve())
            for row in screening_candidates
            if row.get("path")
        }
        screening_candidates = _retain_screening_candidates(
            screening_candidates,
            candidate_row,
            top_k=config.screening_top_k,
        )
        retained_paths = {
            str(Path(row["path"]).resolve())
            for row in screening_candidates
            if row.get("path")
        }
        retained = str(snapshot_path.resolve()) in retained_paths
        if retained:
            atomic_torch_save(
                {
                    "schema_version": 1,
                    "update": int(update),
                    "state_dict": model.state_dict(),
                    "model_config": model.config.__dict__,
                    "vocabulary": model.vocabulary_metadata(),
                    "screening": compact_report,
                },
                snapshot_path,
            )
        for path_text in sorted(previous_paths - retained_paths):
            Path(path_text).unlink(missing_ok=True)
        history_row = {
            "update": int(update),
            "retained": retained,
            **compact_report,
        }
        _append_metrics_history(
            output_dir / "screening-history.jsonl",
            history_row,
        )
        atomic_write_text(
            output_dir / "screening.json",
            json.dumps(
                {
                    "top_k": config.screening_top_k,
                    "screening_every": config.screening_every,
                    "screening_matches": config.screening_matches,
                    "candidates": screening_candidates,
                    "last": history_row,
                },
                indent=2,
            ),
        )
        return history_row

    def opponent_deck_weight(candidate: list[str]) -> float:
        key = "|".join(sorted(candidate))
        outcomes = deck_stats.get(key, {}).get("outcomes", ())
        win_rate = float(np.mean(outcomes)) if outcomes else 0.5
        weight = (1.0 - win_rate) ** 2 + config.pfsp_floor
        if outcomes and win_rate < config.hard_deck_threshold:
            weight *= 1.0 + (
                config.hard_deck_threshold - win_rate
            )
        return weight

    started = time.time()
    stopped_for_patience = False
    run_sample_counts = matching_rollout_sample_counts(
        history,
        matches_per_update=config.matches_per_update,
    )
    for step in range(1, config.updates + 1):
        update = completed_updates + step
        if config.phase_log:
            print(f"update {update}: rollout collect start", flush=True)
        rollout_started = time.monotonic()
        if config.actual_quota_required and opponent_agents:
            raise ValueError(
                "actual league quota is required for this training profile"
            )
        deck_weights = [
            opponent_deck_weight(candidate)
            for candidate in (opponent_decks or [deck])
        ]
        rollout = collect_update(
            model,
            registry=registry,
            vocab=vocab,
            league=league,
            rng=rng,
            config=config,
            deck=deck,
            training_decks=training_decks,
            training_deck_weights=training_deck_weights,
            opponent_decks=opponent_decks,
            opponent_deck_weights=(
                deck_weights if opponent_decks is not None else None
            ),
            strategy=strategy,
            opponent_agents=opponent_agents,
            profiles=profiles,
            parallel_workers=rollout_worker_count(
                config,
                strategy=strategy,
                opponent_agents=opponent_agents,
            ),
        )
        if config.phase_log:
            print(
                f"update {update}: rollout collect done "
                f"{time.monotonic() - rollout_started:.1f}s "
                f"samples={rollout.get('samples', 0)}",
                flush=True,
            )
        quota_requested = rollout.get("opponent_quota_requested")
        quota_actual = dict(
            Counter(
                match.get("opponent_class")
                for match in rollout.get("matches", ())
            )
        )
        if quota_requested is not None:
            quota_blockers = opponent_quota_blockers(
                requested=quota_requested,
                actual=quota_actual,
            )
            if quota_blockers:
                raise ValueError("; ".join(quota_blockers))
        if config.actual_quota_required and quota_requested is None:
            raise ValueError(
                "actual league quota was not computed for this training profile"
            )
        if (
            config.actual_quota_required
            and any(
                match.get("opponent_is_fallback")
                for match in rollout.get("matches", ())
            )
        ):
            raise ValueError(
                "actual league quota cannot use scripted calibrated fallback"
            )
        run_sample_counts.append(int(rollout["samples"]))
        budget_blockers = training_budget_blockers(
            samples_per_update=cumulative_samples_per_update(
                run_sample_counts
            ),
            updates=max(0, config.updates - step),
            minimum_training_samples=config.minimum_training_samples,
            existing_samples=sum(
                int(item.get("samples", 0))
                for item in history
            )
            + int(rollout["samples"]),
        )
        if budget_blockers:
            raise ValueError("; ".join(budget_blockers))
        if config.trace_matches and rollout.get("traces"):
            with (output_dir / "matches.jsonl").open(
                "a", encoding="utf-8"
            ) as trace_file:
                for trace in rollout["traces"]:
                    trace_file.write(
                        json.dumps(trace, ensure_ascii=False) + "\n"
                    )
        if rollout["samples"] == 0:
            break
        for match in rollout["matches"]:
            for def_id in match.get("location_triplet", ()):
                spec = registry.try_location(str(def_id))
                if (
                    spec is not None
                    and spec.def_id in stage_location_counts
                ):
                    stage_location_counts[spec.def_id] += 1
            key = "|".join(sorted(match["deck"]))
            box = deck_stats.setdefault(
                key,
                {"outcomes": [], "cubes": []},
            )
            outcome = (
                0.5
                if match["winner"] is None
                else 1.0
                if match["winner"] == 0
                else 0.0
            )
            cube = (
                float(match["cubes"])
                if match["winner"] == 0
                else -float(match["cubes"])
                if match["winner"] == 1
                else 0.0
            )
            for def_id in match.get("location_triplet", ()):
                spec = registry.try_location(str(def_id))
                if (
                    spec is None
                    or spec.def_id not in stage_location_performance
                ):
                    continue
                location_stats = stage_location_performance[spec.def_id]
                location_stats["matches"] += 1
                location_stats["outcome"] += outcome
                location_stats["cubes"] += cube
            box["outcomes"] = (box["outcomes"] + [outcome])[-32:]
            box["cubes"] = (box["cubes"] + [cube])[-32:]

        critic_metrics: dict[str, float] = {}
        value_only = False
        if critic is not None:
            actor_values = rollout["arrays"]["values"].copy()
            critic_values, critic_win_probs = predict_critic(
                critic,
                rollout["arrays"],
                config=config,
            )
            critic_metrics = train_critic(
                critic,
                critic_optimizer,
                rollout["arrays"],
                config=config,
            )
            critic_metrics["cube_mae"] = float(
                np.mean(
                    np.abs(
                        critic_values
                        - rollout["arrays"]["terminal_targets"]
                    )
                )
            )
            critic_metrics["observed_win_rate"] = float(
                np.mean(critic_win_probs)
            )
            critic_samples_seen += rollout["samples"]
            value_only = critic_samples_seen <= config.critic_warmup
            if not value_only and not critic_active:
                actor_cube_ev = explained_variance(
                    rollout["arrays"]["terminal_targets"],
                    actor_values,
                )
                critic_metrics["actor_cube_ev"] = actor_cube_ev
                critic_active = bool(
                    critic_metrics["cube_ev"] > actor_cube_ev
                    and critic_metrics["win_brier"] < 0.25
                )
            if critic_active:
                recompute_gae_from_values(
                    rollout["arrays"],
                    critic_values,
                    config=config,
                )
            else:
                recompute_gae_from_values(
                    rollout["arrays"],
                    actor_values,
                    config=config,
                )
            critic_metrics["active"] = float(critic_active)
        if config.phase_log:
            print(f"update {update}: ppo update start", flush=True)
        update_started = time.monotonic()
        if value_only:
            metrics = {
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "entropy": 0.0,
                "gradient_norm": 0.0,
                "approx_kl": 0.0,
                "max_approx_kl": 0.0,
                "clip_frac": 0.0,
                "learning_rate": config.lr,
                "value_only": True,
            }
        else:
            metrics = ppo_update(
                model,
                rollout["arrays"],
                optimiser,
                config,
                train_value=not critic_active,
            )
            metrics.update(
                adapt_learning_rate(
                    optimiser,
                    config,
                    metrics,
                )
            )
            if config.bc_coef > 0 and bc_dataset is not None:
                bc_updates = [
                    behaviour_clone_step(
                        model,
                        bc_dataset,
                        optimiser,
                        rng=bc_rng,
                        config=config,
                    )
                    for _ in range(config.bc_steps_per_update)
                ]
                metrics.update(
                    {
                        "bc_loss": sum(
                            update["bc_loss"]
                            for update in bc_updates
                        )
                        / len(bc_updates),
                        "bc_samples": sum(
                            update["bc_samples"]
                            for update in bc_updates
                        ),
                        "bc_steps": len(bc_updates),
                    }
                )
        if config.phase_log:
            print(
                f"update {update}: ppo update done "
                f"{time.monotonic() - update_started:.1f}s",
                flush=True,
            )
        metrics["critic"] = critic_metrics
        wins = sum(1 for m in rollout["matches"] if m["winner"] == 0)
        losses = sum(1 for m in rollout["matches"] if m["winner"] == 1)
        decided = wins + losses
        cube_delta = sum(
            (
                m["cubes"]
                if m["winner"] == 0
                else -m["cubes"]
            )
            for m in rollout["matches"]
            if m["winner"] is not None
        )
        train_snaps = sum(
            int((m.get("snaps") or (0, 0))[0])
            for m in rollout["matches"]
        )
        opponent_snaps = sum(
            int((m.get("snaps") or (0, 0))[1])
            for m in rollout["matches"]
        )
        rollout_arrays = rollout["arrays"]
        input_tokens_per_sample = int(
            rollout_arrays["token_ids"].shape[1]
            + rollout_arrays["global_features"].shape[1]
            + rollout_arrays["candidate_ids"].shape[1]
        )
        input_feature_values_per_sample = int(
            rollout_arrays["token_ids"].shape[1]
            * rollout_arrays["token_features"].shape[2]
            + rollout_arrays["global_features"].shape[1]
            + rollout_arrays["candidate_ids"].shape[1]
            * rollout_arrays["candidate_features"].shape[2]
        )
        metrics.update(
            {
                "update": update,
                "samples": rollout["samples"],
                "matches": len(rollout["matches"]),
                "train_win_rate": wins / max(1, decided),
                "train_cube_ev": cube_delta / max(1, len(rollout["matches"])),
                "train_snaps": train_snaps,
                "train_snap_rate": train_snaps / max(
                    1,
                    len(rollout["matches"]),
                ),
                "opponent_train_snaps": opponent_snaps,
                "train_retreats": sum(
                    m["retreat_player"] == 0
                    for m in rollout["matches"]
                ),
                "opponent_metrics": aggregate_opponent_metrics(
                    rollout["matches"]
                ),
                "opponent_quota_requested": quota_requested,
                "opponent_quota_actual": quota_actual,
                "opponent_fallback_matches": sum(
                    1
                    for m in rollout["matches"]
                    if m.get("opponent_is_fallback")
                ),
                "policy_diagnostics": aggregate_policy_diagnostics(
                    rollout["matches"]
                ),
                "strategy_metrics": rollout.get(
                    "strategy_metrics",
                    {},
                ),
                "card_use_counts": {
                    def_id: sum(
                        int(match.get("card_uses", {}).get(def_id, 0))
                        for match in rollout["matches"]
                    )
                    for def_id in training_card_ids
                },
                "input_tokens_per_sample": input_tokens_per_sample,
                "input_feature_values_per_sample": (
                    input_feature_values_per_sample
                ),
            }
        )
        best_update_payload: dict[str, Any] | None = None
        stop_for_patience = False
        if (
            not value_only
            and evaluation_due(
                update=update,
                final_update=completed_updates + config.updates,
                eval_every=config.eval_every,
            )
        ):
            evaluation_agent = (
                SnapRetreatAgent(
                    model,
                    registry=registry,
                    device=config.device,
                    deterministic=True,
                    profiles=profiles,
                    block_snap=config.block_snap,
                )
                if config.snap_retreat_only
                else ConfidenceHybridAgent(
                    model,
                    registry=registry,
                    strategy=strategy,
                    device=config.device,
                    margin=config.hybrid_margin,
                    block_snap=config.block_snap,
                    profiles=profiles,
                )
                if strategy is not None
                else PolicyAgent(
                    model,
                    registry=registry,
                    device=config.device,
                    name="candidate",
                    block_snap=config.block_snap,
                    profiles=profiles,
                )
            )
            if evaluation_decks is not None:
                metrics["eval_vs_greedy"] = evaluate_deck_panel(
                    evaluation_agent,
                    GreedyAgent(
                        registry=registry,
                        profiles=profiles,
                    ),
                    decks=evaluation_decks,
                    matches=config.eval_matches,
                    seed=validation_seed,
                    registry=registry,
                    curriculum=config.curriculum,
                    min_retreat_turn=config.min_retreat_turn,
                    min_snap_turn=config.min_snap_turn,
                    allow_end_turn_with_play=config.allow_end_turn_with_play,
                    location_pool=config.training_locations,
                )
            else:
                metrics["eval_vs_greedy"] = evaluate(
                    evaluation_agent,
                    GreedyAgent(
                        registry=registry,
                        profiles=profiles,
                    ),
                    matches=config.eval_matches,
                    seed=validation_seed,
                    registry=registry,
                    deck0=deck,
                    deck1=deck,
                    curriculum=config.curriculum,
                    min_retreat_turn=config.min_retreat_turn,
                    min_snap_turn=config.min_snap_turn,
                    allow_end_turn_with_play=config.allow_end_turn_with_play,
                    location_pool=config.training_locations,
                )
            evaluation = metrics["eval_vs_greedy"]
            score = (
                float(evaluation["mean_cubes"]),
                float(evaluation["win_rate"]),
                -float(evaluation["retreats"]),
            )
            if _is_better_score(score, run_best_score):
                run_best_score = score
                best_score = score
                best_update_payload = {
                    "update": update,
                    "score": {
                        "mean_cubes": score[0],
                        "win_rate": score[1],
                        "negative_retreats": score[2],
                    },
                    "eval_vs_greedy": evaluation,
                }
            if config.gate_matches >= 2:
                benchmarks, gate_decks = gate_panel_inputs()
                panel_seeds = gate_panel_seeds(
                    validation_seed=validation_seed,
                    promotion_seeds=promotion_seeds,
                    update=update,
                    final_update=completed_updates + config.updates,
                )
                pure_report = paired_benchmark_panel(
                    candidate_factory=candidate_factory(),
                    champion_factory=champion_factory(),
                    benchmarks=benchmarks,
                    matches=config.gate_matches,
                    seed=panel_seeds[0],
                    additional_seeds=panel_seeds[1:],
                    deck=deck,
                    opponent_decks=gate_decks,
                    candidate_decks=evaluation_decks or [deck],
                    registry=registry,
                    location_pool=config.training_locations,
                    min_retreat_turn=config.min_retreat_turn,
                    min_snap_turn=config.min_snap_turn,
                    allow_end_turn_with_play=config.allow_end_turn_with_play,
                )
                pure_decision = promotion_decision(
                    pure_report,
                    min_gain=config.gate_min_gain,
                    min_champion_rate=config.gate_min_champion_rate,
                    pure_no_snap=config.block_snap,
                    production_floor=config.production_floor,
                    objective=config.gate_objective,
                )
                package_report = pure_report
                package_decision = pure_decision
                if strategy is not None:
                    package_report = paired_benchmark_panel(
                        candidate_factory=candidate_factory(strategy),
                        champion_factory=champion_factory(strategy),
                        benchmarks=benchmarks,
                        matches=config.gate_matches,
                        seed=panel_seeds[0],
                        additional_seeds=panel_seeds[1:],
                        deck=deck,
                        opponent_decks=gate_decks,
                        candidate_decks=evaluation_decks or [deck],
                        registry=registry,
                        location_pool=config.training_locations,
                        min_retreat_turn=config.min_retreat_turn,
                        min_snap_turn=config.min_snap_turn,
                        allow_end_turn_with_play=(
                            config.allow_end_turn_with_play
                        ),
                    )
                    package_decision = promotion_decision(
                        package_report,
                        min_gain=config.gate_min_gain,
                        min_champion_rate=config.gate_min_champion_rate,
                        production_floor=config.production_floor,
                        objective=config.gate_objective,
                    )
                gate = {
                    "update": update,
                    "pure": {
                        "report": pure_report,
                        "decision": pure_decision,
                    },
                    "package": {
                        "report": package_report,
                        "decision": package_decision,
                    },
                    "promoted": bool(
                        pure_decision["accepted"]
                        and package_decision["accepted"]
                    ),
                }
                patience_active = _patience_active(
                    update=update,
                    start_update=(
                        config.evaluation_patience_start_update
                    ),
                )
                if patience_active:
                    consecutive_non_promotions = _next_non_promotions(
                        consecutive_non_promotions,
                        promoted=gate["promoted"],
                    )
                else:
                    consecutive_non_promotions = 0
                patience_exhausted = bool(
                    config.evaluation_patience > 0
                    and patience_active
                    and consecutive_non_promotions
                    >= config.evaluation_patience
                )
                metrics["evaluation_patience"] = {
                    "limit": config.evaluation_patience,
                    "start_update": (
                        config.evaluation_patience_start_update
                    ),
                    "active": patience_active,
                    "consecutive_non_promotions": (
                        consecutive_non_promotions
                    ),
                    "exhausted": patience_exhausted,
                }
                stop_for_patience = patience_exhausted
                if gate["promoted"]:
                    champion.load_state_dict(model.state_dict())
                    champion.eval()
                gates.append(gate)
                compact_gate = json.loads(json.dumps(gate))
                for side in ("pure", "package"):
                    compact_gate[side]["report"].pop("rows", None)
                metrics["gate"] = compact_gate
                (output_dir / "gate.json").write_text(
                    json.dumps(compact_gate, indent=2),
                    encoding="utf-8",
                )
        screening_due = bool(
            not value_only
            and config.screening_every > 0
            and config.screening_matches >= 2
            and update % config.screening_every == 0
            and not evaluation_due(
                update=update,
                final_update=completed_updates + config.updates,
                eval_every=config.eval_every,
            )
        )
        if (
            config.phase_log
            and config.screening_every > 0
            and update % config.screening_every == 0
        ):
            print(
                f"update {update}: screening due={screening_due} "
                f"value_only={value_only} "
                f"evaluation_due={evaluation_due(update=update, final_update=completed_updates + config.updates, eval_every=config.eval_every)}",
                flush=True,
            )
        if screening_due:
            if config.phase_log:
                print(f"update {update}: screening start", flush=True)
            screening_benchmarks, screening_decks = gate_panel_inputs()
            screening_report = paired_benchmark_panel(
                candidate_factory=candidate_factory(),
                champion_factory=champion_factory(),
                benchmarks=screening_benchmarks,
                matches=config.screening_matches,
                seed=screening_panel_seed(
                    validation_seed=validation_seed,
                    update=update,
                ),
                deck=deck,
                opponent_decks=screening_decks,
                candidate_decks=evaluation_decks or [deck],
                registry=registry,
                location_pool=config.training_locations,
                min_retreat_turn=config.min_retreat_turn,
                min_snap_turn=config.min_snap_turn,
                allow_end_turn_with_play=config.allow_end_turn_with_play,
            )
            metrics["screening"] = record_screening_candidate(
                update,
                screening_report,
            )
            if config.phase_log:
                print(
                    f"update {update}: screening done "
                    f"gain={metrics['screening'].get('cube_gain', 0.0):.3f}",
                    flush=True,
                )
        history.append(metrics)
        stage_gate = write_stage_artifacts()
        metrics["stage_gate"] = {
            "stage": stage_gate["stage"],
            "advance": stage_gate["advance"],
            "blockers": stage_gate["blockers"],
        }
        location_performance = {}
        for def_id, location_stats in sorted(
            stage_location_performance.items()
        ):
            location_matches = int(location_stats["matches"])
            location_performance[def_id] = {
                "matches": location_matches,
                "win_rate": (
                    float(location_stats["outcome"]) / location_matches
                    if location_matches
                    else None
                ),
                "mean_cubes": (
                    float(location_stats["cubes"]) / location_matches
                    if location_matches
                    else None
                ),
            }
        atomic_write_text(
            output_dir / "location-performance.json",
            json.dumps(
                {
                    "update": update,
                    "locations": location_performance,
                },
                indent=2,
            ),
        )
        if best_update_payload is not None:
            save_checkpoint(output_dir / "best.pt")
            (output_dir / "best.json").write_text(
                json.dumps(best_update_payload, indent=2),
                encoding="utf-8",
            )
        print(
            f"update {update}: samples={metrics['samples']} "
            f"pi={metrics['policy_loss']:.4f} v={metrics['value_loss']:.4f} "
            f"kl={metrics['approx_kl']:.4f} "
            f"lr={optimiser.param_groups[0]['lr']:.2g} "
            f"win={metrics['train_win_rate']:.3f} "
            f"cube={metrics['train_cube_ev']:.3f} "
            f"snaps={metrics['train_snaps']} "
            f"retreats={metrics['train_retreats']}",
            flush=True,
        )
        elapsed = round(time.time() - started, 2)
        _append_metrics_history(output_dir / "metrics-history.jsonl", metrics)
        _write_metrics_monitor_snapshot(
            output_dir,
            history,
            seconds=elapsed,
        )
        (output_dir / "deck_stats.json").write_text(
            json.dumps(
                {
                    key: {
                        "games": len(values["outcomes"]),
                        "win_rate": float(
                            np.mean(values["outcomes"])
                        ),
                        "mean_cubes": float(
                            np.mean(values["cubes"])
                        ),
                    }
                    for key, values in sorted(deck_stats.items())
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (output_dir / "opponent_stats.json").write_text(
            json.dumps(league.describe(), indent=2),
            encoding="utf-8",
        )
        (output_dir / "league.json").write_text(
            json.dumps(
                {
                    "snapshots": len(league.snapshots),
                    "results": league.results,
                    "pfsp_floor": config.pfsp_floor,
                    "weights": {
                        "self": config.league.latest_weight,
                        "history": config.league.history_weight,
                        "calibrated": config.league.calibrated_weight,
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        if (
            config.league.history_weight > 0
            and config.league.history_size > 0
        ):
            league.snapshot()
        if (
            config.snapshot_every > 0
            and update % config.snapshot_every == 0
        ):
            save_checkpoint(
                output_dir / f"checkpoint-{update:06d}.pt"
            )
            atomic_write_text(
                output_dir / "metrics.json",
                json.dumps(
                    {
                        "updates": len(history),
                        "history": history,
                        "seconds": elapsed,
                    },
                    indent=2,
                ),
            )
        save_checkpoint(output_dir / "latest.pt")
        write_gpu_memory_profile(output_dir, device=config.device)
        if stop_for_patience:
            stopped_for_patience = True
            break
    save_checkpoint(output_dir / "latest.pt")
    final_stage_gate = write_stage_artifacts()
    save_checkpoint(
        output_dir
        / f"stage-{config.curriculum.stage.value}.pt"
    )
    write_gpu_memory_profile(output_dir, device=config.device)
    screening_audit: dict[str, Any] | None = None
    if (
        config.screening_every > 0
        and config.screening_final_matches >= 2
        and screening_candidates
    ):
        audit_benchmarks, audit_decks = gate_panel_inputs()
        audit_seed = screening_panel_seed(
            validation_seed=validation_seed,
            update=completed_updates + config.updates + 10_000,
        )
        audit_model = SnapPolicy(model.config).to(config.device)
        audit_model.bind_vocabulary(vocab)
        audit_rows: list[dict[str, Any]] = []

        def audit_candidate(
            *,
            update: int,
            source: str,
            candidate_model,
        ) -> dict[str, Any]:
            report = paired_benchmark_panel(
                candidate_factory=candidate_factory(
                    candidate_model=candidate_model
                ),
                champion_factory=champion_factory(),
                benchmarks=audit_benchmarks,
                matches=config.screening_final_matches,
                seed=audit_seed,
                deck=deck,
                opponent_decks=audit_decks,
                candidate_decks=evaluation_decks or [deck],
                registry=registry,
                location_pool=config.training_locations,
                min_retreat_turn=config.min_retreat_turn,
                min_snap_turn=config.min_snap_turn,
                allow_end_turn_with_play=(
                    config.allow_end_turn_with_play
                ),
            )
            return {
                "update": int(update),
                "source": source,
                "matches": int(report.get("matches", 0)),
                "seed": audit_seed,
                "candidate_win_rate": float(
                    report.get("candidate_win_rate", 0.0)
                ),
                "champion_win_rate": float(
                    report.get("champion_win_rate", 0.0)
                ),
                "candidate_mean_cubes": float(
                    report.get("candidate_mean_cubes", 0.0)
                ),
                "champion_mean_cubes": float(
                    report.get("champion_mean_cubes", 0.0)
                ),
                "cube_gain": float(report.get("cube_gain", 0.0)),
                "cube_gain_ci95": list(
                    report.get("cube_gain_ci95") or (0.0, 0.0)
                ),
            }

        current_update = completed_updates + config.updates
        audit_rows.append(
            audit_candidate(
                update=current_update,
                source="current",
                candidate_model=model,
            )
        )
        snapshot_rows: list[dict[str, Any]] = []
        for candidate_row in screening_candidates:
            snapshot_path = Path(str(candidate_row["path"]))
            if not snapshot_path.is_file():
                continue
            payload = torch.load(
                snapshot_path,
                map_location=config.device,
                weights_only=False,
            )
            load_compatible_state_dict(
                audit_model,
                payload["state_dict"],
            )
            audit_model.eval()
            row = audit_candidate(
                update=int(candidate_row["update"]),
                source="screening",
                candidate_model=audit_model,
            )
            row["path"] = str(snapshot_path)
            snapshot_rows.append(row)
        audit_rows.extend(snapshot_rows)
        selected = max(
            audit_rows,
            key=lambda row: (
                row["cube_gain"],
                row["candidate_mean_cubes"],
                row["candidate_win_rate"],
                row["update"],
            ),
        )
        if selected["source"] == "current":
            selected_state = model.state_dict()
        else:
            selected_payload = torch.load(
                Path(selected["path"]),
                map_location=config.device,
                weights_only=False,
            )
            selected_state = selected_payload["state_dict"]
        audited_best_path = output_dir / "audited-best.pt"
        atomic_torch_save(
            {
                "schema_version": 1,
                "update": selected["update"],
                "state_dict": selected_state,
                "model_config": model.config.__dict__,
                "vocabulary": model.vocabulary_metadata(),
                "audit": selected,
            },
            audited_best_path,
        )
        screening_audit = {
            "matches_per_candidate": config.screening_final_matches,
            "seed": audit_seed,
            "candidates": audit_rows,
            "selected": selected,
            "artifact": str(audited_best_path),
        }
        atomic_write_text(
            output_dir / "screening-audit.json",
            json.dumps(screening_audit, indent=2),
        )
    learner_decisions = sum(
        int(item.get("samples", 0))
        for item in history
    )
    opponent_evidence_issues: list[str] = []
    for item in history:
        opponent_evidence_issues.extend(
            opponent_evidence_blockers(
                item,
                minimum_categories={"self", "history", "calibrated"},
            )
        )
    evidence_eligible = (
        None
        if config.minimum_training_samples <= 0
        else (
            learner_decisions >= config.minimum_training_samples
            and not opponent_evidence_issues
        )
    )
    evidence_eligible = effective_evidence_eligible(
        evidence_eligible,
        profile_evidence_eligible=config.profile_evidence_eligible,
    )
    elapsed = round(time.time() - started, 2)
    result = {
        "output_dir": str(output_dir),
        "updates": len(history),
        "history": history,
        "seconds": elapsed,
        "stage_gate": final_stage_gate,
        "screening_audit": screening_audit,
        "early_stopped": stopped_for_patience,
        "early_stop_reason": (
            "evaluation_patience" if stopped_for_patience else None
        ),
        "consecutive_non_promotions": consecutive_non_promotions,
        "evaluation_patience": config.evaluation_patience,
        "evaluation_patience_start_update": (
            config.evaluation_patience_start_update
        ),
        "experiment": {
            "learner_decisions": learner_decisions,
            "minimum_training_samples": (
                config.minimum_training_samples
            ),
            "evidence_eligible": evidence_eligible,
            "profile_evidence_eligible": config.profile_evidence_eligible,
            "actual_quota_required": config.actual_quota_required,
            "evidence_blockers": sorted(
                set(opponent_evidence_issues)
            ),
            "validation_seed": validation_seed,
            "promotion_seeds": list(promotion_seeds),
            "exam_seeds": list(exam_seeds),
        },
    }
    atomic_write_text(
        output_dir / "metrics.json",
        json.dumps(result, indent=2),
    )
    _write_metrics_monitor_snapshot(
        output_dir,
        history,
        seconds=elapsed,
    )
    return result
