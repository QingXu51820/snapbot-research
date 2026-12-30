"""Controlled Strong Guy model-capacity ablation.

The only intentional difference between the two runs is the model width and
depth. Every other training input is hashed into a control fingerprint so the
harness refuses to compare runs that changed the experiment while measuring
model capacity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


@dataclass(frozen=True)
class CapacityRunConfig:
    label: str
    output_dir: Path
    architecture: Mapping[str, int]
    control_fingerprint: str
    command: tuple[str, ...]


_FINGERPRINT_IGNORED_OPTIONS = {
    "--out",
    "--d-model",
    "--layers",
    "--heads",
}
_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def model_parameter_count(
    *,
    vocab_size: int,
    d_model: int,
    layers: int,
    heads: int,
) -> int:
    from snapbot.ml.model import ModelConfig, SnapPolicy

    model = SnapPolicy(
        ModelConfig(
            vocab_size=vocab_size,
            d_model=d_model,
            layers=layers,
            heads=heads,
        )
    )
    return sum(parameter.numel() for parameter in model.parameters())


def _fingerprint(control: Mapping[str, object]) -> str:
    payload = json.dumps(
        control,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _resume_checkpoint(command: Sequence[str]) -> Path | None:
    for index, token in enumerate(command):
        if token == "--resume" and index + 1 < len(command):
            return Path(command[index + 1])
        if token.startswith("--resume="):
            return Path(token.split("=", 1)[1])
    return None


def _resume_checkpoint_sha256(command: Sequence[str]) -> str | None:
    checkpoint = _resume_checkpoint(command)
    if checkpoint is None or not checkpoint.is_file():
        return None
    digest = hashlib.sha256()
    with checkpoint.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _command_control_fingerprint(
    command: Sequence[str],
) -> str:
    """Hash effective non-architecture command controls."""

    normalized: list[str] = []
    skip_value = False
    for token in command:
        if skip_value:
            skip_value = False
            continue
        if token.startswith("--") and "=" in token:
            option, value = token.split("=", 1)
            if option in _FINGERPRINT_IGNORED_OPTIONS:
                continue
            normalized.extend((option, value))
            continue
        if token in _FINGERPRINT_IGNORED_OPTIONS:
            skip_value = True
            continue
        normalized.append(token)
    resume_checkpoint = _resume_checkpoint(command)
    return _fingerprint(
        {
            "effective_command": normalized,
            "resume_checkpoint": (
                str(resume_checkpoint.resolve())
                if resume_checkpoint is not None
                else None
            ),
            "resume_checkpoint_sha256": _resume_checkpoint_sha256(command),
        }
    )


def build_capacity_runs(
    *,
    output_root: Path,
    deck: str,
    opponent_library: str,
    seed: int,
    validation_seed: int | None = None,
    catalog_root: str = "data/catalog",
    matches_per_update: int | None = None,
    updates: int | None = None,
    parallel_envs: int | None = None,
    parallel_rollout_workers: int | None = None,
    eval_every: int | None = None,
    eval_matches: int | None = None,
    resume_checkpoint: str = (
        "runs/models/archive/strong-guy-no-snap-20261209/stage-cube.pt"
    ),
    device: str = "auto",
    critic_device: str | None = None,
    opponent_device: str | None = None,
    project_root: Path | None = None,
) -> tuple[CapacityRunConfig, CapacityRunConfig]:
    project_root = project_root or Path(__file__).resolve().parents[1]
    effective_validation_seed = (
        seed + 1 if validation_seed is None else validation_seed
    )
    resume_path = project_root / resume_checkpoint
    if not resume_path.is_file():
        raise FileNotFoundError(
            f"capacity ablation resume checkpoint not found: {resume_path}"
        )
    common_args = [
        "--training-profile",
        "evidence",
        "--deck",
        str(project_root / deck),
        "--opponent-library",
        str(project_root / opponent_library),
        "--catalog-root",
        str(project_root / catalog_root),
        *(
            ("--matches", str(matches_per_update))
            if matches_per_update is not None
            else ()
        ),
        *(
            ("--updates", str(updates))
            if updates is not None
            else ()
        ),
        *(
            ("--parallel-envs", str(parallel_envs))
            if parallel_envs is not None
            else ()
        ),
        *(
            (
                "--parallel-rollout-workers",
                str(parallel_rollout_workers),
            )
            if parallel_rollout_workers is not None
            else ()
        ),
        *(
            ("--eval-every", str(eval_every))
            if eval_every is not None
            else ()
        ),
        *(
            ("--eval-matches", str(eval_matches))
            if eval_matches is not None
            else ()
        ),
        "--curriculum-stage",
        "cube",
        "--snap-retreat-only",
        "--block-snap",
        "--resume",
        str(resume_path),
        "--reset-history",
        "--phase-log",
        "--seed",
        str(seed),
        "--validation-seed",
        str(effective_validation_seed),
        "--device",
        device,
        *(
            ("--critic-device", critic_device)
            if critic_device is not None
            else ()
        ),
        *(
            ("--opponent-device", opponent_device)
            if opponent_device is not None
            else ()
        ),
    ]
    architectures = (
        {"label": "baseline", "d_model": 128, "layers": 4, "heads": 4},
        {"label": "larger", "d_model": 256, "layers": 6, "heads": 8},
    )
    runs: list[CapacityRunConfig] = []
    control_fingerprints: list[str] = []
    for arch in architectures:
        output_dir = output_root / arch["label"]
        command = (
            sys.executable,
            "-m",
            "snapbot.cli",
            "train-ppo",
            *common_args,
            "--out",
            str(output_dir),
            "--d-model",
            str(arch["d_model"]),
            "--layers",
            str(arch["layers"]),
            "--heads",
            str(arch["heads"]),
        )
        control_fingerprint = _command_control_fingerprint(command)
        control_fingerprints.append(control_fingerprint)
        runs.append(
            CapacityRunConfig(
                label=arch["label"],
                output_dir=output_dir,
                architecture={
                    key: int(value)
                    for key, value in arch.items()
                    if key in {"d_model", "layers", "heads"}
                },
                control_fingerprint=control_fingerprint,
                command=command,
            )
        )
    if control_fingerprints[0] != control_fingerprints[1]:
        raise ValueError(
            "generated capacity runs differ outside architecture/output"
        )
    return runs[0], runs[1]


def validate_ablation_pair(
    baseline: CapacityRunConfig,
    larger: CapacityRunConfig,
) -> None:
    if baseline.control_fingerprint != _command_control_fingerprint(
        baseline.command
    ):
        raise ValueError(
            f"{baseline.label} control fingerprint does not match its command"
        )
    if larger.control_fingerprint != _command_control_fingerprint(
        larger.command
    ):
        raise ValueError(
            f"{larger.label} control fingerprint does not match its command"
        )
    if baseline.control_fingerprint != larger.control_fingerprint:
        raise ValueError(
            "capacity ablation runs have different control fingerprint: "
            f"{baseline.label}={baseline.control_fingerprint}, "
            f"{larger.label}={larger.control_fingerprint}"
        )
    if baseline.architecture == larger.architecture:
        raise ValueError("capacity ablation architectures must differ")


def _consume_stream(
    stream,
    tail: deque[str],
    log_handle,
    lock: threading.Lock,
) -> None:
    if stream is None:
        return
    for line in iter(stream.readline, ""):
        stripped = line.rstrip("\r\n")
        tail.append(stripped)
        with lock:
            log_handle.write(stripped + "\n")
            log_handle.flush()
    stream.close()


def run_one(
    config: CapacityRunConfig,
) -> dict[str, object]:
    started = time.monotonic()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = config.output_dir / "run.log"
    log_handle = log_path.open("w", encoding="utf-8", buffering=1)
    log_lock = threading.Lock()
    process = subprocess.Popen(
        list(config.command),
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=1,
        creationflags=_CREATE_NO_WINDOW,
    )
    stdout_tail: deque[str] = deque(maxlen=50)
    stderr_tail: deque[str] = deque(maxlen=50)
    readers = [
        threading.Thread(
            target=_consume_stream,
            args=(process.stdout, stdout_tail, log_handle, log_lock),
            daemon=True,
        ),
        threading.Thread(
            target=_consume_stream,
            args=(process.stderr, stderr_tail, log_handle, log_lock),
            daemon=True,
        ),
    ]
    for reader in readers:
        reader.start()
    returncode = process.wait()
    for reader in readers:
        reader.join(timeout=2)
    log_handle.close()
    elapsed = time.monotonic() - started
    return {
        "label": config.label,
        "architecture": dict(config.architecture),
        "status": "success" if returncode == 0 else "failed",
        "returncode": returncode,
        "wall_seconds": elapsed,
        "log_path": str(log_path),
        "stdout_tail": "\n".join(stdout_tail),
        "stderr_tail": "\n".join(stderr_tail),
    }


def run_pair(
    baseline: CapacityRunConfig,
    larger: CapacityRunConfig,
    *,
    runner: Callable[[CapacityRunConfig], dict[str, object]] = run_one,
    post_runner: (
        Callable[[CapacityRunConfig, dict[str, object]], dict[str, object]]
        | None
    ) = None,
) -> dict[str, object]:
    validate_ablation_pair(baseline, larger)
    baseline_result = runner(baseline)
    if baseline_result.get("status") != "success":
        return {
            "baseline": baseline_result,
            "larger": {
                "label": larger.label,
                "status": "skipped",
                "skipped": True,
                "reason": "baseline run failed",
            },
        }
    if post_runner is not None:
        try:
            baseline_result["post_evaluation"] = post_runner(
                baseline,
                baseline_result,
            )
        except Exception as error:
            baseline_result["status"] = "failed"
            baseline_result["post_evaluation_error"] = str(error)
            return {
                "baseline": baseline_result,
                "larger": {
                    "label": larger.label,
                    "status": "skipped",
                    "skipped": True,
                    "reason": "baseline post-training evaluation failed",
                },
            }
    larger_result = runner(larger)
    if (
        larger_result.get("status") == "success"
        and post_runner is not None
    ):
        try:
            larger_result["post_evaluation"] = post_runner(
                larger,
                larger_result,
            )
        except Exception as error:
            larger_result["status"] = "failed"
            larger_result["post_evaluation_error"] = str(error)
    return {
        "baseline": baseline_result,
        "larger": larger_result,
    }


def evaluate_existing_pair(
    baseline: CapacityRunConfig,
    larger: CapacityRunConfig,
    *,
    post_runner: Callable[[CapacityRunConfig], dict[str, object]],
) -> dict[str, object]:
    """Evaluate completed run directories without starting training."""

    validate_ablation_pair(baseline, larger)
    results: dict[str, object] = {}
    for config in (baseline, larger):
        try:
            evaluation = post_runner(config)
            results[config.label] = {
                "label": config.label,
                "status": "success",
                "post_evaluation": evaluation,
            }
        except Exception as error:
            results[config.label] = {
                "label": config.label,
                "status": "failed",
                "post_evaluation_error": str(error),
            }
    return results


class _ValueLossRecorder:
    """Policy adapter that records actor value errors on fixed holdout games."""

    def __init__(self, agent, errors: list[float]) -> None:
        self.agent = agent
        self.policy = getattr(agent, "policy", agent)
        self.errors = errors
        self.values: list[float] = []

    def reset(self) -> None:
        self.values.clear()
        self.agent.reset()

    def act(self, observation, legal_actions):
        action = self.agent.act(observation, legal_actions)
        import torch

        from snapbot.ml.actions import SNAP_INDEX, action_index
        from snapbot.ml.tensorizer import encode_observation

        encoded = encode_observation(
            observation,
            vocab=self.policy.vocab,
            registry=self.policy.registry,
            profiles=self.policy.profiles,
        )
        mask = np.zeros(len(encoded["legal_mask"]), dtype=np.bool_)
        for legal_action in legal_actions:
            index = action_index(observation, legal_action)
            if index is not None and 0 <= index < len(mask):
                mask[index] = True
        if len(mask) > SNAP_INDEX:
            without_snap = mask.copy()
            without_snap[SNAP_INDEX] = False
            if bool(without_snap.any()):
                mask = without_snap
        if not mask.any():
            raise RuntimeError("holdout validation produced an empty legal mask")
        encoded["legal_mask"] = mask
        batch = {
            key: torch.as_tensor(value[None, ...], device=self.policy.device)
            for key, value in encoded.items()
        }
        with torch.no_grad():
            _logits, value = self.policy.model(batch)
        self.values.append(float(value[0].item()))
        return action

    def finish_match(self, result: Mapping[str, object], seat: int) -> None:
        winner = result.get("winner")
        cubes = float(result.get("cubes") or 0.0)
        target = (
            0.0
            if winner is None
            else cubes
            if int(winner) == seat
            else -cubes
        )
        self.errors.extend(
            (value - target) ** 2 for value in self.values
        )


def _holdout_evaluation_agent(
    model,
    *,
    registry,
    device: str,
    min_retreat_turn: int,
    allow_end_turn_with_play: bool,
):
    from snapbot.ml.policy_agent import SnapRetreatAgent

    return SnapRetreatAgent(
        model,
        registry=registry,
        device=device,
        deterministic=True,
        block_snap=True,
        min_retreat_turn=min_retreat_turn,
        allow_end_turn_with_play=allow_end_turn_with_play,
    )


def run_holdout_evaluation(
    config: CapacityRunConfig,
    *,
    split_name: str,
    seeds: Sequence[int],
    matches_per_seed: int,
    deck_path: Path,
    opponent_library_path: Path,
    project_root: Path,
    device: str,
    catalog_root: Path | None = None,
    min_retreat_turn: int = 5,
    min_snap_turn: int = 0,
    allow_end_turn_with_play: bool = False,
) -> dict[str, object]:
    """Evaluate one checkpoint on fixed holdout seeds and opponents."""

    from snapbot.catalog import CatalogStore
    from snapbot.cards import Registry
    from snapbot.knowledge.active_locations import active_location_ids
    from snapbot.ml.curriculum import CurriculumConfig, CurriculumStage
    from snapbot.ml.evaluate import play_match
    from snapbot.ml.league import League
    from snapbot.ml.model import SnapPolicy, resolve_device
    from snapbot.ml.opponent_library import OpponentLibrary
    from snapbot.ml.strong_guy_diagnostics import (
        aggregate_strong_guy_diagnostics,
    )

    if matches_per_seed < 1:
        raise ValueError("holdout matches per seed must be positive")
    if not seeds:
        raise ValueError(f"{split_name} holdout seeds are empty")
    checkpoint = _evaluation_checkpoint(config.output_dir)
    snapshot = CatalogStore(
        catalog_root or project_root / "data" / "catalog"
    ).load_current()
    if snapshot is None:
        raise RuntimeError("active catalogue snapshot is unavailable")
    registry = Registry.from_snapshot(snapshot)
    library = OpponentLibrary.load(opponent_library_path)
    materialized = League(
        model=object(),
        registry=registry,
        device=device,
    ).materialize_library_split(
        library,
        split_name,
        registry=registry,
        device=device,
    )
    if not materialized:
        raise RuntimeError(f"{split_name} split has no materialized opponents")
    deck_payload = json.loads(deck_path.read_text(encoding="utf-8"))
    deck = list(deck_payload["card_def_ids"])
    resolved_device = resolve_device(device)
    model = SnapPolicy.load(checkpoint).to(resolved_device).eval()
    location_pool = active_location_ids(registry)
    value_errors: list[float] = []
    outcomes: list[float] = []
    cubes: list[float] = []
    final_turn_rows: list[dict[str, float]] = []
    diagnostic_rows: list[dict[str, object]] = []
    group_rows: dict[str, list[dict[str, float]]] = {}
    for seed in seeds:
        for index in range(matches_per_seed):
            benchmark, benchmark_agent = materialized[
                index % len(materialized)
            ]
            seat = index % 2
            recorder = _ValueLossRecorder(
                _holdout_evaluation_agent(
                    model,
                    registry=registry,
                    device=resolved_device,
                    min_retreat_turn=min_retreat_turn,
                    allow_end_turn_with_play=allow_end_turn_with_play,
                ),
                value_errors,
            )
            curriculum = CurriculumConfig.for_stage(CurriculumStage.CUBE)
            match_seed = int(seed) * 1_000_003 + index
            if seat == 0:
                result = play_match(
                    recorder,
                    benchmark_agent,
                    deck0=deck,
                    deck1=benchmark.deck,
                    seed=match_seed,
                    registry=registry,
                    location_pool=location_pool,
                    curriculum=curriculum,
                    min_retreat_turn=min_retreat_turn,
                    min_snap_turn=min_snap_turn,
                    allow_end_turn_with_play=allow_end_turn_with_play,
                )
            else:
                result = play_match(
                    benchmark_agent,
                    recorder,
                    deck0=benchmark.deck,
                    deck1=deck,
                    seed=match_seed,
                    registry=registry,
                    location_pool=location_pool,
                    curriculum=curriculum,
                    min_retreat_turn=min_retreat_turn,
                    min_snap_turn=min_snap_turn,
                    allow_end_turn_with_play=allow_end_turn_with_play,
                )
            recorder.finish_match(result, seat)
            winner = result.get("winner")
            outcome = (
                0.5
                if winner is None
                else 1.0
                if int(winner) == seat
                else 0.0
            )
            signed_cubes = (
                0.0
                if winner is None
                else float(result.get("cubes") or 0.0)
                if int(winner) == seat
                else -float(result.get("cubes") or 0.0)
            )
            outcomes.append(outcome)
            cubes.append(signed_cubes)
            if int(result.get("turns", 0)) >= 6:
                final_turn_rows.append(
                    {
                        "outcome": outcome,
                        "cubes": signed_cubes,
                    }
                )
            group_rows.setdefault(benchmark.key, []).append(
                {
                    "outcome": outcome,
                    "cubes": signed_cubes,
                }
            )
            diagnostic_rows.append(
                {
                    "opponent_class": benchmark.key,
                    "location_triplet": result.get(
                        "location_triplet",
                        (),
                    ),
                    "strong_guy_diagnostics": result.get(
                        "strong_guy_diagnostics",
                        {},
                    ),
                }
            )
    diagnostics = aggregate_strong_guy_diagnostics(diagnostic_rows)
    payload: dict[str, object] = {
        "split": split_name,
        "checkpoint": str(checkpoint),
        "seeds": [int(seed) for seed in seeds],
        "matches_per_seed": matches_per_seed,
        "matches": len(outcomes),
        "candidate_win_rate": float(np.mean(outcomes)),
        "candidate_mean_cubes": float(np.mean(cubes)),
        "exam_subgroup": {
            "matches": len(outcomes),
            "candidate_win_rate": float(np.mean(outcomes)),
            "candidate_mean_cubes": float(np.mean(cubes)),
            "opponent_keys": sorted(group_rows),
        },
        "opponent_groups": {
            key: {
                "matches": len(rows),
                "candidate_win_rate": float(
                    np.mean([row["outcome"] for row in rows])
                ),
                "candidate_mean_cubes": float(
                    np.mean([row["cubes"] for row in rows])
                ),
            }
            for key, rows in sorted(group_rows.items())
        },
        "candidate_strong_guy_diagnostics": diagnostics,
        "final_turn_metrics": (
            {
                "matches": len(final_turn_rows),
                "minimum_turn": 6,
                "win_rate": float(
                    np.mean(
                        [row["outcome"] for row in final_turn_rows]
                    )
                ),
                "mean_cubes": float(
                    np.mean(
                        [row["cubes"] for row in final_turn_rows]
                    )
                ),
            }
            if final_turn_rows
            else None
        ),
        "value_loss": (
            float(np.mean(value_errors)) if value_errors else None
        ),
        "value_samples": len(value_errors),
        "value_loss_source": (
            "actor value MSE against signed terminal cubes on fixed "
            f"{split_name} seeds and opponents"
        ),
    }
    filename = "exam.json" if split_name == "exam" else "validation-loss.json"
    (config.output_dir / filename).write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
    return payload


def _evaluation_checkpoint(output_dir: Path) -> Path:
    for name in ("latest.pt", "stage-cube.pt"):
        candidate = output_dir / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"capacity run did not produce latest.pt or stage-cube.pt in "
        f"{output_dir}"
    )


def run_post_training_evaluations(
    config: CapacityRunConfig,
    *,
    deck_path: Path,
    opponent_library_path: Path,
    project_root: Path,
    device: str,
    catalog_root: Path,
    validation_matches: int,
    exam_matches: int,
) -> dict[str, object]:
    metrics = json.loads(
        (config.output_dir / "metrics.json").read_text(encoding="utf-8")
    )
    experiment = metrics.get("experiment") or {}
    validation_seed = int(experiment["validation_seed"])
    exam_seeds = tuple(int(seed) for seed in experiment["exam_seeds"])
    validation = run_holdout_evaluation(
        config,
        split_name="validation",
        seeds=(validation_seed,),
        matches_per_seed=validation_matches,
        deck_path=deck_path,
        opponent_library_path=opponent_library_path,
        project_root=project_root,
        device=device,
        catalog_root=catalog_root,
    )
    exam = run_holdout_evaluation(
        config,
        split_name="exam",
        seeds=exam_seeds,
        matches_per_seed=exam_matches,
        deck_path=deck_path,
        opponent_library_path=opponent_library_path,
        project_root=project_root,
        device=device,
        catalog_root=catalog_root,
    )
    return {
        "validation_loss": validation["value_loss"],
        "validation_matches": validation["matches"],
        "exam_win_rate": exam["candidate_win_rate"],
        "exam_mean_cubes": exam["candidate_mean_cubes"],
        "exam_matches": exam["matches"],
    }


def _input_cardinality() -> tuple[int, int]:
    from snapbot.ml.actions import CANDIDATE_COUNT
    from snapbot.ml.tensorizer import (
        CANDIDATE_FEATURES,
        GLOBAL_FEATURES,
        MAX_TOKENS,
        TOKEN_FEATURES,
    )

    tokens_per_sample = MAX_TOKENS + 1 + CANDIDATE_COUNT
    feature_values = (
        MAX_TOKENS * TOKEN_FEATURES
        + GLOBAL_FEATURES
        + CANDIDATE_COUNT * CANDIDATE_FEATURES
    )
    return tokens_per_sample, feature_values


def _last_history_item(payload: Mapping[str, object]) -> Mapping[str, object]:
    history = payload.get("history")
    if isinstance(history, list) and history and isinstance(history[-1], Mapping):
        return history[-1]
    return {}


def _weighted_history_metric(
    payload: Mapping[str, object],
    key: str,
) -> float | None:
    history = payload.get("history")
    if not isinstance(history, list) or not history:
        return None
    weighted = 0.0
    total_samples = 0
    for item in history:
        if not isinstance(item, Mapping):
            continue
        value = item.get(key)
        samples = int(item.get("samples") or 0)
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and samples > 0
        ):
            weighted += float(value) * samples
            total_samples += samples
    if total_samples:
        return weighted / total_samples
    value = history[-1].get(key) if isinstance(history[-1], Mapping) else None
    return (
        float(value)
        if isinstance(value, (int, float)) and not isinstance(value, bool)
        else None
    )


def _empty_summary(output_dir: Path) -> dict[str, object]:
    tokens_per_sample, feature_values = _input_cardinality()
    return {
        "output_dir": str(output_dir),
        "available": False,
        "learner_decisions": None,
        "evidence_eligible": None,
        "seconds": None,
        "wall_seconds": None,
        "win_rate": None,
        "mean_cubes": None,
        "exam_matches": None,
        "exam_seeds": None,
        "validation_value_loss": None,
        "validation_value_samples": None,
        "own_total_power": None,
        "decisions_per_second": None,
        "cost_seconds_per_1m_decisions": None,
        "tokens_per_sample": tokens_per_sample,
        "feature_values_per_sample": feature_values,
        "tokens_per_second": None,
        "gpu_memory_mb": None,
        "calibrated_subgroup": None,
        "exam_subgroup": None,
        "opponent_groups": None,
        "hostile_location_metrics": None,
        "final_turn_metrics": None,
    }


def summarize_run(
    output_dir: Path,
    *,
    run_result: Mapping[str, object] | None = None,
) -> dict[str, object]:
    metrics_path = output_dir / "metrics.json"
    if not metrics_path.is_file():
        summary = _empty_summary(output_dir)
        if run_result is not None:
            summary["gpu_memory_mb"] = run_result.get(
                "max_gpu_memory_mb"
            )
            summary["wall_seconds"] = run_result.get("wall_seconds")
        return summary
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    experiment = payload.get("experiment") or {}
    stage = payload.get("stage_gate") or {}
    stage_metrics = stage.get("metrics") or {}
    history_item = _last_history_item(payload)
    exam_path = output_dir / "exam.json"
    exam = (
        json.loads(exam_path.read_text(encoding="utf-8"))
        if exam_path.is_file()
        else {}
    )
    validation_path = output_dir / "validation-loss.json"
    validation = (
        json.loads(validation_path.read_text(encoding="utf-8"))
        if validation_path.is_file()
        else {}
    )
    calibrated = (
        dict(history_item["opponent_metrics"]["calibrated"])
        if isinstance(history_item.get("opponent_metrics"), Mapping)
        and isinstance(
            history_item["opponent_metrics"].get("calibrated"),
            Mapping,
        )
        else None
    )
    exam_subgroup = (
        dict(exam["exam_subgroup"])
        if isinstance(exam.get("exam_subgroup"), Mapping)
        else None
    )
    opponent_groups = (
        dict(exam["opponent_groups"])
        if isinstance(exam.get("opponent_groups"), Mapping)
        else None
    )
    diagnostics = exam.get(
        "candidate_strong_guy_diagnostics"
    ) or history_item.get("strong_guy_diagnostics") or {}
    hostile_locations = (
        diagnostics.get("by_location")
        if isinstance(diagnostics, Mapping)
        else None
    )
    fallback_tokens_per_sample, fallback_feature_values = _input_cardinality()
    history_tokens_per_sample = _weighted_history_metric(
        payload,
        "input_tokens_per_sample",
    )
    history_feature_values = _weighted_history_metric(
        payload,
        "input_feature_values_per_sample",
    )
    tokens_per_sample = (
        history_tokens_per_sample
        if history_tokens_per_sample is not None
        else fallback_tokens_per_sample
    )
    feature_values = (
        history_feature_values
        if history_feature_values is not None
        else fallback_feature_values
    )
    decisions = int(experiment.get("learner_decisions") or 0)
    if decisions <= 0:
        history = payload.get("history")
        if isinstance(history, list):
            decisions = sum(
                int(item.get("samples") or 0)
                for item in history
                if isinstance(item, Mapping)
            )
    seconds = float(payload.get("seconds") or 0.0)
    supervisor_seconds = _read_supervisor_wall_seconds(output_dir)
    effective_seconds = (
        supervisor_seconds
        if supervisor_seconds is not None
        else seconds
    )
    summary: dict[str, object] = {
        "output_dir": str(output_dir),
        "available": True,
        "learner_decisions": decisions,
        "evidence_eligible": experiment.get("evidence_eligible"),
        "seconds": seconds,
        "win_rate": exam.get("candidate_win_rate"),
        "mean_cubes": exam.get("candidate_mean_cubes"),
        "exam_matches": exam.get("matches"),
        "exam_seeds": exam.get("seeds"),
        "validation_value_loss": validation.get(
            "value_loss"
        ),
        "validation_value_samples": validation.get(
            "value_samples"
        ),
        "own_total_power": stage_metrics.get("own_total_power"),
        "decisions_per_second": (
            decisions / effective_seconds
            if effective_seconds
            else None
        ),
        "cost_seconds_per_1m_decisions": (
            (effective_seconds / decisions * 1_000_000)
            if decisions
            else None
        ),
        "tokens_per_sample": tokens_per_sample,
        "feature_values_per_sample": feature_values,
        "tokens_per_second": (
            decisions * tokens_per_sample / effective_seconds
            if effective_seconds
            else None
        ),
        "gpu_memory_mb": None,
        "calibrated_subgroup": calibrated,
        "exam_subgroup": exam_subgroup,
        "opponent_groups": opponent_groups,
        "hostile_location_metrics": (
            dict(hostile_locations)
            if isinstance(hostile_locations, Mapping)
            else None
        ),
        "final_turn_metrics": exam.get("final_turn_metrics"),
        "wall_seconds": effective_seconds,
    }
    gpu_memory = _read_gpu_memory(output_dir)
    if run_result is not None:
        summary["wall_seconds"] = run_result.get("wall_seconds")
    if gpu_memory is not None:
        summary["gpu_memory_mb"] = gpu_memory
    return summary


def _read_gpu_memory(output_dir: Path) -> float | None:
    values = []
    for profile_path in output_dir.glob("gpu-memory*.json"):
        try:
            payload = json.loads(profile_path.read_text(encoding="utf-8"))
            values.append(float(payload.get("max_allocated_mb", 0.0)))
        except (OSError, ValueError, TypeError):
            continue
    return max(values) if values else None


def _read_supervisor_wall_seconds(output_dir: Path) -> float | None:
    timing_path = output_dir / "supervisor-timings.jsonl"
    if not timing_path.is_file():
        return None
    total = 0.0
    found = False
    timing_text = timing_path.read_text(
        encoding="utf-8",
        errors="replace",
    ).replace("\x00", "\n")
    for line in timing_text.splitlines():
        try:
            payload = json.loads(line)
            wall_seconds = float(payload.get("wall_seconds", 0.0))
        except (ValueError, TypeError):
            continue
        if wall_seconds < 0:
            continue
        total += wall_seconds
        found = True
    return total if found else None


def active_vocabulary_size(catalog_root: Path | None = None) -> int:
    from snapbot.catalog import CatalogStore
    from snapbot.cards import default_registry
    from snapbot.ml.tensorizer import CardVocab

    catalog_root = catalog_root or (
        Path(__file__).resolve().parents[1] / "data" / "catalog"
    )
    snapshot = CatalogStore(catalog_root).load_current()
    registry = (
        default_registry().from_snapshot(snapshot)
        if snapshot is not None
        else default_registry()
    )
    return len(CardVocab(registry))


def build_ablation_report(
    baseline: CapacityRunConfig,
    larger: CapacityRunConfig,
    *,
    include_summaries: bool = False,
    catalog_root: Path | None = None,
) -> dict[str, object]:
    validate_ablation_pair(baseline, larger)
    vocab_size = active_vocabulary_size(catalog_root)
    report: dict[str, object] = {
        "baseline": asdict(baseline),
        "larger": asdict(larger),
        "resume_checkpoint": str(_resume_checkpoint(baseline.command)),
        "resume_checkpoint_sha256": _resume_checkpoint_sha256(
            baseline.command
        ),
        "initialization_note": (
            "Both architectures resume from the same cube-stage checkpoint. "
            "The larger model can load only compatible parameter tensors, so "
            "this ablation has a known initialization asymmetry and cannot "
            "promote a model by itself."
        ),
        "baseline_parameters": model_parameter_count(
            vocab_size=vocab_size,
            **baseline.architecture,
        ),
        "larger_parameters": model_parameter_count(
            vocab_size=vocab_size,
            **larger.architecture,
        ),
    }
    if include_summaries:
        report["baseline_summary"] = summarize_run(baseline.output_dir)
        report["larger_summary"] = summarize_run(larger.output_dir)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the controlled Strong Guy model-capacity ablation."
    )
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--deck", default="runs/strong-guy.deck.json")
    parser.add_argument(
        "--opponent-library",
        default="configs/opponent-libraries/active-models-v1.json",
    )
    parser.add_argument("--catalog-root", default="data/catalog")
    parser.add_argument("--matches-per-update", type=int)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--parallel-envs", type=int)
    parser.add_argument("--parallel-rollout-workers", type=int)
    parser.add_argument("--eval-every", type=int)
    parser.add_argument("--eval-matches", type=int)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--validation-seed", type=int)
    parser.add_argument(
        "--resume-checkpoint",
        default=(
            "runs/models/archive/strong-guy-no-snap-20261209/"
            "stage-cube.pt"
        ),
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--critic-device")
    parser.add_argument("--opponent-device")
    parser.add_argument(
        "--validation-loss-matches",
        type=int,
        default=1000,
        help="fixed validation matches used to measure actor value loss",
    )
    parser.add_argument(
        "--exam-matches",
        type=int,
        default=1000,
        help="matches per held-out exam seed after each training run",
    )
    parser.add_argument("--report", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument(
        "--evaluate-existing",
        action="store_true",
        help="run validation and exam against existing baseline/larger outputs",
    )
    args = parser.parse_args(argv)
    if sum((args.dry_run, args.run, args.evaluate_existing)) > 1:
        parser.error(
            "--dry-run, --run, and --evaluate-existing are mutually exclusive"
        )

    project_root = Path(__file__).resolve().parents[1]
    output_root = args.output_root or (
        project_root / "runs" / "capacity-ablation"
    )
    baseline, larger = build_capacity_runs(
        output_root=output_root,
        deck=args.deck,
        opponent_library=args.opponent_library,
        catalog_root=args.catalog_root,
        matches_per_update=args.matches_per_update,
        updates=args.updates,
        parallel_envs=args.parallel_envs,
        parallel_rollout_workers=args.parallel_rollout_workers,
        eval_every=args.eval_every,
        eval_matches=args.eval_matches,
        seed=args.seed,
        validation_seed=args.validation_seed,
        resume_checkpoint=args.resume_checkpoint,
        device=args.device,
        critic_device=args.critic_device,
        opponent_device=args.opponent_device,
    )
    validate_ablation_pair(baseline, larger)

    if args.dry_run or args.run:
        for run in (baseline, larger):
            print(" ".join(run.command))
    if args.run or args.evaluate_existing:
        def post_runner(
            config: CapacityRunConfig,
            _result: Mapping[str, object] | None = None,
        ) -> dict[str, object]:
            return run_post_training_evaluations(
                config,
                deck_path=project_root / args.deck,
                opponent_library_path=(
                    project_root / args.opponent_library
                ),
                project_root=project_root,
                device=args.device,
                catalog_root=project_root / args.catalog_root,
                validation_matches=args.validation_loss_matches,
                exam_matches=args.exam_matches,
            )

    if args.evaluate_existing:
        results = evaluate_existing_pair(
            baseline,
            larger,
            post_runner=post_runner,
        )
        report = build_ablation_report(
            baseline,
            larger,
            include_summaries=True,
            catalog_root=project_root / args.catalog_root,
        )
        report["execution"] = results
        report["baseline_summary"] = summarize_run(
            baseline.output_dir,
            run_result=results["baseline"],
        )
        report["larger_summary"] = summarize_run(
            larger.output_dir,
            run_result=results["larger"],
        )
    elif args.run:
        results = run_pair(
            baseline,
            larger,
            post_runner=post_runner,
        )
        report = build_ablation_report(
            baseline,
            larger,
            include_summaries=True,
            catalog_root=project_root / args.catalog_root,
        )
        report["execution"] = results
        report["baseline_summary"] = summarize_run(
            baseline.output_dir,
            run_result=results["baseline"],
        )
        larger_result = results.get("larger")
        report["larger_summary"] = (
            summarize_run(
                larger.output_dir,
                run_result=larger_result,
            )
            if isinstance(larger_result, Mapping)
            else _empty_summary(larger.output_dir)
        )
    else:
        report = build_ablation_report(
            baseline,
            larger,
            catalog_root=project_root / args.catalog_root,
        )

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
    else:
        print(json.dumps(report, indent=2, default=str))
    if args.run or args.evaluate_existing:
        if any(
            not isinstance(result, Mapping)
            or result.get("status") != "success"
            for result in results.values()
        ):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
