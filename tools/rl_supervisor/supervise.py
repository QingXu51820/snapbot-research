#!/usr/bin/env python3
"""Recommend bounded MARVEL SNAP training controls from persisted metrics."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence


SCRIPT_DIR = Path(__file__).resolve().parent
SKILL_DIR = SCRIPT_DIR.parent
DEFAULT_POLICY = SKILL_DIR / "assets" / "supervision.json"


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _entries(document: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    history = document.get("history")
    if not isinstance(history, list):
        return []
    return [entry for entry in history if isinstance(entry, Mapping)]


def _eval_points(
    entries: Sequence[Mapping[str, Any]],
) -> list[dict[str, float | int]]:
    points: list[dict[str, float | int]] = []
    for entry in entries:
        evaluation = _mapping(entry.get("eval_vs_greedy"))
        win_rate = _number(evaluation.get("win_rate"))
        matches = _number(evaluation.get("matches"))
        if win_rate is None or matches is None or matches <= 0:
            continue
        mean_cubes = _number(evaluation.get("mean_cubes"))
        if mean_cubes is None:
            mean_cubes = 0.0
        points.append(
            {
                "update": int(_number(entry.get("update")) or len(points) + 1),
                "matches": int(matches),
                "win_rate": win_rate,
                "mean_cubes": mean_cubes,
                "draws": int(_number(evaluation.get("draws")) or 0),
                "avg_loss_cubes": _number(evaluation.get("avg_loss_cubes")) or 0.0,
            }
        )
    return points


def _values(
    entries: Sequence[Mapping[str, Any]],
    key: str,
) -> list[float]:
    values: list[float] = []
    for entry in entries:
        value = _number(entry.get(key))
        if value is not None:
            values.append(value)
    return values


def _median(values: Sequence[float]) -> float | None:
    return float(statistics.median(values)) if values else None


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def _rounded(value: float) -> float:
    return float(f"{value:.12g}")


def _policy(document: Mapping[str, Any], fallback: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(fallback)
    for key, value in document.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = {**merged[key], **value}
        else:
            merged[key] = value
    return merged


def _best(points: Sequence[Mapping[str, float | int]]) -> Mapping[str, float | int]:
    return max(points, key=lambda point: (point["win_rate"], point["mean_cubes"]))


def _result(
    decision: str,
    risk: str,
    summary: str,
    *,
    evidence: Mapping[str, Any],
    adjustments: Mapping[str, Any] | None = None,
    next_flags: Sequence[str] | None = None,
    checkpoint: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "decision": decision,
        "risk": risk,
        "summary": summary,
        "evidence": dict(evidence),
        "adjustments": dict(adjustments or {}),
        "next_flags": list(next_flags or []),
        "checkpoint": dict(checkpoint or {}),
        "boundaries": [
            "reward function",
            "action space",
            "network architecture",
            "card rules",
            "opponent-pool definition",
            "live safety envelope",
            "promotion gate",
        ],
    }


def analyze(
    document: Mapping[str, Any],
    *,
    policy_document: Mapping[str, Any] | None = None,
    current_lr: float = 1e-4,
    matches_per_update: int = 32,
    epochs: int = 4,
    exploration: float = 0.15,
    eval_matches: int = 40,
) -> dict[str, Any]:
    policy = _policy(policy_document or {}, json.loads(DEFAULT_POLICY.read_text("utf-8")))
    entries = _entries(document)
    if not entries:
        return _result(
            "stop_for_diagnosis",
            "high",
            "metrics.json 中没有可用的训练历史。",
            evidence={"history_entries": 0},
        )

    latest = entries[-1]
    samples = _number(latest.get("samples"))
    eval_points = _eval_points(entries)
    window = max(1, int(policy.get("window", 3)))
    recent = entries[-window:]
    recent_samples = [_number(entry.get("samples")) for entry in recent]
    recent_train_cube = [
        value for value in _values(recent, "train_cube_ev") if value is not None
    ]
    recent_train_cube_positive = (
        _median(recent_train_cube) is not None
        and float(_median(recent_train_cube)) > 0.0
    )

    evidence: dict[str, Any] = {
        "updates": len(entries),
        "latest_update": latest.get("update", len(entries)),
        "latest_samples": samples,
        "evaluation_points": len(eval_points),
        "recent_train_cube_ev_median": _median(recent_train_cube),
        "recent_missing_samples": sum(
            value is None or value <= 0 for value in recent_samples
        ),
    }
    repeated_errors = sum(bool(entry.get("error")) for entry in recent)
    evidence["recent_error_entries"] = repeated_errors

    if samples is None or samples <= 0:
        return _result(
            "stop_for_diagnosis",
            "high",
            "最新更新没有产生可训练样本，继续训练不会改善模型。",
            evidence=evidence,
        )

    if repeated_errors >= 2:
        return _result(
            "stop_for_diagnosis",
            "high",
            "最近的在线学习记录连续出现错误，停止更新并保留现场。",
            evidence=evidence,
        )

    minimum_eval_points = max(2, int(policy.get("minimum_eval_points", 2)))
    if len(eval_points) < minimum_eval_points:
        return _result(
            "collect_more_data",
            "watch",
            "可比较的固定对手评估不足，暂不根据训练波动自动调参。",
            evidence=evidence,
            next_flags=[
                "--eval-matches",
                str(max(eval_matches, int(policy["bounds"]["eval_matches_min"]))),
            ],
        )

    latest_eval = eval_points[-1]
    previous = eval_points[:-1]
    previous_best = _best(previous)
    evidence.update(
        {
            "latest_eval_update": latest_eval["update"],
            "latest_eval_matches": latest_eval["matches"],
            "latest_eval_win_rate": latest_eval["win_rate"],
            "latest_eval_mean_cubes": latest_eval["mean_cubes"],
            "previous_best_eval_update": previous_best["update"],
            "previous_best_eval_win_rate": previous_best["win_rate"],
            "previous_best_eval_mean_cubes": previous_best["mean_cubes"],
        }
    )

    rollback = _mapping(policy.get("rollback"))
    min_rollback_matches = int(rollback.get("minimum_eval_matches", 20))
    if (
        latest_eval["matches"] >= min_rollback_matches
        and (
            latest_eval["win_rate"]
            <= previous_best["win_rate"]
            - float(rollback.get("win_rate_drop", 0.15))
            or latest_eval["mean_cubes"]
            <= previous_best["mean_cubes"]
            - float(rollback.get("mean_cubes_drop", 0.75))
        )
    ):
        return _result(
            "rollback",
            "high",
            "最新固定对手评估明显低于此前最佳点，先回到已评估较好的检查点。",
            evidence=evidence,
            adjustments={
                "evaluation_matches": max(
                    int(eval_matches),
                    min(80, int(policy["bounds"]["eval_matches_max"])),
                )
            },
            next_flags=[
                "--eval-matches",
                str(
                    max(
                        int(eval_matches),
                        min(80, int(policy["bounds"]["eval_matches_max"])),
                    )
                ),
            ],
            checkpoint={
                "rollback_update": previous_best["update"],
                "strategy": "resume from the checkpoint nearest the best evaluated update, then re-evaluate before updating",
            },
        )

    entropy_values = _values(entries, "entropy")
    value_values = _values(entries, "value_loss")
    entropy_baseline = _median(entropy_values[:window])
    entropy_recent = _median(entropy_values[-window:])
    value_baseline = _median(value_values[:window])
    value_recent = _median(value_values[-window:])
    evidence.update(
        {
            "entropy_baseline_median": entropy_baseline,
            "entropy_recent_median": entropy_recent,
            "value_loss_baseline_median": value_baseline,
            "value_loss_recent_median": value_recent,
        }
    )

    bounds = _mapping(policy.get("bounds"))
    value_spike = _mapping(policy.get("value_loss_spike"))
    if (
        value_baseline is not None
        and value_baseline > 0
        and value_recent is not None
        and value_recent
        > value_baseline * float(value_spike.get("baseline_ratio", 3.0))
        and not recent_train_cube_positive
    ):
        return _result(
            "stop_for_diagnosis",
            "high",
            "value loss 持续显著升高且近期 cube EV 不强，先调查优化器或标签质量。",
            evidence=evidence,
        )

    collapse = _mapping(policy.get("entropy_collapse"))
    if (
        entropy_baseline is not None
        and entropy_baseline > 0
        and entropy_recent is not None
        and entropy_recent
        < entropy_baseline * float(collapse.get("baseline_ratio", 0.35))
    ):
        next_exploration = _clamp(
            exploration + float(collapse.get("exploration_add", 0.05)),
            0.0,
            float(bounds.get("exploration_max", 0.3)),
        )
        return _result(
            "increase_exploration",
            "watch",
            "策略熵持续偏低，下一轮提高显式探索率而不是直接改奖励。",
            evidence=evidence,
            adjustments={"exploration": _rounded(next_exploration)},
            next_flags=["--exploration", f"{next_exploration:.3g}"],
        )

    stagnant_policy = _mapping(policy.get("stagnation"))
    recent_evals = eval_points[-window:]
    flat_win = (
        max(point["win_rate"] for point in recent_evals)
        - min(point["win_rate"] for point in recent_evals)
        <= float(stagnant_policy.get("win_rate_band", 0.05))
    )
    flat_cubes = (
        max(point["mean_cubes"] for point in recent_evals)
        - min(point["mean_cubes"] for point in recent_evals)
        <= float(stagnant_policy.get("mean_cubes_band", 0.25))
    )
    if (
        len(recent_evals) >= window
        and flat_win
        and flat_cubes
        and not recent_train_cube_positive
    ):
        scale = _clamp(
            float(stagnant_policy.get("learning_rate_scale", 0.5)),
            float(bounds.get("learning_rate_scale_min", 0.25)),
            float(bounds.get("learning_rate_scale_max", 2.0)),
        )
        next_lr = _clamp(
            current_lr * scale,
            float(bounds.get("learning_rate_min", 1e-6)),
            float(bounds.get("learning_rate_max", 1e-3)),
        )
        next_matches = int(
            round(
                _clamp(
                    matches_per_update
                    * float(stagnant_policy.get("matches_scale", 1.5)),
                    float(bounds.get("matches_min", 8)),
                    float(bounds.get("matches_max", 256)),
                )
            )
        )
        next_eval_matches = int(
            round(
                _clamp(
                    eval_matches
                    * float(stagnant_policy.get("eval_matches_scale", 2.0)),
                    float(bounds.get("eval_matches_min", 20)),
                    float(bounds.get("eval_matches_max", 400)),
                )
            )
        )
        return _result(
            "reduce_learning_rate",
            "watch",
            "固定对手评估停滞且近期训练 cube EV 不占优，降低步长并扩大更新和评估样本。",
            evidence=evidence,
            adjustments={
                "learning_rate": _rounded(next_lr),
                "matches_per_update": next_matches,
                "evaluation_matches": next_eval_matches,
            },
            next_flags=[
                "--lr",
                f"{next_lr:.3g}",
                "--matches",
                str(next_matches),
                "--eval-matches",
                str(next_eval_matches),
            ],
        )

    acceptance = _mapping(policy.get("acceptance"))
    accepted = (
        latest_eval["win_rate"] >= float(acceptance.get("win_rate", 0.5))
        and latest_eval["mean_cubes"] > float(acceptance.get("mean_cubes", 0.0))
        and latest_eval["matches"]
        >= int(acceptance.get("minimum_eval_matches", 100))
    )
    better = (
        latest_eval["win_rate"] > previous_best["win_rate"] + 0.02
        or (
            latest_eval["win_rate"] >= previous_best["win_rate"] - 0.02
            and latest_eval["mean_cubes"] > previous_best["mean_cubes"] + 0.2
        )
    )
    if accepted or better:
        return _result(
            "continue",
            "low",
            (
                "最新评估通过候选门槛，可保留并继续较小步长训练。"
                if accepted
                else "最新评估优于此前最佳点，保留当前配置继续收集证据。"
            ),
            evidence=evidence,
            checkpoint={
                "candidate_update": latest_eval["update"],
                "accepted": accepted,
                "strategy": "copy the matching checkpoint only after the evaluation gate and tests pass",
            },
        )

    return _result(
        "continue",
        "low",
        "当前证据没有触发回退、停止或调参条件，继续训练并等待下一评估点。",
        evidence=evidence,
        next_flags=[
            "--epochs",
            str(max(1, epochs)),
            "--eval-matches",
            str(max(eval_matches, int(bounds.get("eval_matches_min", 20)))),
        ],
    )


def _load_json(path: Path) -> Mapping[str, Any]:
    payload = json.loads(path.read_text("utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"expected a JSON object in {path}")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(
        description="Recommend bounded controls for a MARVEL SNAP learning run."
    )
    parser.add_argument("--metrics", required=True, type=Path)
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--current-lr", type=float, default=1e-4)
    parser.add_argument("--matches", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--exploration", type=float, default=0.15)
    parser.add_argument("--eval-matches", type=int, default=40)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    try:
        metrics = _load_json(args.metrics)
        policy = _load_json(args.policy)
        result = analyze(
            metrics,
            policy_document=policy,
            current_lr=args.current_lr,
            matches_per_update=args.matches,
            epochs=args.epochs,
            exploration=args.exploration,
            eval_matches=args.eval_matches,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"supervision failed: {exc}", file=sys.stderr)
        return 2

    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(rendered + "\n", encoding="utf-8")
        temporary.replace(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
