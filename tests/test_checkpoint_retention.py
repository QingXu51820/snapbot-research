from __future__ import annotations

import pytest
import torch

from snapbot.ml import ppo
from snapbot.ml.ppo import (
    PPOConfig,
    _is_better_score,
    _restored_best_score,
    atomic_torch_save,
    atomic_write_text,
    build_metrics_monitor_snapshot,
    train_ppo,
)


def test_training_only_tracks_best_and_latest_by_default() -> None:
    config = PPOConfig()

    assert config.snapshot_every == 0


def test_resume_keeps_historical_best_threshold() -> None:
    historical = (0.386, 0.6717, -137.0)

    restored = _restored_best_score(
        {
            "best_score": (0.369, 0.6667, -137.0),
            "history": [
                {
                    "eval_vs_greedy": {
                        "mean_cubes": historical[0],
                        "win_rate": historical[1],
                        "retreats": -historical[2],
                    }
                }
            ],
        },
        reset_history=False,
    )

    assert restored == historical
    assert not _is_better_score((0.369, 0.6667, -137.0), restored)
    assert _is_better_score((0.390, 0.6700, -130.0), restored)
    assert (
        _restored_best_score(
            {"best_score": historical},
            reset_history=True,
        )
        is None
    )


def test_best_score_history_floor_ignores_pre_rebase_evaluations() -> None:
    payload = {
        "best_score": None,
        "history": [
            {
                "update": 1120,
                "eval_vs_greedy": {
                    "mean_cubes": 1.2,
                    "win_rate": 0.8,
                    "retreats": 5,
                },
            },
            {
                "update": 1200,
                "eval_vs_greedy": {
                    "mean_cubes": 0.4,
                    "win_rate": 0.7,
                    "retreats": 20,
                },
            },
        ],
    }

    restored = _restored_best_score(
        payload,
        reset_history=False,
        history_start_update=1160,
    )

    assert restored == (0.4, 0.7, -20.0)
    assert not _is_better_score((0.4, 0.7, -20.0), restored)
    assert _is_better_score((0.5, 0.7, -20.0), restored)
    assert (
        _restored_best_score(
            payload,
            reset_history=False,
            history_start_update=1201,
        )
        is None
    )


def test_training_rejects_invalid_checkpoint_frequency(tmp_path) -> None:
    with pytest.raises(ValueError, match="snapshot_every cannot be negative"):
        train_ppo(
            config=PPOConfig(snapshot_every=-1),
            output_dir=tmp_path,
        )


def test_atomic_checkpoint_preserves_previous_file_on_failed_write(
    tmp_path,
    monkeypatch,
) -> None:
    path = tmp_path / "latest.pt"
    path.write_bytes(b"previous")

    def fail_after_partial_write(payload, handle):
        handle.write(b"partial")
        raise RuntimeError("disk write failed")

    monkeypatch.setattr(ppo.torch, "save", fail_after_partial_write)

    with pytest.raises(RuntimeError, match="disk write failed"):
        atomic_torch_save({"payload": True}, path)

    assert path.read_bytes() == b"previous"


def test_atomic_checkpoint_round_trips_payload(tmp_path) -> None:
    path = tmp_path / "latest.pt"

    atomic_torch_save({"value": torch.tensor([1, 2, 3])}, path)

    payload = torch.load(path, weights_only=False)
    assert payload["value"].tolist() == [1, 2, 3]


def test_atomic_text_preserves_previous_file_on_failed_sync(
    tmp_path,
    monkeypatch,
) -> None:
    path = tmp_path / "metrics.json"
    path.write_text("previous", encoding="utf-8")

    def fail_sync(_descriptor: int) -> None:
        raise OSError("disk sync failed")

    monkeypatch.setattr(ppo.os, "fsync", fail_sync)

    with pytest.raises(OSError, match="disk sync failed"):
        atomic_write_text(path, '{"updates": 2}')

    assert path.read_text(encoding="utf-8") == "previous"
    assert not list(tmp_path.glob(".metrics.json.tmp-*"))


def test_atomic_text_round_trips_payload(tmp_path) -> None:
    path = tmp_path / "metrics.json"

    atomic_write_text(path, '{"updates": 2}')

    assert path.read_text(encoding="utf-8") == '{"updates": 2}'


def test_atomic_text_retries_permission_error(
    tmp_path,
    monkeypatch,
) -> None:
    path = tmp_path / "metrics.json"
    original_replace = ppo.os.replace
    calls = 0

    def flaky_replace(source, target):
        nonlocal calls
        calls += 1
        if calls < 3:
            raise PermissionError("reader holds metrics.json")
        return original_replace(source, target)

    monkeypatch.setattr(ppo.os, "replace", flaky_replace)
    monkeypatch.setattr(ppo.time, "sleep", lambda _seconds: None)

    atomic_write_text(
        path,
        '{"updates": 3}',
        replace_timeout_seconds=1.0,
        replace_retry_delay=0.01,
    )

    assert calls == 3
    assert path.read_text(encoding="utf-8") == '{"updates": 3}'
    assert not list(tmp_path.glob(".metrics.json.tmp-*"))


def test_atomic_text_cleans_up_after_replace_timeout(
    tmp_path,
    monkeypatch,
) -> None:
    path = tmp_path / "metrics.json"
    path.write_text("previous", encoding="utf-8")

    def locked_replace(_source, _target):
        raise PermissionError("reader still holds metrics.json")

    monkeypatch.setattr(ppo.os, "replace", locked_replace)

    with pytest.raises(PermissionError):
        atomic_write_text(
            path,
            '{"updates": 4}',
            replace_timeout_seconds=0,
        )

    assert path.read_text(encoding="utf-8") == "previous"
    assert not list(tmp_path.glob(".metrics.json.tmp-*"))


def test_metrics_monitor_snapshot_is_compact_and_complete() -> None:
    history = [
        {
            "update": 1,
            "matches": 128,
            "samples": 1000,
            "policy_loss": 0.1,
            "entropy": 0.5,
            "large_diagnostic": {"rows": [1, 2, 3]},
        },
        {
            "update": 2,
            "matches": 64,
            "samples": 500,
            "policy_loss": -0.1,
            "entropy": 0.4,
            "gradient_norm": 9.0,
            "approx_kl": 0.002,
            "clip_frac": 0.03,
            "learning_rate": 1e-5,
            "train_win_rate": 0.6,
            "train_cube_ev": 0.2,
            "train_snaps": 12,
            "train_snap_rate": 0.1875,
            "train_retreats": 5,
            "gate": {
                "update": 2,
                "promoted": False,
                "pure": {
                    "report": {
                        "matches": 1000,
                        "candidate_win_rate": 0.7,
                        "candidate_mean_cubes": 0.5,
                        "champion_win_rate": 0.68,
                        "champion_mean_cubes": 0.4,
                        "gain": 0.02,
                        "gain_ci95": [0.01, 0.03],
                    },
                    "decision": {
                        "accepted": False,
                        "reason": "behavior_regression",
                        "behavior_blockers": ["one", "two"],
                    },
                },
            },
        },
    ]

    snapshot = build_metrics_monitor_snapshot(history, seconds=123.456)

    assert snapshot["updates"] == 2
    assert snapshot["matches"] == 192
    assert snapshot["learner_decisions"] == 1500
    assert snapshot["seconds"] == 123.46
    assert len(snapshot["recent"]) == 2
    assert "large_diagnostic" not in snapshot["recent"][0]
    assert snapshot["recent"][-1]["approx_kl"] == 0.002
    assert snapshot["recent"][-1]["train_snaps"] == 12
    assert snapshot["recent"][-1]["train_snap_rate"] == 0.1875
    assert snapshot["last_evaluation"] == {
        "update": 2,
        "promoted": False,
        "pure": {
            "accepted": False,
            "reason": "behavior_regression",
            "matches": 1000,
            "candidate_win_rate": 0.7,
            "candidate_mean_cubes": 0.5,
            "champion_win_rate": 0.68,
            "champion_mean_cubes": 0.4,
            "gain": 0.02,
            "gain_ci95": [0.01, 0.03],
            "behavior_blockers": 2,
        },
    }
