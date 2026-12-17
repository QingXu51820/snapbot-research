from __future__ import annotations

import pytest
import torch

from snapbot.ml import ppo
from snapbot.ml.ppo import (
    PPOConfig,
    atomic_torch_save,
    atomic_write_text,
    train_ppo,
)


def test_training_only_tracks_best_and_latest_by_default() -> None:
    config = PPOConfig()

    assert config.snapshot_every == 0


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
