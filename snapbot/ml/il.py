"""Behaviour cloning over engine-expert or recorded human samples."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from snapbot.ml.actions import CANDIDATE_COUNT
from snapbot.ml.dataset import KEYS, SampleSet
from snapbot.ml.model import ModelConfig, SnapPolicy, TORCH_AVAILABLE, masked_log_softmax

if TORCH_AVAILABLE:  # pragma: no branch
    import torch


@dataclass
class ILConfig:
    epochs: int = 5
    batch_size: int = 128
    lr: float = 3e-4
    val_fraction: float = 0.1
    seed: int = 0
    device: str = "cpu"
    d_model: int = 128
    layers: int = 4
    heads: int = 4


def _batch(arrays: dict[str, np.ndarray], indices: np.ndarray, device: str) -> dict[str, Any]:
    return {
        key: torch.as_tensor(arrays[key][indices], device=device)
        for key in KEYS
    }


def train_il(
    dataset: SampleSet,
    *,
    vocab_size: int,
    config: ILConfig | None = None,
    output_dir: Path | None = None,
    resume: Path | None = None,
) -> dict[str, Any]:
    if not TORCH_AVAILABLE:  # pragma: no cover
        raise RuntimeError("torch is not installed; install torch to train")
    config = config or ILConfig()
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    total = len(dataset)
    if total == 0:
        raise ValueError("empty dataset")
    order = rng.permutation(total)
    val_count = max(1, int(total * config.val_fraction))
    val_idx, train_idx = order[:val_count], order[val_count:]

    model = SnapPolicy(
        ModelConfig(vocab_size=vocab_size, d_model=config.d_model, layers=config.layers, heads=config.heads)
    ).to(config.device)
    if resume is not None:
        model.load_state_dict(torch.load(resume, map_location=config.device, weights_only=False)["state_dict"])
    optimiser = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=1e-4)

    history: list[dict[str, Any]] = []
    best_accuracy = -1.0
    output_dir = Path(output_dir) if output_dir else None
    started = time.time()
    for epoch in range(config.epochs):
        model.train()
        shuffled = rng.permutation(train_idx)
        losses = []
        for start in range(0, len(shuffled), config.batch_size):
            indices = shuffled[start : start + config.batch_size]
            batch = _batch(dataset.arrays, indices, config.device)
            actions = torch.as_tensor(dataset.actions[indices], device=config.device)
            logits, _value = model(batch)
            log_probs = masked_log_softmax(logits, batch["legal_mask"])
            loss = -log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1).mean()
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            losses.append(float(loss.item()))
        metrics = evaluate_il(model, dataset, val_idx, config)
        metrics["epoch"] = epoch
        metrics["train_loss"] = float(np.mean(losses)) if losses else 0.0
        history.append(metrics)
        if output_dir is not None and metrics["top1"] >= best_accuracy:
            best_accuracy = metrics["top1"]
            model.save(output_dir / "best.pt")
        print(
            f"epoch {epoch}: train_loss={metrics['train_loss']:.4f} "
            f"val_top1={metrics['top1']:.3f} val_top3={metrics['top3']:.3f}"
        )
    result = {
        "samples": total,
        "train_samples": int(len(train_idx)),
        "val_samples": int(val_count),
        "history": history,
        "best_top1": best_accuracy,
        "seconds": round(time.time() - started, 2),
        "config": config.__dict__,
    }
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        model.save(output_dir / "last.pt")
        (output_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def evaluate_il(model, dataset: SampleSet, indices: np.ndarray, config: ILConfig) -> dict[str, float]:
    model.eval()
    top1 = top3 = total = 0
    losses = []
    with torch.no_grad():
        for start in range(0, len(indices), config.batch_size):
            batch_indices = indices[start : start + config.batch_size]
            batch = _batch(dataset.arrays, batch_indices, config.device)
            actions = torch.as_tensor(dataset.actions[batch_indices], device=config.device)
            logits, _value = model(batch)
            log_probs = masked_log_softmax(logits, batch["legal_mask"])
            loss = -log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1).mean()
            losses.append(float(loss.item()))
            ranked = log_probs.topk(min(3, CANDIDATE_COUNT), dim=-1).indices
            top1 += int((ranked[:, 0] == actions).sum().item())
            top3 += int((ranked == actions.unsqueeze(-1)).any(dim=-1).sum().item())
            total += int(actions.shape[0])
    return {
        "top1": top1 / max(1, total),
        "top3": top3 / max(1, total),
        "loss": float(np.mean(losses)) if losses else 0.0,
    }
