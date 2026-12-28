"""Behaviour cloning over engine-expert or recorded human samples."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from snapbot.ml.actions import SNAP_INDEX
from snapbot.ml.dataset import KEYS, SampleSet
from snapbot.ml.model import ModelConfig, SnapPolicy, TORCH_AVAILABLE, masked_log_softmax
from snapbot.ml.tensorizer import CardVocab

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
    block_snap: bool = False


def _batch(arrays: dict[str, np.ndarray], indices: np.ndarray, device: str) -> dict[str, Any]:
    return {
        key: torch.as_tensor(arrays[key][indices], device=device)
        for key in KEYS
    }


def split_indices(
    total: int,
    *,
    groups: np.ndarray | None,
    val_fraction: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Hold out complete matches when group ids exist."""

    val_count = max(1, int(total * val_fraction))
    if groups is None or len(groups) != total:
        order = rng.permutation(total)
        return order[val_count:], order[:val_count]
    unique = rng.permutation(np.unique(groups.astype(str)))
    if len(unique) < 2:
        order = rng.permutation(total)
        return order[val_count:], order[:val_count]
    validation_groups: list[str] = []
    selected = 0
    for group in unique:
        validation_groups.append(str(group))
        selected += int((groups.astype(str) == str(group)).sum())
        if selected >= val_count:
            break
    mask = np.isin(groups.astype(str), validation_groups)
    train_idx = np.flatnonzero(~mask)
    val_idx = np.flatnonzero(mask)
    if not len(train_idx) or not len(val_idx):
        order = rng.permutation(total)
        return order[val_count:], order[:val_count]
    return train_idx, val_idx


def train_il(
    dataset: SampleSet,
    *,
    vocab_size: int,
    vocab: CardVocab | None = None,
    config: ILConfig | None = None,
    output_dir: Path | None = None,
    resume: Path | None = None,
) -> dict[str, Any]:
    if not TORCH_AVAILABLE:  # pragma: no cover
        raise RuntimeError("torch is not installed; install torch to train")
    config = config or ILConfig()
    if vocab is not None and len(vocab) != vocab_size:
        raise ValueError(
            "training vocabulary size does not match model input width"
        )
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    total = len(dataset)
    if total == 0:
        raise ValueError("empty dataset")
    if (
        config.block_snap
        and dataset.arrays["legal_mask"].shape[1] > SNAP_INDEX
    ):
        arrays = {
            key: value
            for key, value in dataset.arrays.items()
        }
        arrays["legal_mask"] = arrays["legal_mask"].copy()
        arrays["legal_mask"][:, SNAP_INDEX] = False
        dataset = SampleSet(
            arrays=arrays,
            actions=dataset.actions,
            rewards=dataset.rewards,
            groups=dataset.groups,
            weights=dataset.weights,
        )
    candidate_width = dataset.arrays["legal_mask"].shape[1]
    sample_indices = np.arange(total)
    valid_labels = (
        (dataset.actions >= 0)
        & (dataset.actions < candidate_width)
        & dataset.arrays["legal_mask"][
            sample_indices,
            np.clip(dataset.actions, 0, candidate_width - 1),
        ]
    )
    filtered_invalid = int((~valid_labels).sum())
    if filtered_invalid:
        dataset = SampleSet(
            arrays={
                key: value[valid_labels]
                for key, value in dataset.arrays.items()
            },
            actions=dataset.actions[valid_labels],
            rewards=dataset.rewards[valid_labels],
            groups=(
                dataset.groups[valid_labels]
                if dataset.groups is not None
                else None
            ),
            weights=(
                dataset.weights[valid_labels]
                if dataset.weights is not None
                else None
            ),
        )
        total = len(dataset)
        if total == 0:
            raise ValueError("dataset has no valid legal action labels")
        print(
            f"filtered {filtered_invalid} samples with illegal action labels"
        )
    train_idx, val_idx = split_indices(
        total,
        groups=dataset.groups,
        val_fraction=config.val_fraction,
        rng=rng,
    )

    model = SnapPolicy(
        ModelConfig(vocab_size=vocab_size, d_model=config.d_model, layers=config.layers, heads=config.heads),
        vocabulary=vocab,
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
            sample_loss = -log_probs.gather(
                -1,
                actions.unsqueeze(-1),
            ).squeeze(-1)
            if dataset.weights is not None:
                weights = torch.as_tensor(
                    dataset.weights[indices],
                    device=config.device,
                )
                loss = (
                    sample_loss * weights
                ).sum() / weights.sum().clamp_min(1e-8)
            else:
                loss = sample_loss.mean()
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
        "filtered_invalid_samples": filtered_invalid,
        "train_samples": int(len(train_idx)),
        "val_samples": int(len(val_idx)),
        "split_by_match": bool(
            dataset.groups is not None
            and len(np.unique(dataset.groups.astype(str))) >= 2
        ),
        "history": history,
        "best_top1": best_accuracy,
        "seconds": round(time.time() - started, 2),
        "config": config.__dict__,
    }
    if output_dir is not None:
        result["output_dir"] = str(output_dir)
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
            ranked = log_probs.topk(
                min(3, log_probs.shape[-1]),
                dim=-1,
            ).indices
            top1 += int((ranked[:, 0] == actions).sum().item())
            top3 += int((ranked == actions.unsqueeze(-1)).any(dim=-1).sum().item())
            total += int(actions.shape[0])
    return {
        "top1": top1 / max(1, total),
        "top3": top3 / max(1, total),
        "loss": float(np.mean(losses)) if losses else 0.0,
    }
