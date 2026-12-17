"""Train a counterfactual Snap-vs-continue decision head."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from snapbot.ml.actions import SNAP_INDEX
from snapbot.ml.counterfactual import select_snap_threshold
from snapbot.ml.dataset import KEYS, SampleSet
from snapbot.ml.il import split_indices
from snapbot.ml.model import SnapPolicy, resolve_device
from snapbot.ml.snap_gate import SnapDecisionHead


def _state_vectors(
    model,
    dataset: SampleSet,
    indices: np.ndarray,
    *,
    device: str,
    batch_size: int = 256,
) -> np.ndarray:
    vectors = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start : start + batch_size]
            batch = {
                key: torch.as_tensor(
                    dataset.arrays[key][batch_indices],
                    device=device,
                )
                for key in KEYS
            }
            state, _encoded = model.encode_state(batch)
            vectors.append(state.cpu().numpy())
    return np.concatenate(vectors, axis=0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume-gate", type=Path)
    parser.add_argument(
        "--objective",
        choices=["classification", "regression"],
        default="classification",
    )
    args = parser.parse_args()

    device = resolve_device(args.device)
    dataset = SampleSet.load(args.dataset)
    model = SnapPolicy.load(args.base_checkpoint).to(device).eval()
    indices = np.arange(len(dataset))
    train_idx, val_idx = split_indices(
        len(dataset),
        groups=dataset.groups,
        val_fraction=0.1,
        rng=np.random.default_rng(args.seed),
    )
    train_states = _state_vectors(
        model,
        dataset,
        train_idx,
        device=device,
        batch_size=args.batch_size,
    )
    val_states = _state_vectors(
        model,
        dataset,
        val_idx,
        device=device,
        batch_size=args.batch_size,
    )
    train_snap_labels = (
        dataset.actions[train_idx] == SNAP_INDEX
    ).astype(np.float32)
    val_snap_labels = (
        dataset.actions[val_idx] == SNAP_INDEX
    ).astype(np.float32)
    if args.objective == "classification":
        train_targets = train_snap_labels
    else:
        train_targets = dataset.rewards[train_idx].astype(np.float32)
    positive = max(1.0, float(train_snap_labels.sum()))
    negative = max(
        1.0,
        float(len(train_snap_labels) - positive),
    )
    positive_weight = torch.tensor(negative / positive, device=device)
    torch.manual_seed(args.seed)
    head = SnapDecisionHead(train_states.shape[1]).to(device)
    if args.resume_gate is not None:
        previous_head, _previous_payload = SnapDecisionHead.load(
            args.resume_gate,
            device=device,
        )
        head.load_state_dict(previous_head.state_dict())
    optimiser = torch.optim.AdamW(
        head.parameters(),
        lr=args.lr,
        weight_decay=1e-4,
    )
    train_x = torch.as_tensor(train_states, device=device)
    train_y = torch.as_tensor(train_targets, device=device)
    for epoch in range(args.epochs):
        head.train()
        order = torch.randperm(len(train_x), device=device)
        losses = []
        for start in range(0, len(order), args.batch_size):
            batch = order[start : start + args.batch_size]
            logits = head(train_x[batch])
            if args.objective == "classification":
                loss = (
                    torch.nn.functional.binary_cross_entropy_with_logits(
                        logits,
                        train_y[batch],
                        pos_weight=positive_weight,
                    )
                )
            else:
                loss = torch.nn.functional.huber_loss(
                    logits,
                    train_y[batch],
                    delta=1.0,
                )
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimiser.step()
            losses.append(float(loss.item()))
        if (epoch + 1) % 10 == 0:
            print(
                f"epoch {epoch + 1}: loss={np.mean(losses):.4f}",
                flush=True,
            )

    head.eval()
    with torch.no_grad():
        outputs = head(
            torch.as_tensor(val_states, device=device)
        ).cpu().numpy()
    probabilities = (
        torch.sigmoid(torch.as_tensor(outputs)).numpy()
        if args.objective == "classification"
        else outputs
    )
    advantages = dataset.rewards[val_idx].astype(np.float64)
    thresholds = (
        np.linspace(0.1, 0.95, 18)
        if args.objective == "classification"
        else np.linspace(-1.0, 2.0, 31)
    )
    threshold, validation_gain = select_snap_threshold(
        probabilities,
        advantages,
        thresholds=tuple(float(value) for value in thresholds),
    )
    selected = probabilities >= threshold
    report = {
        "dataset": str(args.dataset.resolve()),
        "base_checkpoint": str(args.base_checkpoint.resolve()),
        "samples": len(dataset),
        "train_samples": len(train_idx),
        "validation_samples": len(val_idx),
        "training_snaps": int(train_snap_labels.sum()),
        "validation_snaps": int(val_snap_labels.sum()),
        "threshold": threshold,
        "validation_gain": validation_gain,
        "selected_validation_snaps": int(selected.sum()),
        "selected_validation_true_snaps": int(
            (selected & (val_snap_labels > 0.5)).sum()
        ),
        "selected_validation_false_snaps": int(
            (selected & (val_snap_labels <= 0.5)).sum()
        ),
        "objective": args.objective,
        "out": str(args.out.resolve()),
    }
    head.save(
        args.out,
        base_checkpoint=str(args.base_checkpoint.resolve()),
        threshold=threshold,
        output_type=(
            "value" if args.objective == "regression" else "probability"
        ),
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
