"""Write and attach a deterministic stage gate to a curriculum checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from snapbot.catalog import CatalogStore
from snapbot.cards import Registry
from snapbot.knowledge.active_locations import active_location_ids
from snapbot.ml.curriculum import (
    CurriculumConfig,
    CurriculumStage,
    location_sampling_report,
    stage_decision,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--catalog-root", type=Path, required=True)
    parser.add_argument(
        "--stage",
        choices=[stage.value for stage in CurriculumStage],
        required=True,
    )
    args = parser.parse_args()
    stage = CurriculumStage(args.stage)
    training = json.loads(
        (args.run_dir / "metrics.json").read_text(encoding="utf-8")
    )
    history = training.get("history") or []
    decisions = sum(int(item.get("samples", 0)) for item in history)
    matches = sum(int(item.get("matches", 0)) for item in history)
    evaluation = json.loads(
        args.evaluation.read_text(encoding="utf-8")
    )
    metrics = dict(evaluation.get("strategy_metrics") or {})
    metrics.update(
        {
            "win_rate": float(evaluation.get("win_rate", 0.0)),
            "mean_cubes": float(evaluation.get("mean_cubes", 0.0)),
            "eval_matches": int(evaluation.get("matches", 0)),
            "decisions": decisions,
            "matches": matches,
        }
    )
    baseline = {}
    if args.baseline is not None:
        raw = json.loads(args.baseline.read_text(encoding="utf-8"))
        source = dict(raw.get("strategy_metrics") or {})
        source.update(raw)
        baseline = {
            key: float(value)
            for key, value in source.items()
            if isinstance(value, (int, float))
            and not isinstance(value, bool)
        }
    snapshot = CatalogStore(args.catalog_root).load_current()
    if snapshot is None:
        raise SystemExit("no active catalogue snapshot")
    registry = Registry.from_snapshot(snapshot)
    expected_locations = (
        active_location_ids(registry)
        if evaluation.get("location_pool") == "active"
        else tuple(
            spec.def_id for spec in registry.locations.values()
        )
    )
    sampling = location_sampling_report(
        evaluation.get("location_counts") or {},
        expected_locations,
    )
    gate = stage_decision(
        CurriculumConfig.for_stage(stage),
        metrics,
        decisions=decisions,
        matches=matches,
        baseline=baseline,
        location_sampling=sampling,
    )
    (args.run_dir / "stage_gate.json").write_text(
        json.dumps(gate, indent=2),
        encoding="utf-8",
    )
    (args.run_dir / f"{stage.value}_metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )
    (args.run_dir / "location_sampling.json").write_text(
        json.dumps(sampling, indent=2),
        encoding="utf-8",
    )
    if args.checkpoint is not None:
        payload = torch.load(
            args.checkpoint,
            map_location="cpu",
            weights_only=False,
        )
        payload["last_stage_gate"] = gate
        payload.setdefault("metadata", {})[
            f"{stage.value}_evaluation"
        ] = str(args.evaluation)
        torch.save(payload, args.checkpoint)
    print(json.dumps(gate, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
