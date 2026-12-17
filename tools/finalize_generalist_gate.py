"""Recompute a generalist stage gate with a corrected sampling audit."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from hashlib import sha256
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from snapbot.ml.curriculum import (
    CurriculumConfig,
    CurriculumStage,
    generalist_stage_decision,
)


def _sha256(path: Path) -> str:
    return hashlib_sha256(path.read_bytes())


def hashlib_sha256(content: bytes) -> str:
    return sha256(content).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--sampling", required=True)
    parser.add_argument(
        "--stage",
        choices=[stage.value for stage in CurriculumStage],
        required=True,
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--gate-out", required=True)
    args = parser.parse_args()

    stage = CurriculumStage(args.stage)
    metrics = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
    baseline = json.loads(
        Path(args.baseline).read_text(encoding="utf-8")
    )
    sampling = json.loads(
        Path(args.sampling).read_text(encoding="utf-8")
    )
    baseline_source = dict(baseline.get("strategy_metrics") or {})
    baseline_source.update(baseline)
    baseline_metrics = {
        str(key): float(value)
        for key, value in baseline_source.items()
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
    }
    gate = generalist_stage_decision(
        CurriculumConfig.for_stage(stage),
        metrics,
        decisions=int(metrics.get("decisions", 0)),
        matches=int(metrics.get("matches", 0)),
        card_use_coverage=float(
            metrics.get("card_use_coverage", 0.0)
        ),
        baseline=baseline_metrics,
        location_sampling=sampling,
    )
    gate["evidence"] = {
        "metrics": str(Path(args.metrics).resolve()),
        "metrics_sha256": _sha256(Path(args.metrics)),
        "baseline": str(Path(args.baseline).resolve()),
        "sampling": str(Path(args.sampling).resolve()),
        "sampling_sha256": _sha256(Path(args.sampling)),
        "recomputed_at": datetime.now(UTC).isoformat(
            timespec="seconds"
        ),
        "reason": (
            "count initial active-location draws; "
            "exclude later in-match location replacements"
        ),
    }

    source = Path(args.checkpoint)
    payload = torch.load(source, map_location="cpu", weights_only=False)
    prior_gate = payload.get("last_stage_gate")
    payload["prior_uniformity_gate"] = prior_gate
    payload["last_stage_gate"] = gate
    metadata = dict(payload.get("metadata") or {})
    metadata["stage_gate_evidence"] = gate["evidence"]
    metadata["prior_uniformity_gate"] = prior_gate
    payload["metadata"] = metadata
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    gate_output = Path(args.gate_out)
    gate_output.parent.mkdir(parents=True, exist_ok=True)
    gate_output.write_text(
        json.dumps(gate, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "checkpoint": str(output.resolve()),
                "gate": str(gate_output.resolve()),
                "advance": gate["advance"],
                "blockers": gate["blockers"],
            },
            indent=2,
        )
    )
    return 0 if gate["advance"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
