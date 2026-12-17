"""Package the current-location Strong Guy candidate without promotion."""

from __future__ import annotations

import argparse
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from snapbot.catalog import CatalogStore
from snapbot.cards import Registry
from snapbot.knowledge.active_locations import active_location_ids


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--catalog-root", default="data/catalog")
    parser.add_argument("--gate", required=True)
    parser.add_argument("--stage-gate", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model-id", default="strong-guy-location-v2")
    args = parser.parse_args()

    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    packaged = output / "best.pt"
    shutil.copy2(Path(args.checkpoint), packaged)
    snapshot = CatalogStore(Path(args.catalog_root)).load_current()
    if snapshot is None:
        raise SystemExit("no active catalogue snapshot")
    registry = Registry.from_snapshot(snapshot)
    active_locations = active_location_ids(registry)
    gate = json.loads(Path(args.gate).read_text(encoding="utf-8"))
    stage_gate = json.loads(
        Path(args.stage_gate).read_text(encoding="utf-8")
    )
    payload = torch.load(packaged, map_location="cpu", weights_only=False)
    state = payload["state_dict"]
    manifest = {
        "model_id": args.model_id,
        "display_name": "Strong Guy Current Locations v2",
        "strategy_id": "strong-guy",
        "created_date": date.today().isoformat(),
        "checkpoint": str(packaged),
        "best_checkpoint": str(packaged),
        "checkpoint_sha256": _sha256(packaged),
        "deck": "runs/strong-guy.deck.json",
        "strategy": "runs/strong-guy.strategy.json",
        "catalog_version": snapshot.version,
        "policy": {
            "class": "snapbot.ml.hybrid.ConfidenceHybridAgent",
            "model_override_margin": 0.2,
            "plays_only": True,
            "card_only": False,
            "adjust_model_action": True,
            "allocation_guard": {
                "overkill_threshold": 20.0,
                "max_second_lane_loss": 1.0,
                "overkill_penalty": 0.8,
                "power_bonus": 0.1,
            },
            "retreat_guard": {
                "min_turn": 6,
                "losing_lanes": 2,
                "deficit": 28,
                "require_opponent_snap": True,
            },
        },
        "usable": True,
        "live_use_allowed": True,
        "promotion_passed": False,
        "blocking_reason": "",
        "performance_warning": (
            "current-location candidate is usable but did not beat the "
            "existing Strong Guy champion in the paired promotion gate"
        ),
        "training": {
            "initialized_from": (
                "runs/strong-guy-location-v2/migrated-champion.pt"
            ),
            "input_widths": {
                "token": int(state["token_proj.weight"].shape[1]),
                "global": int(state["global_proj.weight"].shape[1]),
                "candidate": int(state["candidate_proj.weight"].shape[1]),
            },
            "bc_samples": 63216,
            "il_samples": 60298,
            "il_top1": 0.6268236074270557,
            "power_matches": 8192,
            "power_decisions": 119722,
            "allocation_matches": 8192,
            "allocation_decisions": 119056,
            "cube_matches": 12288,
            "cube_decisions": 162856,
            "active_locations": len(active_locations),
            "stage_gate": stage_gate,
            "champion_gate": gate,
        },
        "evidence": {
            "benchmark_bc": (
                "runs/strong-guy-location-v2/benchmark-bc.npz"
            ),
            "allocation_bc": (
                "runs/strong-guy-location-v2/"
                "benchmark-bc-allocation.npz"
            ),
            "power_gate": (
                "runs/strong-guy-location-v2/power/power_metrics.json"
            ),
            "allocation_gate": (
                "runs/strong-guy-location-v2/allocation-v2/"
                "allocation_metrics.json"
            ),
            "cube_gate": (
                "runs/strong-guy-location-v2/cube-v2/cube_metrics.json"
            ),
            "paired_champion_gate": str(Path(args.gate).resolve()),
            "location_sampling": (
                "runs/strong-guy-location-v2/cube-v2/"
                "location_sampling.json"
            ),
        },
    }
    (output / "model.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    shutil.copy2(Path(args.gate), output / "champion-gate-800.json")
    shutil.copy2(
        Path(args.stage_gate),
        output / "stage-gate-cube.json",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
