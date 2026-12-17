"""Package the trained Anti-Polar Magneto fixed-deck model."""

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
    parser.add_argument("--deck", required=True)
    parser.add_argument("--strategy", required=True)
    parser.add_argument("--gate", required=True)
    parser.add_argument(
        "--stage-gate",
        action="append",
        required=True,
    )
    parser.add_argument(
        "--evaluation",
        action="append",
        default=[],
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--model-id", default="anti-polar-magneto")
    args = parser.parse_args()

    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    packaged = output / "best.pt"
    shutil.copy2(Path(args.checkpoint), packaged)
    shutil.copy2(Path(args.deck), output / "deck.json")
    shutil.copy2(Path(args.strategy), output / "strategy.json")

    snapshot = CatalogStore(Path(args.catalog_root)).load_current()
    if snapshot is None:
        raise SystemExit("no active catalogue snapshot")
    registry = Registry.from_snapshot(snapshot)
    active_locations = active_location_ids(registry)
    gate = json.loads(Path(args.gate).read_text(encoding="utf-8"))
    stage_gates = {}
    for path in args.stage_gate:
        gate_payload = json.loads(Path(path).read_text(encoding="utf-8"))
        stage_gates[str(gate_payload["stage"])] = gate_payload
    payload = torch.load(packaged, map_location="cpu", weights_only=False)
    state = payload["state_dict"]
    manifest = {
        "model_id": args.model_id,
        "display_name": "Anti-Polar Magneto",
        "strategy_id": args.model_id,
        "created_date": date.today().isoformat(),
        "checkpoint": str(packaged),
        "best_checkpoint": str(packaged),
        "checkpoint_sha256": _sha256(packaged),
        "deck": str(output / "deck.json"),
        "strategy": str(output / "strategy.json"),
        "catalog_version": snapshot.version,
        "policy": {
            "class": "snapbot.ml.hybrid.ConfidenceHybridAgent",
            "model_override_margin": 0.5,
            "plays_only": False,
            "card_only": False,
            "adjust_model_action": True,
            "allocation_guard": {
                "overkill_threshold": 12.0,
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
            "The pure policy passed the paired final gate with a decisive "
            "improvement. The guarded package is usable and strong in "
            "absolute terms, but its gain over the allocation champion "
            "did not clear the paired confidence interval."
        ),
        "training": {
            "initialized_from": (
                "runs/anti-polar-magneto/allocation-il/best.pt"
            ),
            "input_widths": {
                "token": int(state["token_proj.weight"].shape[1]),
                "global": int(state["global_proj.weight"].shape[1]),
                "candidate": int(state["candidate_proj.weight"].shape[1]),
            },
            "bc_samples": 141255,
            "il_samples": 140061,
            "il_top1": 0.6950314106225014,
            "power_matches": 8192,
            "power_decisions": 90561,
            "allocation_matches": 8192,
            "allocation_decisions": 90046,
            "cube_matches": 12288,
            "cube_decisions": 123335,
            "active_locations": len(active_locations),
            "actor_selection": (
                "Allocation IL actor retained after allocation PPO "
                "self-play failed the independent allocation gate."
            ),
            "stage_gates": stage_gates,
            "champion_gate": gate,
        },
        "evidence": {
            "benchmark_bc": "runs/anti-polar-magneto/bc.npz",
            "allocation_bc": "runs/anti-polar-magneto/bc-allocation.npz",
            "power_gate": (
                "runs/anti-polar-magneto/power/power_metrics.json"
            ),
            "allocation_gate": (
                "runs/anti-polar-magneto/allocation-refined/"
                "allocation_metrics.json"
            ),
            "allocation_external_evaluation": (
                "runs/anti-polar-magneto/allocation-il/"
                "guard-guided-800.json"
            ),
            "cube_gate": (
                "runs/anti-polar-magneto/cube/cube_metrics.json"
            ),
            "pure_evaluation": (
                "runs/anti-polar-magneto/cube/pure-800.json"
            ),
            "paired_champion_gate": str(Path(args.gate).resolve()),
            "location_sampling": (
                "runs/anti-polar-magneto/cube/location_sampling.json"
            ),
        },
    }
    (output / "model.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    shutil.copy2(Path(args.gate), output / "champion-gate-800.json")
    for path in args.evaluation:
        shutil.copy2(Path(path), output / Path(path).name)
    (output / "stage-gates.json").write_text(
        json.dumps(stage_gates, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
