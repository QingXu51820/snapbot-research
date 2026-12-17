"""Package the extended Strong Guy curriculum candidate."""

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
from snapbot.ml.tensorizer import CardVocab


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--deck", type=Path, required=True)
    parser.add_argument("--strategy", type=Path, required=True)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument(
        "--stage-gate",
        type=Path,
        action="append",
        required=True,
    )
    parser.add_argument(
        "--evaluation",
        type=Path,
        action="append",
        default=[],
    )
    parser.add_argument("--catalog-root", type=Path, default=Path("data/catalog"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-id", default="strong-guy-extended")
    parser.add_argument("--display-name", default="Strong Guy Extended")
    parser.add_argument("--hybrid-margin", type=float, default=0.2)
    parser.add_argument(
        "--plays-only",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--live-history-report",
        type=Path,
        default=Path("runs/strong-guy-extended/live-teacher-report.json"),
    )
    parser.add_argument(
        "--training-dataset-report",
        type=Path,
        default=Path("runs/strong-guy-extended/bc-live-cube-report.json"),
    )
    args = parser.parse_args()

    snapshot = CatalogStore(args.catalog_root).load_current()
    if snapshot is None:
        raise SystemExit("no active catalogue snapshot")
    registry = Registry.from_snapshot(snapshot)
    active_locations = active_location_ids(registry)
    gate = _load_json(args.gate)
    stage_gates = {
        str(payload["stage"]): payload
        for payload in (
            _load_json(path) for path in args.stage_gate
        )
    }
    training_payload = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=False,
    )
    state = training_payload["state_dict"]

    args.out.mkdir(parents=True, exist_ok=True)
    packaged = args.out / "best.pt"
    shutil.copy2(args.checkpoint, packaged)
    shutil.copy2(args.deck, args.out / "deck.json")
    shutil.copy2(args.strategy, args.out / "strategy.json")
    shutil.copy2(args.gate, args.out / "champion-gate-800.json")
    (args.out / "stage-gates.json").write_text(
        json.dumps(stage_gates, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    for path in args.evaluation:
        shutil.copy2(path, args.out / path.name)

    live_report = (
        _load_json(args.live_history_report)
        if args.live_history_report.exists()
        else None
    )
    dataset_report = (
        _load_json(args.training_dataset_report)
        if args.training_dataset_report.exists()
        else None
    )
    promoted = bool(gate.get("promoted"))
    manifest = {
        "model_id": args.model_id,
        "display_name": args.display_name,
        "strategy_id": "strong-guy",
        "created_date": date.today().isoformat(),
        "checkpoint": str(packaged),
        "best_checkpoint": str(packaged),
        "checkpoint_sha256": _sha256(packaged),
        "deck": str(args.out / "deck.json"),
        "strategy": str(args.out / "strategy.json"),
        "catalog_version": snapshot.version,
        "vocabulary_size": len(CardVocab(registry)),
        "policy": {
            "class": "snapbot.ml.hybrid.ConfidenceHybridAgent",
            "model_override_margin": args.hybrid_margin,
            "plays_only": args.plays_only,
            "card_only": False,
            "adjust_model_action": True,
            "allocation_guard": {
                "overkill_threshold": 20.0,
                "max_second_lane_loss": 1.0,
                "overkill_penalty": 0.8,
                "power_bonus": 0.1,
            },
            "final_turn_retreat": {
                "power_assessment_required": True,
                "applies_to_all_models": True,
                "power_estimate_margin": 6,
            },
        },
        "usable": True,
        "live_use_allowed": True,
        "promotion_passed": promoted,
        "blocking_reason": "",
        "performance_warning": (
            ""
            if promoted
            else (
                "Extended curriculum candidate is usable, but it did not "
                "beat the current Strong Guy champion in the paired gate."
            )
        ),
        "training": {
            "catalogue_version": snapshot.version,
            "active_locations": len(active_locations),
            "input_widths": {
                "token": int(state["token_proj.weight"].shape[1]),
                "global": int(state["global_proj.weight"].shape[1]),
                "candidate": int(
                    state["candidate_proj.weight"].shape[1]
                ),
            },
            "stage_gates": stage_gates,
            "champion_gate": gate,
            "live_history": live_report,
            "combined_cube_dataset": dataset_report,
        },
        "evidence": {
            "stage_gates": str(args.out / "stage-gates.json"),
            "paired_champion_gate": str(
                args.out / "champion-gate-800.json"
            ),
            "live_history": str(args.live_history_report),
            "cube_training_dataset": str(args.training_dataset_report),
        },
    }
    (args.out / "model.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
