"""Package a completed generalist checkpoint with catalogue and evaluation metadata."""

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
from snapbot.meta.snapcomplete import SnapCompleteMetaClient
from snapbot.ml.decks import build_generalist_deck_pool
from snapbot.ml.tensorizer import CardVocab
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
    parser.add_argument("--evaluation", action="append", default=[])
    parser.add_argument("--out", required=True)
    parser.add_argument("--model-id", default="generalist-base-v1")
    parser.add_argument("--display-name", default="Generalist Base v1")
    args = parser.parse_args()

    source = Path(args.checkpoint)
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    packaged = output / "best.pt"
    shutil.copy2(source, packaged)

    snapshot = CatalogStore(Path(args.catalog_root)).load_current()
    if snapshot is None:
        raise SystemExit("no active catalogue snapshot")
    registry = Registry.from_snapshot(snapshot)
    vocab = CardVocab(registry)
    active_locations = active_location_ids(registry)
    pool = build_generalist_deck_pool(
        registry,
        SnapCompleteMetaClient().fetch(),
        seed=0,
    )
    payload = torch.load(source, map_location="cpu", weights_only=False)
    checkpoint_gate = payload.get("last_stage_gate") or {}
    metadata = payload.get("metadata") or {}
    evaluations = [
        json.loads(Path(path).read_text(encoding="utf-8"))
        for path in args.evaluation
    ]
    win_rates = [float(item["win_rate"]) for item in evaluations]
    mean_cubes = [float(item["mean_cubes"]) for item in evaluations]
    promotion_passed = bool(
        win_rates
        and min(win_rates) >= 0.5
        and min(mean_cubes) > 0.0
    )
    performance_warning = (
        ""
        if promotion_passed
        else "candidate remains below the 50% win / positive-Cube promotion gate"
    )
    record = {
        "model_id": args.model_id,
        "display_name": args.display_name,
        "strategy_id": None,
        "created_date": date.today().isoformat(),
        "checkpoint": str(packaged),
        "best_checkpoint": str(packaged),
        "checkpoint_sha256": _sha256(packaged),
        "deck": None,
        "strategy": None,
        "catalog_version": snapshot.version,
        "policy": {
            "class": "snapbot.ml.policy_agent.PolicyAgent",
            "deterministic": True,
            "generalist": True,
            "requires_caller_deck": True,
        },
        "usable": True,
        "usability_reason": "",
        "live_use_allowed": True,
        "promotion_passed": promotion_passed,
        "performance_warning": performance_warning,
        "blocking_reason": "",
        "generalist": {
            "deckable_cards": len(pool.deckable_cards),
            "model_card_entities": len(vocab.index),
            "model_location_entities": len(vocab.location_index),
            "active_locations": len(active_locations),
            "active_location_ids": list(active_locations),
            "deck_pool": pool.manifest(),
            "strategy_profiles": "effect-derived; no per-card hand-written strategy",
        },
        "training": {
            "stage": checkpoint_gate.get("stage"),
            "gate_profile": checkpoint_gate.get("profile"),
            "gate_passed": checkpoint_gate.get("advance"),
            "training_decks": metadata.get("training_deck_count"),
            "training_cards": metadata.get("training_card_count"),
            "gate_evidence": metadata.get("stage_gate_evidence"),
        },
        "evaluation": {
            "reports": [str(Path(path).resolve()) for path in args.evaluation],
            "cross_seed_win_rate_min": min(win_rates) if win_rates else None,
            "cross_seed_cube_ev_min": min(mean_cubes) if mean_cubes else None,
        },
    }
    (output / "model.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output / "vocab.json").write_text(
        json.dumps(
            {
                "card_index": vocab.index,
                "location_index": vocab.location_index,
                "vocab_size": len(vocab),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (output / "stage-gate.json").write_text(
        json.dumps(checkpoint_gate, indent=2) + "\n",
        encoding="utf-8",
    )
    for path in args.evaluation:
        source_eval = Path(path)
        shutil.copy2(source_eval, output / source_eval.name)
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
