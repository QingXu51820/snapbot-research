"""Evaluate a deck-agnostic checkpoint against Greedy on held-out decks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from snapbot.agents import GreedyAgent
from snapbot.catalog import CatalogStore
from snapbot.cards import Registry
from snapbot.meta.snapcomplete import SnapCompleteMetaClient
from snapbot.ml.curriculum import CurriculumConfig, CurriculumStage
from snapbot.ml.decks import build_generalist_deck_pool
from snapbot.ml.evaluate import evaluate_deck_panel
from snapbot.ml.gate import require_training_registry
from snapbot.ml.model import SnapPolicy, resolve_device
from snapbot.ml.policy_agent import PolicyAgent
from snapbot.knowledge.active_locations import active_location_ids


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--catalog-root", default="data/catalog")
    parser.add_argument("--matches", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--location-pool",
        choices=("active", "all"),
        default="active",
    )
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    snapshot = CatalogStore(Path(args.catalog_root)).load_current()
    if snapshot is None:
        raise SystemExit("no active catalogue snapshot")
    pool = build_generalist_deck_pool(
        Registry.from_snapshot(snapshot),
        SnapCompleteMetaClient().fetch(),
        seed=0,
    )
    registry = require_training_registry(
        snapshot,
        deck=pool.deckable_cards,
    )
    location_pool = (
        active_location_ids(registry)
        if args.location_pool == "active"
        else tuple(sorted(registry.locations))
    )
    device = resolve_device(args.device)
    model = SnapPolicy.load(Path(args.checkpoint)).to(device)
    result = evaluate_deck_panel(
        PolicyAgent(
            model,
            registry=registry,
            device=device,
            deterministic=True,
            name="generalist",
        ),
        GreedyAgent(registry=registry),
        decks=[
            list(deck) for deck in pool.evaluation_decks
        ],
        matches=args.matches,
        seed=args.seed,
        registry=registry,
        curriculum=CurriculumConfig.for_stage(CurriculumStage.CUBE),
        location_pool=location_pool,
        verbose=True,
    )
    result.update(
        {
            "checkpoint": str(Path(args.checkpoint).resolve()),
            "catalogue_version": snapshot.version,
            "seed": args.seed,
            "deck_pool": pool.manifest(),
            "location_pool": args.location_pool,
            "location_ids": list(location_pool),
        }
    )
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=2)
    output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
