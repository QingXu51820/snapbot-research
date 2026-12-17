"""Evaluate a deck-specific checkpoint against the local greedy baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from snapbot.agent.config import DeckConfig
from snapbot.agents import ComboAgent, GreedyAgent
from snapbot.catalog import CatalogStore
from snapbot.live.deck_strategy import DeckStrategy
from snapbot.ml.evaluate import evaluate
from snapbot.ml.gate import require_training_registry
from snapbot.ml.model import SnapPolicy, resolve_device
from snapbot.ml.policy_agent import PolicyAgent
from snapbot.paths import DATA_DIR
from snapbot.knowledge.active_locations import active_location_ids


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--deck", default="runs/current-deck.json")
    parser.add_argument(
        "--strategy",
        default="runs/current-deck.strategy.json",
    )
    parser.add_argument(
        "--no-policy-strategy",
        action="store_true",
    )
    parser.add_argument("--matches", type=int, default=200)
    parser.add_argument(
        "--opponent",
        choices=["greedy", "combo"],
        default="greedy",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--catalog-root",
        default=str(DATA_DIR / "catalog"),
    )
    parser.add_argument("--out", default=None)
    parser.add_argument(
        "--location-pool",
        choices=("active", "all"),
        default="active",
    )
    args = parser.parse_args()

    deck_config = DeckConfig.load(Path(args.deck))
    snapshot = CatalogStore(Path(args.catalog_root)).load_current()
    if snapshot is None:
        raise RuntimeError("no active catalogue snapshot")
    registry = require_training_registry(
        snapshot,
        deck=deck_config.card_def_ids,
    )
    location_pool = (
        active_location_ids(registry)
        if args.location_pool == "active"
        else tuple(sorted(registry.locations))
    )
    device = resolve_device(args.device)
    model = SnapPolicy.load(Path(args.checkpoint)).to(device)
    strategy = (
        DeckStrategy.load(Path(args.strategy))
        if Path(args.strategy).exists()
        else None
    )
    if args.no_policy_strategy:
        strategy = None
    if args.opponent == "combo" and strategy is None:
        raise RuntimeError("--opponent combo requires a deck strategy")
    opponent = (
        ComboAgent(strategy, registry=registry)
        if args.opponent == "combo"
        else GreedyAgent()
    )
    result = evaluate(
        PolicyAgent(
            model,
            registry=registry,
            device=device,
            strategy=strategy,
        ),
        opponent,
        matches=args.matches,
        seed=args.seed,
        registry=registry,
        deck0=list(deck_config.card_def_ids),
        deck1=list(deck_config.card_def_ids),
        location_pool=location_pool,
    )
    result["location_pool"] = args.location_pool
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
