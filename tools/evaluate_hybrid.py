"""Evaluate a confidence-gated model/expert hybrid."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from snapbot.agent.config import DeckConfig
from snapbot.agents import ComboAgent, GreedyAgent
from snapbot.catalog import CatalogStore
from snapbot.live.deck_strategy import DeckStrategy
from snapbot.ml.evaluate import evaluate
from snapbot.ml.gate import require_training_registry
from snapbot.ml.hybrid import ConfidenceHybridAgent
from snapbot.ml.model import SnapPolicy, resolve_device


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--deck", required=True)
    parser.add_argument("--strategy", required=True)
    parser.add_argument("--catalog-root", required=True)
    parser.add_argument("--matches", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--margin", type=float, default=1.0)
    parser.add_argument("--lane-only", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--opponent", choices=["greedy", "combo"], default="greedy")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    deck = DeckConfig.load(Path(args.deck))
    snapshot = CatalogStore(Path(args.catalog_root)).load_current()
    if snapshot is None:
        raise RuntimeError("no active catalogue snapshot")
    registry = require_training_registry(
        snapshot,
        deck=deck.card_def_ids,
    )
    strategy = DeckStrategy.load(Path(args.strategy))
    device = resolve_device(args.device)
    model = SnapPolicy.load(Path(args.checkpoint)).to(device)
    agent = ConfidenceHybridAgent(
        model,
        registry=registry,
        strategy=strategy,
        device=device,
        margin=args.margin,
        lane_only=args.lane_only,
    )
    opponent = (
        ComboAgent(strategy, registry=registry)
        if args.opponent == "combo"
        else GreedyAgent()
    )
    result = evaluate(
        agent,
        opponent,
        matches=args.matches,
        seed=args.seed,
        registry=registry,
        deck0=list(deck.card_def_ids),
        deck1=list(deck.card_def_ids),
    )
    text = json.dumps(result, indent=2)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
