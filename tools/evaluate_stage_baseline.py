"""Evaluate a deterministic policy on the staged power/allocation metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from snapbot.agent.config import DeckConfig
from snapbot.agents import GreedyAgent
from snapbot.catalog import CatalogStore
from snapbot.cards import Registry, default_registry
from snapbot.engine.env import MatchConfig, SnapEnv
from snapbot.knowledge.strategy_profiles import StrategyProfiles
from snapbot.live.deck_strategy import DeckStrategy
from snapbot.meta.snapcomplete import SnapCompleteMetaClient
from snapbot.ml.decks import (
    build_generalist_deck_pool,
    executable_cards,
)
from snapbot.ml.gate import require_training_registry
from snapbot.ml.hybrid import ConfidenceHybridAgent
from snapbot.ml.curriculum import (
    CurriculumConfig,
    CurriculumStage,
    aggregate_strategy_metrics,
    match_strategy_metrics,
)
from snapbot.ml.model import SnapPolicy, resolve_device
from snapbot.ml.policy_agent import PolicyAgent
from snapbot.knowledge.active_locations import active_location_ids


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--deck", type=Path)
    parser.add_argument(
        "--generalist",
        action="store_true",
        help="evaluate on the held-out all-card deck pool",
    )
    parser.add_argument("--catalog-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--matches", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261123)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--deck-strategy", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--allocation-teacher", action="store_true")
    parser.add_argument(
        "--location-pool",
        choices=("active", "all"),
        default="active",
    )
    parser.add_argument(
        "--stage",
        choices=[stage.value for stage in CurriculumStage],
        default=CurriculumStage.POWER.value,
    )
    args = parser.parse_args()
    if bool(args.deck) == bool(args.generalist):
        parser.error("choose exactly one of --deck or --generalist")
    stage = CurriculumStage(args.stage)
    config = CurriculumConfig.for_stage(stage)
    snapshot = CatalogStore(args.catalog_root).load_current()
    if snapshot is None:
        raise SystemExit("no active catalogue snapshot")
    if args.generalist:
        pool = build_generalist_deck_pool(
            Registry.from_snapshot(snapshot),
            SnapCompleteMetaClient().fetch(),
            seed=0,
        )
        registry = require_training_registry(
            snapshot,
            deck=pool.deckable_cards,
        )
        decks = [list(deck) for deck in pool.evaluation_decks]
    else:
        deck = list(DeckConfig.load(args.deck).card_def_ids)
        registry = require_training_registry(snapshot, deck=deck)
        decks = [deck]
    profiles = StrategyProfiles.build(registry)
    evaluation_locations = (
        active_location_ids(registry)
        if args.location_pool == "active"
        else tuple(sorted(registry.locations))
    )

    def new_agent():
        if args.checkpoint is None:
            return GreedyAgent(
                registry=registry,
                profiles=profiles,
                allocation_weight=(
                    1.0 if args.allocation_teacher else 0.0
                ),
            )
        device = resolve_device(args.device)
        model = SnapPolicy.load(args.checkpoint).to(device)
        if args.deck_strategy is not None:
            return ConfidenceHybridAgent(
                model,
                registry=registry,
                strategy=DeckStrategy.load(args.deck_strategy),
                device=device,
                margin=0.5,
                profiles=profiles,
            )
        return PolicyAgent(
            model,
            registry=registry,
            device=device,
            deterministic=True,
            profiles=profiles,
        )

    agents = {0: new_agent(), 1: new_agent()}
    rows: list[dict[str, float]] = []
    location_counts = {
        str(def_id): 0
        for def_id in (
            evaluation_locations
        )
    }
    for index in range(args.matches):
        deck = decks[index % len(decks)]
        opponent_deck = decks[(index * 7 + 3) % len(decks)]
        env = SnapEnv(
            MatchConfig(
                deck0=tuple(deck),
                deck1=tuple(opponent_deck),
                seed=args.seed + index,
                registry=registry,
                max_steps=512,
                location_pool=evaluation_locations,
            )
        )
        observation = env.reset()
        energy_spent = {0: 0, 1: 0}
        for location in env.state.locations:
            def_id = registry.location(location.def_id).def_id
            if def_id in location_counts:
                location_counts[def_id] += 1
        for _ in range(512):
            legal = env.legal_actions()
            if not legal:
                break
            player = env.current_player
            if player < 0:
                break
            legal = config.allowed_actions(legal)
            if not legal:
                break
            action = agents[player].act(observation, legal)
            if action not in set(legal):
                action = legal[0]
            if action.type.value == "play" and action.card_eid is not None:
                energy_spent[player] += env.state.cost_of(action.card_eid)
            result = env.step(action, known_legal=legal)
            observation = result.observation
            if result.done:
                break
        state = env.state
        assert state is not None
        for player in (0, 1):
            rows.append(
                match_strategy_metrics(
                    state,
                    player=player,
                    energy_spent=energy_spent[player],
                )
            )
    metrics = aggregate_strategy_metrics(rows)
    metrics.update(
        {
            "matches": args.matches,
            "seed": args.seed,
            "stage": stage.value,
            "catalogue_version": snapshot.version,
            "location_counts": location_counts,
            "evaluation_mode": (
                "generalist" if args.generalist else "fixed-deck"
            ),
            "decks_evaluated": len(decks),
            "location_pool": args.location_pool,
        }
    )
    if args.generalist:
        metrics["deck_pool"] = pool.manifest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
