"""Paired stage evaluation of a checkpoint against the fixed greedy panel."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from snapbot.agent.config import DeckConfig
from snapbot.agents import GreedyAgent
from snapbot.catalog import CatalogStore
from snapbot.cards import Registry
from snapbot.knowledge.strategy_profiles import StrategyProfiles
from snapbot.knowledge.active_locations import active_location_ids
from snapbot.live.deck_strategy import DeckStrategy
from snapbot.ml.curriculum import CurriculumConfig, CurriculumStage
from snapbot.ml.evaluate import evaluate
from snapbot.ml.hybrid import ConfidenceHybridAgent
from snapbot.ml.model import SnapPolicy, resolve_device
from snapbot.ml.policy_agent import (
    AllocationGuardAgent,
    FinalTurnRetreatGuardAgent,
    PolicyAgent,
    ProjectedAllocationAgent,
    ProjectedPowerAgent,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--deck", type=Path, required=True)
    parser.add_argument("--catalog-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--deck-strategy", type=Path)
    parser.add_argument(
        "--agent-mode",
        choices=[
            "pure",
            "guided",
            "hybrid",
            "projected-pure",
            "projected-guided",
            "projected-hybrid",
            "projected-allocation-pure",
            "projected-allocation-guided",
            "projected-allocation-hybrid",
            "allocation-guard-pure",
            "allocation-guard-guided",
            "allocation-guard-hybrid",
        ],
        default="pure",
    )
    parser.add_argument(
        "--stage",
        choices=[stage.value for stage in CurriculumStage],
        required=True,
    )
    parser.add_argument("--matches", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261123)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--hybrid-margin", type=float, default=0.5)
    parser.add_argument(
        "--location-pool",
        choices=("active", "all"),
        default="active",
    )
    parser.add_argument(
        "--allocation-guard-threshold",
        type=float,
        default=28.0,
    )
    parser.add_argument(
        "--allocation-guard-min-turn",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--final-turn-retreat",
        action="store_true",
    )
    args = parser.parse_args()
    snapshot = CatalogStore(args.catalog_root).load_current()
    if snapshot is None:
        raise SystemExit("no active catalogue snapshot")
    registry = Registry.from_snapshot(snapshot)
    profiles = StrategyProfiles.build(registry)
    location_pool = (
        active_location_ids(registry)
        if args.location_pool == "active"
        else tuple(sorted(registry.locations))
    )
    deck = list(DeckConfig.load(args.deck).card_def_ids)
    device = resolve_device(args.device)
    model = SnapPolicy.load(args.checkpoint).to(device)
    if (
        args.agent_mode in {
            "hybrid",
            "projected-hybrid",
            "projected-allocation-hybrid",
            "allocation-guard-hybrid",
        }
        and args.deck_strategy is not None
    ):
        candidate = ConfidenceHybridAgent(
            model,
            registry=registry,
            strategy=DeckStrategy.load(args.deck_strategy),
            device=device,
            margin=args.hybrid_margin,
            profiles=profiles,
        )
    elif (
        args.agent_mode in {
            "guided",
            "projected-guided",
            "projected-allocation-guided",
            "allocation-guard-guided",
        }
        and args.deck_strategy is not None
    ):
        candidate = PolicyAgent(
            model,
            registry=registry,
            device=device,
            deterministic=True,
            strategy=DeckStrategy.load(args.deck_strategy),
            profiles=profiles,
        )
    else:
        candidate = PolicyAgent(
            model,
            registry=registry,
            device=device,
            deterministic=True,
            profiles=profiles,
        )
    if args.agent_mode.startswith("projected-"):
        if args.agent_mode.startswith("projected-allocation-"):
            candidate = ProjectedAllocationAgent(
                candidate,
                model,
                registry=registry,
                device=device,
                profiles=profiles,
            )
        else:
            candidate = ProjectedPowerAgent(
                candidate,
                model,
                registry=registry,
                device=device,
                profiles=profiles,
            )
    if args.agent_mode.startswith("allocation-guard-"):
        candidate = AllocationGuardAgent(
            candidate,
            registry=registry,
            overkill_threshold=args.allocation_guard_threshold,
            min_turn=args.allocation_guard_min_turn,
        )
    if args.final_turn_retreat:
        candidate = FinalTurnRetreatGuardAgent(
            candidate,
            registry=registry,
            strategy=(
                DeckStrategy.load(args.deck_strategy)
                if args.deck_strategy is not None
                else None
            ),
            require_visible_retreat_button=False,
        )
    opponent = GreedyAgent(
        registry=registry,
        profiles=profiles,
    )
    result = evaluate(
        candidate,
        opponent,
        matches=args.matches,
        seed=args.seed,
        registry=registry,
        deck0=deck,
        deck1=deck,
        curriculum=CurriculumConfig.for_stage(
            CurriculumStage(args.stage)
        ),
        location_pool=location_pool,
    )
    result.update(
        {
            "stage": args.stage,
            "catalogue_version": snapshot.version,
            "checkpoint": str(args.checkpoint),
            "location_pool": args.location_pool,
        }
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
