"""Collect expert labels on states visited by the deployment package."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from snapbot.agent.config import DeckConfig
from snapbot.agents import ComboAgent, GreedyAgent
from snapbot.cards import Registry
from snapbot.catalog import CatalogStore
from snapbot.engine.env import MatchConfig, SnapEnv
from snapbot.knowledge.active_locations import active_location_ids
from snapbot.knowledge.strategy_profiles import StrategyProfiles
from snapbot.live.deck_strategy import DeckStrategy
from snapbot.meta.snapcomplete import (
    SnapCompleteMetaClient,
    load_saved_opponent_decks,
    train_test_split,
)
from snapbot.ml.actions import action_index
from snapbot.ml.dataset import KEYS, SampleSet, zip_samples
from snapbot.ml.gate import require_training_registry
from snapbot.ml.hybrid import ConfidenceHybridAgent
from snapbot.ml.model import SnapPolicy, resolve_device
from snapbot.ml.policy_agent import AllocationGuardAgent, RetreatGuardAgent
from snapbot.ml.tensorizer import CardVocab, encode_observation


def _merge(base: SampleSet, extra: SampleSet) -> SampleSet:
    arrays: dict[str, np.ndarray] = {}
    for key in KEYS:
        width = max(base.arrays[key].shape[1], extra.arrays[key].shape[1])
        padded = []
        for value in (base.arrays[key], extra.arrays[key]):
            if value.shape[1] == width:
                padded.append(value)
                continue
            padding = [(0, 0)] * value.ndim
            padding[1] = (0, width - value.shape[1])
            padded.append(
                np.pad(value, padding, mode="constant", constant_values=0)
            )
        arrays[key] = np.concatenate(padded, axis=0)
    groups = None
    if base.groups is not None and extra.groups is not None:
        groups = np.concatenate([base.groups, extra.groups], axis=0)
    weights = None
    if base.weights is not None or extra.weights is not None:
        weights = np.concatenate(
            [
                (
                    base.weights
                    if base.weights is not None
                    else np.ones(len(base.actions), dtype=np.float32)
                ),
                (
                    extra.weights
                    if extra.weights is not None
                    else np.ones(len(extra.actions), dtype=np.float32)
                ),
            ],
            axis=0,
        )
    return SampleSet(
        arrays=arrays,
        actions=np.concatenate([base.actions, extra.actions], axis=0),
        rewards=np.concatenate([base.rewards, extra.rewards], axis=0),
        groups=groups,
        weights=weights,
    )


def _resolve_location_pool(
    active_locations: tuple[str, ...],
    requested: str | None,
) -> tuple[str, ...]:
    if requested is None:
        return tuple(active_locations)
    requested_locations = tuple(
        value.strip()
        for value in requested.split(",")
        if value.strip()
    )
    missing = sorted(set(requested_locations) - set(active_locations))
    if not requested_locations or missing:
        raise RuntimeError(
            "unknown active training locations: "
            + ", ".join(missing)
        )
    return requested_locations


def _encoded_legal_mask(
    encoded: dict[str, np.ndarray],
    observation: dict,
    legal_actions,
) -> np.ndarray:
    mask = np.zeros(len(encoded["candidate_ids"]), dtype=bool)
    for action in legal_actions:
        index = action_index(observation, action)
        if index is not None and 0 <= index < len(mask):
            mask[index] = True
    if not mask.any():
        raise RuntimeError(
            "package DAgger legal actions produced an empty encoded mask"
        )
    return mask


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--deck", required=True)
    parser.add_argument("--strategy", required=True)
    parser.add_argument("--catalog-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--base-dataset")
    parser.add_argument("--matches", type=int, default=1600)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--margin", type=float, default=0.2)
    parser.add_argument("--allocation-guard-threshold", type=float, default=20.0)
    parser.add_argument("--plays-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--raw-model-plays", action="store_true")
    parser.add_argument("--opponent-decks-json", type=Path)
    parser.add_argument(
        "--training-locations",
        default=None,
        help="comma-separated active location subset",
    )
    args = parser.parse_args()

    deck_config = DeckConfig.load(Path(args.deck))
    deck = list(deck_config.card_def_ids)
    snapshot = CatalogStore(Path(args.catalog_root)).load_current()
    if snapshot is None:
        raise RuntimeError("no active catalogue snapshot")
    registry = require_training_registry(snapshot, deck=deck)
    active_locations = active_location_ids(registry)
    location_pool = _resolve_location_pool(
        active_locations,
        args.training_locations,
    )
    strategy = DeckStrategy.load(Path(args.strategy))
    profiles = StrategyProfiles.build(registry)
    if args.opponent_decks_json is not None:
        opponent_decks = [
            list(deck)
            for deck in load_saved_opponent_decks(
                args.opponent_decks_json
            )
            if all(registry.try_card(card) is not None for card in deck)
        ]
    else:
        meta = SnapCompleteMetaClient().fetch()
        train_decks, _ = train_test_split(meta, seed=0)
        opponent_decks = [
            list(item.def_ids)
            for item in train_decks
            if len(item.def_ids) == 12
            and len(set(item.def_ids)) == 12
            and all(
                registry.try_card(card) is not None
                for card in item.def_ids
            )
        ]
    if not opponent_decks:
        raise RuntimeError("no executable meta deck is available")

    device = resolve_device(args.device)
    model = SnapPolicy.load(Path(args.checkpoint)).to(device).eval()
    vocab = CardVocab.for_model(model, registry)
    samples: list[dict] = []
    match_reports: list[dict] = []

    for index in range(args.matches):
        benchmark = "greedy" if index % 2 == 0 else "combo"
        opponent_deck = opponent_decks[index % len(opponent_decks)]
        candidate_seat = index % 2
        match_seed = args.seed * 1_000_003 + index
        deck0 = deck if candidate_seat == 0 else opponent_deck
        deck1 = opponent_deck if candidate_seat == 0 else deck
        env = SnapEnv(
            MatchConfig(
                deck0=tuple(deck0),
                deck1=tuple(deck1),
                seed=match_seed,
                registry=registry,
                location_pool=tuple(location_pool),
            )
        )
        observation = env.reset()

        package = ConfidenceHybridAgent(
            model,
            registry=registry,
            strategy=strategy,
            device=device,
            margin=args.margin,
            plays_only=args.plays_only,
            adjust_model_action=not args.raw_model_plays,
            profiles=profiles,
        )
        package = AllocationGuardAgent(
            package,
            registry=registry,
            overkill_threshold=args.allocation_guard_threshold,
        )
        package = RetreatGuardAgent(package)
        opponent = (
            GreedyAgent(registry=registry, profiles=profiles)
            if benchmark == "greedy"
            else ComboAgent(strategy, registry=registry, profiles=profiles)
        )
        teacher = ComboAgent(
            strategy,
            registry=registry,
            profiles=profiles,
        )
        for agent in (package, opponent, teacher):
            if hasattr(agent, "reset"):
                agent.reset()

        decisions = 0
        while True:
            legal = env.legal_actions()
            if not legal:
                break
            player = env.current_player
            if player == candidate_seat:
                teacher_action = teacher.act(observation, legal)
                label = action_index(observation, teacher_action)
                sample = None
                if label is not None:
                    encoded = encode_observation(
                        observation,
                        vocab=vocab,
                        registry=registry,
                        profiles=profiles,
                    )
                    encoded["legal_mask"] = _encoded_legal_mask(
                        encoded,
                        observation,
                        legal,
                    )
                    encoded["meta_index"] = label
                    encoded["meta_action"] = teacher_action
                    encoded["meta_observation"] = observation
                    encoded["meta_group"] = (
                        f"package-{args.seed + index}"
                    )
                    sample = encoded
                    samples.append(encoded)
                action = package.act(observation, legal)
                if sample is not None:
                    trace = getattr(
                        package,
                        "last_decision_trace",
                        {},
                    )
                    sample["meta_weight"] = (
                        5.0
                        if trace.get("decision_source") == "expert"
                        else 1.0
                    )
                decisions += 1
            else:
                action = opponent.act(observation, legal)
            if action not in set(legal):
                raise RuntimeError(
                    f"illegal action for player {player}: {action}"
                )
            result = env.step(action)
            observation = result.observation
            if result.done:
                break
        state = env.state
        assert state is not None
        match_reports.append(
            {
                "match": index,
                "benchmark": benchmark,
                "seat": candidate_seat,
                "winner": state.winner,
                "decisions": decisions,
            }
        )
        if (index + 1) % 100 == 0:
            print(f"collected {index + 1}/{args.matches}", flush=True)

    if not samples:
        raise RuntimeError("no package DAgger samples were produced")
    dataset = zip_samples(samples)
    if args.base_dataset:
        dataset = _merge(
            SampleSet.load(Path(args.base_dataset)),
            dataset,
        )
    output = dataset.save(Path(args.out))
    candidate_wins = sum(
        item["winner"] == item["seat"] for item in match_reports
    )
    decided = sum(
        item["winner"] is not None for item in match_reports
    )
    report = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "matches": args.matches,
        "dagger_samples": len(samples),
        "total_samples": len(dataset),
        "candidate_win_rate": candidate_wins / max(1, decided),
        "dataset": str(output),
        "training_locations": list(location_pool),
    }
    Path(args.report).write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
