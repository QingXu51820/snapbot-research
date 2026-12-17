"""Collect Snap-vs-wait labels by rolling both branches to match end."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from snapbot.agent.config import DeckConfig
from snapbot.agents import ComboAgent, GreedyAgent
from snapbot.catalog import CatalogStore
from snapbot.engine.env import MatchConfig, SnapEnv
from snapbot.knowledge.active_locations import active_location_ids
from snapbot.knowledge.strategy_profiles import StrategyProfiles
from snapbot.live.deck_strategy import DeckStrategy
from snapbot.meta.snapcomplete import load_saved_opponent_decks
from snapbot.ml.actions import action_index
from snapbot.ml.counterfactual import preferred_snap_branch
from snapbot.ml.dataset import zip_samples
from snapbot.ml.model import SnapPolicy, resolve_device
from snapbot.ml.policy_agent import PolicyAgent
from snapbot.ml.snap_gate import SnapDecisionHead
from snapbot.ml.tensorizer import CardVocab, encode_observation
from snapbot.types import ActionType


def _terminal_cube(state, learner: int) -> float:
    if state is None or state.winner is None:
        return 0.0
    return float(
        state.cubes
        if state.winner == learner
        else -state.cubes
    )


def _run_branch(
    *,
    source_state,
    first_action,
    learner: int,
    model,
    registry,
    strategy,
    profiles,
    opponent_factory,
    deck0,
    deck1,
    location_pool,
    device: str,
    suppress_snap_turn: int | None = None,
    snap_gate=None,
    snap_gate_threshold: float = 0.5,
) -> tuple[float, bool]:
    branch_state = copy.deepcopy(source_state)
    branch_state.registry = registry
    env = SnapEnv(
        MatchConfig(
            deck0=tuple(deck0),
            deck1=tuple(deck1),
            seed=branch_state.seed,
            registry=registry,
            location_pool=tuple(location_pool),
        )
    )
    env.state = branch_state
    env._episode_steps = 0
    observation = env.observation()
    learner_agent = PolicyAgent(
        model,
        registry=registry,
        device=device,
        deterministic=True,
        profiles=profiles,
        snap_gate=snap_gate,
        snap_gate_threshold=snap_gate_threshold,
    )
    opponent = opponent_factory()
    if hasattr(opponent, "reset"):
        opponent.reset()
    result = env.step(first_action)
    observation = result.observation
    steps = 1
    while not result.done and steps < 256:
        legal = env.legal_actions()
        if not legal:
            break
        player = env.current_player
        if (
            player == learner
            and suppress_snap_turn is not None
            and env.state is not None
            and env.state.turn == suppress_snap_turn
        ):
            legal = [
                action
                for action in legal
                if action.type is not ActionType.SNAP
            ]
        agent = learner_agent if player == learner else opponent
        action = agent.act(observation, legal)
        result = env.step(action)
        observation = result.observation
        steps += 1
    return _terminal_cube(env.state, learner), bool(result.done)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--deck", type=Path, required=True)
    parser.add_argument("--strategy", type=Path, required=True)
    parser.add_argument("--catalog-root", type=Path, required=True)
    parser.add_argument("--opponent-decks-json", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-decisions-per-match", type=int, default=2)
    parser.add_argument("--minimum-advantage", type=float, default=0.0)
    parser.add_argument("--snap-gate", type=Path)
    parser.add_argument("--snap-gate-threshold", type=float)
    args = parser.parse_args()

    snapshot = CatalogStore(args.catalog_root).load_current()
    if snapshot is None:
        raise RuntimeError("no active catalogue snapshot")
    from snapbot.cards import Registry

    registry = Registry.from_snapshot(snapshot)
    deck = list(DeckConfig.load(args.deck).card_def_ids)
    strategy = DeckStrategy.load(args.strategy)
    profiles = StrategyProfiles.build(registry)
    opponent_decks = [
        list(candidate)
        for candidate in load_saved_opponent_decks(
            args.opponent_decks_json
        )
        if all(registry.try_card(card) is not None for card in candidate)
    ]
    location_pool = active_location_ids(registry)
    device = resolve_device(args.device)
    model = SnapPolicy.load(args.checkpoint).to(device).eval()
    vocab = CardVocab.for_model(model, registry)
    snap_gate = None
    snap_gate_threshold = 0.5
    if args.snap_gate is not None:
        snap_gate, gate_payload = SnapDecisionHead.load(
            args.snap_gate,
            device=device,
        )
        snap_gate_threshold = float(
            gate_payload.get("threshold", 0.5)
        )
        if args.snap_gate_threshold is not None:
            snap_gate_threshold = args.snap_gate_threshold

    samples: list[dict] = []
    label_counts = {"snap": 0, "continue": 0}
    advantages: list[float] = []
    unfinished = 0
    for episode in range(args.episodes):
        benchmark_name = "greedy" if episode % 2 == 0 else "combo"
        opponent_deck = opponent_decks[episode % len(opponent_decks)]
        learner = episode % 2
        deck0 = deck if learner == 0 else opponent_deck
        deck1 = opponent_deck if learner == 0 else deck
        env = SnapEnv(
            MatchConfig(
                deck0=tuple(deck0),
                deck1=tuple(deck1),
                seed=args.seed * 1_000_003 + episode,
                registry=registry,
                location_pool=tuple(location_pool),
            )
        )
        observation = env.reset()

        def opponent_factory():
            return (
                GreedyAgent(registry=registry, profiles=profiles)
                if benchmark_name == "greedy"
                else ComboAgent(
                    strategy,
                    registry=registry,
                    profiles=profiles,
                )
            )

        learner_agent = PolicyAgent(
            model,
            registry=registry,
            device=device,
            deterministic=True,
            profiles=profiles,
            snap_gate=snap_gate,
            snap_gate_threshold=snap_gate_threshold,
        )
        expert = ComboAgent(
            strategy,
            registry=registry,
            profiles=profiles,
        )
        main_opponent = opponent_factory()
        if hasattr(main_opponent, "reset"):
            main_opponent.reset()
        sampled = 0
        steps = 0
        while steps < 256:
            legal = env.legal_actions()
            if not legal:
                break
            player = env.current_player
            if player == learner:
                snap_action = next(
                    (
                        action
                        for action in legal
                        if action.type is ActionType.SNAP
                    ),
                    None,
                )
                continue_legal = [
                    action
                    for action in legal
                    if action.type
                    not in {ActionType.SNAP, ActionType.RETREAT}
                ]
                if (
                    snap_action is not None
                    and continue_legal
                    and sampled < args.max_decisions_per_match
                ):
                    continue_action = expert.act(
                        observation,
                        continue_legal,
                    )
                    snap_cube, snap_finished = _run_branch(
                        source_state=env.state,
                        first_action=snap_action,
                        learner=learner,
                        model=model,
                        registry=registry,
                        strategy=strategy,
                        profiles=profiles,
                        opponent_factory=opponent_factory,
                        deck0=deck0,
                        deck1=deck1,
                        location_pool=location_pool,
                        device=device,
                        suppress_snap_turn=None,
                        snap_gate=snap_gate,
                        snap_gate_threshold=snap_gate_threshold,
                    )
                    wait_cube, wait_finished = _run_branch(
                        source_state=env.state,
                        first_action=continue_action,
                        learner=learner,
                        model=model,
                        registry=registry,
                        strategy=strategy,
                        profiles=profiles,
                        opponent_factory=opponent_factory,
                        deck0=deck0,
                        deck1=deck1,
                        location_pool=location_pool,
                        device=device,
                        suppress_snap_turn=int(env.state.turn),
                        snap_gate=snap_gate,
                        snap_gate_threshold=snap_gate_threshold,
                    )
                    if not snap_finished or not wait_finished:
                        unfinished += 1
                    else:
                        preferred = preferred_snap_branch(
                            snap_cube,
                            wait_cube,
                            minimum_advantage=args.minimum_advantage,
                        )
                        preferred_action = (
                            snap_action
                            if preferred == "snap"
                            else continue_action
                        )
                        index = action_index(
                            observation,
                            preferred_action,
                        )
                        snap_index = action_index(
                            observation,
                            snap_action,
                        )
                        continue_index = action_index(
                            observation,
                            continue_action,
                        )
                        if (
                            index is not None
                            and snap_index is not None
                            and continue_index is not None
                        ):
                            encoded = encode_observation(
                                observation,
                                vocab=vocab,
                                registry=registry,
                                profiles=profiles,
                            )
                            binary_mask = np.zeros_like(
                                encoded["legal_mask"],
                                dtype=np.bool_,
                            )
                            binary_mask[snap_index] = True
                            binary_mask[continue_index] = True
                            encoded["legal_mask"] = binary_mask
                            advantage = snap_cube - wait_cube
                            encoded["meta_index"] = index
                            encoded["meta_action"] = preferred_action
                            encoded["meta_observation"] = observation
                            encoded["meta_group"] = (
                                f"counterfactual-{episode}"
                            )
                            encoded["reward"] = advantage
                            samples.append(encoded)
                            label_counts[preferred] += 1
                            advantages.append(advantage)
                    sampled += 1
                action = learner_agent.act(observation, legal)
            else:
                action = main_opponent.act(observation, legal)
            result = env.step(action)
            observation = result.observation
            steps += 1
            if result.done:
                break
        if (episode + 1) % 25 == 0:
            print(f"collected {episode + 1}/{args.episodes}", flush=True)

    if not samples:
        raise RuntimeError("no finished counterfactual samples")
    dataset = zip_samples(samples)
    dataset.save(args.out)
    report = {
        "checkpoint": str(args.checkpoint.resolve()),
        "episodes": args.episodes,
        "samples": len(dataset),
        "labels": label_counts,
        "mean_snap_advantage": (
            sum(advantages) / len(advantages)
        ),
        "positive_snap_advantage": sum(
            advantage > 0 for advantage in advantages
        ),
        "unfinished_branches": unfinished,
        "snap_gate": (
            str(args.snap_gate.resolve())
            if args.snap_gate is not None
            else None
        ),
        "snap_gate_threshold": (
            snap_gate_threshold
            if snap_gate is not None
            else None
        ),
        "dataset": str(args.out),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
