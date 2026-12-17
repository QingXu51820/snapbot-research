"""Collect DAgger samples from learner-visited states with expert labels."""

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
from snapbot.catalog import CatalogStore
from snapbot.engine.env import MatchConfig, SnapEnv
from snapbot.live.deck_strategy import DeckStrategy
from snapbot.ml.actions import action_index
from snapbot.ml.dataset import SampleSet, KEYS, stack_sample_arrays
from snapbot.ml.gate import require_training_registry
from snapbot.ml.model import SnapPolicy, resolve_device
from snapbot.ml.policy_agent import PolicyAgent
from snapbot.ml.ppo import training_legal_actions
from snapbot.ml.tensorizer import CardVocab, encode_observation


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--deck", required=True)
    parser.add_argument("--strategy", required=True)
    parser.add_argument("--catalog-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--base-dataset", default=None)
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--min-retreat-turn", type=int, default=5)
    parser.add_argument(
        "--opponent",
        choices=["expert", "greedy", "mix"],
        default="expert",
    )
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
    model = SnapPolicy.load(Path(args.checkpoint)).to(device).eval()
    learner = PolicyAgent(
        model,
        registry=registry,
        device=device,
        deterministic=True,
    )
    expert = ComboAgent(strategy, registry=registry)
    greedy = GreedyAgent()
    vocab = CardVocab.for_model(model, registry)
    samples: list[dict] = []
    episode_results: list[dict] = []

    for episode in range(args.episodes):
        env = SnapEnv(
            MatchConfig(
                deck0=tuple(deck.card_def_ids),
                deck1=tuple(deck.card_def_ids),
                seed=args.seed + episode,
                registry=registry,
            )
        )
        observation = env.reset()
        learner.reset()
        expert.reset()
        greedy.reset()
        opponent = (
            greedy
            if args.opponent == "greedy"
            else expert
            if args.opponent == "expert"
            else greedy
            if episode % 2 == 0
            else expert
        )
        decisions = 0
        while True:
            legal = training_legal_actions(
                env.legal_actions(),
                turn=int(observation.get("turn", 0)),
                min_retreat_turn=args.min_retreat_turn,
            )
            if not legal:
                break
            player = env.current_player
            if player == 0:
                expert_action = expert.act(observation, legal)
                index = action_index(observation, expert_action)
                if index is not None:
                    encoded = encode_observation(
                        observation,
                        vocab=vocab,
                        registry=registry,
                    )
                    encoded["meta_index"] = index
                    encoded["meta_action"] = expert_action
                    encoded["meta_observation"] = observation
                    encoded["meta_group"] = f"dagger-{args.seed + episode}"
                    samples.append(encoded)
                action = learner.act(observation, legal)
                decisions += 1
            else:
                action = opponent.act(observation, legal)
            result = env.step(action)
            observation = result.observation
            if result.done:
                break
        state = env.state
        assert state is not None
        episode_results.append(
            {
                "seed": args.seed + episode,
                "winner": state.winner,
                "cubes": state.cubes,
                "decisions": decisions,
            }
        )

    if not samples:
        raise RuntimeError("no DAgger samples were produced")
    arrays = stack_sample_arrays(samples)
    actions = np.asarray(
        [int(sample["meta_index"]) for sample in samples],
        dtype=np.int64,
    )
    rewards = np.zeros(len(actions), dtype=np.float32)
    base_groups: np.ndarray | None = None
    if args.base_dataset:
        base = SampleSet.load(Path(args.base_dataset))
        base_groups = base.groups
        for key in KEYS:
            left = base.arrays[key]
            right = arrays[key]
            if key not in {
                "candidate_ids",
                "candidate_features",
                "legal_mask",
            }:
                arrays[key] = np.concatenate([left, right], axis=0)
                continue
            width = max(left.shape[1], right.shape[1])
            padded = []
            for value in (left, right):
                if value.shape[1] == width:
                    padded.append(value)
                    continue
                padding = [(0, 0)] * value.ndim
                padding[1] = (0, width - value.shape[1])
                padded.append(
                    np.pad(
                        value,
                        padding,
                        mode="constant",
                        constant_values=0,
                    )
                )
            arrays[key] = np.concatenate(padded, axis=0)
        actions = np.concatenate([base.actions, actions], axis=0)
        rewards = np.concatenate([base.rewards, rewards], axis=0)
    dataset = SampleSet(arrays=arrays, actions=actions, rewards=rewards)
    groups = []
    if args.base_dataset and base_groups is None:
        groups = None
    else:
        if base_groups is not None:
            groups.extend(str(value) for value in base_groups)
        groups.extend(
            str(sample["meta_group"])
            for sample in samples
        )
    if groups is not None:
        dataset.groups = np.asarray(groups, dtype=str)
    output = dataset.save(Path(args.out))
    summary = {
        "episodes": args.episodes,
        "dagger_samples": len(samples),
        "total_samples": len(dataset),
        "learner_wins": sum(item["winner"] == 0 for item in episode_results),
        "expert_wins": sum(item["winner"] == 1 for item in episode_results),
        "draws": sum(item["winner"] is None for item in episode_results),
        "avg_decisions": (
            sum(item["decisions"] for item in episode_results)
            / max(1, len(episode_results))
        ),
        "dataset": str(output),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
