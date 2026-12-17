"""PPO against decisions made interactively by the assistant."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
TOOLS_ROOT = Path(__file__).resolve().parent
if str(TOOLS_ROOT) not in sys.path:
    sys.path.insert(0, str(TOOLS_ROOT))

from snapbot.agent.config import DeckConfig
from snapbot.agents import ComboAgent
from snapbot.catalog import CatalogStore
from snapbot.cards import default_registry
from snapbot.engine.env import MatchConfig, SnapEnv
from snapbot.live.deck_strategy import DeckStrategy
from snapbot.ml.dataset import KEYS, stack_sample_arrays
from snapbot.ml.gate import require_training_registry
from snapbot.ml.model import (
    ModelConfig,
    SnapPolicy,
    batch_from_samples,
    resolve_device,
)
from snapbot.ml.ppo import (
    PPOConfig,
    model_training_action,
    ppo_update,
    training_legal_actions,
)
from snapbot.ml.tensorizer import CardVocab, encode_observation
from snapbot.paths import DATA_DIR
from play_manual_match import _choose_action

import torch


def _arrays_for_episode(
    samples: list[dict[str, np.ndarray]],
    actions: list[int],
    log_probs: list[float],
    values: list[float],
    rewards: list[float],
    dones: list[float],
    config: PPOConfig,
) -> dict[str, np.ndarray]:
    returns = [0.0] * len(rewards)
    advantages = [0.0] * len(rewards)
    last_gae = 0.0
    next_value = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        non_terminal = 1.0 - dones[index]
        delta = (
            rewards[index]
            + config.gamma * next_value * non_terminal
            - values[index]
        )
        last_gae = (
            delta
            + config.gamma * config.lam * non_terminal * last_gae
        )
        advantages[index] = last_gae
        returns[index] = last_gae + values[index]
        next_value = values[index]
    arrays = stack_sample_arrays(samples)
    arrays["actions"] = np.asarray(actions, dtype=np.int64)
    arrays["log_probs"] = np.asarray(log_probs, dtype=np.float32)
    arrays["values"] = np.asarray(values, dtype=np.float32)
    arrays["returns"] = np.asarray(returns, dtype=np.float32)
    arrays["advantages"] = np.asarray(advantages, dtype=np.float32)
    return arrays


def _concatenate_episodes(
    episodes: list[dict[str, np.ndarray]],
) -> dict[str, np.ndarray]:
    combined: dict[str, np.ndarray] = {}
    for key in episodes[0]:
        values = [episode[key] for episode in episodes]
        if values[0].ndim < 2:
            combined[key] = np.concatenate(values, axis=0)
            continue
        width = max(value.shape[1] for value in values)
        padded = []
        for value in values:
            if value.shape[1] == width:
                padded.append(value)
                continue
            padding = [(0, 0)] * value.ndim
            padding[1] = (0, width - value.shape[1])
            padded.append(
                np.pad(value, padding, mode="constant", constant_values=0)
            )
        combined[key] = np.concatenate(padded, axis=0)
    return combined


def main() -> int:
    parser = argparse.ArgumentParser()
    checkpoint_group = parser.add_mutually_exclusive_group(required=True)
    checkpoint_group.add_argument("--checkpoint")
    checkpoint_group.add_argument("--new-model", action="store_true")
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--deck",
        default="runs/zabu-front-row.deck.json",
    )
    parser.add_argument(
        "--strategy",
        default="runs/zabu-front-row.strategy.json",
    )
    parser.add_argument("--matches", type=int, default=1)
    parser.add_argument("--update-every", type=int, default=3)
    parser.add_argument(
        "--assistant",
        choices=["human", "combo"],
        default="human",
    )
    parser.add_argument("--min-retreat-turn", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--catalog-root",
        default=str(DATA_DIR / "catalog"),
    )
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--exploration", type=float, default=0.05)
    args = parser.parse_args()

    deck = DeckConfig.load(Path(args.deck))
    snapshot = CatalogStore(Path(args.catalog_root)).load_current()
    if snapshot is None:
        raise RuntimeError("no active catalogue snapshot")
    registry = require_training_registry(snapshot, deck=deck.card_def_ids)
    strategy = DeckStrategy.load(Path(args.strategy))
    device = resolve_device(args.device)
    vocab = CardVocab(registry)
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    if args.new_model:
        model = SnapPolicy(
            ModelConfig(vocab_size=len(vocab)),
            vocabulary=vocab,
        ).to(device)
        model.save(output / "initial.pt")
        print(f"initialized new model at {output / 'initial.pt'}")
    else:
        model = SnapPolicy.load(Path(args.checkpoint)).to(device)
        vocab = CardVocab.for_model(model, registry)
    rng = random.Random(args.seed)
    assistant_agent = ComboAgent(strategy, registry=registry)
    config = PPOConfig(
        epochs=4,
        minibatch=256,
        lr=args.lr,
        device=device,
        seed=args.seed,
        exploration=args.exploration,
        min_retreat_turn=args.min_retreat_turn,
    )
    optimistic = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4,
    )
    history: list[dict[str, Any]] = []
    pending_arrays: list[dict[str, np.ndarray]] = []

    for match_index in range(args.matches):
        seed = args.seed + match_index
        env = SnapEnv(
            MatchConfig(
                deck0=tuple(deck.card_def_ids),
                deck1=tuple(deck.card_def_ids),
                seed=seed,
                registry=registry,
            )
        )
        observation = env.reset()
        samples: list[dict[str, np.ndarray]] = []
        actions: list[int] = []
        log_probs: list[float] = []
        values: list[float] = []
        rewards: list[float] = []
        dones: list[float] = []
        assistant_actions: list[dict[str, Any]] = []
        print(f"\nMANUAL PPO MATCH {match_index + 1}/{args.matches}")
        assistant_agent.reset()

        while True:
            legal = training_legal_actions(
                env.legal_actions(),
                turn=int(observation.get("turn", 0)),
                min_retreat_turn=args.min_retreat_turn,
            )
            if not legal:
                break
            player = env.current_player
            if player != 0:
                action = (
                    assistant_agent.act(observation, legal)
                    if args.assistant == "combo"
                    else _choose_action(observation, legal)
                )
                assistant_actions.append(
                    {
                        "turn": observation.get("turn"),
                        "type": action.type.value,
                        "card_eid": action.card_eid,
                        "card_def_id": action.card_def_id,
                        "location": action.location,
                    }
                )
            else:
                encoded = encode_observation(
                    observation,
                    vocab=vocab,
                    registry=registry,
                )
                batch = batch_from_samples([encoded], device=device)
                chosen, log_prob, value, action = model_training_action(
                    model,
                    batch,
                    observation,
                    legal,
                    registry=registry,
                    strategy=strategy,
                    rng=rng,
                    exploration=args.exploration,
                )
                samples.append(encoded)
                actions.append(chosen)
                log_probs.append(log_prob)
                values.append(value)
                rewards.append(0.0)
                dones.append(0.0)
            result = env.step(action)
            observation = result.observation
            if result.done:
                state = env.state
                assert state is not None
                terminal = 0.0
                if state.winner is not None:
                    terminal = (
                        float(state.cubes)
                        if state.winner == 0
                        else -float(state.cubes)
                    )
                if rewards:
                    rewards[-1] = terminal
                    dones[-1] = 1.0
                break

        if not samples:
            raise RuntimeError("model made no decisions in the manual match")
        arrays = _arrays_for_episode(
            samples,
            actions,
            log_probs,
            values,
            rewards,
            dones,
            config,
        )
        state = env.state
        assert state is not None
        pending_arrays.append(arrays)
        metrics: dict[str, Any] = {
            "match": match_index + 1,
            "seed": seed,
            "samples": len(samples),
            "winner": state.winner,
            "winner_name": (
                "model"
                if state.winner == 0
                else "assistant"
                if state.winner == 1
                else "draw"
            ),
            "cubes": state.cubes,
            "retreat_player": state.retreat_player,
            "assistant_actions": assistant_actions,
            "updated": False,
        }
        should_update = (
            len(pending_arrays) >= args.update_every
            or match_index + 1 == args.matches
        )
        if should_update:
            combined = _concatenate_episodes(pending_arrays)
            metrics.update(
                ppo_update(model, combined, optimistic, config)
            )
            metrics["updated"] = True
            metrics["update_matches"] = len(pending_arrays)
            pending_arrays.clear()
            model.save(output / "latest.pt")
        history.append(metrics)
        (output / "metrics.json").write_text(
            json.dumps(
                {"matches": len(history), "history": history},
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print("\nMATCH UPDATE")
        print(
            json.dumps(
                {
                    key: metrics[key]
                    for key in (
                        "match",
                        "samples",
                        "winner_name",
                        "cubes",
                        "updated",
                    )
                    if key in metrics
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
