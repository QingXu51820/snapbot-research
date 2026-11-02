"""PPO self-play against a league of past checkpoints and scripted bots."""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from snapbot.agents import GreedyAgent
from snapbot.cards import Registry, default_registry
from snapbot.engine.env import MatchConfig, SnapEnv, default_deck
from snapbot.ml.actions import index_to_action
from snapbot.ml.dataset import KEYS, stack_sample_arrays
from snapbot.ml.evaluate import evaluate
from snapbot.ml.league import League, LeagueConfig
from snapbot.ml.model import (
    ModelConfig,
    SnapPolicy,
    TORCH_AVAILABLE,
    batch_from_samples,
    resolve_device,
)
from snapbot.ml.policy_agent import PolicyAgent
from snapbot.ml.tensorizer import CardVocab, encode_observation
from snapbot.types import ActionType

if TORCH_AVAILABLE:  # pragma: no branch
    import torch


@dataclass
class PPOConfig:
    updates: int = 100
    matches_per_update: int = 32
    epochs: int = 4
    minibatch: int = 256
    gamma: float = 1.0
    lam: float = 0.95
    clip: float = 0.2
    lr: float = 1e-4
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 1.0
    device: str = "cpu"
    seed: int = 0
    snapshot_every: int = 10
    eval_every: int = 20
    eval_matches: int = 40
    d_model: int = 128
    layers: int = 4
    heads: int = 4
    league: LeagueConfig = field(default_factory=LeagueConfig)


def _model_for(vocab_size: int, config: PPOConfig) -> "SnapPolicy":
    return SnapPolicy(
        ModelConfig(vocab_size=vocab_size, d_model=config.d_model, layers=config.layers, heads=config.heads)
    ).to(config.device)


def collect_update(
    model,
    *,
    registry: Registry,
    vocab: CardVocab,
    league: League,
    rng: random.Random,
    config: PPOConfig,
    deck: list[str],
    opponent_decks: list[list[str]] | None = None,
) -> dict[str, Any]:
    """Run matches and return PPO training arrays from player 0's perspective."""

    samples: list[dict[str, np.ndarray]] = []
    rewards: list[float] = []
    dones: list[float] = []
    values: list[float] = []
    log_probs: list[float] = []
    actions: list[int] = []
    match_stats: list[dict[str, Any]] = []

    for match_index in range(config.matches_per_update):
        seed = rng.randrange(1 << 30)
        opponent_deck = rng.choice(opponent_decks) if opponent_decks else deck
        env = SnapEnv(
            MatchConfig(
                deck0=tuple(deck),
                deck1=tuple(opponent_deck),
                seed=seed,
                registry=registry,
            )
        )
        observation = env.reset()
        opponent = league.sample_opponent(rng)
        if hasattr(opponent, "reset"):
            opponent.reset()
        trajectory: list[dict[str, np.ndarray]] = []
        step = 0
        finished = False
        while step < 256:
            legal = env.legal_actions()
            if not legal:
                break
            player = env.current_player
            if player == 0:
                encoded = encode_observation(observation, vocab=vocab, registry=registry)
                batch = batch_from_samples([encoded], device=config.device)
                with torch.no_grad():
                    index, log_prob, value = model.act(batch, deterministic=False)
                chosen = int(index.item())
                action = index_to_action(observation, chosen)
                if action is None or action not in set(legal):
                    action = legal[0]
                    chosen = _canonical_index(action, observation)
                    if chosen is None:
                        break
                trajectory.append(encoded)
                actions.append(chosen)
                log_probs.append(float(log_prob.item()))
                values.append(float(value.item()))
                rewards.append(0.0)
                dones.append(0.0)
            else:
                action = opponent.act(observation, legal)
                if action not in set(legal):
                    action = legal[0]
            result = env.step(action)
            observation = result.observation
            step += 1
            if result.done:
                finished = True
                state = env.state
                terminal = 0.0
                if state is not None and state.winner is not None:
                    terminal = float(state.cubes if state.winner == 0 else -state.cubes)
                if rewards:
                    rewards[-1] = terminal
                    dones[-1] = 1.0
                break
        samples.extend(trajectory)
        state = env.state
        match_stats.append(
            {
                "winner": state.winner if state else None,
                "cubes": state.cubes if state else 0,
                "finished": finished,
            }
        )

    if not samples:
        return {"samples": 0, "matches": match_stats}

    # GAE (episodes are independent, rewards are terminal only).
    returns = [0.0] * len(rewards)
    advantages = [0.0] * len(rewards)
    last_gae = 0.0
    next_value = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        non_terminal = 1.0 - dones[index]
        delta = rewards[index] + config.gamma * next_value * non_terminal - values[index]
        last_gae = delta + config.gamma * config.lam * non_terminal * last_gae
        advantages[index] = last_gae
        returns[index] = last_gae + values[index]
        next_value = values[index]

    arrays = stack_sample_arrays(samples)
    arrays["actions"] = np.asarray(actions, dtype=np.int64)
    arrays["log_probs"] = np.asarray(log_probs, dtype=np.float32)
    arrays["values"] = np.asarray(values, dtype=np.float32)
    arrays["returns"] = np.asarray(returns, dtype=np.float32)
    arrays["advantages"] = np.asarray(advantages, dtype=np.float32)
    return {"samples": len(samples), "arrays": arrays, "matches": match_stats}


def _canonical_index(action, observation) -> int | None:
    from snapbot.ml.actions import action_index

    return action_index(observation, action)


def ppo_update(model, arrays: dict[str, np.ndarray], optimiser, config: PPOConfig) -> dict[str, float]:
    model.train()
    total = arrays["actions"].shape[0]
    indices = np.arange(total)
    np.random.shuffle(indices)
    policy_losses, value_losses, entropies = [], [], []
    advantages = arrays["advantages"]
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    for start in range(0, total, config.minibatch):
        batch_idx = indices[start : start + config.minibatch]
        batch_samples = [
            {key: arrays[key][index] for key in KEYS}
            for index in batch_idx
        ]
        batch = batch_from_samples(batch_samples, device=config.device)
        actions = torch.as_tensor(arrays["actions"][batch_idx], device=config.device)
        old_log_probs = torch.as_tensor(arrays["log_probs"][batch_idx], device=config.device)
        returns = torch.as_tensor(arrays["returns"][batch_idx], device=config.device)
        adv = torch.as_tensor(advantages[batch_idx], device=config.device)
        for _ in range(config.epochs):
            log_probs, entropy, values = model.evaluate_actions(batch, actions)
            ratio = (log_probs - old_log_probs).exp()
            unclipped = ratio * adv
            clipped = torch.clamp(ratio, 1.0 - config.clip, 1.0 + config.clip) * adv
            policy_loss = -torch.min(unclipped, clipped).mean()
            value_loss = torch.nn.functional.mse_loss(values, returns)
            entropy_bonus = entropy.mean()
            loss = policy_loss + config.value_coef * value_loss - config.entropy_coef * entropy_bonus
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimiser.step()
            policy_losses.append(float(policy_loss.item()))
            value_losses.append(float(value_loss.item()))
            entropies.append(float(entropy_bonus.item()))
    return {
        "policy_loss": float(np.mean(policy_losses)) if policy_losses else 0.0,
        "value_loss": float(np.mean(value_losses)) if value_losses else 0.0,
        "entropy": float(np.mean(entropies)) if entropies else 0.0,
    }


def train_ppo(
    *,
    config: PPOConfig | None = None,
    output_dir: Path,
    resume: Path | None = None,
    registry: Registry | None = None,
    deck: list[str] | None = None,
    opponent_decks: list[list[str]] | None = None,
) -> dict[str, Any]:
    if not TORCH_AVAILABLE:  # pragma: no cover
        raise RuntimeError("torch is not installed; install torch to train")
    config = config or PPOConfig()
    config.device = resolve_device(config.device)
    registry = registry or default_registry()
    vocab = CardVocab(registry)
    rng = random.Random(config.seed)
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    model = _model_for(len(vocab), config)
    if resume is not None:
        payload = torch.load(resume, map_location=config.device, weights_only=False)
        model.load_state_dict(payload["state_dict"])
    optimiser = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=1e-4)
    league = League(model=model, registry=registry, device=config.device, config=config.league)
    deck = list(deck or default_deck(registry))
    if len(deck) != 12 or len(set(deck)) != 12:
        raise ValueError("training deck must contain 12 unique card def ids")
    if opponent_decks is not None:
        opponent_decks = [list(candidate) for candidate in opponent_decks]
        if not opponent_decks:
            raise ValueError("opponent deck pool cannot be empty")
        for candidate in opponent_decks:
            if len(candidate) != 12 or len(set(candidate)) != 12:
                raise ValueError("every opponent deck must contain 12 unique card def ids")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    history: list[dict[str, Any]] = []
    started = time.time()
    for update in range(1, config.updates + 1):
        rollout = collect_update(
            model,
            registry=registry,
            vocab=vocab,
            league=league,
            rng=rng,
            config=config,
            deck=deck,
            opponent_decks=opponent_decks,
        )
        if rollout["samples"] == 0:
            break
        metrics = ppo_update(model, rollout["arrays"], optimiser, config)
        wins = sum(1 for m in rollout["matches"] if m["winner"] == 0)
        losses = sum(1 for m in rollout["matches"] if m["winner"] == 1)
        metrics.update(
            {
                "update": update,
                "samples": rollout["samples"],
                "train_win_rate": wins / max(1, wins + losses),
            }
        )
        if update % config.eval_every == 0 or update == config.updates:
            metrics["eval_vs_greedy"] = evaluate(
                PolicyAgent(model, registry=registry, device=config.device, name="candidate"),
                GreedyAgent(),
                matches=config.eval_matches,
                seed=config.seed + update,
                registry=registry,
            )
        history.append(metrics)
        print(
            f"update {update}: samples={metrics['samples']} "
            f"pi={metrics['policy_loss']:.4f} v={metrics['value_loss']:.4f} "
            f"win={metrics['train_win_rate']:.3f}"
        )
        if update % config.snapshot_every == 0:
            league.snapshot()
            model.save(output_dir / f"checkpoint-{update:06d}.pt")
        model.save(output_dir / "latest.pt")
    model.save(output_dir / "latest.pt")
    result = {"updates": len(history), "history": history, "seconds": round(time.time() - started, 2)}
    (output_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
