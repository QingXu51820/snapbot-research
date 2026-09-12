"""Head-to-head evaluation with win rate and cube EV."""

from __future__ import annotations

import random
from typing import Any, Sequence

from snapbot.cards import Registry, default_registry
from snapbot.engine.env import MatchConfig, SnapEnv, default_deck


def play_match(
    agent0,
    agent1,
    *,
    deck0: Sequence[str] | None = None,
    deck1: Sequence[str] | None = None,
    seed: int = 0,
    registry: Registry | None = None,
    max_steps: int = 256,
) -> dict[str, Any]:
    registry = registry or default_registry()
    deck0 = tuple(deck0 or default_deck(registry))
    deck1 = tuple(deck1 or default_deck(registry))
    env = SnapEnv(MatchConfig(deck0=deck0, deck1=deck1, seed=seed, registry=registry, max_steps=max_steps))
    observation = env.reset()
    for agent in (agent0, agent1):
        if hasattr(agent, "reset"):
            agent.reset()
    steps = 0
    while steps < max_steps:
        legal = env.legal_actions()
        if not legal:
            break
        player = env.current_player
        agent = agent0 if player == 0 else agent1
        action = agent.act(observation, legal)
        result = env.step(action)
        observation = result.observation
        steps += 1
        if result.done:
            break
    state = env.state
    assert state is not None
    return {
        "seed": seed,
        "winner": state.winner,
        "cubes": state.cubes,
        "turns": state.turn,
        "steps": steps,
    }


def evaluate(
    agent0,
    agent1,
    *,
    matches: int = 100,
    seed: int = 0,
    registry: Registry | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    rng = random.Random(seed)
    results = []
    for index in range(matches):
        match_seed = seed * 100000 + index
        # Alternate sides so deck/priority asymmetry does not favour one agent.
        first, second = (agent0, agent1) if index % 2 == 0 else (agent1, agent0)
        result = play_match(first, second, seed=match_seed, registry=registry)
        if index % 2 == 1 and result["winner"] is not None:
            result["winner"] = 1 - result["winner"]
        results.append(result)
        if verbose and index % 25 == 0:
            print(f"  eval {index}/{matches}")
    wins = sum(1 for r in results if r["winner"] == 0)
    losses = sum(1 for r in results if r["winner"] == 1)
    draws = sum(1 for r in results if r["winner"] is None)
    cube_delta = sum((r["cubes"] if r["winner"] == 0 else -r["cubes"]) for r in results if r["winner"] is not None)
    return {
        "matches": matches,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate": wins / max(1, wins + losses),
        "mean_cubes": cube_delta / max(1, matches),
        "avg_turns": sum(r["turns"] for r in results) / max(1, matches),
    }
