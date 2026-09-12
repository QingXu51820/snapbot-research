"""Multiprocess self-play for throughput measurements and batch evaluation."""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any, Sequence

from snapbot.agents import GreedyAgent, RandomAgent
from snapbot.cards import default_registry
from snapbot.engine.env import MatchConfig, SnapEnv, default_deck


def make_agent(name: str, seed: int = 0):
    if name == "greedy":
        return GreedyAgent()
    if name == "random":
        return RandomAgent(seed=seed)
    raise KeyError(f"unknown scripted agent: {name}")


def _play_chunk(payload: tuple[str, str, Sequence[int], int]) -> dict[str, Any]:
    agent0_name, agent1_name, seeds, max_steps = payload
    registry = default_registry()
    deck = default_deck(registry)
    agent0 = make_agent(agent0_name, seed=1)
    agent1 = make_agent(agent1_name, seed=2)
    wins = losses = draws = 0
    cube_delta = 0.0
    turns = 0
    for seed in seeds:
        env = SnapEnv(MatchConfig(deck0=tuple(deck), deck1=tuple(deck), seed=int(seed), registry=registry, max_steps=max_steps))
        observation = env.reset()
        steps = 0
        while steps < max_steps:
            legal = env.legal_actions()
            if not legal:
                break
            player = env.current_player
            action = (agent0 if player == 0 else agent1).act(observation, legal)
            result = env.step(action)
            observation = result.observation
            steps += 1
            if result.done:
                break
        state = env.state
        assert state is not None
        if state.winner == 0:
            wins += 1
            cube_delta += state.cubes
        elif state.winner == 1:
            losses += 1
            cube_delta -= state.cubes
        else:
            draws += 1
        turns += state.turn
    return {
        "matches": len(seeds),
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "cube_delta": cube_delta,
        "turns": turns,
    }


@dataclass
class ParallelResult:
    matches: int
    wins: int
    losses: int
    draws: int
    mean_cubes: float
    avg_turns: float
    seconds: float
    games_per_second: float

    def to_json(self) -> dict[str, Any]:
        return {
            "matches": self.matches,
            "wins": self.wins,
            "losses": self.losses,
            "draws": self.draws,
            "win_rate": self.wins / max(1, self.wins + self.losses),
            "mean_cubes": self.mean_cubes,
            "avg_turns": self.avg_turns,
            "seconds": self.seconds,
            "games_per_second": self.games_per_second,
        }


def parallel_selfplay(
    *,
    matches: int = 1000,
    workers: int = 8,
    seed: int = 0,
    agent0: str = "greedy",
    agent1: str = "random",
    max_steps: int = 256,
) -> ParallelResult:
    workers = max(1, workers)
    seeds = list(range(seed, seed + matches))
    chunks = [seeds[index::workers] for index in range(workers)]
    payloads = [(agent0, agent1, chunk, max_steps) for chunk in chunks if chunk]
    started = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        partials = list(pool.map(_play_chunk, payloads))
    seconds = max(1e-9, time.time() - started)
    total = {
        "matches": sum(p["matches"] for p in partials),
        "wins": sum(p["wins"] for p in partials),
        "losses": sum(p["losses"] for p in partials),
        "draws": sum(p["draws"] for p in partials),
        "cube_delta": sum(p["cube_delta"] for p in partials),
        "turns": sum(p["turns"] for p in partials),
    }
    return ParallelResult(
        matches=total["matches"],
        wins=total["wins"],
        losses=total["losses"],
        draws=total["draws"],
        mean_cubes=total["cube_delta"] / max(1, total["matches"]),
        avg_turns=total["turns"] / max(1, total["matches"]),
        seconds=round(seconds, 3),
        games_per_second=round(total["matches"] / seconds, 1),
    )
