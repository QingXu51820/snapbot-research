"""Opponent pool for self-play: past checkpoints plus scripted baselines."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from snapbot.agents import GreedyAgent, RandomAgent
from snapbot.cards import Registry, default_registry
from snapbot.ml.policy_agent import PolicyAgent


@dataclass
class LeagueConfig:
    latest_weight: float = 0.5
    history_weight: float = 0.3
    scripted_weight: float = 0.2
    history_size: int = 8


@dataclass
class League:
    model: Any
    registry: Registry = field(default_factory=default_registry)
    device: str = "cpu"
    config: LeagueConfig = field(default_factory=LeagueConfig)
    snapshots: list[dict] = field(default_factory=list)
    _snapshot_agents: list[PolicyAgent] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.scripted: list[tuple[str, Any]] = [
            ("greedy", GreedyAgent()),
            ("random", RandomAgent(seed=17)),
        ]

    def snapshot(self) -> None:
        state = {key: value.detach().cpu().clone() for key, value in self.model.state_dict().items()}
        self.snapshots.append(state)
        if len(self.snapshots) > self.config.history_size:
            self.snapshots.pop(0)

    def _agent_for_snapshot(self, state: dict, index: int) -> PolicyAgent:
        from snapbot.ml.model import SnapPolicy

        model = SnapPolicy(self.model.config)
        model.load_state_dict(state)
        model.eval()
        agent = PolicyAgent(model, registry=self.registry, device=self.device, name=f"snapshot-{index}")
        return agent

    def sample_opponent(self, rng: random.Random) -> Any:
        weights = [self.config.latest_weight]
        if self.snapshots:
            weights.append(self.config.history_weight)
        weights.append(self.config.scripted_weight)
        roll = rng.random() * sum(weights)
        if roll < weights[0] or not self.snapshots and len(weights) == 2 and roll < sum(weights):
            return PolicyAgent(self.model, registry=self.registry, device=self.device, name="latest")
        if len(weights) == 3 and roll < weights[0] + weights[1] and self.snapshots:
            index = rng.randrange(len(self.snapshots))
            if index >= len(self._snapshot_agents):
                self._snapshot_agents.append(self._agent_for_snapshot(self.snapshots[index], index))
            return self._snapshot_agents[index]
        return rng.choice(self.scripted)[1]

    def describe(self) -> dict[str, int]:
        return {"snapshots": len(self.snapshots), "scripted": len(self.scripted)}
