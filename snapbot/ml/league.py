"""Opponent pool for self-play: past checkpoints plus scripted baselines."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from snapbot.agents import GreedyAgent, RandomAgent
from snapbot.cards import Registry, default_registry
from snapbot.knowledge.strategy_profiles import StrategyProfiles
from snapbot.ml.policy_agent import PolicyAgent


@dataclass
class LeagueConfig:
    latest_weight: float = 0.5
    history_weight: float = 0.3
    scripted_weight: float = 0.2
    history_size: int = 8
    pfsp_floor: float = 0.05
    result_window: int = 32


@dataclass
class League:
    model: Any
    registry: Registry = field(default_factory=default_registry)
    device: str = "cpu"
    config: LeagueConfig = field(default_factory=LeagueConfig)
    snapshots: list[dict] = field(default_factory=list)
    _snapshot_agents: list[PolicyAgent | None] = field(default_factory=list)
    _latest_agent: PolicyAgent | None = None
    results: dict[str, list[float]] = field(default_factory=dict)
    profiles: StrategyProfiles | None = None

    def __post_init__(self) -> None:
        if self.profiles is None:
            self.profiles = StrategyProfiles.build(self.registry)
        self.scripted: list[tuple[str, Any]] = [
            (
                "greedy",
                GreedyAgent(
                    registry=self.registry,
                    profiles=self.profiles,
                ),
            ),
            ("random", RandomAgent(seed=17)),
        ]

    def snapshot(self) -> None:
        state = {
            key: value.detach().cpu().clone()
            for key, value in self.model.state_dict().items()
        }
        self.snapshots.append(state)
        self._snapshot_agents.append(None)
        if len(self.snapshots) > self.config.history_size:
            self.snapshots.pop(0)
            self._snapshot_agents.pop(0)

    def _agent_for_snapshot(self, state: dict, index: int) -> PolicyAgent:
        from snapbot.ml.model import SnapPolicy

        model = SnapPolicy(self.model.config)
        model.load_state_dict(state, strict=False)
        model.to(self.device)
        model.eval()
        agent = PolicyAgent(
            model,
            registry=self.registry,
            device=self.device,
            name=f"snapshot-{index}",
            profiles=self.profiles,
        )
        return agent

    def _win_rate(self, key: str) -> float:
        values = self.results.get(key, ())
        return float(np.mean(values)) if values else 0.5

    def _pfsp_weight(self, key: str) -> float:
        return (
            (1.0 - self._win_rate(key)) ** 2
            + self.config.pfsp_floor
        )

    def sample_opponent(self, rng: random.Random) -> Any:
        if self._latest_agent is None:
            self._latest_agent = PolicyAgent(
                self.model,
                registry=self.registry,
                device=self.device,
                name="latest",
                profiles=self.profiles,
            )
        entries: list[tuple[float, str, Any]] = [
            (
                self.config.latest_weight,
                "latest",
                self._latest_agent,
            )
        ]
        for index in range(len(self.snapshots)):
            if self._snapshot_agents[index] is None:
                self._snapshot_agents[index] = self._agent_for_snapshot(
                    self.snapshots[index],
                    index,
                )
            key = f"snapshot-{index}"
            entries.append(
                (
                    self.config.history_weight * self._pfsp_weight(key),
                    key,
                    self._snapshot_agents[index],
                )
            )
        for name, agent in self.scripted:
            key = f"scripted-{name}"
            entries.append(
                (
                    self.config.scripted_weight * self._pfsp_weight(key),
                    key,
                    agent,
                )
            )
        weights = [entry[0] for entry in entries]
        if sum(weights) <= 0:
            weights = [1.0] * len(entries)
        _, key, agent = rng.choices(entries, weights=weights, k=1)[0]
        setattr(agent, "_league_key", key)
        return agent

    def record_result(self, key: str | None, outcome: float) -> None:
        if not key:
            return
        recent = self.results.setdefault(key, [])
        recent.append(float(outcome))
        del recent[: -self.config.result_window]

    def state_dict(self) -> dict[str, Any]:
        return {
            "snapshots": [
                {key: value.detach().cpu() for key, value in state.items()}
                for state in self.snapshots
            ],
            "results": {
                key: list(values) for key, values in self.results.items()
            },
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.snapshots = [
            {
                key: value.detach().cpu()
                for key, value in snapshot.items()
            }
            for snapshot in state.get("snapshots", ())
        ]
        self.results = {
            str(key): [float(item) for item in values]
            for key, values in (state.get("results") or {}).items()
        }
        self._snapshot_agents = [None] * len(self.snapshots)

    def describe(self) -> dict[str, Any]:
        return {
            "snapshots": len(self.snapshots),
            "scripted": len(self.scripted),
            "opponents": {
                key: {
                    "games": len(values),
                    "win_rate": self._win_rate(key),
                    "pfsp_weight": self._pfsp_weight(key),
                }
                for key, values in sorted(self.results.items())
            },
        }
