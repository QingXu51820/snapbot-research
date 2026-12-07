"""Deterministic deck expert built from a checked-in combo strategy."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from snapbot.agents.greedy import GreedyAgent
from snapbot.cards import Registry, default_registry
from snapbot.knowledge.strategy_profiles import StrategyProfiles
from snapbot.live.deck_strategy import DeckStrategy
from snapbot.types import Action


class ComboAgent:
    name = "combo"

    def __init__(
        self,
        strategy: DeckStrategy,
        *,
        registry: Registry | None = None,
        base_agent: GreedyAgent | None = None,
        profiles: StrategyProfiles | None = None,
    ):
        self.strategy = strategy
        self.registry = registry or default_registry()
        self.profiles = profiles or StrategyProfiles.build(self.registry)
        self.base_agent = base_agent or GreedyAgent(
            registry=self.registry,
            profiles=self.profiles,
            retreat_margin=1_000_000.0,
            snap_retreat_margin=1_000_000.0,
        )

    def reset(self) -> None:
        if hasattr(self.base_agent, "reset"):
            self.base_agent.reset()

    def act(
        self,
        observation: Mapping[str, Any],
        legal_actions: Sequence[Action],
    ) -> Action:
        default = self.base_agent.act(observation, legal_actions)
        adjusted = self.strategy.adjust(
            observation,
            legal_actions,
            default,
            registry=self.registry,
        )
        return adjusted if adjusted in set(legal_actions) else default
