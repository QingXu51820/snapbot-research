"""Opponent pool for self-play: past checkpoints plus scripted baselines."""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from snapbot.agents import GreedyAgent, RandomAgent
from snapbot.cards import Registry, default_registry
from snapbot.knowledge.strategy_profiles import StrategyProfiles
from snapbot.ml.policy_agent import PolicyAgent


@dataclass
class LeagueConfig:
    latest_weight: float = 0.3
    history_weight: float = 0.3
    calibrated_weight: float = 0.4
    history_size: int = 8
    pfsp_floor: float = 0.05
    result_window: int = 32

    def __post_init__(self) -> None:
        weights = (
            self.latest_weight,
            self.history_weight,
            self.calibrated_weight,
        )
        if any(weight < 0 for weight in weights):
            raise ValueError("league category weights must be non-negative")
        if abs(sum(weights) - 1.0) > 1e-8:
            raise ValueError("league category weights must sum to 1.0")


def opponent_category(key: str | None) -> str:
    if key == "latest":
        return "self"
    if key and key.startswith("snapshot-"):
        return "history"
    if key and key.startswith("fixed-"):
        return "fixed"
    return "calibrated"


@dataclass(frozen=True)
class LeagueSelection:
    agent: Any
    key: str
    category: str
    deck: tuple[str, ...]
    is_fallback: bool = False


def _validate_deck(deck: Sequence[str]) -> tuple[str, ...]:
    cards = tuple(str(card) for card in deck)
    if len(cards) != 12 or len(set(cards)) != 12:
        raise ValueError("league opponent deck must contain 12 unique cards")
    if any(not card for card in cards):
        raise ValueError("league opponent deck contains an empty card id")
    return cards


@dataclass
class League:
    model: Any
    registry: Registry = field(default_factory=default_registry)
    device: str = "cpu"
    opponent_device: str | None = None
    config: LeagueConfig = field(default_factory=LeagueConfig)
    snapshots: list[dict] = field(default_factory=list)
    _snapshot_agents: list[PolicyAgent | None] = field(default_factory=list)
    _latest_agent: PolicyAgent | None = None
    _calibrated: list[tuple[str, Any, tuple[str, ...], float]] = field(
        default_factory=list
    )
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

    def register_calibrated(
        self,
        *,
        key: str,
        agent: Any,
        deck: Sequence[str],
        weight: float = 1.0,
    ) -> None:
        key = str(key).strip()
        if not key:
            raise ValueError("calibrated opponent key must not be empty")
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("calibrated opponent weight must be positive")
        if any(existing_key == key for existing_key, *_ in self._calibrated):
            raise ValueError(f"duplicate calibrated opponent key: {key}")
        self._calibrated.append(
            (key, agent, _validate_deck(deck), float(weight))
        )

    def register_library(
        self,
        library,
        *,
        registry: Registry | None = None,
        device: str | None = None,
        profiles: StrategyProfiles | None = None,
    ) -> None:
        for entry, agent in self.materialize_library_split(
            library,
            "train",
            registry=registry,
            device=device,
            profiles=profiles,
        ):
            self.register_calibrated(
                key=entry.key,
                agent=agent,
                deck=entry.deck,
                weight=entry.weight,
            )

    def materialize_library_split(
        self,
        library,
        split_name: str,
        *,
        registry: Registry | None = None,
        device: str | None = None,
        profiles: StrategyProfiles | None = None,
    ) -> list[tuple[Any, Any]]:
        from snapbot.agents import ComboAgent, GreedyAgent, RandomAgent
        from snapbot.live.deck_strategy import DeckStrategy
        from snapbot.ml.hybrid import ConfidenceHybridAgent
        from snapbot.ml.model import SnapPolicy
        from snapbot.ml.policy_agent import SnapRetreatAgent

        registry = registry or self.registry
        profiles = profiles or self.profiles
        device = device or self.device

        materialized: list[tuple[Any, Any]] = []
        for entry in library.by_split(split_name):
            if entry.kind == "greedy":
                agent = GreedyAgent(registry=registry, profiles=profiles)
            elif entry.kind == "random":
                seed = int(
                    hashlib.sha256(entry.key.encode("utf-8")).hexdigest(),
                    16,
                ) % (2**31)
                agent = RandomAgent(seed=seed)
            elif entry.kind == "combo":
                if entry.strategy is None:
                    raise ValueError(
                        f"combo opponent requires a strategy: {entry.key}"
                    )
                agent = ComboAgent(
                    DeckStrategy.load(entry.strategy),
                    registry=registry,
                    profiles=profiles,
                )
            elif entry.kind == "model":
                if entry.checkpoint is None:
                    raise ValueError(
                        f"model opponent requires a checkpoint: {entry.key}"
                    )
                model = SnapPolicy.load(entry.checkpoint).to(device)
                model.eval()
                agent = self._model_agent_for(
                    entry,
                    model,
                    registry=registry,
                    device=device,
                    profiles=profiles,
                )
            else:
                raise ValueError(f"unsupported opponent kind: {entry.kind}")
            materialized.append((entry, agent))
        return materialized

    def _model_agent_for(
        self,
        entry,
        model,
        *,
        registry: Registry,
        device: str,
        profiles: StrategyProfiles | None,
    ) -> Any:
        from snapbot.live.deck_strategy import DeckStrategy
        from snapbot.ml.hybrid import ConfidenceHybridAgent
        from snapbot.ml.policy_agent import SnapRetreatAgent

        policy: dict[str, Any] = {}
        if entry.checkpoint is not None:
            manifest_path = Path(entry.checkpoint).with_name("model.json")
            if manifest_path.is_file():
                payload = json.loads(
                    manifest_path.read_text(encoding="utf-8")
                )
                policy = payload.get("policy") or {}

        policy_class = str(policy.get("class") or "")
        if policy_class == "snapbot.ml.hybrid.ConfidenceHybridAgent":
            if entry.strategy is None:
                raise ValueError(
                    f"hybrid opponent requires a strategy: {entry.key}"
                )
            return ConfidenceHybridAgent(
                model,
                registry=registry,
                strategy=DeckStrategy.load(entry.strategy),
                device=device,
                margin=float(policy.get("model_override_margin", 0.2)),
                plays_only=bool(policy.get("plays_only", False)),
                card_only=bool(policy.get("card_only", False)),
                adjust_model_action=bool(
                    policy.get("adjust_model_action", True)
                ),
            )
        if policy_class == "snapbot.ml.policy_agent.SnapRetreatAgent":
            return SnapRetreatAgent(
                model,
                registry=registry,
                device=device,
                deterministic=True,
                profiles=profiles,
                block_snap=bool(policy.get("block_snap", False)),
                min_retreat_turn=int(
                    policy.get("min_retreat_turn", 0)
                ),
                allow_end_turn_with_play=bool(
                    policy.get("allow_end_turn_with_play", True)
                ),
            )
        return PolicyAgent(
            model,
            registry=registry,
            device=device,
            name=entry.key,
            profiles=profiles,
        )

    def ensure_history_snapshot(self) -> None:
        if (
            self.config.history_weight > 0
            and self.config.history_size > 0
            and not self.snapshots
        ):
            self.snapshot()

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
        from snapbot.ml.model import (
            SnapPolicy,
            load_compatible_state_dict,
        )

        model = SnapPolicy(
            self.model.config,
            vocabulary=getattr(self.model, "vocabulary", None),
        )
        load_compatible_state_dict(model, state)
        model.to(self.opponent_device or self.device)
        model.eval()
        agent = PolicyAgent(
            model,
            registry=self.registry,
            device=self.opponent_device or self.device,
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

    def allocate_categories(
        self,
        total: int,
        rng: random.Random,
    ) -> list[str]:
        if total < 0:
            raise ValueError("total matches must be non-negative")
        weights = {
            "self": self.config.latest_weight,
            "history": self.config.history_weight,
            "calibrated": self.config.calibrated_weight,
        }
        exact = {key: total * value for key, value in weights.items()}
        counts = {
            key: int(value)
            for key, value in exact.items()
        }
        remainder = total - sum(counts.values())
        order = sorted(
            weights,
            key=lambda key: (
                exact[key] - counts[key],
                {"self": 0, "history": 1, "calibrated": 2}[key],
            ),
            reverse=True,
        )
        for index in range(remainder):
            counts[order[index % len(order)]] += 1
        labels = [
            key
            for key, count in counts.items()
            for _ in range(count)
        ]
        rng.shuffle(labels)
        return labels

    def sample_opponent(
        self,
        rng: random.Random,
        *,
        category: str | None = None,
    ) -> LeagueSelection:
        if self._latest_agent is None:
            self._latest_agent = PolicyAgent(
                self.model,
                registry=self.registry,
                device=self.device,
                name="latest",
                profiles=self.profiles,
            )
        categories: dict[str, list[tuple[float, str, Any]]] = {
            "self": [
                (
                    self._pfsp_weight("latest"),
                    "latest",
                    self._latest_agent,
                )
            ],
            "history": [],
            "calibrated": [],
        }
        for index in range(len(self.snapshots)):
            if self._snapshot_agents[index] is None:
                self._snapshot_agents[index] = self._agent_for_snapshot(
                    self.snapshots[index],
                    index,
                )
            key = f"snapshot-{index}"
            categories["history"].append(
                (
                    self._pfsp_weight(key),
                    key,
                    self._snapshot_agents[index],
                )
            )
        calibrated_entries: list[tuple[float, str, Any, tuple[str, ...]]] = []
        if self._calibrated:
            for key, agent, deck, declared_weight in self._calibrated:
                weight = declared_weight * self._pfsp_weight(key)
                categories["calibrated"].append(
                    (weight, key, agent)
                )
                calibrated_entries.append(
                    (weight, key, agent, deck)
                )
        else:
            for name, agent in self.scripted:
                key = f"scripted-{name}"
                categories["calibrated"].append(
                    (
                        self._pfsp_weight(key),
                        key,
                        agent,
                    )
                )
                calibrated_entries.append(
                    (self._pfsp_weight(key), key, agent, ())
                )
        category_weights = {
            "self": self.config.latest_weight,
            "history": self.config.history_weight,
            "calibrated": self.config.calibrated_weight,
        }
        if category is not None:
            if category not in categories or not categories[category]:
                raise ValueError(
                    f"requested league category is unavailable: {category}"
                )
        else:
            available = [
                item
                for item, entries in categories.items()
                if entries
            ]
            category = rng.choices(
                available,
                weights=[category_weights[item] for item in available],
                k=1,
            )[0]
        entries = categories[category]
        weights = [entry[0] for entry in entries]
        if sum(weights) <= 0:
            weights = [1.0] * len(entries)
        chosen = rng.choices(
            entries,
            weights=weights,
            k=1,
        )[0]
        _, key, agent = chosen
        deck = (
            next(
                (
                    entry[3]
                    for entry in calibrated_entries
                    if entry[1] == key
                ),
                (),
            )
            if category == "calibrated"
            else ()
        )
        setattr(agent, "_league_key", key)
        setattr(agent, "_league_class", category)
        return LeagueSelection(
            agent=agent,
            key=key,
            category=category,
            deck=deck,
            is_fallback=bool(
                category == "calibrated" and not self._calibrated
            ),
        )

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
        calibrated_keys = {key for key, *_rest in self._calibrated}
        self.results = {}
        for raw_key, values in (state.get("results") or {}).items():
            key = str(raw_key)
            if (
                calibrated_keys
                and opponent_category(key) == "calibrated"
                and key not in calibrated_keys
            ):
                continue
            self.results[key] = [float(item) for item in values]
        self._snapshot_agents = [None] * len(self.snapshots)

    def describe(self) -> dict[str, Any]:
        return {
            "snapshots": len(self.snapshots),
            "scripted": len(self.scripted),
            "weights": {
                "self": self.config.latest_weight,
                "history": self.config.history_weight,
                "calibrated": self.config.calibrated_weight,
            },
            "opponents": {
                key: {
                    "games": len(values),
                    "win_rate": self._win_rate(key),
                    "pfsp_weight": self._pfsp_weight(key),
                    "class": opponent_category(key),
                }
                for key, values in sorted(self.results.items())
            },
        }
