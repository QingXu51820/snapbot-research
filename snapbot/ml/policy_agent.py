"""Adapter that turns a trained model into an ``agent.act`` callable."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from snapbot.cards import Registry, default_registry
from snapbot.ml.actions import index_to_action
from snapbot.ml.tensorizer import CardVocab, encode_observation
from snapbot.types import Action, ActionType

try:  # pragma: no cover
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]


class PolicyAgent:
    name = "policy"

    def __init__(
        self,
        model,
        *,
        registry: Registry | None = None,
        device: str = "cpu",
        deterministic: bool = True,
        name: str = "policy",
    ):
        self.model = model
        self.registry = registry or default_registry()
        self.vocab = CardVocab(self.registry)
        self.device = device
        self.deterministic = deterministic
        self.name = name

    def reset(self) -> None:
        return

    def act(self, observation: Mapping[str, Any], legal_actions: Sequence[Action]) -> Action:
        if torch is None:  # pragma: no cover
            raise RuntimeError("torch is not installed")
        encoded = encode_observation(observation, vocab=self.vocab, registry=self.registry)
        batch = {
            key: torch.as_tensor(value[None, ...], device=self.device)
            for key, value in encoded.items()
        }
        with torch.no_grad():
            index, _log_prob, _value = self.model.act(batch, deterministic=self.deterministic)
        chosen = int(index.item())
        action = index_to_action(observation, chosen)
        if action is None or action not in set(legal_actions):
            # Fall back to the first legal play, then end turn.
            for candidate in legal_actions:
                if candidate.type is not ActionType.END_TURN:
                    return candidate
            return Action.end_turn()
        return action
