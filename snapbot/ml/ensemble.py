"""Logit-ensemble policy for multiple compatible SnapPolicy checkpoints."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch

from snapbot.ml.actions import index_to_action
from snapbot.ml.model import masked_log_softmax
from snapbot.ml.tensorizer import CardVocab, encode_observation
from snapbot.types import Action, ActionType


class EnsemblePolicyAgent:
    name = "ensemble"

    def __init__(
        self,
        models,
        *,
        registry,
        device: str,
        strategy=None,
    ):
        if not models:
            raise ValueError("ensemble requires at least one model")
        self.models = [model.eval() for model in models]
        self.registry = registry
        self.vocab = CardVocab.for_model(self.models[0], registry)
        saved_vocabularies = [
            model.vocabulary_metadata()
            for model in self.models
        ]
        pinned = {
            repr(metadata)
            for metadata in saved_vocabularies
            if metadata is not None
        }
        if len(pinned) > 1 or any(
            metadata is None and pinned
            for metadata in saved_vocabularies
        ):
            raise ValueError(
                "ensemble checkpoints must use the same vocabulary"
            )
        self.device = device
        self.strategy = strategy

    def reset(self) -> None:
        return

    def act(
        self,
        observation: Mapping[str, Any],
        legal_actions: Sequence[Action],
    ) -> Action:
        legal = list(legal_actions)
        encoded = encode_observation(
            observation,
            vocab=self.vocab,
            registry=self.registry,
        )
        batch = {
            key: torch.as_tensor(value[None, ...], device=self.device)
            for key, value in encoded.items()
        }
        logits = None
        with torch.no_grad():
            for model in self.models:
                current, _value = model(batch)
                logits = current if logits is None else logits + current
            logits = logits / len(self.models)
            log_probs = masked_log_softmax(logits, batch["legal_mask"])
        action = index_to_action(
            observation,
            int(log_probs[0].argmax().item()),
        )
        if action is None or action not in set(legal):
            action = next(
                (
                    candidate
                    for candidate in legal
                    if candidate.type is not ActionType.END_TURN
                ),
                legal[0],
            )
        if self.strategy is not None:
            adjusted = self.strategy.adjust(
                observation,
                legal,
                action,
                registry=self.registry,
            )
            if adjusted in set(legal):
                action = adjusted
        return action
