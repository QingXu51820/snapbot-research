"""Confidence-gated combination of a learned policy and a deck expert."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch

from snapbot.agents import ComboAgent
from snapbot.knowledge.strategy_profiles import StrategyProfiles
from snapbot.live.deck_strategy import DeckStrategy
from snapbot.ml.actions import SNAP_INDEX, action_index, index_to_action
from snapbot.ml.model import masked_log_softmax
from snapbot.ml.tensorizer import CardVocab, encode_observation
from snapbot.types import Action, ActionType


class ConfidenceHybridAgent:
    """Use the expert unless the model is confidently better than it."""

    name = "hybrid"

    def __init__(
        self,
        model,
        *,
        registry,
        vocab: CardVocab | None = None,
        strategy: DeckStrategy,
        device: str,
        margin: float,
        lane_only: bool = False,
        card_only: bool = False,
        plays_only: bool = False,
        adjust_model_action: bool = True,
        block_snap: bool = False,
        profiles: StrategyProfiles | None = None,
    ):
        self.model = model.eval()
        self.registry = registry
        self.strategy = strategy
        self.profiles = profiles or StrategyProfiles.build(registry)
        self.expert = ComboAgent(
            strategy,
            registry=registry,
            profiles=self.profiles,
        )
        self.vocab = vocab or CardVocab.for_model(model, registry)
        self.device = device
        self.margin = margin
        self.lane_only = lane_only
        self.card_only = card_only
        self.plays_only = plays_only
        self.adjust_model_action = adjust_model_action
        self.block_snap = bool(block_snap)

    def reset(self) -> None:
        self.expert.reset()

    def act(
        self,
        observation: Mapping[str, Any],
        legal_actions: Sequence[Action],
    ) -> Action:
        legal = list(legal_actions)
        expert_action = self.expert.act(observation, legal)
        admissible_actions = self.strategy.admissible_actions(
            observation,
            legal,
            registry=self.registry,
        )
        encoded = encode_observation(
            observation,
            vocab=self.vocab,
            registry=self.registry,
            profiles=self.profiles,
        )
        batch = {
            key: torch.as_tensor(value[None, ...], device=self.device)
            for key, value in encoded.items()
        }
        if self.block_snap and int(batch["legal_mask"].shape[1]) > SNAP_INDEX:
            without_snap = batch["legal_mask"].clone()
            without_snap[:, SNAP_INDEX] = False
            if bool(without_snap.any()):
                batch["legal_mask"] = without_snap
        with torch.no_grad():
            logits, _value = self.model(batch)
            log_probs = masked_log_softmax(logits, batch["legal_mask"])[0]
        model_action = index_to_action(
            observation,
            int(log_probs.argmax().item()),
        )
        raw_model_action = model_action
        strategy_action = model_action
        strategy_adjustment_legal = None
        if model_action is not None and self.adjust_model_action:
            adjusted = self.strategy.adjust(
                observation,
                legal,
                model_action,
                registry=self.registry,
            )
            strategy_action = adjusted
            strategy_adjustment_legal = adjusted in set(legal)
            if strategy_adjustment_legal:
                model_action = adjusted
        trace = {
            "raw_model_action": (
                raw_model_action.to_json()
                if raw_model_action is not None
                else None
            ),
            "expert_action": expert_action.to_json(),
            "strategy_action": (
                strategy_action.to_json()
                if strategy_action is not None
                else None
            ),
            "strategy_adjustment_legal": strategy_adjustment_legal,
            "model_snap_blocked": self.block_snap,
            "admissible_actions": [
                action.to_json() for action in admissible_actions
            ],
        }

        def finish(action: Action, source: str) -> Action:
            trace["decision_source"] = source
            trace["final_action"] = action.to_json()
            self.last_decision_trace = trace
            return action

        if model_action is None or model_action not in set(legal):
            return finish(expert_action, "expert_fallback")
        if model_action == expert_action:
            return finish(expert_action, "agreement")
        if model_action.type not in {
            ActionType.PLAY,
            ActionType.CHOOSE,
            ActionType.MOVE,
            ActionType.ACTIVATE,
        }:
            return finish(expert_action, "expert_non_action")
        model_index = action_index(observation, model_action)
        expert_index = action_index(observation, expert_action)
        if model_index is None or expert_index is None:
            return finish(expert_action, "expert_missing_index")
        if model_index >= log_probs.shape[0] or expert_index >= log_probs.shape[0]:
            return finish(expert_action, "expert_index_out_of_bounds")
        if self.plays_only:
            if model_action.type in {
                ActionType.PLAY,
                ActionType.CHOOSE,
                ActionType.MOVE,
                ActionType.ACTIVATE,
            }:
                return finish(model_action, "model_plays_only")
            return finish(expert_action, "expert_plays_only")
        advantage = float(
            (log_probs[model_index] - log_probs[expert_index]).item()
        )
        if self.lane_only:
            if (
                model_action.type is ActionType.PLAY
                and expert_action.type is ActionType.PLAY
                and model_action.card_eid == expert_action.card_eid
                and model_action.location != expert_action.location
            ):
                return finish(
                    model_action if advantage >= self.margin else expert_action,
                    "model_lane" if advantage >= self.margin else "expert_lane",
                )
            return finish(expert_action, "expert_lane_only")
        if self.card_only:
            if (
                model_action.type is ActionType.PLAY
                and expert_action.type is ActionType.PLAY
                and model_action.card_eid != expert_action.card_eid
                and expert_action.location is not None
            ):
                combined = Action.play(
                    int(model_action.card_eid),
                    int(expert_action.location),
                    model_action.card_def_id,
                )
                if combined in set(legal):
                    return finish(
                        combined if advantage >= self.margin else expert_action,
                        "model_card" if advantage >= self.margin else "expert_card",
                    )
            return finish(expert_action, "expert_card_only")
        return finish(
            model_action if advantage >= self.margin else expert_action,
            "model" if advantage >= self.margin else "expert",
        )
