"""Adapter that turns a trained model into an ``agent.act`` callable."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from snapbot.cards import Registry, default_registry
from snapbot.knowledge.strategy_profiles import StrategyProfiles
from snapbot.live.final_turn import assess_final_turn
from snapbot.ml.actions import (
    RETREAT_INDEX,
    SNAP_INDEX,
    action_index,
    index_to_action,
)
from snapbot.ml.model import masked_log_softmax
from snapbot.ml.tensorizer import CardVocab, encode_observation
from snapbot.types import Action, ActionType

try:  # pragma: no cover
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]


def _legal_mask_from_actions(
    observation: Mapping[str, Any],
    legal_actions: Sequence[Action],
    size: int,
) -> np.ndarray:
    mask = np.zeros(size, dtype=np.bool_)
    for action in legal_actions:
        index = action_index(observation, action)
        if index is not None and 0 <= index < size:
            mask[index] = True
    if not mask.any():
        raise RuntimeError(
            "legal actions produced an empty policy mask: "
            f"legal={[action.to_json() for action in legal_actions]}"
        )
    return mask


def _preview_kwargs(model) -> dict[str, Any]:
    config = getattr(model, "config", None)
    return {
        "preview_mode": getattr(config, "preview_mode", "legacy"),
        "feature_mode": (
            config.resolved_feature_mode()
            if hasattr(config, "resolved_feature_mode")
            else ("pure" if getattr(config, "preview_mode", "legacy") != "legacy" else "legacy")
        ),
        "simulation_scenarios": int(
            getattr(config, "simulation_scenarios", 1)
        ),
        "simulation_seed": int(getattr(config, "simulation_seed", 0)),
    }


def _candidate_power_records(
    model,
    observation: Mapping[str, Any],
    legal_actions: Sequence[Action],
    *,
    vocab: CardVocab,
    registry: Registry,
    profiles: StrategyProfiles | None,
    device: str,
) -> list[dict[str, Any]]:
    if torch is None:  # pragma: no cover
        raise RuntimeError("torch is not installed")
    encoded = encode_observation(
        observation,
        vocab=vocab,
        registry=registry,
        profiles=profiles,
        **_preview_kwargs(model),
    )
    batch = {
        key: torch.as_tensor(value[None, ...], device=device)
        for key, value in encoded.items()
    }
    with torch.no_grad():
        projected = model.predict_candidate_power(batch)[0]
    results: list[dict[str, Any]] = []
    for action in legal_actions:
        index = action_index(observation, action)
        if index is None or not 0 <= index < projected.shape[0]:
            continue
        results.append(
            {
                "action": action,
                "index": int(index),
                "projected_power": float(projected[index].item()),
            }
        )
    return results


def _candidate_allocation_records(
    model,
    observation: Mapping[str, Any],
    legal_actions: Sequence[Action],
    *,
    vocab: CardVocab,
    registry: Registry,
    profiles: StrategyProfiles | None,
    device: str,
) -> list[dict[str, Any]]:
    if torch is None:  # pragma: no cover
        raise RuntimeError("torch is not installed")
    encoded = encode_observation(
        observation,
        vocab=vocab,
        registry=registry,
        profiles=profiles,
        **_preview_kwargs(model),
    )
    batch = {
        key: torch.as_tensor(value[None, ...], device=device)
        for key, value in encoded.items()
    }
    with torch.no_grad():
        projected = model.predict_candidate_allocation(batch)[0]
    results: list[dict[str, Any]] = []
    for action in legal_actions:
        index = action_index(observation, action)
        if index is None or not 0 <= index < projected.shape[0]:
            continue
        results.append(
            {
                "action": action,
                "index": int(index),
                "projected_allocation": float(
                    projected[index].item()
                ),
            }
        )
    return results


def _record_guard_decision(
    agent,
    *,
    selected: Action,
    result: Action,
    reason: str,
) -> None:
    trace = dict(
        getattr(getattr(agent, "base_agent", None), "last_decision_trace", {})
        or {}
    )
    guard_layers = list(trace.get("guard_layers", ()))
    guard_layers.append(
        {
            "layer": agent.name,
            "input_action": selected.to_json(),
            "output_action": result.to_json(),
            "reason": reason,
        }
    )
    trace["guard_layers"] = guard_layers
    trace["guard_action"] = result.to_json()
    trace["final_action"] = result.to_json()
    agent.last_decision_trace = trace


class PolicyAgent:
    name = "policy"

    def __init__(
        self,
        model,
        *,
        registry: Registry | None = None,
        vocab: CardVocab | None = None,
        device: str = "cpu",
        deterministic: bool = True,
        name: str = "policy",
        strategy=None,
        profiles: StrategyProfiles | None = None,
        snap_min_probability: float = 0.0,
        snap_compare_best_continue: bool = False,
        snap_gate=None,
        snap_gate_threshold: float = 0.5,
        snap_gate_is_value: bool = False,
        block_snap: bool = False,
    ):
        self.model = model
        self.registry = registry or default_registry()
        self.vocab = vocab or CardVocab.for_model(
            model,
            self.registry,
        )
        self.device = device
        self.deterministic = deterministic
        self.name = name
        self.strategy = strategy
        self.snap_min_probability = snap_min_probability
        self.snap_compare_best_continue = snap_compare_best_continue
        self.snap_gate = snap_gate
        self.snap_gate_threshold = snap_gate_threshold
        self.snap_gate_is_value = snap_gate_is_value
        self.block_snap = bool(block_snap)
        self.profiles = profiles or (
            StrategyProfiles.build(self.registry)
            if registry is not None
            else None
        )

    def reset(self) -> None:
        return

    def act(self, observation: Mapping[str, Any], legal_actions: Sequence[Action]) -> Action:
        if torch is None:  # pragma: no cover
            raise RuntimeError("torch is not installed")
        encoded = encode_observation(
            observation,
            vocab=self.vocab,
            registry=self.registry,
            profiles=self.profiles,
            **_preview_kwargs(self.model),
        )
        encoded["legal_mask"] = _legal_mask_from_actions(
            observation,
            legal_actions,
            len(encoded["legal_mask"]),
        )
        batch = {
            key: torch.as_tensor(value[None, ...], device=self.device)
            for key, value in encoded.items()
        }
        if (
            self.block_snap
            and int(batch["legal_mask"].shape[1]) > SNAP_INDEX
        ):
            without_snap = batch["legal_mask"].clone()
            without_snap[:, SNAP_INDEX] = False
            if bool(without_snap.any()):
                batch["legal_mask"] = without_snap
        with torch.no_grad():
            index, _log_prob, _value = self.model.act(batch, deterministic=self.deterministic)
        chosen = int(index.item())
        action = index_to_action(observation, chosen)
        if self.block_snap and action is not None and action.type is ActionType.SNAP:
            with torch.no_grad():
                logits, _value = self.model(batch)
            best_non_snap = int(
                logits.masked_fill(
                    ~batch["legal_mask"],
                    float("-inf"),
                ).argmax(dim=-1).item()
            )
            action = index_to_action(observation, best_non_snap)
            if action is None or action not in set(legal_actions):
                action = next(
                    (
                        candidate
                        for candidate in legal_actions
                        if candidate.type is not ActionType.SNAP
                    ),
                    None,
                )
        snap_gate_probability = None
        snap_gate_value = None
        if self.snap_gate is not None and not self.block_snap:
            snap_action = next(
                (
                    candidate
                    for candidate in legal_actions
                    if candidate.type is ActionType.SNAP
                ),
                None,
            )
            if snap_action is not None:
                with torch.no_grad():
                    state_vector, _encoded = self.model.encode_state(
                        batch
                    )
                    gate_output = self.snap_gate(state_vector)[0]
                    if self.snap_gate_is_value:
                        snap_gate_value = float(
                            gate_output.item()
                        )
                        take_snap = (
                            snap_gate_value
                            >= self.snap_gate_threshold
                        )
                    else:
                        snap_gate_probability = float(
                            torch.sigmoid(gate_output).item()
                        )
                        take_snap = (
                            snap_gate_probability
                            >= self.snap_gate_threshold
                        )
                    if take_snap:
                        action = snap_action
                    else:
                        logits, _value = self.model(batch)
                        continue_mask = batch["legal_mask"].clone()
                        continue_mask[:, SNAP_INDEX] = False
                        if (
                            int(batch["legal_mask"].shape[1])
                            > RETREAT_INDEX
                        ):
                            continue_mask[:, RETREAT_INDEX] = False
                        if bool(continue_mask.any()):
                            best_continue = int(
                                logits.masked_fill(
                                    ~continue_mask,
                                    float("-inf"),
                                ).argmax(dim=-1).item()
                            )
                            action = index_to_action(
                                observation,
                                best_continue,
                            )
                        else:
                            action = snap_action
        snap_probability = None
        if (
            action is not None
            and action.type is ActionType.SNAP
            and int(batch["legal_mask"].shape[1]) > SNAP_INDEX
        ):
            with torch.no_grad():
                logits, _value = self.model(batch)
                log_probs = masked_log_softmax(
                    logits,
                    batch["legal_mask"],
                )[0]
            if self.snap_compare_best_continue:
                continue_mask = batch["legal_mask"].clone()
                continue_mask[:, SNAP_INDEX] = False
                if (
                    int(batch["legal_mask"].shape[1])
                    > RETREAT_INDEX
                ):
                    continue_mask[:, RETREAT_INDEX] = False
                if bool(continue_mask.any()):
                    best_continue = int(
                        logits.masked_fill(
                            ~continue_mask,
                            float("-inf"),
                        ).argmax(dim=-1).item()
                    )
                    if (
                        float(logits[0, best_continue].item())
                        > float(logits[0, SNAP_INDEX].item())
                    ):
                        action = index_to_action(
                            observation,
                            best_continue,
                        )
            snap_probability = float(log_probs[SNAP_INDEX].exp().item())
            if (
                action is not None
                and action.type is ActionType.SNAP
                and self.snap_min_probability > 0
                and snap_probability < self.snap_min_probability
            ):
                fallback_mask = batch["legal_mask"].clone()
                fallback_mask[:, SNAP_INDEX] = False
                fallback_index = int(
                    logits.masked_fill(
                        ~fallback_mask,
                        float("-inf"),
                    ).argmax(dim=-1).item()
                )
                action = index_to_action(
                    observation,
                    fallback_index,
                )
        if action is None or action not in set(legal_actions):
            # The environment's legal set is authoritative. Prefer a non-passing
            # action, but never synthesize END_TURN when it is not legal.
            for candidate in legal_actions:
                if candidate.type is not ActionType.END_TURN:
                    action = candidate
                    break
            else:
                action = (
                    next(
                        (
                            candidate
                            for candidate in legal_actions
                            if candidate.type is ActionType.END_TURN
                        ),
                        None,
                    )
                    or legal_actions[0]
                )
        if self.strategy is not None:
            adjusted = self.strategy.adjust(
                observation,
                legal_actions,
                action,
                registry=self.registry,
            )
            if adjusted in set(legal_actions):
                action = adjusted
        self.last_decision_trace = {
            "decision_source": self.name,
            "snap_probability": snap_probability,
            "snap_gate_probability": snap_gate_probability,
            "snap_gate_value": snap_gate_value,
            "snap_blocked": self.block_snap,
            "final_action": action.to_json(),
        }
        return action

    def project_candidate_power(
        self,
        observation: Mapping[str, Any],
        legal_actions: Sequence[Action],
    ) -> list[dict[str, Any]]:
        """Estimate own total Power after each supplied legal action."""

        return _candidate_power_records(
            self.model,
            observation,
            legal_actions,
            vocab=self.vocab,
            registry=self.registry,
            profiles=self.profiles,
            device=self.device,
        )

    def project_candidate_allocation(
        self,
        observation: Mapping[str, Any],
        legal_actions: Sequence[Action],
    ) -> list[dict[str, Any]]:
        """Estimate post-play win-two-lanes potential per legal action."""

        return _candidate_allocation_records(
            self.model,
            observation,
            legal_actions,
            vocab=self.vocab,
            registry=self.registry,
            profiles=self.profiles,
            device=self.device,
        )


class ModelContinuationAgent:
    """Choose the model's best non-Snap/non-Retreat continuation action."""

    name = "model-continuation"

    def __init__(
        self,
        model,
        *,
        registry: Registry | None = None,
        device: str = "cpu",
        profiles: StrategyProfiles | None = None,
    ):
        self.model = model
        self.registry = registry or default_registry()
        self.vocab = CardVocab.for_model(model, self.registry)
        self.device = device
        self.profiles = profiles or StrategyProfiles.build(self.registry)
        self.last_decision_trace: dict[str, Any] = {}

    def reset(self) -> None:
        return

    def act(
        self,
        observation: Mapping[str, Any],
        legal_actions: Sequence[Action],
    ) -> Action:
        if torch is None:  # pragma: no cover
            raise RuntimeError("torch is not installed")
        continuation = [
            action
            for action in legal_actions
            if action.type in {
                ActionType.PLAY,
                ActionType.END_TURN,
                ActionType.CHOOSE,
            }
        ]
        if not continuation:
            raise ValueError(
                "model continuation requires a non-Snap/non-Retreat action"
            )
        encoded = encode_observation(
            observation,
            vocab=self.vocab,
            registry=self.registry,
            profiles=self.profiles,
            **_preview_kwargs(self.model),
        )
        encoded["legal_mask"] = _legal_mask_from_actions(
            observation,
            continuation,
            len(encoded["legal_mask"]),
        )
        batch = {
            key: torch.as_tensor(value[None, ...], device=self.device)
            for key, value in encoded.items()
        }
        with torch.no_grad():
            logits, _value = self.model(batch)
        index = int(
            logits.masked_fill(
                ~batch["legal_mask"],
                float("-inf"),
            ).argmax(dim=-1).item()
        )
        action = index_to_action(observation, index)
        if action is None or action not in set(continuation):
            raise RuntimeError(
                "model continuation did not map to a legal action"
            )
        self.last_decision_trace = {
            "decision_source": self.name,
            "final_action": action.to_json(),
        }
        return action


class SnapRetreatAgent:
    """Keep the model continuation while choosing Snap or Retreat."""

    name = "snap-retreat"

    def __init__(
        self,
        model,
        *,
        registry: Registry | None = None,
        device: str = "cpu",
        deterministic: bool = True,
        profiles: StrategyProfiles | None = None,
        block_snap: bool = False,
        min_retreat_turn: int = 0,
        allow_end_turn_with_play: bool = True,
    ):
        self.model = model
        self.registry = registry or default_registry()
        self.device = device
        self.profiles = profiles or StrategyProfiles.build(self.registry)
        self.min_retreat_turn = int(min_retreat_turn)
        self.allow_end_turn_with_play = bool(allow_end_turn_with_play)
        self.continuation = ModelContinuationAgent(
            model,
            registry=self.registry,
            device=device,
            profiles=self.profiles,
        )
        self.policy = PolicyAgent(
            model,
            registry=self.registry,
            device=device,
            deterministic=deterministic,
            name=self.name,
            profiles=self.profiles,
            block_snap=block_snap,
        )
        self.last_decision_trace: dict[str, Any] = {}

    def reset(self) -> None:
        self.continuation.reset()
        self.policy.reset()

    def act(
        self,
        observation: Mapping[str, Any],
        legal_actions: Sequence[Action],
    ) -> Action:
        legal_actions = list(legal_actions)
        turn = int(observation.get("turn", 0))
        if turn < self.min_retreat_turn:
            legal_actions = [
                action
                for action in legal_actions
                if action.type is not ActionType.RETREAT
            ]
        if (
            not self.allow_end_turn_with_play
            and any(
                action.type is ActionType.PLAY
                for action in legal_actions
            )
        ):
            legal_actions = [
                action
                for action in legal_actions
                if action.type not in {
                    ActionType.END_TURN,
                    ActionType.RETREAT,
                }
            ]
        continuation = [
            action
            for action in legal_actions
            if action.type in {
                ActionType.PLAY,
                ActionType.END_TURN,
                ActionType.CHOOSE,
            }
        ]
        if not continuation:
            action = self.policy.act(observation, legal_actions)
            self.last_decision_trace = dict(self.policy.last_decision_trace)
            return action
        keep = self.continuation.act(observation, legal_actions)
        candidates = [keep]
        candidates.extend(
            action
            for action in legal_actions
            if (
                action.type in {ActionType.SNAP, ActionType.RETREAT}
                and action not in candidates
            )
        )
        action = self.policy.act(observation, candidates)
        self.last_decision_trace = {
            **dict(self.policy.last_decision_trace),
            "continuation_action": keep.to_json(),
        }
        return action


class ProjectedPowerAgent:
    """Keep the base card choice but select its highest projected Power lane."""

    name = "projected-power"

    def __init__(
        self,
        base_agent,
        model,
        *,
        registry: Registry | None = None,
        device: str = "cpu",
        profiles: StrategyProfiles | None = None,
        minimum_gain: float = 0.0,
    ):
        self.base_agent = base_agent
        self.model = model
        self.registry = registry or default_registry()
        self.vocab = CardVocab.for_model(model, self.registry)
        self.device = device
        self.profiles = profiles or (
            StrategyProfiles.build(self.registry)
            if registry is not None
            else None
        )
        self.minimum_gain = float(minimum_gain)

    def reset(self) -> None:
        reset = getattr(self.base_agent, "reset", None)
        if reset is not None:
            reset()

    def act(
        self,
        observation: Mapping[str, Any],
        legal_actions: Sequence[Action],
    ) -> Action:
        legal = list(legal_actions)
        selected = self.base_agent.act(observation, legal)
        if selected not in set(legal):
            return selected
        if (
            selected.type is not ActionType.PLAY
            or selected.card_eid is None
        ):
            return selected
        alternatives = [
            action
            for action in legal
            if action.type is ActionType.PLAY
            and action.card_eid == selected.card_eid
            and action.card_def_id == selected.card_def_id
        ]
        if len(alternatives) <= 1:
            return selected
        projections = _candidate_power_records(
            self.model,
            observation,
            alternatives,
            vocab=self.vocab,
            registry=self.registry,
            profiles=self.profiles,
            device=self.device,
        )
        if not projections:
            return selected
        best = max(projections, key=lambda row: row["projected_power"])
        current = next(
            (
                row
                for row in projections
                if row["action"] == selected
            ),
            None,
        )
        if (
            current is None
            or best["projected_power"]
            >= current["projected_power"] + self.minimum_gain
        ):
            return best["action"]
        return selected


class ProjectedAllocationAgent:
    """Keep the base card choice but select its best projected lane score."""

    name = "projected-allocation"

    def __init__(
        self,
        base_agent,
        model,
        *,
        registry: Registry | None = None,
        device: str = "cpu",
        profiles: StrategyProfiles | None = None,
        minimum_gain: float = 0.0,
    ):
        self.base_agent = base_agent
        self.model = model
        self.registry = registry or default_registry()
        self.vocab = CardVocab.for_model(model, self.registry)
        self.device = device
        self.profiles = profiles or (
            StrategyProfiles.build(self.registry)
            if registry is not None
            else None
        )
        self.minimum_gain = float(minimum_gain)

    def reset(self) -> None:
        reset = getattr(self.base_agent, "reset", None)
        if reset is not None:
            reset()

    def act(
        self,
        observation: Mapping[str, Any],
        legal_actions: Sequence[Action],
    ) -> Action:
        legal = list(legal_actions)
        selected = self.base_agent.act(observation, legal)
        if selected not in set(legal):
            return selected
        if (
            selected.type is not ActionType.PLAY
            or selected.card_eid is None
        ):
            return selected
        alternatives = [
            action
            for action in legal
            if action.type is ActionType.PLAY
            and action.card_eid == selected.card_eid
            and action.card_def_id == selected.card_def_id
        ]
        if len(alternatives) <= 1:
            return selected
        projections = _candidate_allocation_records(
            self.model,
            observation,
            alternatives,
            vocab=self.vocab,
            registry=self.registry,
            profiles=self.profiles,
            device=self.device,
        )
        if not projections:
            return selected
        best = max(
            projections,
            key=lambda row: row["projected_allocation"],
        )
        current = next(
            (
                row
                for row in projections
                if row["action"] == selected
            ),
            None,
        )
        if (
            current is None
            or best["projected_allocation"]
            >= current["projected_allocation"] + self.minimum_gain
        ):
            return best["action"]
        return selected


class GrowthAwareAgent:
    """Rerank safety-filtered plays by learned long-horizon value."""

    name = "growth-aware"

    def __init__(
        self,
        base_agent,
        model,
        *,
        registry: Registry | None = None,
        vocab: CardVocab | None = None,
        strategy=None,
        device: str = "cpu",
        profiles: StrategyProfiles | None = None,
        policy_weight: float = 1.0,
        cube_weight: float = 1.0,
        power_weight: float = 0.2,
        allocation_weight: float = 0.5,
        minimum_gain: float = 0.05,
    ):
        self.base_agent = base_agent
        self.model = model.eval()
        self.registry = registry or default_registry()
        self.strategy = strategy
        self.device = device
        self.profiles = profiles or StrategyProfiles.build(self.registry)
        self.vocab = vocab or CardVocab.for_model(
            model,
            self.registry,
        )
        self.policy_weight = float(policy_weight)
        self.cube_weight = float(cube_weight)
        self.power_weight = float(power_weight)
        self.allocation_weight = float(allocation_weight)
        self.minimum_gain = float(minimum_gain)

    def reset(self) -> None:
        reset = getattr(self.base_agent, "reset", None)
        if reset is not None:
            reset()

    def act(
        self,
        observation: Mapping[str, Any],
        legal_actions: Sequence[Action],
    ) -> Action:
        legal = list(legal_actions)
        selected = self.base_agent.act(observation, legal)
        if torch is None:
            return selected
        admissible = (
            self.strategy.admissible_actions(
                observation,
                legal,
                registry=self.registry,
            )
            if self.strategy is not None
            else legal
        )
        plays = [
            action
            for action in admissible
            if action.type is ActionType.PLAY
        ]
        if not plays:
            return selected
        encoded = encode_observation(
            observation,
            vocab=self.vocab,
            registry=self.registry,
            profiles=self.profiles,
            **_preview_kwargs(self.model),
        )
        encoded["legal_mask"] = _legal_mask_from_actions(
            observation,
            legal,
            len(encoded["legal_mask"]),
        )
        batch = {
            key: torch.as_tensor(value[None, ...], device=self.device)
            for key, value in encoded.items()
        }
        with torch.no_grad():
            logits, _value = self.model(batch)
            log_probs = masked_log_softmax(
                logits,
                batch["legal_mask"],
            )[0]
            _final_log_power, final_allocation, final_cube = (
                self.model.predict_candidate_long_horizon(batch)
            )
            final_power = torch.expm1(
                torch.nn.functional.softplus(
                    _final_log_power[0]
                )
            )

        def score(action: Action) -> tuple[float, int]:
            index = action_index(observation, action)
            if index is None or index >= log_probs.shape[0]:
                return float("-inf"), -1
            score_value = (
                self.policy_weight * float(log_probs[index].item())
                + self.cube_weight * float(final_cube[0, index].item())
                + self.power_weight * float(
                    torch.log1p(final_power[index]).item()
                )
                + self.allocation_weight
                * float(final_allocation[0, index].item())
            )
            return score_value, index

        baseline_score, baseline_index = score(selected)
        scored = [
            (*score(action), action)
            for action in plays
        ]
        scored = [row for row in scored if row[0] != float("-inf")]
        if not scored:
            return selected
        best_score, best_index, best_action = max(
            scored,
            key=lambda row: (row[0], -row[1]),
        )
        if (
            baseline_index < 0
            or best_score >= baseline_score + self.minimum_gain
        ):
            return best_action
        return selected


class AllocationGuardAgent:
    """Replace an immediately overkilling play with a safe two-lane play."""

    name = "allocation-guard"

    def __init__(
        self,
        base_agent,
        *,
        registry: Registry | None = None,
        min_turn: int = 0,
        overkill_threshold: float = 28.0,
        max_second_lane_loss: float = 1.0,
        overkill_penalty: float = 0.8,
        power_bonus: float = 0.1,
    ):
        self.base_agent = base_agent
        self.registry = registry or default_registry()
        self.min_turn = int(min_turn)
        self.overkill_threshold = float(overkill_threshold)
        self.max_second_lane_loss = float(max_second_lane_loss)
        self.overkill_penalty = float(overkill_penalty)
        self.power_bonus = float(power_bonus)

    def reset(self) -> None:
        reset = getattr(self.base_agent, "reset", None)
        if reset is not None:
            reset()

    def act(
        self,
        observation: Mapping[str, Any],
        legal_actions: Sequence[Action],
    ) -> Action:
        legal = list(legal_actions)
        selected = self.base_agent.act(observation, legal)

        def finish(action: Action, reason: str) -> Action:
            _record_guard_decision(
                self,
                selected=selected,
                result=action,
                reason=reason,
            )
            return action

        if selected not in set(legal):
            return finish(selected, "selected_action_not_legal")
        if int(observation.get("turn", 0)) < self.min_turn:
            return finish(selected, "before_allocation_guard_turn")
        plays = [
            action
            for action in legal
            if action.type is ActionType.PLAY
            and action.card_eid is not None
            and action.location is not None
        ]
        if (
            selected.type is not ActionType.PLAY
            or selected.card_eid is None
            or selected.location is None
            or not plays
        ):
            return finish(selected, "not_replaced")
        overkill, second, _power = self._probe(
            observation,
            selected,
        )
        if overkill <= self.overkill_threshold:
            return finish(selected, "overkill_below_threshold")

        def score(action: Action) -> float:
            candidate_overkill, candidate_second, power = self._probe(
                observation,
                action,
            )
            return (
                math.tanh(candidate_second / 3.0)
                - self.overkill_penalty
                * math.tanh(candidate_overkill / 10.0)
                + self.power_bonus * power
            )

        best = max(plays, key=score)
        best_overkill, best_second, _ = self._probe(
            observation,
            best,
        )
        if (
            best_overkill < overkill
            and best_second
            >= second - self.max_second_lane_loss
        ):
            return finish(best, "safer_second_lane")
        return finish(selected, "no_safer_allocation")

    @staticmethod
    def _probe(
        observation: Mapping[str, Any],
        action: Action,
    ) -> tuple[float, float, float]:
        hand = {
            int(card["eid"]): card
            for card in observation.get("hand", ())
            if card.get("eid") is not None
        }
        power = float(
            hand.get(int(action.card_eid or -1), {}).get("power", 0)
        )
        lane_power = observation.get("lane_power") or [
            [0, 0, 0],
            [0, 0, 0],
        ]
        differences = []
        for lane in range(3):
            own = float(lane_power[0][lane])
            enemy = float(lane_power[1][lane])
            if lane == int(action.location or 0):
                own += power
            differences.append(own - enemy)
        differences.sort()
        second = differences[1]
        overkill = max(
            0.0,
            differences[2] - max(second, 0.0),
        )
        return overkill, second, power


class RetreatGuardAgent:
    """Allow model retreats only after the shared risk conditions are met."""

    name = "retreat-guard"

    def __init__(
        self,
        base_agent,
        *,
        min_turn: int = 5,
        losing_lanes: int = 2,
        deficit: int = 14,
        require_opponent_snap: bool = True,
    ):
        self.base_agent = base_agent
        self.min_turn = int(min_turn)
        self.losing_lanes = int(losing_lanes)
        self.deficit = int(deficit)
        self.require_opponent_snap = bool(require_opponent_snap)

    def reset(self) -> None:
        reset = getattr(self.base_agent, "reset", None)
        if reset is not None:
            reset()

    def act(
        self,
        observation: Mapping[str, Any],
        legal_actions: Sequence[Action],
    ) -> Action:
        legal = list(legal_actions)
        selected = self.base_agent.act(observation, legal)

        def finish(action: Action, reason: str) -> Action:
            _record_guard_decision(
                self,
                selected=selected,
                result=action,
                reason=reason,
            )
            return action

        if (
            selected.type is not ActionType.RETREAT
            or self._retreat_allowed(observation)
        ):
            return finish(selected, "retreat_not_blocked")
        recovery = next(
            (
                action
                for action in legal
                if action.type is ActionType.PLAY
            ),
            None,
        ) or next(
            (
                action
                for action in legal
                if action.type is ActionType.END_TURN
            ),
            None,
        )
        if recovery is not None:
            return finish(recovery, "retreat_blocked_by_policy")
        return finish(selected, "no_recovery_action")

    def _retreat_allowed(
        self,
        observation: Mapping[str, Any],
    ) -> bool:
        if int(observation.get("turn", 0)) < self.min_turn:
            return False
        if (
            self.require_opponent_snap
            and int(observation.get("opponent_snaps", 0)) <= 0
        ):
            return False
        lane_power = observation.get("lane_power") or [[], []]
        if len(lane_power) < 2:
            return False
        differences = [
            int(lane_power[0][index]) - int(lane_power[1][index])
            for index in range(
                min(len(lane_power[0]), len(lane_power[1]))
            )
        ]
        losing = sum(difference < 0 for difference in differences)
        total_deficit = -sum(
            min(0, difference) for difference in differences
        )
        return (
            losing >= self.losing_lanes
            and (
                total_deficit >= self.deficit
                or losing >= len(differences)
            )
        )


class FinalTurnRetreatGuardAgent:
    """Force retreat only after a final-turn Power envelope loss."""

    name = "final-turn-retreat"

    def __init__(
        self,
        base_agent,
        *,
        registry: Registry | None = None,
        strategy=None,
        require_visible_retreat_button: bool = True,
        power_estimate_margin: int = 6,
        **_unused: Any,
    ):
        self.base_agent = base_agent
        self.registry = registry or default_registry()
        self.strategy = strategy
        self.require_visible_retreat_button = bool(
            require_visible_retreat_button
        )
        self.power_estimate_margin = max(0, int(power_estimate_margin))

    def reset(self) -> None:
        reset = getattr(self.base_agent, "reset", None)
        if reset is not None:
            reset()

    def act(
        self,
        observation: Mapping[str, Any],
        legal_actions: Sequence[Action],
    ) -> Action:
        legal = list(legal_actions)
        selected = self.base_agent.act(observation, legal)
        final_turn = int(observation.get("turn", 0)) >= int(
            observation.get("total_turns", 6)
        )
        if not final_turn:
            if selected.type is ActionType.RETREAT:
                replacement = next(
                    (
                        action
                        for action in legal
                        if action.type is ActionType.PLAY
                    ),
                    None,
                ) or next(
                    (
                        action
                        for action in legal
                        if action.type is ActionType.END_TURN
                    ),
                    None,
                )
                if replacement is not None:
                    return self._finish(
                        selected,
                        replacement,
                        "retreat_blocked_before_final_turn",
                    )
            return self._finish(
                selected,
                selected,
                "before_final_turn",
            )
        retreat_allowed = (
            bool(observation.get("retreat_available", False))
            if self.require_visible_retreat_button
            else Action.retreat() in set(legal)
        )
        if not retreat_allowed:
            return self._finish(
                selected,
                selected,
                "retreat_button_unavailable",
            )
        assessment = assess_final_turn(
            observation,
            legal,
            registry=self.registry,
            power_estimate_margin=self.power_estimate_margin,
        )
        if assessment.should_retreat:
            return self._finish(
                selected,
                Action.retreat(),
                "final_turn_power_envelope_cannot_win",
                assessment=assessment.to_json(),
            )
        return self._finish(
            selected,
            selected,
            (
                "final_turn_power_outcome_uncertain"
                if assessment.uncertain_reason is not None
                else "final_turn_power_can_still_win"
            ),
            assessment=assessment.to_json(),
        )

    def _finish(
        self,
        selected: Action,
        result: Action,
        reason: str,
        *,
        assessment: Mapping[str, Any] | None = None,
    ) -> Action:
        _record_guard_decision(
            self,
            selected=selected,
            result=result,
            reason=reason,
        )
        if assessment is not None:
            self.last_decision_trace["final_turn_power"] = dict(
                assessment
            )
        return result
