"""Strict task-first policy overlay for active clan bounties."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from snapbot.cards import Registry
from snapbot.knowledge.strategy_profiles import StrategyProfiles
from snapbot.live.clan_bounties import ClanBounty
from snapbot.types import Action, ActionType


def _tag_key(value: str | None) -> str:
    return (value or "").replace("-", "_")


class ClanBountyPolicy:
    """Prefer legal actions that directly advance active bounty metrics."""

    name = "clan-bounty-task-priority"

    def __init__(
        self,
        base_policy,
        *,
        registry: Registry,
        profiles: StrategyProfiles | None = None,
    ) -> None:
        self.base_policy = base_policy
        self.registry = registry
        self.profiles = profiles or StrategyProfiles.build(registry)
        self.active: list[ClanBounty] = []
        self._snap_issued = False
        self.last_decision_trace: dict[str, Any] = {}

    def set_base_policy(self, policy) -> None:
        if policy is self.base_policy:
            return
        self.base_policy = policy
        reset = getattr(policy, "reset", None)
        if reset is not None:
            reset()

    def reset(self) -> None:
        self._snap_issued = False
        reset = getattr(self.base_policy, "reset", None)
        if reset is not None:
            reset()

    def begin_match(self) -> None:
        self._snap_issued = False
        begin = getattr(self.base_policy, "begin_match", None)
        if begin is not None:
            begin()

    def set_active(self, active: Sequence[ClanBounty]) -> None:
        self.active = [
            task for task in active if not task.claimed and not task.complete
        ]

    @property
    def wants_snap(self) -> bool:
        return (
            not self._snap_issued
            and any(
                task.classification.required_tag == "snap"
                for task in self.active
            )
        )

    def mark_snap_issued(self) -> None:
        self._snap_issued = True

    def act(
        self,
        observation: Mapping[str, Any],
        legal_actions: Sequence[Action],
    ) -> Action:
        legal = list(legal_actions)
        base_action = self.base_policy.act(observation, legal)
        if not self.active:
            self._record(base_action, 0, "no_active_tasks")
            return base_action

        scored = [
            (
                self._action_task_score(action, observation),
                action == base_action,
                action.type is not ActionType.END_TURN,
                -index,
                action,
            )
            for index, action in enumerate(legal)
        ]
        best = max(scored, default=None)
        if best is None or best[0] <= 0:
            self._record(base_action, 0, "base_no_task_progress")
            return base_action
        selected = best[-1]
        if selected.type is ActionType.SNAP:
            self._snap_issued = True
        self._record(selected, best[0], "task_priority")
        return selected

    def _record(
        self,
        action: Action,
        score: int,
        source: str,
    ) -> None:
        self.last_decision_trace = {
            "decision_source": source,
            "task_score": score,
            "active_tasks": [task.def_id for task in self.active],
            "final_action": action.to_json(),
        }

    def _action_task_score(
        self,
        action: Action,
        observation: Mapping[str, Any],
    ) -> int:
        score = 0
        for task in self.active:
            weight = max(1, task.reward_points)
            classification = task.classification
            action_name = classification.action
            category = classification.selection_category
            if action.type is ActionType.SNAP:
                if classification.required_tag == "snap":
                    score += 1000 * weight
                continue
            if action.type is ActionType.END_TURN:
                continue
            if action.type is ActionType.MOVE:
                if action_name == "move" or category == "move":
                    score += 40 * weight
                continue
            if action.type is ActionType.ACTIVATE:
                if action_name == "activate" or category == "misc":
                    score += 40 * weight
                continue
            if action.type is ActionType.CHOOSE:
                if action_name in {"destroy", "discard", "move"}:
                    score += 25 * weight
                continue
            if action.type is not ActionType.PLAY:
                continue

            card_id = action.card_def_id
            card = self.registry.try_card(card_id or "")
            profile = (
                self.profiles.cards.get(card.key)
                if card is not None
                else None
            )
            tags = profile.tags if profile is not None else frozenset()
            cost = self._play_cost(action, observation)
            if category in {"destroy", "discard", "move"}:
                if self._card_can_trigger(card, category):
                    score += 50 * weight
                elif any(
                    candidate.selection_category == category
                    for candidate in self.active
                ):
                    score += 4 * weight
            elif category == "fill":
                occupancy = self._lane_occupancy(
                    observation,
                    action.location,
                )
                score += max(4, 24 - occupancy * 5) * weight
            elif classification.metric in {
                "cards_played",
                "cards_played_in_match",
                "energy_spent",
                "energy_spent_in_match",
            }:
                score += (12 + max(0, cost or 0)) * weight
            elif classification.required_cost is not None:
                if cost == classification.required_cost:
                    score += 30 * weight
            elif classification.required_tag:
                wanted = _tag_key(classification.required_tag)
                if wanted in tags:
                    score += 35 * weight
            elif action_name == "play":
                score += 10 * weight
        return score

    @staticmethod
    def _play_cost(
        action: Action,
        observation: Mapping[str, Any],
    ) -> int | None:
        if action.card_eid is None:
            return None
        slot = int(action.card_eid) - 1
        for card in observation.get("hand", ()):
            if not isinstance(card, Mapping):
                continue
            if int(card.get("hand_slot", -1)) == slot:
                try:
                    return int(card.get("cost", 0))
                except (TypeError, ValueError):
                    return None
        return None

    @staticmethod
    def _lane_occupancy(
        observation: Mapping[str, Any],
        location: int | None,
    ) -> int:
        if location is None:
            return 0
        board = observation.get("board") or []
        try:
            return len(board[0][int(location)])
        except (IndexError, KeyError, TypeError, ValueError):
            return 0

    @staticmethod
    def _card_can_trigger(card, action: str) -> bool:
        if card is None:
            return False
        needle = action.casefold()
        if needle in card.text.casefold():
            return True

        def contains(value: Any) -> bool:
            if isinstance(value, Mapping):
                return any(contains(item) for item in value.values())
            if isinstance(value, (list, tuple)):
                return any(contains(item) for item in value)
            return needle in str(value).casefold()

        return contains(card.triggers) or contains(card.statics)
