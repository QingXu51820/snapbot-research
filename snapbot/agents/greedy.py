"""Hand-written heuristic: contest lanes, snap when ahead, retreat when lost."""

from __future__ import annotations

from typing import Any, Mapping, Sequence
import math

from snapbot.cards import Registry
from snapbot.knowledge.strategy_profiles import StrategyProfiles
from snapbot.types import Action, ActionType


class GreedyAgent:
    name = "greedy"

    def __init__(
        self,
        snap_from_turn: int = 4,
        retreat_margin: float = 8.0,
        snap_retreat_margin: float = 6.0,
        registry: Registry | None = None,
        profiles: StrategyProfiles | None = None,
        allocation_weight: float = 0.0,
        allocation_from_turn: int = 4,
    ):
        self.snap_from_turn = snap_from_turn
        self.retreat_margin = retreat_margin
        self.snap_retreat_margin = snap_retreat_margin
        self.registry = registry
        self.profiles = profiles or (
            StrategyProfiles.build(registry)
            if registry is not None
            else None
        )
        self.allocation_weight = max(0.0, float(allocation_weight))
        self.allocation_from_turn = int(allocation_from_turn)

    def reset(self) -> None:
        return

    def act(self, observation: Mapping[str, Any], legal_actions: Sequence[Action]) -> Action:
        legal = list(legal_actions)
        plays = [a for a in legal if a.type is ActionType.PLAY]
        turn = int(observation.get("turn", 0))
        lane_power = observation.get("lane_power") or [[0, 0, 0], [0, 0, 0]]
        diffs = [lane_power[0][i] - lane_power[1][i] for i in range(3)]
        hand = {card["eid"]: card for card in observation.get("hand", [])}
        locations = observation.get("locations") or []

        if plays:
            best = max(
                plays,
                key=lambda action: self._score(
                    action,
                    diffs,
                    hand,
                    locations,
                    observation,
                    turn,
                ),
            )
            if self._retreat_worthwhile(observation, diffs, turn, legal):
                retreat = next((a for a in legal if a.type is ActionType.RETREAT), None)
                if retreat is not None:
                    return retreat
            return best

        if self._retreat_worthwhile(observation, diffs, turn, legal):
            retreat = next((a for a in legal if a.type is ActionType.RETREAT), None)
            if retreat is not None:
                return retreat

        snap = next((a for a in legal if a.type is ActionType.SNAP), None)
        if snap is not None and turn >= self.snap_from_turn and sum(1 for d in diffs if d > 0) >= 2:
            return snap
        return next(
            (
                action
                for action in legal
                if action.type is ActionType.END_TURN
            ),
            legal[0],
        )

    def _score(
        self,
        action: Action,
        diffs: list[float],
        hand: Mapping[int, Mapping[str, Any]],
        locations: Sequence[Mapping[str, Any]],
        observation: Mapping[str, Any],
        turn: int,
    ) -> float:
        card = hand.get(action.card_eid or -1, {})
        power = float(card.get("power", 0))
        location = int(action.location or 0)
        diff = float(diffs[location])
        projected = diff + power
        synergy = risk = 0.0
        if self.profiles is not None and location < len(locations):
            synergy, risk = self.profiles.interaction(
                str(card.get("def_id", "")),
                str(locations[location].get("def_id", "")),
            )
            evaluation = self.profiles.evaluate_play(
                str(card.get("def_id", "")),
                str(locations[location].get("def_id", "")),
                observation,
                location_index=location,
            )
            synergy += 0.45 * evaluation.compatibility
            risk += 0.35 * evaluation.risk
        profile_bonus = 2.0 * synergy - 1.5 * risk
        if projected > 0:
            score = power + 2.0 * min(-diff, 0.0) + profile_bonus
        else:
            score = power - 1.5 * (-projected) + profile_bonus
        if (
            self.allocation_weight > 0
            and turn >= self.allocation_from_turn
        ):
            future = list(diffs)
            future[location] += power
            ranked = sorted((float(value) for value in future), reverse=True)
            second_margin = ranked[1]
            overkill = (
                max(0.0, ranked[0] - ranked[1])
                if ranked[1] > 0
                else 0.0
            )
            score += self.allocation_weight * (
                2.4 * math.tanh(second_margin / 5.0)
                - 0.9 * math.tanh(overkill / 8.0)
            )
        return score

    def _retreat_worthwhile(
        self,
        observation: Mapping[str, Any],
        diffs: list[float],
        turn: int,
        legal: Sequence[Action],
    ) -> bool:
        if turn < 5 or not any(a.type is ActionType.RETREAT for a in legal):
            return False
        losing = sum(1 for diff in diffs if diff < 0)
        deficit = -sum(min(0.0, diff) for diff in diffs)
        if losing >= 3 or (losing == 2 and deficit > self.retreat_margin):
            return True
        opponent_snaps = int(observation.get("opponent_snaps", 0))
        stake = int(observation.get("stake", 1))
        return (
            opponent_snaps > 0
            and stake > 1
            and losing == 2
            and deficit >= self.snap_retreat_margin
        )
