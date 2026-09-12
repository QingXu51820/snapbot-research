"""Hand-written heuristic: contest lanes, snap when ahead, retreat when lost."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from snapbot.types import Action, ActionType


class GreedyAgent:
    name = "greedy"

    def __init__(self, snap_from_turn: int = 4, retreat_margin: float = 8.0):
        self.snap_from_turn = snap_from_turn
        self.retreat_margin = retreat_margin

    def reset(self) -> None:
        return

    def act(self, observation: Mapping[str, Any], legal_actions: Sequence[Action]) -> Action:
        legal = list(legal_actions)
        plays = [a for a in legal if a.type is ActionType.PLAY]
        turn = int(observation.get("turn", 0))
        lane_power = observation.get("lane_power") or [[0, 0, 0], [0, 0, 0]]
        diffs = [lane_power[0][i] - lane_power[1][i] for i in range(3)]
        hand = {card["eid"]: card for card in observation.get("hand", [])}

        if plays:
            best = max(plays, key=lambda action: self._score(action, diffs, hand))
            if self._retreat_worthwhile(diffs, turn, legal):
                retreat = next((a for a in legal if a.type is ActionType.RETREAT), None)
                if retreat is not None:
                    return retreat
            return best

        if self._retreat_worthwhile(diffs, turn, legal):
            retreat = next((a for a in legal if a.type is ActionType.RETREAT), None)
            if retreat is not None:
                return retreat

        snap = next((a for a in legal if a.type is ActionType.SNAP), None)
        if snap is not None and turn >= self.snap_from_turn and sum(1 for d in diffs if d > 0) >= 2:
            return snap
        return Action.end_turn()

    def _score(self, action: Action, diffs: list[float], hand: Mapping[int, Mapping[str, Any]]) -> float:
        card = hand.get(action.card_eid or -1, {})
        power = float(card.get("power", 0))
        location = int(action.location or 0)
        diff = float(diffs[location])
        projected = diff + power
        if projected > 0:
            return power + 2.0 * min(-diff, 0.0)
        return power - 1.5 * (-projected)

    def _retreat_worthwhile(self, diffs: list[float], turn: int, legal: Sequence[Action]) -> bool:
        if turn < 5 or not any(a.type is ActionType.RETREAT for a in legal):
            return False
        losing = sum(1 for diff in diffs if diff < 0)
        deficit = -sum(min(0.0, diff) for diff in diffs)
        return losing >= 3 or (losing == 2 and deficit > self.retreat_margin)
