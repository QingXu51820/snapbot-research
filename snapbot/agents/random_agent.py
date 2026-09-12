"""Uniform-random legal policy."""

from __future__ import annotations

import random
from typing import Mapping, Sequence

from snapbot.types import Action, ActionType


class RandomAgent:
    name = "random"

    def __init__(self, seed: int = 0, *, include_snap_retreat: bool = False):
        self.rng = random.Random(seed)
        self.include_snap_retreat = include_snap_retreat

    def act(self, observation: Mapping, legal_actions: Sequence[Action]) -> Action:
        actions = list(legal_actions)
        if not self.include_snap_retreat:
            filtered = [a for a in actions if a.type in (ActionType.PLAY, ActionType.END_TURN)]
            if filtered:
                return self.rng.choice(filtered)
        return self.rng.choice(actions)

    def reset(self) -> None:
        return
