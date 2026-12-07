"""Execute server-authorized semantic actions against one observation."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Callable

from snapbot.live.geometry import LiveLayout, Rect
from snapbot.live.input import MouseController
from snapbot.live.observation import GameObservation


@dataclass(frozen=True)
class ExecutionResult:
    accepted: bool
    executed: bool
    verified: bool
    state_changed: bool
    reason: str
    record_id: str | None


class ActionExecutor:
    def __init__(
        self,
        observe: Callable[[], GameObservation | None],
        mouse: MouseController,
        window: Callable[[], Rect],
        layout: LiveLayout | None = None,
        max_actions: int = 120,
        verify_attempts: int = 3,
        verify_delay: float = 0.08,
    ):
        self.observe = observe
        self.mouse = mouse
        self.window = window
        self.layout = layout or LiveLayout()
        self.max_actions = max_actions
        self.verify_attempts = max(1, verify_attempts)
        self.verify_delay = verify_delay
        self._action_count = 0
        self._executed: set[tuple[str, str]] = set()

    def execute(self, snapshot_id: str, action_id: str) -> ExecutionResult:
        if self._action_count >= self.max_actions:
            return self._reject("action budget exhausted")

        current = self.observe()
        if current is None or current.snapshot_id != snapshot_id:
            return self._reject("stale snapshot")
        action = next(
            (item for item in current.legal_actions if item.action_id == action_id),
            None,
        )
        if action is None:
            return self._reject("illegal action")

        key = (snapshot_id, action_id)
        if key in self._executed:
            return self._reject("duplicate action")

        rect = self.window()
        if action.kind == "play":
            self.mouse.drag(
                self.layout.hand_point(rect, action.card_slot or 0),
                self.layout.lane_point(rect, action.lane or 0),
                rect,
            )
        elif action.kind == "end_turn":
            self.mouse.click(self.layout.button_point(rect, "end_turn"), rect)
        elif action.kind == "snap":
            self.mouse.click(self.layout.button_point(rect, "snap_button"), rect)
            self.mouse.click(self.layout.button_point(rect, "snap_confirm"), rect)
        elif action.kind == "retreat":
            self.mouse.click(self.layout.button_point(rect, "retreat_button"), rect)
            self.mouse.click(self.layout.button_point(rect, "retreat_confirm"), rect)
        else:
            return self._reject(f"unsupported action kind: {action.kind}")

        self._executed.add(key)
        self._action_count += 1
        after = self._wait_for_change(snapshot_id, current.phase.value)
        changed = after is not None
        record_id = hashlib.sha256(f"{snapshot_id}:{action_id}".encode()).hexdigest()[:20]
        return ExecutionResult(
            True,
            True,
            changed,
            changed,
            "executed and verified" if changed else "executed; change not observed",
            record_id,
        )

    def _wait_for_change(
        self, snapshot_id: str, phase: str
    ) -> GameObservation | None:
        for attempt in range(self.verify_attempts):
            after = self.observe()
            if after is not None and (
                after.snapshot_id != snapshot_id or after.phase.value != phase
            ):
                return after
            if attempt + 1 < self.verify_attempts:
                time.sleep(self.verify_delay)
        return None

    @staticmethod
    def _reject(reason: str) -> ExecutionResult:
        return ExecutionResult(False, False, False, False, reason, None)
