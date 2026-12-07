"""Decide and execute one action at a time against the live client."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from snapbot.collectors.client_state import ClientStateReader
from snapbot.collectors.parser import parse_match_state
from snapbot.live.geometry import LiveLayout, hand_slot_for_def_id
from snapbot.live.input import MouseController
from snapbot.live.safety import SafetyEnvelope
from snapbot.live.window import find_snap_window, window_rect_or_default
from snapbot.ml.dataset import observation_from_match_state
from snapbot.types import Action, ActionType


class LiveMode(str, Enum):
    SHADOW = "shadow"
    ASSIST = "assist"
    SEMI = "semi"
    AUTO = "auto"


@dataclass
class LiveConfig:
    mode: LiveMode = LiveMode.SHADOW
    client_root: Path | None = None
    layout_path: Path | None = None
    poll_interval: float = 0.5
    verify_timeout: float = 3.0
    dry_run: bool = True


@dataclass
class ActionAck:
    ok: bool
    detail: str
    gesture: dict[str, Any] | None = None


class LiveAgent:
    """Reads state, decides, executes, verifies.

    Modes:
    * ``shadow`` - decide and log only.
    * ``assist`` - decide and log a suggestion for the human.
    * ``semi``  - execute card plays, leave Snap/Retreat to the human.
    * ``auto``  - execute everything within the safety envelope.
    """

    def __init__(
        self,
        policy,
        *,
        config: LiveConfig | None = None,
        safety: SafetyEnvelope | None = None,
        mouse: MouseController | None = None,
    ):
        self.policy = policy
        self.config = config or LiveConfig()
        self.reader = ClientStateReader(self.config.client_root)
        self.layout = LiveLayout.load(self.config.layout_path)
        self.safety = safety or SafetyEnvelope()
        self.mouse = mouse or MouseController()
        self.last_action: Action | None = None
        self.log: list[dict[str, Any]] = []

    # -- perception -----------------------------------------------------
    def read_observation(self) -> tuple[Any, dict[str, Any]] | None:
        state_file = self.reader.read("GameState.json")
        if state_file is None or not isinstance(state_file.payload, dict):
            return None
        match_state = parse_match_state(state_file.payload)
        observation = observation_from_match_state(match_state, player=0)
        return match_state, observation

    # -- execution ------------------------------------------------------
    def execute(self, action: Action, observation: dict[str, Any]) -> ActionAck:
        rect = window_rect_or_default()
        if self.config.mode is LiveMode.SHADOW:
            return ActionAck(ok=True, detail=f"shadow: would {action.type.value}")
        if self.config.mode is LiveMode.ASSIST:
            return ActionAck(ok=True, detail=f"assist: {self.describe(action)}")
        if self.config.mode is LiveMode.SEMI and action.type in (ActionType.SNAP, ActionType.RETREAT):
            return ActionAck(ok=True, detail=f"semi: confirm {action.type.value} manually")

        if action.type is ActionType.PLAY:
            slot = hand_slot_for_def_id(observation, action.card_def_id or "")
            if slot is None:
                return ActionAck(ok=False, detail="card not in hand")
            start = self.layout.hand_point(rect, slot)
            end = self.layout.lane_point(rect, int(action.location or 0))
            self.mouse.drag(start, end, rect)
            return ActionAck(True, f"dragged slot {slot} to lane {action.location}", {"drag": [start, end]})
        if action.type is ActionType.END_TURN:
            point = self.layout.button_point(rect, "end_turn")
            self.mouse.click(point, rect)
            return ActionAck(True, "clicked end turn", {"click": point})
        if action.type is ActionType.SNAP:
            self.mouse.click(self.layout.button_point(rect, "snap_button"), rect)
            self.mouse.click(self.layout.button_point(rect, "snap_confirm"), rect)
            return ActionAck(True, "clicked snap")
        if action.type is ActionType.RETREAT:
            self.mouse.click(self.layout.button_point(rect, "retreat_button"), rect)
            self.mouse.click(self.layout.button_point(rect, "retreat_confirm"), rect)
            return ActionAck(True, "clicked retreat")
        return ActionAck(False, f"unsupported action {action}")

    def describe(self, action: Action) -> str:
        if action.type is ActionType.PLAY:
            return f"play {action.card_def_id} to lane {action.location}"
        return action.type.value

    # -- verification ---------------------------------------------------
    def verify(self, action: Action, previous: dict[str, Any], timeout: float | None = None) -> bool:
        timeout = timeout or self.config.verify_timeout
        deadline = time.time() + timeout
        while time.time() < deadline:
            current = self.read_observation()
            if current is None:
                time.sleep(self.config.poll_interval)
                continue
            _state, observation = current
            if action.type is ActionType.PLAY:
                return action.card_def_id not in [card["def_id"] for card in observation.get("hand", [])]
            if action.type is ActionType.END_TURN:
                return observation.get("turn", 0) > previous.get("turn", 0)
            return True
        return False

    # -- loop -----------------------------------------------------------
    def step(self) -> dict[str, Any]:
        self.safety.check()
        current = self.read_observation()
        if current is None:
            return {"ok": False, "reason": "no client state"}
        match_state, observation = current
        if observation.get("finished"):
            return {"ok": False, "reason": "match finished"}
        if match_state.turn <= 0:
            return {"ok": False, "reason": "match not started"}

        from snapbot.ml.actions import legal_mask, index_to_action

        legal = [
            index_to_action(observation, index)
            for index, allowed in enumerate(legal_mask(observation))
            if allowed
        ]
        legal = [action for action in legal if action is not None]
        if not legal:
            return {"ok": False, "reason": "no legal actions"}
        action = self.policy.act(observation, legal)
        self.last_action = action
        delay = self.safety.wait()
        ack = self.execute(action, observation)
        verified = self.verify(action, observation) if ack.ok and self.config.mode in (LiveMode.SEMI, LiveMode.AUTO) else None
        entry = {
            "at": time.time(),
            "turn": match_state.turn,
            "action": action.to_json(),
            "detail": ack.detail,
            "ok": ack.ok,
            "verified": verified,
            "thinking_seconds": delay,
        }
        self.log.append(entry)
        return entry

    def run(self, *, duration: float | None = None, max_steps: int = 500) -> list[dict[str, Any]]:
        deadline = None if duration is None else time.time() + duration
        steps = 0
        while steps < max_steps and (deadline is None or time.time() < deadline):
            entry = self.step()
            steps += 1
            if entry.get("reason") == "no client state":
                time.sleep(self.config.poll_interval)
            if entry.get("reason") == "match finished":
                self.safety.note_game_finished()
                time.sleep(self.config.poll_interval)
        return self.log
