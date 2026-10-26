"""Live UI controller used by the continuous ladder supervisor."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Callable

from snapbot.agent.config import DeckConfig
from snapbot.live.geometry import LiveLayout, Rect
from snapbot.live.input import MouseController
from snapbot.live.observation import GameObservation, LiveObservationSource, LivePhase
from snapbot.live.window import window_rect_or_default


class LiveLadderController:
    def __init__(
        self,
        client_root: Path | None = None,
        layout: LiveLayout | None = None,
        mouse: MouseController | None = None,
        window: Callable[[], Rect] = window_rect_or_default,
        source=None,
        poll_interval: float = 0.5,
        dry_run: bool = True,
    ):
        self.source = source or LiveObservationSource(client_root)
        self.layout = layout or LiveLayout.load()
        self.mouse = mouse or MouseController(dry_run=dry_run)
        self.window = window
        self.poll_interval = max(0.0, poll_interval)
        self._current: GameObservation | None = None

    @property
    def reader(self):
        return self.source.reader

    def current_observation(self) -> GameObservation:
        if self._current is None:
            raise RuntimeError("no current observation")
        return self._current

    async def prepare(self, deck: DeckConfig) -> bool:
        deck.validate()
        self._current = self.source.observe()
        if self._current is None:
            return False
        if self._current.phase in (LivePhase.NO_CLIENT, LivePhase.UNKNOWN):
            return False
        if self._current.phase == LivePhase.MENU:
            rect = self.window()
            self.mouse.click(self.layout.button_point(rect, "deck_button"), rect)
            self.mouse.click(self.layout.button_point(rect, "deck_first_slot"), rect)
        return True

    async def start_match(self) -> None:
        self._current = self.source.observe()
        if self._current is None:
            raise RuntimeError("SNAP client is not available")
        if self._current.phase == LivePhase.IN_MATCH:
            return
        rect = self.window()
        if self._current.phase == LivePhase.MATCH_ENDED:
            self.mouse.click(
                self.layout.button_point(rect, "post_match_continue"), rect
            )
            self._current = await self._wait_for(LivePhase.MENU, 60.0)
        if self._current.phase == LivePhase.MENU:
            self.mouse.click(self.layout.button_point(rect, "play_button"), rect)
            return
        raise RuntimeError(f"cannot start a match from phase {self._current.phase.value}")

    async def wait_for_match(self, timeout: float) -> GameObservation:
        return await self._wait_for(LivePhase.IN_MATCH, timeout)

    async def wait_for_result(self, timeout: float) -> GameObservation:
        return await self._wait_for(LivePhase.MATCH_ENDED, timeout)

    async def _wait_for(
        self, phase: LivePhase, timeout: float
    ) -> GameObservation:
        deadline = time.monotonic() + max(0.0, timeout)
        while time.monotonic() <= deadline:
            observation = self.source.observe()
            if observation is not None and observation.phase == phase:
                self._current = observation
                return observation
            await asyncio.sleep(self.poll_interval)
        raise TimeoutError(f"timed out waiting for {phase.value}")
