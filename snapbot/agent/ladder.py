"""Outer supervisor for continuous fixed-deck ladder matches."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Awaitable, Callable, Protocol

from snapbot.agent.config import DeckConfig
from snapbot.agent.runner import MatchRunner
from snapbot.live.observation import GameObservation


class LadderController(Protocol):
    async def prepare(self, deck: DeckConfig) -> bool: ...

    async def start_match(self) -> None: ...

    async def wait_for_match(self, timeout: float) -> GameObservation: ...

    async def wait_for_result(self, timeout: float) -> GameObservation: ...

    def current_observation(self) -> GameObservation: ...


@dataclass(frozen=True)
class LadderRunResult:
    completed: int
    stopped_reason: str
    outputs: tuple[str, ...]
    last_error: str | None = None


class LadderSupervisor:
    def __init__(
        self,
        controller: LadderController,
        runner: MatchRunner,
        deck: DeckConfig,
        *,
        stop_file: Path,
        cooldown: float = 20.0,
        match_timeout: float = 900.0,
        max_consecutive_failures: int = 3,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        self.controller = controller
        self.runner = runner
        self.deck = deck
        self.stop_file = Path(stop_file)
        self.cooldown = max(0.0, cooldown)
        self.match_timeout = max(1.0, match_timeout)
        self.max_consecutive_failures = max(1, max_consecutive_failures)
        self.sleep = sleep

    async def run(self, max_matches: int) -> LadderRunResult:
        self.deck.validate()
        if max_matches <= 0:
            return LadderRunResult(0, "max_matches", ())
        if not await self.controller.prepare(self.deck):
            return LadderRunResult(0, "deck_unavailable", ())

        outputs: list[str] = []
        failures = 0
        last_error: str | None = None
        while len(outputs) < max_matches:
            if self.stop_file.exists():
                return LadderRunResult(
                    len(outputs), "stop_requested", tuple(outputs), last_error
                )
            try:
                await self.controller.start_match()
                observation = await self.controller.wait_for_match(self.match_timeout)
                output = await self.runner.run_match(observation)
                await self.controller.wait_for_result(self.match_timeout)
                outputs.append(output.final_output)
                failures = 0
            except Exception as exc:
                failures += 1
                last_error = f"{type(exc).__name__}: {exc}"
                if failures >= self.max_consecutive_failures:
                    return LadderRunResult(
                        len(outputs),
                        "repeated_failure",
                        tuple(outputs),
                        last_error,
                    )
                continue

            if len(outputs) < max_matches:
                if self.stop_file.exists():
                    return LadderRunResult(
                        len(outputs), "stop_requested", tuple(outputs), last_error
                    )
                await self.sleep(self.cooldown)

        return LadderRunResult(
            len(outputs), "max_matches", tuple(outputs), last_error
        )
