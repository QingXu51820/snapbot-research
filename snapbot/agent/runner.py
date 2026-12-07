"""Bounded per-match agent loops."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from snapbot.live.observation import GameObservation
from snapbot.paths import PROJECT_ROOT


@dataclass(frozen=True)
class MatchRunResult:
    final_output: str


class MatchRuntime(Protocol):
    async def run_match(
        self, observation: GameObservation, max_decisions: int = 120
    ) -> str: ...


class MatchRunner:
    def __init__(self, runtime: MatchRuntime):
        self.runtime = runtime

    async def run_match(
        self, observation: GameObservation, max_decisions: int = 120
    ) -> MatchRunResult:
        return MatchRunResult(
            await self.runtime.run_match(observation, max_decisions=max_decisions)
        )


class AgentsMatchRuntime:
    INSTRUCTIONS = """Play the current Marvel Snap match to completion.
Call observe_game before every decision. Choose exactly one action_id from the
latest legal_actions and call execute_action with that snapshot_id. Re-observe
after each action. Query get_card, get_synergies, or get_combo_memory only when
useful. Never invent actions, coordinates, hidden information, or stale
snapshot ids. When the observation phase is match_ended, stop and report the
visible result."""

    def __init__(
        self,
        model: str | None = None,
        max_turns: int = 160,
    ):
        self.model = model
        self.max_turns = max_turns

    async def run_match(
        self, observation: GameObservation, max_decisions: int = 120
    ) -> str:
        from agents import Agent, Runner
        from agents.mcp import MCPServerStdio

        params = {
            "command": sys.executable,
            "args": ["-m", "snapbot.mcp.server"],
            "cwd": str(PROJECT_ROOT),
            "env": dict(os.environ),
        }
        async with MCPServerStdio(
            name="snapbot",
            params=params,
            cache_tools_list=True,
            client_session_timeout_seconds=30,
        ) as server:
            agent = Agent(
                name="Marvel Snap player",
                instructions=self.INSTRUCTIONS,
                mcp_servers=[server],
                model=self.model,
            )
            prompt = (
                f"Play the match from snapshot {observation.snapshot_id}. "
                f"Use at most {max_decisions} action calls and keep observing "
                "until the match ends."
            )
            result = await Runner.run(
                agent,
                prompt,
                max_turns=self.max_turns,
            )
            return str(result.final_output or "")
