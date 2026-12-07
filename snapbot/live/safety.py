"""Human-pacing and stop-loss envelope around live play."""

from __future__ import annotations

import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from snapbot.paths import RUNS_DIR


class SafetyStop(RuntimeError):
    """Raised when the safety envelope forbids continuing."""


@dataclass
class SafetyConfig:
    min_action_interval: float = 0.8
    think_time_range: tuple[float, float] = (1.6, 4.5)
    max_actions_per_minute: int = 18
    max_games_per_hour: int = 10
    max_consecutive_games: int = 5
    break_seconds_after_streak: float = 600.0
    kill_switch_vk: int = 0x7B  # F12
    kill_switch_file: Path = field(default_factory=lambda: RUNS_DIR / "STOP")
    require_assist_for_first_games: int = 0


class SafetyEnvelope:
    def __init__(self, config: SafetyConfig | None = None, rng: random.Random | None = None):
        self.config = config or SafetyConfig()
        self.rng = rng or random.Random()
        self.action_times: list[float] = []
        self.game_starts: list[float] = []
        self.consecutive_games = 0
        self.break_until = 0.0

    # -- checks ---------------------------------------------------------
    def kill_requested(self) -> bool:
        if self.config.kill_switch_file.exists():
            return True
        if sys.platform == "win32":
            try:
                import ctypes

                if ctypes.windll.user32.GetAsyncKeyState(self.config.kill_switch_vk) & 0x8000:
                    return True
            except Exception:
                return False
        return False

    def check(self) -> None:
        now = time.time()
        if self.kill_requested():
            raise SafetyStop("kill switch engaged")
        if now < self.break_until:
            raise SafetyStop(f"break until {self.break_until:.0f}")
        if self.action_times:
            if now - self.action_times[-1] < self.config.min_action_interval:
                raise SafetyStop("action rate too high")
            recent = [t for t in self.action_times if now - t < 60]
            if len(recent) >= self.config.max_actions_per_minute:
                raise SafetyStop("actions per minute cap reached")
        recent_games = [t for t in self.game_starts if now - t < 3600]
        if len(recent_games) >= self.config.max_games_per_hour:
            raise SafetyStop("games per hour cap reached")
        if self.consecutive_games >= self.config.max_consecutive_games:
            self.break_until = now + self.config.break_seconds_after_streak
            self.consecutive_games = 0
            raise SafetyStop("consecutive game cap reached; taking a break")

    # -- pacing ---------------------------------------------------------
    def note_action(self) -> None:
        self.action_times.append(time.time())

    def note_game_started(self) -> None:
        self.game_starts.append(time.time())
        self.consecutive_games += 1

    def note_game_finished(self) -> None:
        return

    def think(self) -> float:
        delay = self.rng.uniform(*self.config.think_time_range)
        return delay

    def wait(self) -> float:
        delay = self.think()
        time.sleep(delay)
        self.note_action()
        return delay
