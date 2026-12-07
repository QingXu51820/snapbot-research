"""Human-like mouse input via SendInput."""

from __future__ import annotations

import ctypes
import math
import random
import sys
import time
from dataclasses import dataclass

from snapbot.live.geometry import Rect

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_ABSOLUTE = 0x8000
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004


@dataclass
class InputConfig:
    dry_run: bool = False
    duration_range: tuple[float, float] = (0.35, 0.85)
    steps: int = 24
    jitter: float = 0.004
    settle_range: tuple[float, float] = (0.05, 0.18)


if sys.platform == "win32":  # pragma: no branch

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", ctypes.c_long),
            ("dy", ctypes.c_long),
            ("mouseData", ctypes.c_ulong),
            ("dwFlags", ctypes.c_ulong),
            ("time", ctypes.c_ulong),
            ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
        ]

    class _INPUTUNION(ctypes.Union):
        _fields_ = [("mi", MOUSEINPUT)]

    class INPUT(ctypes.Structure):
        _fields_ = [("type", ctypes.c_ulong), ("union", _INPUTUNION)]


class MouseController:
    """Sends left-click/drag sequences, optionally in dry-run mode."""

    def __init__(self, config: InputConfig | None = None, rng: random.Random | None = None):
        self.config = config or InputConfig()
        self.rng = rng or random.Random()
        self.history: list[dict] = []

    # -- low level ------------------------------------------------------
    def _send(self, flags: int, x: int, y: int, rect: Rect) -> None:
        if self.config.dry_run or sys.platform != "win32":
            return
        screen_w = ctypes.windll.user32.GetSystemMetrics(78) or 1920
        screen_h = ctypes.windll.user32.GetSystemMetrics(79) or 1080
        width = rect.width or screen_w
        height = rect.height or screen_h
        nx = int((x - rect.x) * 65535 / max(1, screen_w - 1))
        ny = int((y - rect.y) * 65535 / max(1, screen_h - 1))
        mouse = MOUSEINPUT(int(nx), int(ny), 0, flags | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK, 0, None)
        item = INPUT(0, _INPUTUNION(mouse))
        ctypes.windll.user32.SendInput(1, ctypes.byref(item), ctypes.sizeof(INPUT))
        _ = (width, height)

    def _sleep(self, value: float) -> None:
        if not self.config.dry_run:
            time.sleep(max(0.0, value))

    # -- gestures -------------------------------------------------------
    def move_to(self, x: int, y: int, rect: Rect, *, duration: float | None = None) -> None:
        duration = duration if duration is not None else self.rng.uniform(*self.config.duration_range)
        steps = max(2, self.config.steps)
        for step in range(steps + 1):
            fraction = step / steps
            jitter_x = self.rng.uniform(-self.config.jitter, self.config.jitter) * rect.width
            jitter_y = self.rng.uniform(-self.config.jitter, self.config.jitter) * rect.height
            self._send(MOUSEEVENTF_MOVE, int(x + jitter_x), int(y + jitter_y), rect)
            self._sleep(duration / steps)

    def drag(self, start: tuple[int, int], end: tuple[int, int], rect: Rect) -> None:
        duration = self.rng.uniform(*self.config.duration_range)
        self.move_to(*start, rect, duration=duration * 0.35)
        self._send(MOUSEEVENTF_LEFTDOWN, *start, rect)
        steps = max(4, self.config.steps)
        control = (
            (start[0] + end[0]) / 2 + self.rng.uniform(-0.02, 0.02) * rect.width,
            (start[1] + end[1]) / 2 - self.rng.uniform(0.01, 0.05) * rect.height,
        )
        for step in range(steps + 1):
            t = step / steps
            x = (1 - t) ** 2 * start[0] + 2 * (1 - t) * t * control[0] + t**2 * end[0]
            y = (1 - t) ** 2 * start[1] + 2 * (1 - t) * t * control[1] + t**2 * end[1]
            self._send(MOUSEEVENTF_MOVE, int(x), int(y), rect)
            self._sleep(duration / steps)
        self._send(MOUSEEVENTF_LEFTUP, *end, rect)
        self._sleep(self.rng.uniform(*self.config.settle_range))
        self.history.append({"gesture": "drag", "start": start, "end": end})

    def click(self, point: tuple[int, int], rect: Rect) -> None:
        self.move_to(*point, rect)
        self._send(MOUSEEVENTF_LEFTDOWN, *point, rect)
        self._sleep(self.rng.uniform(0.03, 0.09))
        self._send(MOUSEEVENTF_LEFTUP, *point, rect)
        self._sleep(self.rng.uniform(*self.config.settle_range))
        self.history.append({"gesture": "click", "point": point})
