"""Deterministic event queue for trigger resolution."""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class Event:
    name: str
    source_eid: int | None = None
    player: int | None = None
    location: int | None = None
    priority: int = 0
    payload: dict[str, Any] = field(default_factory=dict)


class EventQueue:
    def __init__(self, *, max_events: int = 4096):
        self.max_events = max_events
        self._heap: list[tuple[int, int, Event]] = []
        self._sequence = 0

    def push(self, event: Event) -> None:
        heapq.heappush(self._heap, (event.priority, self._sequence, event))
        self._sequence += 1

    @property
    def empty(self) -> bool:
        return not self._heap

    def drain(self, handler: Callable[[Event], None]) -> None:
        processed = 0
        while self._heap:
            if processed >= self.max_events:
                raise RuntimeError(f"event limit of {self.max_events} exceeded")
            _priority, _sequence, event = heapq.heappop(self._heap)
            handler(event)
            processed += 1
