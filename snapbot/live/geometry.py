"""Window-relative coordinates for hand slots, lanes and buttons."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from snapbot.paths import DATA_DIR

DEFAULT_LAYOUT_PATH = DATA_DIR / "live_layout.json"


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    width: int
    height: int

    def point(self, nx: float, ny: float) -> tuple[int, int]:
        return int(self.x + nx * self.width), int(self.y + ny * self.height)


@dataclass
class LiveLayout:
    """Normalised positions; calibrate against the real client once."""

    hand_slots: list[tuple[float, float]] = field(
        default_factory=lambda: [(0.30 + 0.0667 * i, 0.905) for i in range(7)]
    )
    lane_centers: list[tuple[float, float]] = field(
        default_factory=lambda: [(0.18, 0.46), (0.50, 0.40), (0.82, 0.46)]
    )
    end_turn: tuple[float, float] = (0.935, 0.55)
    snap_button: tuple[float, float] = (0.11, 0.86)
    snap_confirm: tuple[float, float] = (0.50, 0.62)
    retreat_button: tuple[float, float] = (0.11, 0.72)
    retreat_confirm: tuple[float, float] = (0.50, 0.62)
    play_button: tuple[float, float] = (0.83, 0.91)
    deck_button: tuple[float, float] = (0.12, 0.90)
    deck_first_slot: tuple[float, float] = (0.20, 0.32)
    post_match_continue: tuple[float, float] = (0.50, 0.78)
    game_modes_button: tuple[float, float] = (0.68, 0.93)
    ai_test_mode: tuple[float, float] = (0.50, 0.62)
    start_match: tuple[float, float] = (0.50, 0.80)
    confirm_deck: tuple[float, float] = (0.62, 0.69)
    window_margin: float = 0.0

    def hand_point(
        self,
        rect: Rect,
        slot: int,
        *,
        count: int | None = None,
    ) -> tuple[int, int]:
        if not self.hand_slots:
            raise ValueError("layout has no hand slots")
        if count is not None and count > 0:
            spacing = 0.13
            start = 0.5 - spacing * (count - 1) / 2
            index = max(0, min(slot, count - 1))
            return rect.point(start + spacing * index, 0.85)
        index = max(0, min(slot, len(self.hand_slots) - 1))
        return rect.point(*self.hand_slots[index])

    def lane_point(self, rect: Rect, location: int) -> tuple[int, int]:
        index = max(0, min(location, len(self.lane_centers) - 1))
        return rect.point(*self.lane_centers[index])

    def button_point(self, rect: Rect, name: str) -> tuple[int, int]:
        point = getattr(self, name)
        return rect.point(*point)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path | None = None) -> Path:
        path = Path(path) if path else DEFAULT_LAYOUT_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=2), encoding="utf-8")
        return path

    @staticmethod
    def load(path: Path | None = None) -> "LiveLayout":
        path = Path(path) if path else DEFAULT_LAYOUT_PATH
        if not path.exists():
            return LiveLayout()
        data = json.loads(path.read_text(encoding="utf-8"))
        data["hand_slots"] = [tuple(point) for point in data.get("hand_slots", [])]
        data["lane_centers"] = [tuple(point) for point in data.get("lane_centers", [])]
        for key in (
            "end_turn",
            "snap_button",
            "snap_confirm",
            "retreat_button",
            "retreat_confirm",
            "play_button",
            "deck_button",
            "deck_first_slot",
            "post_match_continue",
            "game_modes_button",
            "ai_test_mode",
            "start_match",
            "confirm_deck",
        ):
            if key in data:
                data[key] = tuple(data[key])
        return LiveLayout(**data)


def hand_slot_for_def_id(observation: dict[str, Any], def_id: str) -> int | None:
    for slot, card in enumerate(observation.get("hand", [])):
        if card.get("def_id") == def_id:
            return slot
    return None
