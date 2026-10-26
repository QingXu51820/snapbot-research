"""Runtime configuration for the fixed-deck ladder agent."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DeckConfig:
    name: str
    card_def_ids: tuple[str, ...]

    def validate(self) -> None:
        if len(self.card_def_ids) != 12 or len(set(self.card_def_ids)) != 12:
            raise ValueError("fixed deck must contain 12 unique card def ids")
        if any(not card.strip() for card in self.card_def_ids):
            raise ValueError("fixed deck card def ids cannot be empty")

    @staticmethod
    def load(path: Path) -> "DeckConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        config = DeckConfig(
            str(data["name"]),
            tuple(str(card) for card in data["card_def_ids"]),
        )
        config.validate()
        return config
