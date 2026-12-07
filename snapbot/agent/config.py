"""Runtime configuration for the fixed-deck ladder agent."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class DeckConfig:
    name: str
    card_def_ids: tuple[str, ...]
    source: str | None = None
    snapshot_version: str | None = None
    mode: str | None = None
    period: str | None = None
    min_games: int | None = None
    matches: int | None = None
    win_rate: float | None = None
    cube_rate: float | None = None
    selection_rank: int = 1
    model_id: str | None = None
    base_model: str | None = None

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
            source=data.get("source"),
            snapshot_version=data.get("snapshot_version"),
            mode=data.get("mode"),
            period=data.get("period"),
            min_games=data.get("min_games"),
            matches=data.get("matches"),
            win_rate=data.get("win_rate"),
            cube_rate=data.get("cube_rate"),
            selection_rank=int(data.get("selection_rank", 1)),
            model_id=data.get("model_id"),
            base_model=data.get("base_model"),
        )
        config.validate()
        return config

    def to_json(self) -> dict:
        return asdict(self)

    def save(self, path: Path) -> Path:
        self.validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_json(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return path
