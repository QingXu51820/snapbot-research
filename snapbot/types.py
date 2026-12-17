"""Shared data contracts.

These types are the boundary between the recorder, the rules engine, the
learning stack and the live client. Keep them JSON-serialisable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from enum import Enum, IntEnum
from typing import Any, Mapping, Sequence


class ActionType(str, Enum):
    PLAY = "play"
    END_TURN = "end_turn"
    SNAP = "snap"
    RETREAT = "retreat"
    CHOOSE = "choose"
    MOVE = "move"
    ACTIVATE = "activate"


@dataclass(frozen=True)
class Action:
    """One agent decision.

    ``card_eid``/``location`` are only meaningful for :attr:`ActionType.PLAY`.
    ``card_def_id`` is carried alongside the entity id so that recorded human
    actions stay usable even if entity ids are re-created on replay.
    """

    type: ActionType
    card_eid: int | None = None
    card_def_id: str | None = None
    location: int | None = None

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        data["type"] = self.type.value
        return data

    @staticmethod
    def from_json(data: Mapping[str, Any]) -> "Action":
        return Action(
            type=ActionType(data["type"]),
            card_eid=data.get("card_eid"),
            card_def_id=data.get("card_def_id"),
            location=data.get("location"),
        )

    @staticmethod
    def play(card_eid: int, location: int, card_def_id: str | None = None) -> "Action":
        return Action(ActionType.PLAY, card_eid=card_eid, card_def_id=card_def_id, location=location)

    @staticmethod
    def end_turn() -> "Action":
        return Action(ActionType.END_TURN)

    @staticmethod
    def snap() -> "Action":
        return Action(ActionType.SNAP)

    @staticmethod
    def retreat() -> "Action":
        return Action(ActionType.RETREAT)

    @staticmethod
    def choose(card_eid: int, location: int | None = None) -> "Action":
        return Action(ActionType.CHOOSE, card_eid=card_eid, location=location)

    @staticmethod
    def move(card_eid: int, location: int) -> "Action":
        return Action(ActionType.MOVE, card_eid=card_eid, location=location)

    @staticmethod
    def activate(card_eid: int, card_def_id: str | None = None) -> "Action":
        return Action(
            ActionType.ACTIVATE,
            card_eid=card_eid,
            card_def_id=card_def_id,
        )


class Zone(str, Enum):
    DECK = "deck"
    HAND = "hand"
    BOARD = "board"
    DISCARD = "discard"
    DESTROYED = "destroyed"
    REMOVED = "removed"


@dataclass
class Snapshot:
    """A raw client state file capture."""

    file_name: str
    captured_at: float
    sha256: str
    client_major: str | None = None
    client_minor: str | None = None
    data_version: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PlayedCard:
    """A card observed on the board of one side."""

    card_def_id: str
    owner: int
    location: int
    turn_resolved: int | None = None
    cost: int | None = None
    power: int | None = None
    base_cost: int | None = None
    base_power: int | None = None

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MatchState:
    """Normalised, visibility-aware state shared by recorder and engine."""

    match_id: str
    turn: int = 0
    total_turns: int = 6
    local_player: int = 0
    priority_player: int | None = None
    energy: dict[int, int] = field(default_factory=dict)
    hand: dict[int, list[str]] = field(default_factory=dict)
    deck_counts: dict[int, int] = field(default_factory=dict)
    draws: dict[int, list[str]] = field(default_factory=dict)
    board: dict[int, list[list[PlayedCard]]] = field(default_factory=dict)
    locations: list[str] = field(default_factory=list)
    snaps_used: dict[int, int] = field(default_factory=dict)
    snap_turns: dict[int, list[int]] = field(default_factory=dict)
    stake: int = 1
    retreat: dict[int, bool] = field(default_factory=dict)
    winner: int | None = None
    cubes: int | None = None
    mode: str = "ladder"
    raw: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        data["board"] = {
            str(owner): [[c.to_json() for c in lane] for lane in lanes] for owner, lanes in self.board.items()
        }
        return data

    @staticmethod
    def from_json(data: Mapping[str, Any]) -> "MatchState":
        state = MatchState(match_id=str(data.get("match_id", "")))
        state.turn = int(data.get("turn", 0))
        state.total_turns = int(data.get("total_turns", 6))
        state.local_player = int(data.get("local_player", 0))
        state.priority_player = data.get("priority_player")
        state.energy = {int(k): int(v) for k, v in (data.get("energy") or {}).items()}
        state.hand = {int(k): list(v) for k, v in (data.get("hand") or {}).items()}
        state.deck_counts = {int(k): int(v) for k, v in (data.get("deck_counts") or {}).items()}
        state.draws = {int(k): list(v) for k, v in (data.get("draws") or {}).items()}
        state.board = {
            int(owner): [[PlayedCard(**card) for card in lane] for lane in lanes]
            for owner, lanes in (data.get("board") or {}).items()
        }
        state.locations = list(data.get("locations") or [])
        state.snaps_used = {int(k): int(v) for k, v in (data.get("snaps_used") or {}).items()}
        state.snap_turns = {int(k): list(v) for k, v in (data.get("snap_turns") or {}).items()}
        state.stake = int(data.get("stake", 1))
        state.retreat = {int(k): bool(v) for k, v in (data.get("retreat") or {}).items()}
        state.winner = data.get("winner")
        state.cubes = data.get("cubes")
        state.mode = str(data.get("mode", "ladder"))
        state.raw = dict(data.get("raw") or {})
        return state


@dataclass
class Transition:
    """One (observation, action, reward) sample."""

    step: int
    turn: int
    player: int
    action: Action
    reward: float = 0.0
    done: bool = False

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        data["action"] = self.action.to_json()
        return data


@dataclass
class Episode:
    """A complete reconstructed match."""

    match_id: str
    states: list[MatchState] = field(default_factory=list)
    transitions: list[Transition] = field(default_factory=list)
    winner: int | None = None
    cubes: int | None = None
    local_player: int = 0
    client_version: str | None = None
    source_file: str | None = None
    reconstruction: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {
            "match_id": self.match_id,
            "local_player": self.local_player,
            "winner": self.winner,
            "cubes": self.cubes,
            "client_version": self.client_version,
            "source_file": self.source_file,
            "reconstruction": self.reconstruction,
            "states": [s.to_json() for s in self.states],
            "transitions": [t.to_json() for t in self.transitions],
        }

    def dumps(self) -> str:
        return json.dumps(self.to_json(), ensure_ascii=False)

    @staticmethod
    def loads(text: str) -> "Episode":
        data = json.loads(text)
        return Episode(
            match_id=str(data["match_id"]),
            states=[MatchState.from_json(s) for s in data.get("states", [])],
            transitions=[
                Transition(
                    step=int(t["step"]),
                    turn=int(t["turn"]),
                    player=int(t["player"]),
                    action=Action.from_json(t["action"]),
                    reward=float(t.get("reward", 0.0)),
                    done=bool(t.get("done", False)),
                )
                for t in data.get("transitions", [])
            ],
            winner=data.get("winner"),
            cubes=data.get("cubes"),
            local_player=int(data.get("local_player", 0)),
            client_version=data.get("client_version"),
            source_file=data.get("source_file"),
            reconstruction=dict(data.get("reconstruction") or {}),
        )


class Phase(IntEnum):
    """Where a match currently is."""

    NOT_STARTED = 0
    PLAYING = 1
    FINISHED = 2
