"""Normalize current client state into a visibility-safe observation."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping

from snapbot.collectors.client_state import ClientStateReader, deref
from snapbot.collectors.parser import find_result_message


class LivePhase(str, Enum):
    NO_CLIENT = "no_client"
    UNKNOWN = "unknown"
    MENU = "menu"
    IN_MATCH = "in_match"
    MATCH_ENDED = "match_ended"


@dataclass(frozen=True)
class ActionRef:
    action_id: str
    kind: str
    card_slot: int | None = None
    card_def_id: str | None = None
    lane: int | None = None
    card_eid: int | None = None


@dataclass
class GameObservation:
    snapshot_id: str
    client_revision: int
    phase: LivePhase
    match_id: str = ""
    turn: int = 0
    energy: int = 0
    max_energy: int = 0
    stake: int = 1
    hand: list[dict[str, Any]] = field(default_factory=list)
    deck: list[str] = field(default_factory=list)
    discard: list[str] = field(default_factory=list)
    own_deck_top: str | None = None
    board: list[list[list[dict[str, Any]]]] = field(default_factory=list)
    locations: list[dict[str, Any]] = field(default_factory=list)
    legal_actions: list[ActionRef] = field(default_factory=list)
    visible_warnings: list[str] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)
    special_state: dict[str, Any] = field(default_factory=dict)
    retreat_available: bool = False
    winner: int | None = None
    cubes: int = 0
    opponent_hand_count: int = 0
    opponent_deck_count: int = 0


def _get(data: Any, *keys: str | int, default: Any = None) -> Any:
    value = data
    for key in keys:
        if isinstance(key, int):
            if not isinstance(value, (list, tuple)) or not 0 <= key < len(value):
                return default
            value = value[key]
        else:
            if not isinstance(value, Mapping) or key not in value:
                return default
            value = value[key]
    return value


def _optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _turn(game: Mapping[str, Any]) -> int:
    for key in ("_turn", "_currentTurn", "Turn", "_turnsTaken"):
        value = _optional_int(game.get(key))
        if value is not None and value >= 0:
            return value
    resolved = [
        value
        for lane in game.get("_to", []) or []
        if isinstance(lane, Mapping)
        for key in ("_player1Cards", "_player2Cards")
        for card in lane.get(key, []) or []
        if isinstance(card, Mapping)
        for value in (_optional_int(card.get("TurnResolved")),)
        if value is not None
    ]
    return min(7, max(resolved, default=0) + 1)


def _visible_card(card: Mapping[str, Any], visible: bool) -> dict[str, Any]:
    return {
        "def_id": str(card.get("CardDefId", "")) if visible else "",
        "hidden": not visible,
        "cost": card.get("Cost", card.get("DefCost")),
        "initial_cost": card.get("DefCost") if visible else None,
        "power": card.get("Power", card.get("DefPower")),
        "turn_resolved": card.get("TurnResolved"),
    }


class LiveObservationSource:
    def __init__(
        self,
        root: Path | None = None,
        local_account_id: str | None = None,
        cost_lookup: Callable[[str], int | None] | None = None,
    ):
        self.reader = ClientStateReader(root)
        self.local_account_id = local_account_id
        self.cost_lookup = cost_lookup
        self._revision = 0

    def observe(self) -> GameObservation | None:
        states = self.reader.read_all()
        game_file = states.get("GameState.json")
        if game_file is None:
            return None
        raw_payload = game_file.payload
        digest = hashlib.sha256(
            "|".join(
                f"{name}:{state.sha256}" for name, state in sorted(states.items())
            ).encode()
        ).hexdigest()
        self._revision += 1

        result = find_result_message(raw_payload)
        payload = deref(raw_payload)
        remote = _get(payload, "RemoteGame", default={}) or {}
        game = remote.get("GameState", {}) or {}
        if result:
            match_id = str(result.get("GameId", ""))
            return GameObservation(
                digest,
                self._revision,
                LivePhase.MATCH_ENDED,
                match_id=match_id,
                visible_warnings=[] if match_id else ["missing match id"],
            )

        lanes = game.get("_to") or []
        players = game.get("_players") or []
        if not lanes or not players:
            return GameObservation(digest, self._revision, LivePhase.MENU)

        turn = _turn(game)
        local_index = 0 if game.get("_localIsPlayer1", True) else 1
        serialized_player = local_index + 1
        played = remote.get("ClientPlayerInfo", {}).get("CardsPlayed", []) or []
        spent = sum(
            int(card.get("cost", 0))
            for card in played
            if card.get("player") == serialized_player and card.get("turn") == turn
        )
        energy = max(0, min(turn, 6) - spent)
        result_locations = result.get("LocationDefIdsAtEndOfGame", []) or []
        locations = []
        for index, lane in enumerate(lanes[:3]):
            defined = _get(lane, "DefId", default=None)
            locations.append(
                {
                    "def_id": defined
                    or (result_locations[index] if index < len(result_locations) else "")
                }
            )

        local_key = f"_player{local_index + 1}Cards"
        opponent_key = f"_player{2 - local_index}Cards"
        board: list[list[list[dict[str, Any]]]] = [[], []]
        for owner, card_key in ((0, local_key), (1, opponent_key)):
            for lane in lanes[:3]:
                cards = lane.get(card_key, []) if isinstance(lane, Mapping) else []
                board[owner].append(
                    [
                        _visible_card(card, owner == 0)
                        for card in cards
                        if isinstance(card, Mapping)
                    ]
                )
            while len(board[owner]) < 3:
                board[owner].append([])

        hand = self._hand(remote, turn, serialized_player)
        costs_unknown = any(card.get("cost") is None for card in hand)
        actions = [
            ActionRef(
                f"play:{slot}:{lane}",
                "play",
                slot,
                card["def_id"],
                lane,
            )
            for slot, card in enumerate(hand)
            for lane in range(3)
            if card.get("cost") is not None
            and int(card["cost"]) <= energy
            and len(board[0][lane]) < 4
            and not locations[lane].get("blocked", False)
        ]
        actions.extend(
            [
                ActionRef("end_turn", "end_turn"),
                ActionRef("snap", "snap"),
                ActionRef("retreat", "retreat"),
            ]
        )
        warnings = []
        if not hand:
            warnings.append("no visible hand cards")
        if costs_unknown:
            warnings.append("card costs unavailable")
        if not any(location["def_id"] for location in locations):
            warnings.append("location ids unavailable")
        return GameObservation(
            digest,
            self._revision,
            LivePhase.IN_MATCH,
            match_id=str(_get(remote, "ClientGameInfo", "GameId", default="")),
            turn=turn,
            energy=energy,
            hand=hand,
            board=board,
            locations=locations,
            legal_actions=actions,
            visible_warnings=warnings,
        )

    def _hand(
        self, remote: Mapping[str, Any], turn: int, player: int
    ) -> list[dict[str, Any]]:
        info = remote.get("ClientPlayerInfo", {}) or {}
        drawn = [
            card
            for card in info.get("CardsDrawn", []) or []
            if (_optional_int(card.get("TurnDrawn")) or 0) <= turn
        ]
        remaining = list(drawn)
        for played in info.get("CardsPlayed", []) or []:
            if played.get("player") != player or int(played.get("turn", 99)) > turn:
                continue
            for index, card in enumerate(remaining):
                if card.get("CardDefId") == played.get("card"):
                    remaining.pop(index)
                    break
        result: list[dict[str, Any]] = []
        for index, card in enumerate(remaining):
            def_id = str(card.get("CardDefId", ""))
            initial_cost = _optional_int(card.get("DefCost"))
            if initial_cost is None and self.cost_lookup is not None:
                initial_cost = self.cost_lookup(def_id)
            cost = _optional_int(
                card.get("OutputCost", card.get("Cost", card.get("DefCost")))
            )
            if cost is None and self.cost_lookup is not None:
                cost = self.cost_lookup(def_id)
            result.append(
                {
                    "slot": index,
                    "def_id": def_id,
                    "cost": cost,
                    "initial_cost": (
                        initial_cost if initial_cost is not None else cost
                    ),
                    "entity_id": card.get("EntityId"),
                }
            )
        return result
