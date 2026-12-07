"""Turn ``GameState.json`` into normalised match states and episodes.

Field paths follow the community tracker's published parsing metadata:

* ``RemoteGame.ClientGameInfo.LocalPlayerEntityId``
* ``RemoteGame.GameState._players[i].PlayerInfo.AccountId``
* ``RemoteGame.GameState._players[i]._turnsOnStakesRaiseRequested``
* ``RemoteGame.GameState._to[location]._player{1,2}Cards[]`` with
  ``CardDefId``/``TurnResolved``/``DefCost``/``DefPower``/``Cost``/``Power``
* ``RemoteGame.GameState.ClientResultMessage.*``

Anything missing is recorded as unknown instead of guessed.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from snapbot.collectors.client_state import deref
from snapbot.types import Action, Episode, MatchState, PlayedCard, Transition

MAX_TURNS = 6


def _get(data: Any, *keys: str | int, default: Any = None) -> Any:
    value = data
    for key in keys:
        if isinstance(value, dict) and set(value.keys()) == {"$ref"}:
            value = value["$ref"]
        if isinstance(key, int):
            if not isinstance(value, (list, tuple)) or len(value) <= key or key < 0:
                return default
            value = value[key]
        else:
            if not isinstance(value, Mapping) or key not in value:
                return default
            value = value[key]
    return value


def _resolve_local_index(game_state: Mapping[str, Any], local_account_id: str | None) -> int:
    players = _get(game_state, "_players", default=[]) or []
    if local_account_id:
        for index, player in enumerate(players):
            if str(_get(player, "PlayerInfo", "AccountId", default="")) == str(local_account_id):
                return index
    if isinstance(game_state.get("_localIsPlayer1"), bool):
        return 0 if game_state["_localIsPlayer1"] else 1
    return 0


def _lane_cards(lane: Mapping[str, Any], key: str) -> list[PlayedCard]:
    cards = lane.get(key) or []
    result: list[PlayedCard] = []
    for card in cards:
        if not isinstance(card, Mapping):
            continue
        def_id = str(card.get("CardDefId", ""))
        if not def_id:
            continue
        result.append(
            PlayedCard(
                card_def_id=def_id,
                owner=-1,
                location=-1,
                turn_resolved=_optional_int(card.get("TurnResolved")),
                cost=_optional_int(card.get("Cost")),
                power=_optional_int(card.get("Power")),
                base_cost=_optional_int(card.get("DefCost")),
                base_power=_optional_int(card.get("DefPower")),
            )
        )
    return result


def _optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _result_item(result_message: Mapping[str, Any], local_account_id: str | None) -> Mapping[str, Any]:
    items = _get(result_message, "GameResultAccountItems", default=[]) or []
    if local_account_id:
        for item in items:
            if str(_get(item, "AccountId", default="")) == str(local_account_id):
                return item
    return items[0] if items else {}


def parse_episode(
    payload: Mapping[str, Any],
    *,
    local_account_id: str | None = None,
    client_version: str | None = None,
    source_file: str | None = None,
) -> Episode:
    """Reconstruct an :class:`Episode` from one client ``GameState.json`` blob."""

    payload = deref(payload)
    game_state = _get(payload, "RemoteGame", "GameState", default={}) or {}
    result_message = _get(game_state, "ClientResultMessage", default={}) or {}
    local_index = _resolve_local_index(game_state, local_account_id)
    opponent_index = 1 - local_index
    local_item = _result_item(result_message, local_account_id)
    opponents = _get(game_state, "_players", default=[]) or []
    opponent_item = opponents[opponent_index] if len(opponents) > opponent_index else {}

    game_id = str(_get(result_message, "GameId", default="") or "")
    turns_taken = _optional_int(_get(result_message, "TurnsTaken")) or MAX_TURNS
    final_cube_value = _optional_int(_get(result_message, "FinalCubeValue")) or 0
    locations = list(_get(result_message, "LocationDefIdsAtEndOfGame", default=[]) or [])
    opponent_account = str(_get(opponent_item, "PlayerInfo", "AccountId", default=""))

    is_winner = bool(_get(local_item, "IsWinner", default=False))
    is_loser = bool(_get(local_item, "IsLoser", default=False))
    winner: int | None
    if is_winner:
        winner = 0
    elif is_loser:
        winner = 1
    else:
        winner = None

    local_snaps = [int(t) for t in (_get(opponents, local_index, "_turnsOnStakesRaiseRequested", default=[]) or [])]
    opponent_snaps = [
        int(t) for t in (_get(opponents, opponent_index, "_turnsOnStakesRaiseRequested", default=[]) or [])
    ]

    # Board reconstruction. ``_to`` is ordered by location.
    lanes: dict[int, list[list[PlayedCard]]] = {0: [[], [], []], 1: [[], [], []]}
    to_entries = _get(game_state, "_to", default=[]) or []
    for location, lane in enumerate(to_entries):
        if location >= 3 or not isinstance(lane, Mapping):
            continue
        player1 = _lane_cards(lane, "_player1Cards")
        player2 = _lane_cards(lane, "_player2Cards")
        for card in player1:
            card.owner = 0 if local_index == 0 else 1
            card.location = location
            lanes[card.owner][location].append(card)
        for card in player2:
            card.owner = 1 if local_index == 0 else 0
            card.location = location
            lanes[card.owner][location].append(card)

    local_deck = [
        str(_get(card, "CardDefId", default=""))
        for card in (_get(local_item, "Deck", "Cards", default=[]) or [])
        if _get(card, "CardDefId")
    ]
    cards_played = _get(payload, "RemoteGame", "ClientPlayerInfo", "CardsPlayed", default=[]) or []
    cards_drawn = _get(payload, "RemoteGame", "ClientPlayerInfo", "CardsDrawn", default=[]) or []
    draw_order = [
        str(_get(card, "CardDefId", default=""))
        for card in cards_drawn
        if _get(card, "CardDefId", default="")
    ]

    transitions: list[Transition] = []
    # Explode the board into (turn, player, card, location) actions.
    for turn in range(1, turns_taken + 1):
        plays_this_turn: list[tuple[int, PlayedCard]] = []
        for owner in (0, 1):
            for location in range(3):
                for card in lanes[owner][location]:
                    if card.turn_resolved == turn:
                        plays_this_turn.append((owner, card))
        for owner, card in plays_this_turn:
            transitions.append(
                Transition(
                    step=len(transitions),
                    turn=turn,
                    player=owner,
                    action=Action.play(0, card.location, card.card_def_id),
                )
            )
        if turn in local_snaps:
            transitions.append(Transition(len(transitions), turn, 0, Action.snap()))
        if turn in opponent_snaps:
            transitions.append(Transition(len(transitions), turn, 1, Action.snap()))
        if any(card.turn_resolved == turn for card in lanes[0][0] + lanes[0][1] + lanes[0][2]):
            transitions.append(Transition(len(transitions), turn, 0, Action.end_turn()))
        if any(card.turn_resolved == turn for card in lanes[1][0] + lanes[1][1] + lanes[1][2]):
            transitions.append(Transition(len(transitions), turn, 1, Action.end_turn()))
    if bool(_get(local_item, "Conceded", default=False)):
        transitions.append(Transition(len(transitions), turns_taken, 0, Action.retreat()))

    states: list[MatchState] = []
    for turn in range(1, turns_taken + 1):
        played_local = [c.card_def_id for c in lanes[0][0] + lanes[0][1] + lanes[0][2] if (c.turn_resolved or 99) <= turn]
        drawn = draw_order[: min(len(draw_order), 3 + turn)]
        hand = [card for card in drawn if card not in played_local]
        board: dict[int, list[list[PlayedCard]]] = {
            owner: [
                [card for card in lanes[owner][location] if (card.turn_resolved or 99) <= turn]
                for location in range(3)
            ]
            for owner in (0, 1)
        }
        states.append(
            MatchState(
                match_id=game_id,
                turn=turn,
                total_turns=int(_get(result_message, "TotalTurns", default=MAX_TURNS) or MAX_TURNS),
                local_player=0,
                energy={0: min(turn, 6), 1: min(turn, 6)},
                hand={0: hand, 1: []},
                deck_counts={0: max(0, len(local_deck) - len(drawn)), 1: max(0, 12 - 3 - turn)},
                draws={0: drawn, 1: []},
                board=board,
                locations=locations,
                snaps_used={0: len(local_snaps), 1: len(opponent_snaps)},
                snap_turns={0: local_snaps, 1: opponent_snaps},
                stake=min(8, 2 ** (len(local_snaps) + len(opponent_snaps))),
                retreat={0: bool(_get(local_item, "Conceded", default=False)), 1: False},
                winner=winner,
                cubes=final_cube_value,
                mode="battle" if _get(result_message, "IsBattleMode", default=False) else "ladder",
            )
        )

    unknown: list[str] = []
    if not local_deck:
        unknown.append("local_deck")
    if not locations:
        unknown.append("locations")
    if not draw_order:
        unknown.append("draw_order")
    if not game_id:
        unknown.append("game_id")

    return Episode(
        match_id=game_id or "unknown",
        states=states,
        transitions=transitions,
        winner=winner,
        cubes=final_cube_value,
        local_player=0,
        client_version=client_version,
        source_file=source_file,
        reconstruction={
            "local_index": local_index,
            "opponent_account": opponent_account,
            "turns_taken": turns_taken,
            "local_deck": local_deck,
            "local_deck_name": str(_get(local_item, "Deck", "Name", default="")),
            "local_snap_turns": local_snaps,
            "opponent_snap_turns": opponent_snaps,
            "local_cards_played": sum(len(lanes[0][loc]) for loc in range(3)),
            "opponent_cards_played": sum(len(lanes[1][loc]) for loc in range(3)),
            "unknown_fields": unknown,
            "parsed_from": "GameState.json",
        },
    )


def parse_match_state(
    payload: Mapping[str, Any],
    *,
    local_account_id: str | None = None,
) -> MatchState:
    episode = parse_episode(payload, local_account_id=local_account_id)
    return episode.states[-1] if episode.states else MatchState(match_id=episode.match_id)


def find_result_message(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    payload = deref(payload)
    return _get(payload, "RemoteGame", "GameState", "ClientResultMessage", default={}) or {}


def iter_play_records(payload: Mapping[str, Any], local_account_id: str | None = None) -> Sequence[PlayedCard]:
    episode = parse_episode(payload, local_account_id=local_account_id)
    cards: list[PlayedCard] = []
    for state in episode.states[-1:]:
        for owner in (0, 1):
            for lane in state.board.get(owner, []):
                cards.extend(lane)
    return cards
