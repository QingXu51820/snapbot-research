"""Mode selection, model observation adapters and direct game execution."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence, TYPE_CHECKING

from snapbot.cards import Registry, default_registry, location_lane_capacity
from snapbot.live.first_fill import first_fill_available
from snapbot.live.geometry import LiveLayout, Rect
from snapbot.live.observation import GameObservation
from snapbot.live.team_clash import TeamClashStop
from snapbot.types import Action, ActionType

if TYPE_CHECKING:
    from snapbot.live.bepinex_backend import BepInExBridgeClient


MATCH_START_TIMEOUT = 180.0
TURN_TRANSITION_TIMEOUT = 180.0
START_BUTTON_RETRY_SECONDS = 3.0
MATCH_LOAD_STUCK_SECONDS = 30.0
EMPTY_TURN_RECOVERY_SECONDS = 8.0
RECONNECT_RESPONSE_SECONDS = 3.0
SOURCE_MISS_LIMIT = 20
TRANSIENT_MENU_TIMEOUT = 8.0
TRANSIENT_PLAY_FAILURES = (
    "ZoneView not found",
    "CardView not found",
    "controller not active",
)
CONQUEST_FREE_ENTRY = "btn_enter"
CONQUEST_TICKET_ENTRY = "BasicButton_Tickets"
CONQUEST_GOLD_PURCHASE = "BasicButton_Gold"
GRAND_ARENA_ENTRY = "ChampionArena_GameModeButtonRoot"
GRAND_ARENA_START = (
    "ChampionArenaModeView(Clone)/Root/"
    "container_PlayMatchPanelAnchor/container_matchStart/btn_start"
)
CONQUEST_FINAL_BATTLE_CONFIRM = (
    "FinalBattleDialog(Clone)/Contents/MessageAnchor/ButtonContainer/"
    "BasicButton(Clone)"
)


class MatchmakingUnavailable(RuntimeError):
    """The client is showing its matchmaking error/reconnect state."""


class StopRequested(RuntimeError):
    """An explicit stop control file was created."""


class LiveSourceUnavailable(RuntimeError):
    """The running SNAP client stopped exposing an observation source."""


@dataclass(frozen=True)
class LiveModePreset:
    key: str
    label: str
    league_def_id: str
    start_buttons: tuple[str, ...]
    ai_only: bool = True
    navigation: str = "conquest"
    league_prefix: str | None = None
    conquest_tier: int = 0

    def accepts_league(self, league_def_id: str | None) -> bool:
        if not league_def_id:
            return True
        if self.navigation == "team-clash":
            return league_def_id.startswith(
                ("TeamUp", "CustomGame")
            )
        if self.league_prefix and league_def_id.startswith(
            self.league_prefix
        ):
            return True
        return league_def_id == self.league_def_id


LIVE_MODES = (
    LiveModePreset(
        key="ai-test",
        label="试炼之地",
        league_def_id="ConquestProvingGrounds",
        start_buttons=(
            "game_modes_button",
            "ai_test_mode",
            "start_match",
            "confirm_deck",
        ),
        league_prefix="Conquest",
    ),
    LiveModePreset(
        key="ranked",
        label="天梯",
        league_def_id="RankedIntermediate",
        start_buttons=(
            "play",
            "start_match",
            "confirm_deck",
        ),
        navigation="ranked",
        league_prefix="Ranked",
    ),
    LiveModePreset(
        key="grand-arena",
        label="大竞技场",
        league_def_id="ChampionArena",
        start_buttons=(
            "game_modes_button",
            "grand_arena_mode",
            "start_match",
            "confirm_deck",
        ),
        navigation="grand-arena",
        league_prefix="ChampionArena",
    ),
    LiveModePreset(
        key="team-clash",
        label="团队对决",
        league_def_id="TeamUp",
        start_buttons=(
            "game_modes_button",
            "team_up_mode",
            "start_match",
        ),
        navigation="team-clash",
        league_prefix="TeamUp",
    ),
    LiveModePreset(
        key="conquest-silver",
        label="白银场",
        league_def_id="ConquestSilver",
        start_buttons=(
            "game_modes_button",
            "conquest_mode",
            "use_ticket",
            "start_match",
            "confirm_deck",
        ),
        league_prefix="Conquest",
        conquest_tier=1,
    ),
    LiveModePreset(
        key="conquest-gold",
        label="黄金场",
        league_def_id="ConquestGold",
        start_buttons=(
            "game_modes_button",
            "conquest_mode",
            "use_ticket",
            "start_match",
            "confirm_deck",
        ),
        league_prefix="Conquest",
        conquest_tier=2,
    ),
    LiveModePreset(
        key="conquest-infinite",
        label="无限场",
        league_def_id="ConquestInfinity",
        start_buttons=(
            "game_modes_button",
            "conquest_mode",
            "use_ticket",
            "start_match",
            "confirm_deck",
        ),
        league_prefix="Conquest",
        conquest_tier=3,
    ),
)


def actions_from_observation(observation: GameObservation) -> list[Action]:
    actions: list[Action] = []
    for item in observation.legal_actions:
        if item.kind == "play":
            actions.append(
                Action.play(
                    int(item.card_slot or 0) + 1,
                    int(item.lane or 0),
                    item.card_def_id,
                )
            )
        elif item.kind == "move":
            if item.card_eid is None or item.lane is None:
                continue
            actions.append(
                Action.move(
                    int(item.card_eid),
                    int(item.lane),
                )
            )
        elif item.kind == "activate":
            if item.card_eid is None:
                continue
            actions.append(
                Action.activate(
                    int(item.card_eid),
                    item.card_def_id,
                )
            )
        elif item.kind == "end_turn":
            actions.append(Action.end_turn())
        elif item.kind == "snap":
            actions.append(Action.snap())
        elif item.kind == "retreat":
            actions.append(Action.retreat())
    return actions


def _play_cost(
    action: Action,
    observation: GameObservation,
) -> int | None:
    if action.type is not ActionType.PLAY or action.card_eid is None:
        return None
    slot = int(action.card_eid) - 1
    for card in observation.hand:
        if int(card.get("slot", -1)) == slot:
            try:
                return max(0, int(card.get("cost", 0)))
            except (TypeError, ValueError):
                return None
    return None


def _has_affordable_play(
    observation: GameObservation,
    *,
    include_turn_limit: bool = False,
    registry: Registry | None = None,
) -> bool:
    energy = max(0, int(observation.energy))
    if include_turn_limit:
        energy = max(energy, int(observation.max_energy))
    active_lanes: list[int] = []
    for lane in range(3):
        def_id = (
            str(observation.locations[lane].get("def_id", ""))
            if lane < len(observation.locations)
            else ""
        )
        capacity = location_lane_capacity(
            registry,
            def_id,
            default=4,
        )
        occupied = (
            len(observation.board[0][lane])
            if (
                len(observation.board) >= 2
                and len(observation.board[0]) > lane
            )
            else 0
        )
        if occupied < capacity:
            active_lanes.append(lane)
    return bool(active_lanes) and any(
        int(card.get("cost", 0) or 0) <= energy
        for card in observation.hand
    )


def _effect_ends_game(effect: Mapping[str, Any]) -> bool:
    if effect.get("op") == "end_game":
        return True
    return any(
        _effect_ends_game(child)
        for child in effect.get("effects", ())
        if isinstance(child, Mapping)
    )


def _effective_total_turns(
    locations: Sequence[Mapping[str, Any]],
    *,
    registry: Registry,
) -> int:
    has_extra_turn = False
    scheduled_end_turns: list[int] = []
    for location in locations:
        spec = registry.try_location(str(location.get("def_id", "")))
        if spec is None:
            continue
        for effect in spec.effects:
            operator = effect.get("op")
            if operator == "location_extra_turn":
                has_extra_turn = True
            elif operator == "location_end_game_after_turn":
                try:
                    scheduled_end_turns.append(int(effect["turn"]))
                except (KeyError, TypeError, ValueError):
                    continue
            elif (
                operator == "location_scheduled_effect"
                and _effect_ends_game(effect)
            ):
                try:
                    scheduled_end_turns.append(int(effect["turn"]))
                except (KeyError, TypeError, ValueError):
                    continue
    if scheduled_end_turns:
        return min(scheduled_end_turns)
    return 7 if has_extra_turn else 6


def observation_for_policy(
    observation: GameObservation,
    *,
    registry: Registry | None = None,
    history: list[dict[str, Any]] | None = None,
    turn_start_lane_counts: Sequence[Sequence[int]] | None = None,
) -> dict[str, Any]:
    registry = registry or default_registry()
    next_eid = 1

    def card_payload(
        card: dict[str, Any],
        *,
        hand_slot: int | None = None,
    ) -> dict[str, Any]:
        nonlocal next_eid
        def_id = str(card.get("def_id", ""))
        spec = registry.try_card(def_id)
        ability_text_def_id = card.get("ability_text_def_id")
        copied_def_id = card.get("copied_def_id")
        if copied_def_id is None and ability_text_def_id != def_id:
            copied_def_id = ability_text_def_id
        payload = {
            "eid": next_eid,
            "def_id": def_id,
            "cost": card.get("cost", spec.cost if spec else 0),
            "initial_cost": card.get(
                "initial_cost",
                spec.cost if spec else card.get("cost", 0),
            ),
            "declared_cost": card.get(
                "initial_cost",
                spec.cost if spec else card.get("cost", 0),
            ),
            "power": card.get("power", spec.power if spec else 0),
            "revealed": bool(card.get("revealed", hand_slot is not None)),
            "ability_removed": bool(card.get("ability_removed", False)),
            "copied_def_id": copied_def_id,
            "quickdraw": bool(card.get("quickdraw", False)),
            "herald_eid": card.get("herald_eid"),
            "galactus_bonus_power": int(
                card.get("galactus_bonus_power", 0) or 0
            ),
            "location": (
                card.get("location")
                if card.get("location") is not None
                else (-1 if hand_slot is not None else 0)
            ),
            "turn_resolved": card.get("turn_resolved"),
            "resolution_order": card.get("resolution_order", 0),
        }
        if hand_slot is not None:
            payload["hand_slot"] = hand_slot
        next_eid += 1
        return payload

    hand = [
        card_payload(card, hand_slot=slot)
        for slot, card in enumerate(observation.hand)
    ]
    board: list[list[list[dict[str, Any]]]] = [[], []]
    lane_power: list[list[int]] = [[0, 0, 0], [0, 0, 0]]
    for owner, lanes in enumerate(observation.board):
        for location in range(3):
            source = lanes[location] if location < len(lanes) else []
            rendered = []
            for index, card in enumerate(source):
                payload = card_payload(card)
                payload["location"] = location
                payload["slot_index"] = int(
                    card.get("slot_index", index) or index
                )
                rendered.append(payload)
            board[owner].append(rendered)
            card_power = sum(
                int(card.get("power") or 0) for card in rendered
            )
            location_payload = (
                observation.locations[location]
                if location < len(observation.locations)
                else {}
            )
            authoritative = location_payload.get(
                "player1_power" if owner == 0 else "player2_power"
            )
            lane_power[owner][location] = (
                int(authoritative)
                if authoritative is not None
                and not (int(authoritative) == 0 and card_power != 0)
                else card_power
            )
        while len(board[owner]) < 3:
            board[owner].append([])

    total_turns = _effective_total_turns(
        observation.locations,
        registry=registry,
    )
    deck = sorted(str(def_id) for def_id in observation.deck if def_id)

    return {
        "match_id": observation.match_id,
        "turn": observation.turn,
        "total_turns": total_turns,
        "player": 0,
        "finished": bool(observation.winner is not None),
        "winner": observation.winner,
        "energy": observation.energy,
        "max_energy": observation.max_energy or observation.energy,
        "stake": observation.stake,
        "priority": False,
        "snaps_left": 1,
        "hand": hand,
        "deck": deck,
        "hand_count": len(hand),
        "deck_count": len(deck),
        "opponent_hand_count": int(observation.opponent_hand_count),
        "opponent_deck_count": int(observation.opponent_deck_count),
        "opponent_snaps": 0,
        "board": board,
        "lane_power": lane_power,
        "turn_start_lane_counts": (
            [
                [int(value) for value in side[:3]]
                for side in turn_start_lane_counts[:2]
            ]
            if turn_start_lane_counts is not None
            else None
        ),
        "locations": _rendered_policy_locations(
            observation.locations,
            turn_start_lane_counts,
        ),
        "discard": list(observation.discard),
        "opponent_revealed": [
            str(card.get("def_id", ""))
            for lane in (
                observation.board[1]
                if len(observation.board) > 1
                else []
            )
            for card in lane
            if card.get("revealed", True)
        ],
        "opponent_staged": [],
        "own_deck_top": observation.own_deck_top,
        "visibility": {
            "opponent_hand_visible": False,
            "opponent_deck_order_visible": False,
            "own_hand_visible": True,
            "own_deck_order_known": False,
            "own_deck_top_visible": observation.own_deck_top is not None,
            "opponent_staged_visible": False,
        },
        "history": list(history or observation.history[-24:]),
        "discard": [],
        "available_moves": [
            {
                "eid": int(action.card_eid),
                "def_id": action.card_def_id,
                "location": int(action.lane),
            }
            for action in observation.legal_actions
            if action.kind == "move" and action.card_eid is not None
        ],
        "available_activates": [
            {
                "eid": int(action.card_eid),
                "def_id": action.card_def_id,
            }
            for action in observation.legal_actions
            if action.kind == "activate" and action.card_eid is not None
        ],
        "opponent_revealed": [
            card.get("def_id", "")
            for lane in board[1]
            for card in lane
            if card.get("def_id")
        ],
        "special_state": dict(observation.special_state),
        "retreat_available": bool(observation.retreat_available),
    }


def observation_summary(observation: GameObservation) -> dict[str, Any]:
    return {
        "turn": observation.turn,
        "energy": observation.energy,
        "max_energy": observation.max_energy,
        "phase": observation.phase.value,
        "hand": [
            {
                "slot": card.get("slot"),
                "def_id": card.get("def_id"),
                "cost": card.get("cost"),
                "entity_id": card.get("entity_id"),
            }
            for card in observation.hand
        ],
        "board": [
            [
                [
                    {
                        "def_id": card.get("def_id"),
                        "power": card.get("power"),
                        "entity_id": card.get("entity_id"),
                    }
                    for card in lane
                ]
                for lane in side
            ]
            for side in observation.board
        ],
        "locations": [
            {
                "def_id": location.get("def_id"),
                "entity_id": location.get("entity_id"),
                "player1_power": location.get("player1_power"),
                "player2_power": location.get("player2_power"),
            }
            for location in observation.locations
        ],
    }


def _lane_counts(
    board: Sequence[Sequence[Sequence[Mapping[str, Any]]]],
) -> list[list[int]]:
    return [
        [
            len(cards)
            for cards in (side[:3] if len(side) >= 3 else ())
        ]
        + [0] * max(0, 3 - len(side))
        for side in (board[:2] if len(board) >= 2 else ())
    ] + [[0, 0, 0]] * max(0, 2 - len(board))


def _rendered_policy_locations(
    locations: Sequence[Mapping[str, Any]],
    turn_start_lane_counts: Sequence[Sequence[int]] | None,
) -> list[dict[str, Any]]:
    rendered: list[dict[str, Any]] = []
    for lane, payload in enumerate(locations):
        item = dict(payload)
        if turn_start_lane_counts is not None:
            item["first_fill_available"] = first_fill_available(
                turn_start_lane_counts,
                lane,
            )
        rendered.append(item)
    return rendered


def infer_board_events(
    before: GameObservation,
    after: GameObservation,
    *,
    owner: int,
) -> list[dict[str, Any]]:
    def card_map(observation: GameObservation) -> dict[int, tuple[str, int, int]]:
        cards: dict[int, tuple[str, int, int]] = {}
        if owner >= len(observation.board):
            return cards
        for location, lane in enumerate(observation.board[owner]):
            for card in lane:
                entity_id = card.get("entity_id")
                if entity_id is None:
                    continue
                cards[int(entity_id)] = (
                    str(card.get("def_id", "")),
                    location,
                    int(card.get("power") or 0),
                )
        return cards

    previous = card_map(before)
    current = card_map(after)
    hand_entity_ids = {
        int(card["entity_id"])
        for card in after.hand
        if card.get("entity_id") is not None
    }
    hand_def_ids = {
        str(card.get("def_id"))
        for card in after.hand
        if card.get("def_id")
    }
    events: list[dict[str, Any]] = []
    for entity_id, (def_id, location, power) in current.items():
        if entity_id not in previous:
            events.append(
                {
                    "event": "play",
                    "owner": owner,
                    "eid": entity_id,
                    "def_id": def_id,
                    "location": location,
                    "turn": after.turn,
                }
            )
            continue
        old_def_id, old_location, old_power = previous[entity_id]
        if def_id != old_def_id:
            events.append(
                {
                    "event": "transform",
                    "owner": owner,
                    "eid": entity_id,
                    "def_id": old_def_id,
                    "new_def_id": def_id,
                    "location": location,
                    "turn": after.turn,
                }
            )
        if location != old_location:
            events.append(
                {
                    "event": "move",
                    "owner": owner,
                    "eid": entity_id,
                    "def_id": def_id,
                    "from_location": old_location,
                    "location": location,
                    "turn": after.turn,
                }
            )
        if power != old_power:
            events.append(
                {
                    "event": "power_change",
                    "owner": owner,
                    "eid": entity_id,
                    "def_id": def_id,
                    "power": old_power,
                    "new_power": power,
                    "location": location,
                    "turn": after.turn,
                }
            )
    for entity_id, (def_id, location, power) in previous.items():
        if entity_id not in current:
            events.append(
                {
                    "event": (
                        "return_to_hand"
                        if entity_id in hand_entity_ids
                        or def_id in hand_def_ids
                        else "removed"
                    ),
                    "owner": owner,
                    "eid": entity_id,
                    "def_id": def_id,
                    "location": location,
                    "power": power,
                    "turn": after.turn,
                }
            )
    return events


class DirectActionExecutor:
    def __init__(
        self,
        *,
        pointer=None,
        bridge: "BepInExBridgeClient | None" = None,
        layout: LiveLayout | None = None,
        window: Callable[[], Rect] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if pointer is None and bridge is None:
            raise ValueError("a pointer controller or BepInEx bridge is required")
        self.pointer = pointer
        self.bridge = bridge
        self.layout = layout or LiveLayout()
        self.window = window
        self.sleep = sleep

    def execute(self, action: Action, observation: GameObservation) -> str:
        rect = self.window() if self.window is not None else None
        if action.type is ActionType.PLAY:
            slot = (
                int(action.card_eid) - 1
                if action.card_eid is not None
                else next(
                    (
                        int(card["slot"])
                        for card in observation.hand
                        if card.get("def_id") == action.card_def_id
                    ),
                    None,
                )
            )
            if slot is None:
                return "card not in hand"
            if self.bridge is not None:
                card = observation.hand[slot]
                lane = int(action.location or 0)
                card_entity_id = card.get("entity_id")
                if card_entity_id is None:
                    return "card entity id unavailable"
                if lane >= len(observation.locations):
                    return f"lane {lane} unavailable"
                location_entity_id = observation.locations[lane].get("entity_id")
                if location_entity_id is None:
                    return f"lane {lane} entity id unavailable"
                detail = self._stage_with_retry(
                    int(card_entity_id),
                    int(location_entity_id),
                )
                if detail.startswith("action rejected:"):
                    return detail
                return f"staged slot {slot} at lane {lane}: {detail}"
            if self.pointer is None or self.window is None:
                return "pointer input is not configured"
            start = self.layout.hand_point(
                rect,
                slot,
                count=len(observation.hand),
            )
            end = self.layout.lane_point(rect, int(action.location or 0))
            self.pointer.drag(start, end, rect)
            return f"dragged slot {slot} to lane {action.location}"
        if action.type is ActionType.MOVE:
            if self.bridge is not None:
                card_entity_id = action.card_eid
                lane = int(action.location or 0)
                if card_entity_id is None:
                    return "card entity id unavailable"
                if lane >= len(observation.locations):
                    return f"lane {lane} unavailable"
                location_entity_id = observation.locations[lane].get("entity_id")
                if location_entity_id is None:
                    return f"lane {lane} entity id unavailable"
                detail = self._stage_with_retry(
                    int(card_entity_id),
                    int(location_entity_id),
                )
                if detail.startswith("action rejected:"):
                    return detail
                return f"moved card {card_entity_id} to lane {lane}: {detail}"
            return "pointer move is not configured"
        if action.type is ActionType.ACTIVATE:
            if self.bridge is not None:
                if action.card_eid is None:
                    return "card entity id unavailable"
                detail = self.bridge.activate(int(action.card_eid))
                return f"activated card {action.card_eid}: {detail}"
            return "pointer activate is not configured"
        if action.type is ActionType.END_TURN:
            if self.bridge is not None:
                try:
                    detail = self.bridge.end_turn()
                    return f"submitted end turn: {detail}"
                except Exception as exc:
                    last_error = str(exc)
                try:
                    rows = self.bridge.ui()
                    end_button = next(
                        (
                            row
                            for row in rows
                            if "BottomHudContainer/EndTurnButton" in row["path"]
                            and row["interactable"]
                        ),
                        None,
                    )
                    if end_button is not None:
                        detail = self.bridge.click(
                            int(end_button["instance_id"])
                        )
                        return f"clicked end turn: {detail}"
                except Exception:
                    pass
                deadline = time.monotonic() + 10.0
                while time.monotonic() <= deadline:
                    try:
                        detail = self.bridge.end_turn()
                        return f"submitted end turn: {detail}"
                    except Exception as exc:
                        last_error = str(exc)
                    try:
                        rows = self.bridge.ui()
                        if any(
                            "BottomHudContainer/EndTurnButton" in row["path"]
                            and row["interactable"]
                            for row in rows
                        ):
                            detail = self.bridge.click_path("EndTurnSDButton")
                            return f"clicked end turn: {detail}"
                    except Exception:
                        pass
                    self.sleep(0.25)
                return f"end turn was not accepted: {last_error}"
            if self.pointer is None or self.window is None:
                return "pointer input is not configured"
            self.pointer.click(
                self.layout.button_point(rect, "end_turn"),
                rect,
            )
            return "clicked end turn"
        if action.type is ActionType.SNAP:
            if self.bridge is not None:
                self.bridge.click_path("StakesButton")
                return "clicked snap"
            if self.pointer is None or self.window is None:
                return "pointer input is not configured"
            self.pointer.click(
                self.layout.button_point(rect, "snap_button"),
                rect,
            )
            self.pointer.click(
                self.layout.button_point(rect, "snap_confirm"),
                rect,
            )
            return "clicked snap"
        if action.type is ActionType.RETREAT:
            if self.bridge is not None:
                self.bridge.click_path("RetreatSDButton")
                deadline = time.monotonic() + 1.0
                while time.monotonic() <= deadline:
                    rows = self.bridge.ui()
                    confirm = next(
                        (
                            row
                            for row in rows
                            if row["interactable"]
                            and "RetreatConfirmation" in row["path"]
                            and any(
                                fragment in row["path"]
                                for fragment in (
                                    "RetreatNow",
                                    "RetreatNowButton",
                                    "Confirm",
                                )
                            )
                        ),
                        None,
                    )
                    if confirm is not None:
                        self.bridge.click(
                            int(confirm["instance_id"])
                        )
                        return "clicked retreat and confirmed"
                    self.sleep(0.05)
                return "clicked retreat"
            if self.pointer is None or self.window is None:
                return "pointer input is not configured"
            self.pointer.click(
                self.layout.button_point(rect, "retreat_button"),
                rect,
            )
            self.pointer.click(
                self.layout.button_point(rect, "retreat_confirm"),
                rect,
            )
            return "clicked retreat"
        return f"unsupported action {action.type.value}"

    def _stage_with_retry(
        self,
        card_entity_id: int,
        location_entity_id: int,
        *,
        timeout: float = 3.0,
    ) -> str:
        deadline = time.monotonic() + timeout
        last_error = ""
        while time.monotonic() <= deadline:
            try:
                return self.bridge.stage(
                    card_entity_id,
                    location_entity_id,
                )
            except Exception as exc:
                last_error = str(exc)
                self.sleep(0.2)
        return f"action rejected: {last_error}"


class LiveControlCenter:
    """Drive one configured AI test mode with semantic model decisions."""

    def __init__(
        self,
        *,
        source,
        pointer=None,
        bridge: "BepInExBridgeClient | None" = None,
        policy,
        registry: Registry | None = None,
        layout: LiveLayout | None = None,
        window: Callable[[], Rect] | None = None,
        poll_interval: float = 0.5,
        sleep: Callable[[float], None] = time.sleep,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        on_decision: (
            Callable[
                [Mapping[str, Any], Sequence[Action], Action],
                None,
            ]
            | None
        ) = None,
        decision_advisor=None,
        metadata: Mapping[str, Any] | None = None,
        stop_file: Path | None = None,
        pause_file: Path | None = None,
        team_clash_manager=None,
    ):
        self.source = source
        self.pointer = pointer
        self.bridge = bridge
        self.policy = policy
        self.registry = registry or default_registry()
        self.layout = layout or LiveLayout()
        self.window = window
        self.poll_interval = poll_interval
        self.sleep = sleep
        self.on_event = on_event
        self.on_decision = on_decision
        self.decision_advisor = decision_advisor
        self.metadata = dict(metadata or {})
        self.stop_file = stop_file
        self.pause_file = pause_file
        self.team_clash_manager = team_clash_manager
        self.history: list[dict[str, Any]] = []
        self._target_mode: LiveModePreset | None = None
        self._selected_conquest_tier: int | None = None
        self.executor = DirectActionExecutor(
            pointer=pointer,
            bridge=bridge,
            layout=self.layout,
            window=window,
            sleep=sleep,
        )
        self.log: list[dict[str, Any]] = []

    def begin_match(self) -> None:
        self.history.clear()
        self.log.clear()
        begin_match = getattr(self.policy, "begin_match", None)
        if begin_match is not None:
            begin_match()
        reset = getattr(self.decision_advisor, "reset", None)
        if reset is not None:
            reset()

    def _finished_bridge_result(self) -> tuple[int | None, int] | None:
        if self.bridge is None:
            return None
        try:
            battle = self.bridge.battle()
        except Exception:
            return None
        if battle is None or not battle.finished:
            return None
        if not battle.winner_entity_id:
            # Board Power is not authoritative after an early retreat. Only
            # use lane winners after all three locations have been scored.
            lane_winners = [
                int(location.get("winner", 0))
                for location in battle.locations
            ]
            if len(lane_winners) != 3 or any(
                winner_entity_id <= 0
                for winner_entity_id in lane_winners
            ):
                return None
            local_wins = sum(
                winner_entity_id == battle.local_player
                for winner_entity_id in lane_winners
            )
            opponent_wins = 3 - local_wins
            if local_wins == opponent_wins:
                return None
            return (
                (0 if local_wins > opponent_wins else 1),
                battle.cube_value,
            )
        winner = (
            0
            if battle.winner_entity_id == battle.local_player
            else 1
        )
        return winner, battle.cube_value

    def _session_result(self, **payload: Any) -> dict[str, Any]:
        payload["metadata"] = dict(self.metadata)
        return payload

    def click_button(self, name: str) -> None:
        if self.pointer is None or self.window is None:
            raise RuntimeError("pointer input is not configured")
        rect = self.window()
        self.pointer.click(self.layout.button_point(rect, name), rect)

    def start_mode(self, mode: LiveModePreset) -> GameObservation:
        if not mode.ai_only:
            raise ValueError("live control only accepts explicitly AI-only modes")
        self._raise_if_stop_requested()
        self._target_mode = mode
        if self.bridge is not None:
            return self.start_bridge_mode(mode)
        current = self.source.observe()
        from snapbot.live.observation import LivePhase

        if current is not None and current.phase == LivePhase.IN_MATCH:
            league_id = mode_league_id(self.source)
            if not mode.accepts_league(league_id):
                raise ValueError(
                    "refusing input: active match mode "
                    f"{league_id!r} does not match {mode.league_def_id!r}"
                )
            return current
        if current is not None and current.phase == LivePhase.MATCH_ENDED:
            self.click_button("post_match_continue")
            self.sleep(1.0)
        for button in mode.start_buttons:
            self._raise_if_stop_requested()
            self.click_button(button)
            self.sleep(0.8)
        return self.wait_for_in_match(mode, timeout=60.0)

    def start_bridge_mode(self, mode: LiveModePreset) -> GameObservation:
        self._raise_if_stop_requested()
        current = self.source.observe()
        from snapbot.live.observation import LivePhase
        result_timeout = (
            MATCH_START_TIMEOUT
            if mode.navigation == "conquest"
            else 30.0
        )

        if current is not None and current.phase == LivePhase.IN_MATCH:
            self._assert_bridge_mode(mode)
            return current
        if current is not None and current.phase == LivePhase.MATCH_ENDED:
            from snapbot.live.bepinex_backend import (
                advance_match_result,
            )

            try:
                advance_match_result(
                    self.bridge,
                    timeout=result_timeout,
                    settle_grace=3.0,
                    sleep=self.sleep,
                )
            except TimeoutError:
                pass
            current = self.source.observe()
            if current is not None and current.phase == LivePhase.IN_MATCH:
                self._assert_bridge_mode(mode)
                return current

        rows = self.bridge.ui()
        if self._has_result_ui(rows):
            from snapbot.live.bepinex_backend import advance_match_result

            try:
                advance_match_result(
                    self.bridge,
                    timeout=result_timeout,
                    settle_grace=3.0,
                    sleep=self.sleep,
                )
            except TimeoutError:
                pass
            current = self.source.observe()
            if current is not None and current.phase == LivePhase.IN_MATCH:
                self._assert_bridge_mode(mode)
                return current
            rows = self.bridge.ui()
        if self._has_reconnect_prompt(rows):
            if (
                not self._controller_active()
                and not self._click_active_row(rows, self._reconnect_button)
            ):
                raise MatchmakingUnavailable(
                    "could not click Reconnect to Game"
                )
            deadline = time.monotonic() + RECONNECT_RESPONSE_SECONDS
            rows = self.bridge.ui()
            while self._has_reconnect_prompt(rows):
                if time.monotonic() >= deadline:
                    break
                self.sleep(self.poll_interval)
                rows = self.bridge.ui()
        try:
            controller_active = bool(
                self.bridge.inspect().get("controller")
            )
        except Exception:
            controller_active = False
        if self._matchmaking_unavailable(
            rows,
            controller_active=controller_active,
        ):
            raise MatchmakingUnavailable(
                "SNAP is showing its matchmaking error or reconnect prompt"
            )
        if mode.navigation == "ranked":
            return self._start_ranked_bridge_mode(mode, rows)
        if mode.navigation == "grand-arena":
            return self._start_grand_arena_bridge_mode(mode, rows)
        if mode.navigation == "team-clash":
            return self._start_team_clash_bridge_mode(mode, rows)
        return self._start_conquest_bridge_mode(mode, rows)

    def _start_team_clash_bridge_mode(
        self,
        mode: LiveModePreset,
        rows: Sequence[dict[str, Any]],
    ) -> GameObservation:
        if any("MatchLoadViewController" in row["path"] for row in rows):
            return self.wait_for_in_match(
                mode,
                timeout=MATCH_START_TIMEOUT,
                cancel_stale_overlay=True,
            )
        rows = self._wait_for_team_clash_start(rows)

        if self.team_clash_manager is None:
            raise TeamClashStop(
                "team_clash_manager_missing",
                "Team Clash mission manager is not configured",
            )
        self.team_clash_manager.prepare()
        self._raise_if_stop_requested()
        # Confirming a prebuilt deck can return the client to the mode
        # carousel (often Silver/Gold Conquest). The prepared deck remains
        # equipped, but the Play button is no longer mounted until Team Clash
        # is entered again.
        rows = self._wait_for_team_clash_start(self.bridge.ui())
        start = next(
            (
                row
                for row in rows
                if row.get("interactable")
                and "TeamUpModeView(Clone)/Root/container_FooterUI/"
                "TeamUp_MatchStart/btn_start" in row["path"]
            ),
            None,
        )
        if start is None:
            raise TimeoutError("Team Clash Play button is not available")
        self.bridge.click(int(start["instance_id"]))
        return self.wait_for_in_match(
            mode,
            timeout=MATCH_START_TIMEOUT,
        )

    def _wait_for_team_clash_start(
        self,
        rows: Sequence[dict[str, Any]],
    ) -> Sequence[dict[str, Any]]:
        """Reach the Team Clash screen that owns its Play button."""

        deadline = time.monotonic() + 150.0
        last_modes_click = 0.0
        entry_clicked_at: float | None = None
        while time.monotonic() <= deadline:
            self._raise_if_stop_requested()
            if any(
                "TeamUpModeView(Clone)/Root/container_FooterUI/"
                "TeamUp_MatchStart/btn_start" in row["path"]
                for row in rows
            ):
                return rows
            entry_visible = any(
                "TeamUp_GameModeButtonRoot" in row["path"]
                and row.get("interactable")
                for row in rows
            )
            now = time.monotonic()
            if entry_visible and (
                entry_clicked_at is None
                or now - entry_clicked_at >= 90.0
            ):
                try:
                    self.bridge.click_matching("TeamUp_GameModeButtonRoot")
                    entry_clicked_at = now
                except Exception:
                    pass
            elif (
                not entry_visible
                and now - last_modes_click >= 5.0
                and any(
                    "Button_GameModes" in row["path"]
                    and row.get("interactable")
                    for row in rows
                )
            ):
                try:
                    self.bridge.click_matching("Button_GameModes")
                    last_modes_click = now
                    entry_clicked_at = None
                except Exception:
                    pass
            self.sleep(self.poll_interval)
            rows = self.bridge.ui()
        raise TimeoutError("timed out entering Team Clash")

    def _start_grand_arena_bridge_mode(
        self,
        mode: LiveModePreset,
        rows: Sequence[dict[str, Any]],
    ) -> GameObservation:
        if any("MatchLoadViewController" in row["path"] for row in rows):
            return self.wait_for_in_match(
                mode,
                timeout=MATCH_START_TIMEOUT,
            )

        start_button = self._grand_arena_start_button(rows)
        if start_button is None:
            paths = "\n".join(row["path"] for row in rows)
            if GRAND_ARENA_ENTRY not in paths:
                self._click_path_when_visible(
                    "Button_GameModes",
                    timeout=30.0,
                )
                self._click_path_when_visible(
                    GRAND_ARENA_ENTRY,
                    timeout=30.0,
                )
            else:
                self._click_path_when_visible(
                    GRAND_ARENA_ENTRY,
                    timeout=30.0,
                )

            deadline = time.monotonic() + 45.0
            while time.monotonic() <= deadline:
                self._raise_if_stop_requested()
                rows = self.bridge.ui()
                start_button = self._grand_arena_start_button(rows)
                if start_button is not None:
                    break
                self.sleep(self.poll_interval)
        if start_button is None:
            raise TimeoutError("timed out selecting Grand Arena")

        self.bridge.click(int(start_button["instance_id"]))
        return self.wait_for_in_match(
            mode,
            timeout=MATCH_START_TIMEOUT,
        )

    @staticmethod
    def _grand_arena_start_button(
        rows: Sequence[dict[str, Any]],
    ) -> dict[str, Any] | None:
        return next(
            (
                row
                for row in rows
                if GRAND_ARENA_START in row["path"]
                and row["interactable"]
            ),
            None,
        )

    def _start_conquest_bridge_mode(
        self,
        mode: LiveModePreset,
        rows: Sequence[dict[str, Any]],
    ) -> GameObservation:
        paths = "\n".join(row["path"] for row in rows)
        if self._navigation_stalled(rows):
            self.recover_mode_navigation()
            rows = self.bridge.ui()
            paths = "\n".join(row["path"] for row in rows)
        if any("MatchLoadViewController" in row["path"] for row in rows):
            return self.wait_for_in_match(
                mode,
                timeout=MATCH_START_TIMEOUT,
            )
        if "PlayConquest/btn_start" not in paths:
            if "btn_conquestbattle" not in paths:
                self._click_path_when_visible("Button_GameModes", timeout=30.0)
            self._click_path_when_visible(
                "btn_conquestbattle",
                timeout=30.0,
            )

        deadline = time.monotonic() + 45.0
        selected = False
        entry_attempted = False
        while time.monotonic() <= deadline:
            rows = self.bridge.ui()
            paths = "\n".join(row["path"] for row in rows)
            if "PlayConquest/btn_start" in paths:
                selected = True
                break
            if (
                not entry_attempted
                and self._conquest_carousel_visible(rows)
                and self._enter_available_conquest_tier(
                    mode.conquest_tier
                )
            ):
                entry_attempted = True
                continue
            if self._navigation_stalled(rows):
                self.recover_mode_navigation()
                continue
            self.sleep(self.poll_interval)
        if not selected:
            raise TimeoutError(
                f"timed out selecting Conquest {mode.label}"
            )

        self._click_path_when_visible("PlayConquest/btn_start", timeout=30.0)
        return self.wait_for_in_match(
            mode,
            timeout=MATCH_START_TIMEOUT,
        )

    def _start_ranked_bridge_mode(
        self,
        mode: LiveModePreset,
        rows: Sequence[dict[str, Any]],
    ) -> GameObservation:
        self._raise_if_stop_requested()
        if any("MatchLoadViewController" in row["path"] for row in rows):
            return self.wait_for_in_match(
                mode,
                timeout=MATCH_START_TIMEOUT,
            )

        start_button = self._ranked_start_button(rows)
        if start_button is None:
            self._click_path_when_visible("Button_Play", timeout=30.0)
            deadline = time.monotonic() + 45.0
            while time.monotonic() <= deadline:
                self._raise_if_stop_requested()
                rows = self.bridge.ui()
                start_button = self._ranked_start_button(rows)
                if start_button is not None:
                    break
                if self._has_reconnect_prompt(rows):
                    raise MatchmakingUnavailable(
                        "SNAP requested a reconnect before ranked play"
                    )
                self.sleep(self.poll_interval)
            if start_button is None:
                raise TimeoutError(
                    "timed out waiting for the home Play screen"
                )

        self._raise_if_stop_requested()
        self.bridge.click(int(start_button["instance_id"]))
        return self.wait_for_in_match(
            mode,
            timeout=MATCH_START_TIMEOUT,
        )

    @staticmethod
    def _ranked_start_button(
        rows: Sequence[dict[str, Any]],
    ) -> dict[str, Any] | None:
        return next(
            (
                row
                for row in rows
                if row["interactable"]
                and "PlayScreen" in row["path"]
                and "btn_start" in row["path"]
                and row.get("label") not in {"重新连接", "Reconnect"}
            ),
            None,
        )

    def _assert_bridge_mode(self, mode: LiveModePreset) -> None:
        from snapbot.live.bepinex_backend import BridgeError

        try:
            battle = self.bridge.battle()
        except BridgeError:
            return
        if not mode.accepts_league(battle.league_def_id):
            raise ValueError(
                "refusing input: active match mode "
                f"{battle.league_def_id!r} does not match {mode.league_def_id!r}"
            )

    def _click_path_when_visible(self, fragment: str, *, timeout: float) -> None:
        from snapbot.live.bepinex_backend import BridgeError

        deadline = time.monotonic() + timeout
        while time.monotonic() <= deadline:
            self._raise_if_stop_requested()
            rows = self.bridge.ui()
            if any(fragment in row["path"] for row in rows):
                try:
                    self.bridge.click_matching(fragment)
                    return
                except BridgeError:
                    pass
            self.sleep(self.poll_interval)
        raise TimeoutError(f"timed out waiting for button {fragment!r}")

    def return_to_menu(self, *, timeout: float = 60.0) -> None:
        from snapbot.live.bepinex_backend import (
            BridgeError,
            advance_match_result,
        )
        from snapbot.live.observation import LivePhase

        if self.bridge is not None:
            try:
                battle = self.bridge.battle()
            except BridgeError:
                battle = None
            if battle is not None and battle.finished:
                advance_match_result(
                    self.bridge,
                    timeout=timeout,
                    settle_grace=3.0,
                    sleep=self.sleep,
                )
                return

        deadline = time.monotonic() + timeout
        while time.monotonic() <= deadline:
            observation = self.source.observe()
            if observation is not None and observation.phase == LivePhase.MENU:
                return
            rows = self.bridge.ui()
            paths = "\n".join(row["path"] for row in rows)
            try:
                if "ButtonPanel/btn_mainMenu" in paths:
                    self.bridge.click_path("btn_mainMenu")
                elif "EndTurnSDButton" in paths:
                    self.bridge.click_path("EndTurnSDButton")
                elif "btn_HideResults" in paths:
                    self.bridge.click_path("btn_HideResults")
            except BridgeError:
                pass
            self.sleep(self.poll_interval)
        raise TimeoutError("timed out returning SNAP to the main menu")

    def wait_for_in_match(
        self,
        mode: LiveModePreset,
        *,
        timeout: float,
        cancel_stale_overlay: bool = False,
    ) -> GameObservation:
        deadline = time.monotonic() + timeout
        last_start_attempt = time.monotonic()
        last_reconnect_attempt = 0.0
        load_overlay_since: float | None = None
        while time.monotonic() <= deadline:
            self._raise_if_stop_requested()
            if self.bridge is not None:
                rows = self.bridge.ui()
                controller_active = self._controller_active()
                now = time.monotonic()
                load_overlay = any(
                    "MatchLoadViewController" in str(row.get("path", ""))
                    for row in rows
                )
                if (
                    cancel_stale_overlay
                    and load_overlay
                    and not controller_active
                ):
                    if load_overlay_since is None:
                        load_overlay_since = now
                    elif (
                        now - load_overlay_since
                        >= MATCH_LOAD_STUCK_SECONDS
                    ):
                        cancel = next(
                            (
                                row
                                for row in rows
                                if row.get("interactable")
                                and "MatchLoadViewController" in row["path"]
                                and "Footer_BackButton/btn_hex_red"
                                in row["path"]
                            ),
                            None,
                        )
                        if cancel is not None:
                            try:
                                self.bridge.click(
                                    int(cancel["instance_id"])
                                )
                                load_overlay_since = None
                                last_start_attempt = 0.0
                                self.sleep(self.poll_interval)
                                continue
                            except Exception:
                                pass
                else:
                    load_overlay_since = None
                from snapbot.live.bepinex_backend import (
                    confirm_daily_season_xp_cap,
                )

                if confirm_daily_season_xp_cap(
                    self.bridge,
                    sleep=self.sleep,
                ):
                    last_start_attempt = time.monotonic()
                    continue
                if (
                    not controller_active
                    and self._has_reconnect_prompt(rows)
                ):
                    now = time.monotonic()
                    if (
                        now - last_reconnect_attempt
                        >= START_BUTTON_RETRY_SECONDS
                    ):
                        if not self._click_active_row(
                            rows,
                            self._reconnect_button,
                        ):
                            raise MatchmakingUnavailable(
                                "could not click Reconnect to Game"
                            )
                        last_reconnect_attempt = now
                    self.sleep(self.poll_interval)
                    continue
                if self._matchmaking_unavailable(
                    rows,
                    controller_active=controller_active,
                ):
                    raise MatchmakingUnavailable(
                        "SNAP matchmaking failed or requested a reconnect"
                    )
                confirm_path = (
                    "ConfirmDeckDialog(Clone)/Contents/MessageAnchor/"
                    "ButtonContainer/BasicButton(Clone)"
                )
                final_battle_confirm = next(
                    (
                        row
                        for row in rows
                        if row.get("interactable")
                        and CONQUEST_FINAL_BATTLE_CONFIRM in row["path"]
                    ),
                    None,
                )
                if final_battle_confirm is not None:
                    try:
                        self.bridge.click(
                            int(final_battle_confirm["instance_id"])
                        )
                    except Exception:
                        pass
                elif any(
                    confirm_path in row["path"] and row["interactable"]
                    for row in rows
                ):
                    try:
                        self.bridge.click_path(confirm_path)
                    except Exception:
                        pass
                elif (
                    time.monotonic() - last_start_attempt
                    >= START_BUTTON_RETRY_SECONDS
                    and any(
                        "PlayConquest/btn_start" in row["path"]
                        and row["interactable"]
                        for row in rows
                    )
                    and not any(
                        "MatchLoadViewController" in row["path"]
                        for row in rows
                    )
                ):
                    try:
                        self.bridge.click_matching("PlayConquest/btn_start")
                        last_start_attempt = time.monotonic()
                    except Exception:
                        pass
                elif (
                    mode.navigation == "ranked"
                    and time.monotonic() - last_start_attempt
                    >= START_BUTTON_RETRY_SECONDS
                    and (
                        start_button := self._ranked_start_button(rows)
                    )
                    is not None
                    and not any(
                        "MatchLoadViewController" in row["path"]
                        for row in rows
                    )
                ):
                    try:
                        self.bridge.click(
                            int(start_button["instance_id"])
                        )
                        last_start_attempt = time.monotonic()
                    except Exception:
                        pass
                elif (
                    mode.navigation == "grand-arena"
                    and time.monotonic() - last_start_attempt
                    >= START_BUTTON_RETRY_SECONDS
                    and (
                        start_button := self._grand_arena_start_button(rows)
                    )
                    is not None
                    and not any(
                        "MatchLoadViewController" in row["path"]
                        for row in rows
                    )
                ):
                    try:
                        self.bridge.click(
                            int(start_button["instance_id"])
                        )
                        last_start_attempt = time.monotonic()
                    except Exception:
                        pass
            observation = self.source.observe()
            if observation is not None:
                from snapbot.live.observation import LivePhase

                if observation.phase == LivePhase.IN_MATCH:
                    if self.bridge is not None:
                        self._assert_bridge_mode(mode)
                    else:
                        league_id = mode_league_id(self.source)
                        if not mode.accepts_league(league_id):
                            raise ValueError(
                                "refusing input: active match mode "
                                f"{league_id!r} does not match "
                                f"{mode.league_def_id!r}"
                            )
                    return observation
                if (
                    observation.phase == LivePhase.MATCH_ENDED
                    and self.bridge is not None
                ):
                    from snapbot.live.bepinex_backend import (
                        advance_match_result,
                    )

                    try:
                        advance_match_result(
                            self.bridge,
                            timeout=(
                                MATCH_START_TIMEOUT
                                if mode.navigation == "conquest"
                                else 30.0
                            ),
                            settle_grace=3.0,
                            sleep=self.sleep,
                        )
                    except TimeoutError:
                        pass
                    last_start_attempt = time.monotonic()
            self.sleep(self.poll_interval)
        raise TimeoutError("timed out waiting for an active match")

    @staticmethod
    def _matchmaking_unavailable(
        rows: Sequence[dict[str, Any]],
        *,
        controller_active: bool = False,
    ) -> bool:
        return any(
            "Canvas-Dialogs/ErrorPanel/" in row["path"]
            for row in rows
        ) or (
            not controller_active
            and (
                LiveControlCenter._has_reconnect_prompt(rows)
                or LiveControlCenter._connection_error_close(rows) is not None
            )
        )

    @staticmethod
    def _connection_error_close(
        rows: Sequence[dict[str, Any]],
    ) -> dict[str, Any] | None:
        return next(
            (
                row
                for row in rows
                if "ConnectionStatusCanvas/" in row["path"]
                and "btn_hex_red" in row["path"]
                and row["interactable"]
            ),
            None,
        )

    def _controller_active(self) -> bool:
        if self.bridge is None:
            return False
        try:
            return bool(self.bridge.inspect().get("controller"))
        except Exception:
            return False

    @staticmethod
    def _has_reconnect_prompt(rows: Sequence[dict[str, Any]]) -> bool:
        return LiveControlCenter._reconnect_button(rows) is not None

    @staticmethod
    def _reconnect_button(
        rows: Sequence[dict[str, Any]],
    ) -> dict[str, Any] | None:
        return next(
            (
                row
                for row in rows
                if "btn_start" in row["path"]
                and LiveControlCenter._is_reconnect_label(row.get("label"))
                and row["interactable"]
            ),
            None,
        )

    @staticmethod
    def _is_reconnect_label(label: object) -> bool:
        text = str(label or "").strip()
        return text == "重新连接" or "reconnect" in text.casefold()

    def _click_active_row(
        self,
        rows: Sequence[dict[str, Any]],
        selector: Callable[
            [Sequence[dict[str, Any]]],
            dict[str, Any] | None,
        ],
        *,
        attempts: int = 3,
    ) -> bool:
        for attempt in range(max(1, attempts)):
            row = selector(rows)
            if row is None:
                return False
            try:
                self.bridge.click(int(row["instance_id"]))
                return True
            except Exception:
                if attempt + 1 >= attempts:
                    return False
                self.sleep(self.poll_interval)
                rows = self.bridge.ui()
        return False

    @staticmethod
    def _has_result_ui(rows: Sequence[dict[str, Any]]) -> bool:
        paths = "\n".join(row["path"] for row in rows)
        return any(
            marker in paths
            for marker in (
                "ClaimRewardsCell_Won",
                "GameResultsFlowView",
                "ConquestEndOverlay",
                "TapToSkipButton",
            )
        )

    @staticmethod
    def _navigation_stalled(rows: Sequence[dict[str, Any]]) -> bool:
        paths = "\n".join(row["path"] for row in rows)
        return (
            (
                "ConquestTowerFooter_ProvingGround" in paths
                or "container_ConquestCarousel" in paths
            )
            and "PlayConquest/btn_start" not in paths
            and CONQUEST_FREE_ENTRY not in paths
            and CONQUEST_TICKET_ENTRY not in paths
            and CONQUEST_GOLD_PURCHASE not in paths
            and "MatchLoadViewController" not in paths
        )

    @staticmethod
    def _conquest_carousel_visible(
        rows: Sequence[dict[str, Any]],
    ) -> bool:
        paths = "\n".join(row["path"] for row in rows)
        return (
            "container_ConquestCarousel" in paths
            or "ConquestMiniTowerView_" in paths
        )

    def _enter_available_conquest_tier(
        self,
        requested_tier: int,
    ) -> bool:
        for tier in range(max(0, min(3, requested_tier)), -1, -1):
            self._raise_if_stop_requested()
            previous_action = self._conquest_action(
                self.bridge.ui()
            )
            try:
                self.bridge.conquest_tier(tier)
            except Exception:
                continue
            rows: Sequence[dict[str, Any]] = ()
            for attempt in range(4):
                self.sleep(self.poll_interval)
                rows = self.bridge.ui()
                paths = "\n".join(row["path"] for row in rows)
                current_action = self._conquest_action(rows)
                if current_action and (
                    current_action != previous_action
                    or attempt >= 2
                ):
                    break
            if any(
                "PlayConquest/btn_start" in row["path"]
                for row in rows
            ):
                self._selected_conquest_tier = tier
                return True
            entry_path = (
                CONQUEST_FREE_ENTRY
                if tier == 0
                else CONQUEST_TICKET_ENTRY
            )
            entry = next(
                (
                    row
                    for row in rows
                    if "EnterConquest" in row["path"]
                    and entry_path in row["path"]
                    and row["interactable"]
                ),
                None,
            )
            if entry is None:
                continue
            try:
                if "instance_id" in entry:
                    self.bridge.click(int(entry["instance_id"]))
                else:
                    self.bridge.click_matching(
                        CONQUEST_FREE_ENTRY
                        if tier == 0
                        else CONQUEST_TICKET_ENTRY
                    )
            except Exception:
                continue
            self._selected_conquest_tier = tier
            self.sleep(self.poll_interval)
            return True
        return False

    @staticmethod
    def _conquest_action(
        rows: Sequence[dict[str, Any]],
    ) -> str | None:
        for row in rows:
            path = row["path"]
            if "PlayConquest/btn_start" in path:
                return "play"
            if "EnterConquest" not in path:
                continue
            if CONQUEST_TICKET_ENTRY in path:
                return "ticket"
            if CONQUEST_FREE_ENTRY in path:
                return "free"
            if CONQUEST_GOLD_PURCHASE in path:
                return "gold"
        return None

    def recover_mode_navigation(self) -> bool:
        """Recover UI screens before falling back to a full game restart."""

        self._raise_if_stop_requested()
        if self.bridge is None:
            return False
        from snapbot.live.bepinex_backend import (
            confirm_daily_season_xp_cap,
        )

        if confirm_daily_season_xp_cap(self.bridge, sleep=self.sleep):
            return True
        rows = self.bridge.ui()
        changed = False
        if self._click_active_row(rows, self._connection_error_close):
            changed = True
            self.sleep(self.poll_interval)
            rows = self.bridge.ui()
        loading_cancel = next(
            (
                row
                for row in rows
                if "MatchLoadViewController" in row["path"]
                and (
                    "Footer_BackButton" in row["path"]
                    or "btn_hex_red" in row["path"]
                )
                and row["interactable"]
            ),
            None,
        )
        if loading_cancel is not None:
            self.bridge.click(int(loading_cancel["instance_id"]))
            changed = True
            self.sleep(self.poll_interval)
            rows = self.bridge.ui()
        elif any("MatchLoadViewController" in row["path"] for row in rows):
            return False
        error_close = next(
            (
                row
                for row in rows
                if "Canvas-Dialogs/ErrorPanel/" in row["path"]
                and "btn_hex_red" in row["path"]
                and row["interactable"]
            ),
            None,
        )
        if error_close is not None:
            self.bridge.click(int(error_close["instance_id"]))
            changed = True
            self.sleep(self.poll_interval)
            rows = self.bridge.ui()

        attempted_reconnects: set[int] = set()
        for _ in range(4):
            reconnect = next(
                (
                    row
                    for row in rows
                    if "btn_start" in row["path"]
                    and self._is_reconnect_label(row.get("label"))
                    and row["interactable"]
                    and int(row["instance_id"])
                    not in attempted_reconnects
                ),
                None,
            )
            if reconnect is None:
                break
            attempted_reconnects.add(int(reconnect["instance_id"]))
            try:
                self.bridge.click(int(reconnect["instance_id"]))
            except Exception:
                self.sleep(self.poll_interval)
                rows = self.bridge.ui()
                continue
            changed = True
            self.sleep(self.poll_interval)
            rows = self.bridge.ui()
            if not self._has_reconnect_prompt(rows):
                break

        recovery_mode = self._target_mode or LIVE_MODES[0]
        if (
            recovery_mode.navigation == "conquest"
            and self._conquest_carousel_visible(rows)
            and self._enter_available_conquest_tier(
                recovery_mode.conquest_tier
            )
        ):
            changed = True
            rows = self.bridge.ui()
            if any(
                "PlayConquest/btn_start" in row["path"]
                for row in rows
            ):
                return changed

        from snapbot.live.bepinex_backend import RESULT_ADVANCE_LABELS

        result_continue = next(
            (
                row
                for row in rows
                if "BottomHudContainer/EndTurnButton" in row["path"]
                and row.get("label") in RESULT_ADVANCE_LABELS
                and row["interactable"]
            ),
            None,
        )
        if result_continue is not None:
            self.bridge.click(int(result_continue["instance_id"]))
            changed = True
            self.sleep(self.poll_interval)

        if (
            self._target_mode is not None
            and self._target_mode.navigation == "ranked"
        ):
            fragments = ("Button_Play",)
        elif (
            self._target_mode is not None
            and self._target_mode.navigation == "grand-arena"
        ):
            fragments = (
                "Button_Play",
                "Button_GameModes",
                GRAND_ARENA_ENTRY,
            )
        elif (
            self._target_mode is not None
            and self._target_mode.navigation == "team-clash"
        ):
            fragments = (
                "Button_Play",
                "Button_GameModes",
                "TeamUp_GameModeButtonRoot",
            )
        else:
            fragments = (
                "Button_Play",
                "Button_GameModes",
                "btn_conquestbattle",
            )
        for fragment in fragments:
            if not any(
                fragment in row["path"] and row["interactable"]
                for row in self.bridge.ui()
            ):
                continue
            try:
                self.bridge.click_matching(fragment)
                changed = True
                self.sleep(self.poll_interval)
            except Exception:
                pass
        return changed

    def play_until_end(
        self,
        observation: GameObservation,
        *,
        max_decisions: int = 120,
    ) -> dict[str, Any]:
        from snapbot.live.observation import LivePhase

        current = observation
        decisions = 0
        idle_polls = 0
        attempted_secondary: set[tuple[str, int | None, int | None]] = set()
        failed_actions: set[tuple[str, int | None, int | None]] = set()
        play_retry_counts: dict[
            tuple[int, str, int | None, int | None],
            int,
        ] = {}
        rejected_play_streak = 0
        transient_play_streak = 0
        attempt_id = 0
        action_turn = current.turn
        turn_start_lane_counts = _lane_counts(current.board)
        turn_energy_remaining = (
            current.energy if current.energy > 0 else None
        )
        last_observed_energy = max(0, current.energy)
        turn_first_seen = time.monotonic()
        empty_action_since: float | None = None
        trial_opening_snap = (
            self._target_mode is not None
            and self._target_mode.key == "ai-test"
        )
        opening_snap_pending = (
            trial_opening_snap
            or bool(getattr(self.policy, "wants_snap", False))
        )
        opening_snap_rule = (
            "trial_opening_snap"
            if trial_opening_snap
            else "clan_bounty_snap"
        )
        while decisions < max_decisions:
            control = self._wait_for_control()
            if control == "stop_requested":
                return self._session_result(**{
                    "ok": False,
                    "reason": control,
                    "decisions": decisions,
                    "log": list(self.log),
                })
            if "end_turn_pending" in current.visible_warnings:
                if (
                    _has_affordable_play(
                        current,
                        include_turn_limit=True,
                        registry=self.registry,
                    )
                    and self._undo_end_turn()
                ):
                    after = self.source.observe()
                    if after is not None:
                        current = after
                    continue
            if self._dismiss_blocking_overlay():
                after = self.source.observe()
                if after is not None:
                    current = after
                self.sleep(self.poll_interval)
                continue
            if current.turn != action_turn:
                action_turn = current.turn
                turn_start_lane_counts = _lane_counts(current.board)
                turn_energy_remaining = (
                    current.energy if current.energy > 0 else None
                )
                last_observed_energy = max(0, current.energy)
                turn_first_seen = time.monotonic()
                empty_action_since = None
                attempted_secondary.clear()
                failed_actions.clear()
                play_retry_counts.clear()
            if current.phase == LivePhase.MATCH_ENDED:
                return self._session_result(**{
                    "ok": True,
                    "reason": "match ended",
                    "decisions": decisions,
                    "log": list(self.log),
                    "winner": current.winner,
                    "cubes": current.cubes,
                })
            if current.phase != LivePhase.IN_MATCH:
                deadline = time.monotonic() + TRANSIENT_MENU_TIMEOUT
                while time.monotonic() <= deadline:
                    if self._wait_for_control() == "stop_requested":
                        return self._session_result(**{
                            "ok": False,
                            "reason": "stop_requested",
                            "decisions": decisions,
                            "log": list(self.log),
                        })
                    self.sleep(self.poll_interval)
                    refreshed = self.source.observe()
                    if refreshed is not None and refreshed.phase in {
                        LivePhase.IN_MATCH,
                        LivePhase.MATCH_ENDED,
                    }:
                        current = refreshed
                        break
                if current.phase == LivePhase.IN_MATCH:
                    continue
                if current.phase == LivePhase.MATCH_ENDED:
                    return self._session_result(**{
                        "ok": True,
                        "reason": "match ended",
                        "decisions": decisions,
                        "log": list(self.log),
                        "winner": current.winner,
                        "cubes": current.cubes,
                    })
                if current.phase == LivePhase.MENU:
                    raise LiveSourceUnavailable(
                        "SNAP returned to the menu during an active match"
                    )
                return self._session_result(**{
                    "ok": False,
                    "reason": f"unexpected phase {current.phase.value}",
                    "decisions": decisions,
                    "log": list(self.log),
                })
            observed_current_energy = max(0, current.energy)
            if observed_current_energy != last_observed_energy:
                turn_energy_remaining = observed_current_energy
                last_observed_energy = observed_current_energy
            elif turn_energy_remaining is None and observed_current_energy > 0:
                turn_energy_remaining = observed_current_energy
            legal = actions_from_observation(current)
            if turn_energy_remaining is not None:
                legal = [
                    action
                    for action in legal
                    if (
                        action.type is not ActionType.PLAY
                        or (
                            (cost := _play_cost(action, current))
                            is not None
                            and cost <= turn_energy_remaining
                        )
                    )
                ]
            legal = [
                action
                for action in legal
                if not (
                    action.type in {ActionType.MOVE, ActionType.ACTIVATE}
                    and (
                        action.type.value,
                        action.card_eid,
                        action.location,
                    )
                    in attempted_secondary
                )
                and (
                    action.type.value,
                    action.card_eid,
                    action.location,
                )
                not in failed_actions
            ]
            if not legal and any(
                action_type == ActionType.PLAY.value
                for action_type, _card_eid, _location in failed_actions
            ):
                # A definitive StageCard rejection means the snapshot's play
                # hint is stale. Retry the play decision against another
                # action; if none remains, passing is the only legal action.
                legal = [Action.end_turn()]
            forced_opening_snap = (
                opening_snap_pending
                and current.phase is LivePhase.IN_MATCH
            )
            if forced_opening_snap:
                legal.append(Action.snap())
            if not legal:
                if failed_actions:
                    idle_polls += 1
                    if idle_polls >= 4:
                        failed_actions.clear()
                        idle_polls = 0
                    self.sleep(self.poll_interval)
                    after_wait = self.source.observe()
                    if after_wait is not None:
                        current = after_wait
                    elif idle_polls >= SOURCE_MISS_LIMIT:
                        raise LiveSourceUnavailable(
                            "SNAP stopped returning live observations"
                        )
                    continue
                now = time.monotonic()
                if empty_action_since is None:
                    empty_action_since = now
                if (
                    now - empty_action_since
                    >= EMPTY_TURN_RECOVERY_SECONDS
                    and current.phase is LivePhase.IN_MATCH
                    and "end_turn_pending"
                    not in current.visible_warnings
                ):
                    # Fail-safe: an active bridge turn must never sit with no
                    # operation until inactivity timeout. If observation
                    # produced nothing for a whole grace period, submit one
                    # normal pass. Undo/waiting states remain protected above.
                    legal = [Action.end_turn()]
                else:
                    idle_polls += 1
                    bridge_result = self._finished_bridge_result()
                    if bridge_result is not None:
                        winner, cubes = bridge_result
                        return self._session_result(**{
                            "ok": True,
                            "reason": "match ended",
                            "decisions": decisions,
                            "log": list(self.log),
                            "winner": winner,
                            "cubes": cubes,
                        })
                    self.sleep(self.poll_interval)
                    after_wait = self.source.observe()
                    if after_wait is not None:
                        current = after_wait
                    elif idle_polls >= SOURCE_MISS_LIMIT:
                        raise LiveSourceUnavailable(
                            "SNAP stopped returning live observations"
                        )
                    continue
            else:
                empty_action_since = None
            idle_polls = 0
            play_actions = [
                action
                for action in legal
                if action.type is ActionType.PLAY
            ]
            if play_actions or any(
                action.type in {ActionType.MOVE, ActionType.ACTIVATE}
                for action in legal
            ):
                if not any(
                    action.type is ActionType.END_TURN for action in legal
                ):
                    legal.append(Action.end_turn())
            model_observation = None
            if forced_opening_snap:
                action = Action.snap()
                decision_trace = {
                    "decision_source": "mode_rule",
                    "rule": opening_snap_rule,
                    "final_action": action.to_json(),
                }
            elif (
                len(legal) == 1
                and legal[0].type is ActionType.END_TURN
            ):
                action = legal[0]
                decision_trace = {
                    "decision_source": "mode_rule",
                    "rule": "only_end_turn_available",
                    "final_action": action.to_json(),
                }
            else:
                model_observation = observation_for_policy(
                    current,
                    registry=self.registry,
                    history=self.history,
                    turn_start_lane_counts=turn_start_lane_counts,
                )
                action = self.policy.act(model_observation, legal)
                decision_trace = getattr(
                    self.policy,
                    "last_decision_trace",
                    None,
                )
            advice: dict[str, Any] | None = None
            if (
                self.decision_advisor is not None
                and not forced_opening_snap
            ):
                try:
                    advice = self.decision_advisor.advise(
                        model_observation,
                        legal,
                        action,
                        snapshot_id=current.snapshot_id,
                    )
                except Exception as exc:
                    advice = {
                        "error": f"{type(exc).__name__}: {exc}",
                    }
            if action.type in {ActionType.MOVE, ActionType.ACTIVATE}:
                attempted_secondary.add(
                    (
                        action.type.value,
                        action.card_eid,
                        action.location,
                    )
                )
            before = observation_summary(current)
            if action.type is ActionType.END_TURN:
                confirmed = self.source.observe()
                if confirmed is None:
                    raise LiveSourceUnavailable(
                        "SNAP stopped returning live observations"
                    )
                if (
                    confirmed.phase is LivePhase.IN_MATCH
                    and confirmed.snapshot_id != current.snapshot_id
                ):
                    current = confirmed
                    idle_polls = 0
                    continue
            attempt_id += 1
            try:
                detail = self.executor.execute(action, current)
            except Exception as exc:
                detail = f"action rejected: {exc}"
            rejected = (
                detail.startswith("action rejected:")
                or "was not accepted" in detail
            )
            record_execution = getattr(
                self.decision_advisor,
                "record_execution",
                None,
            )
            if record_execution is not None:
                record_execution(
                    current.snapshot_id,
                    accepted=not rejected,
                )
            transient_play_failure = (
                rejected
                and action.type is ActionType.PLAY
                and any(
                    marker in detail
                    for marker in TRANSIENT_PLAY_FAILURES
                )
            )
            if rejected:
                retry_key = (
                    current.turn,
                    action.type.value,
                    action.card_eid,
                    action.location,
                )
                retries = play_retry_counts.get(retry_key, 0) + 1
                play_retry_counts[retry_key] = retries
                if (
                    action.type is not ActionType.PLAY
                    or (
                        not transient_play_failure
                        or retries >= 8
                    )
                ):
                    failed_actions.add(
                        (
                            action.type.value,
                            action.card_eid,
                            action.location,
                        )
                    )
            if forced_opening_snap and not rejected:
                opening_snap_pending = False
                mark_snap_issued = getattr(
                    self.policy,
                    "mark_snap_issued",
                    None,
                )
                if mark_snap_issued is not None:
                    mark_snap_issued()
            if rejected and action.type is ActionType.PLAY:
                rejected_play_streak += 1
            else:
                rejected_play_streak = 0
            if transient_play_failure:
                transient_play_streak += 1
            else:
                transient_play_streak = 0
            if not (rejected and action.type is ActionType.PLAY):
                decisions += 1
            if action.type is ActionType.END_TURN:
                after = self.wait_for_turn_change(
                    current.turn,
                    timeout=TURN_TRANSITION_TIMEOUT,
                    retry_end_turn=True,
                )
            elif action.type is ActionType.RETREAT and not rejected:
                after = self.wait_for_match_end(
                    timeout=TURN_TRANSITION_TIMEOUT,
                )
            else:
                after = self.wait_for_change(
                    current.snapshot_id,
                    timeout=0.75,
                )
            if (
                not rejected
                and action.type is ActionType.PLAY
                and turn_energy_remaining is not None
            ):
                observed_energy = (
                    after.energy
                    if after is not None
                    and after.turn == current.turn
                    else None
                )
                if (
                    observed_energy is not None
                    and observed_energy != last_observed_energy
                ):
                    turn_energy_remaining = max(0, observed_energy)
                    last_observed_energy = max(0, observed_energy)
                else:
                    cost = _play_cost(action, current)
                    if cost is not None:
                        turn_energy_remaining = max(
                            0,
                            turn_energy_remaining - cost,
                        )
            if self._stop_requested():
                return self._session_result(**{
                    "ok": False,
                    "reason": "stop_requested",
                    "decisions": decisions,
                    "log": list(self.log),
                })
            if action.type is ActionType.END_TURN and after is None:
                bridge_result = self._finished_bridge_result()
                if bridge_result is not None:
                    winner, cubes = bridge_result
                    return self._session_result(**{
                        "ok": True,
                        "reason": "match ended",
                        "decisions": decisions,
                        "log": list(self.log),
                        "winner": winner,
                        "cubes": cubes,
                    })
                return self._session_result(**{
                    "ok": False,
                    "reason": "end turn was not followed by a turn change",
                    "decisions": decisions,
                    "log": list(self.log),
                })
            if (
                action.type is ActionType.RETREAT
                and not rejected
                and after is None
            ):
                bridge_result = self._finished_bridge_result()
                if bridge_result is not None:
                    winner, cubes = bridge_result
                    return self._session_result(**{
                        "ok": True,
                        "reason": "match ended",
                        "decisions": decisions,
                        "log": list(self.log),
                        "winner": winner,
                        "cubes": cubes,
                    })
                return self._session_result(**{
                    "ok": False,
                    "reason": "retreat was not followed by match completion",
                    "decisions": decisions,
                    "log": list(self.log),
                })
            inferred = (
                infer_board_events(current, after, owner=0)
                + infer_board_events(current, after, owner=1)
                if after is not None
                else []
            )
            if (
                after is not None
                and action.type is ActionType.PLAY
                and action.card_def_id in {"Blade", "Gambit"}
                and len(current.hand) - len(after.hand) > 1
            ):
                inferred.append(
                    {
                        "event": "discard",
                        "owner": 0,
                        "def_id": action.card_def_id,
                        "turn": current.turn,
                    }
                )
            for event in inferred:
                if (
                    event.get("event") in {"removed", "transform"}
                    and event.get("owner") == 0
                ):
                    event["event"] = "destroy"
            self.history.extend(inferred)
            self.history = self.history[-48:]
            event = {
                "attempt_id": attempt_id,
                "snapshot": current.snapshot_id,
                "turn": current.turn,
                "turn_elapsed_seconds": round(
                    time.monotonic() - turn_first_seen,
                    3,
                ),
                "action": action.to_json(),
                "accepted": not rejected,
                "failure_reason": (
                    detail.removeprefix("action rejected: ").strip()
                    if rejected
                    else None
                ),
                "state_advanced": bool(
                    after is not None
                    and after.snapshot_id != current.snapshot_id
                ),
                "detail": detail,
                "before": before,
                "after": (
                    observation_summary(after)
                    if after is not None
                    else None
                ),
                "board_events": inferred,
                "advice": advice,
                "decision_trace": decision_trace,
                "forced": forced_opening_snap,
            }
            self.log.append(event)
            if self.on_event is not None:
                self.on_event(event)
            if transient_play_streak >= 8 or rejected_play_streak >= 8:
                self.sleep(max(self.poll_interval, 2.0))
                rejected_play_streak = 0
                transient_play_streak = 0
                refreshed = self.source.observe()
                if refreshed is not None:
                    current = refreshed
                continue
            if (
                after is not None
                and self.on_decision is not None
                and not forced_opening_snap
                and not detail.startswith("action rejected:")
                and "was not accepted" not in detail
            ):
                self.on_decision(model_observation, legal, action)
            if after is None:
                refreshed = None
                for _ in range(SOURCE_MISS_LIMIT):
                    refreshed = self.source.observe()
                    if refreshed is not None:
                        break
                    self.sleep(self.poll_interval)
                if refreshed is None:
                    raise LiveSourceUnavailable(
                        "SNAP stopped returning live observations"
                    )
                current = refreshed
                continue
            current = after
        return {
            "ok": False,
            "reason": "decision budget exhausted",
            "decisions": decisions,
            "log": list(self.log),
        }

    def _wait_for_control(self) -> str | None:
        if self._stop_requested():
            return "stop_requested"
        if self.pause_file is None or not self.pause_file.exists():
            return None
        while self.pause_file.exists():
            if self.stop_file is not None and self.stop_file.exists():
                return "stop_requested"
            self.sleep(self.poll_interval)
        return None

    def _stop_requested(self) -> bool:
        return self.stop_file is not None and self.stop_file.exists()

    def _raise_if_stop_requested(self) -> None:
        if self._stop_requested():
            raise StopRequested("stop requested")

    def _undo_end_turn(self) -> bool:
        if self.bridge is None:
            return False
        try:
            rows = self.bridge.ui()
            button = next(
                (
                    row
                    for row in rows
                    if "BottomHudContainer/EndTurnButton" in row["path"]
                    and row["interactable"]
                    and (
                        "undo"
                        in str(row.get("label", "")).casefold()
                        or "撤销"
                        in str(row.get("label", ""))
                    )
                ),
                None,
            )
            if button is None:
                return False
            self.bridge.click(int(button["instance_id"]))
            return True
        except Exception:
            return False

    def _dismiss_blocking_overlay(self) -> bool:
        if self.bridge is None:
            return False
        try:
            dismiss = getattr(self.bridge, "dismiss_overlays", None)
            if dismiss is not None and dismiss():
                return True
            rows = self.bridge.ui()
            if not self._controller_active():
                if self._click_active_row(
                    rows,
                    self._connection_error_close,
                ):
                    return True
                if self._click_active_row(rows, self._reconnect_button):
                    return True
            markers = (
                "never seen",
                "tapskip",
                "cardreveal",
                "newcardpopup",
                "newcardencountered",
                "vfxdefaultnewcardencountered",
                "cardintro",
                "cardunlock",
            )
            button = next(
                (
                    row
                    for row in rows
                    if row["interactable"]
                    and (
                        "never seen"
                        in str(row.get("label", "")).casefold()
                        or any(
                            marker in row["path"].casefold()
                            for marker in markers
                        )
                    )
                ),
                None,
            )
            if button is None:
                return False
            self.bridge.click(int(button["instance_id"]))
            return True
        except Exception:
            return False

    def wait_for_turn_change(
        self,
        previous_turn: int,
        *,
        timeout: float,
        retry_end_turn: bool = False,
        retry_interval: float = 5.0,
    ) -> GameObservation | None:
        from snapbot.live.observation import LivePhase

        deadline = time.monotonic() + timeout
        next_retry = time.monotonic() + retry_interval
        while time.monotonic() <= deadline:
            if self._wait_for_control() == "stop_requested":
                return None
            observation = self.source.observe()
            if observation is None:
                self.sleep(self.poll_interval)
                continue
            if observation.phase in {
                LivePhase.MATCH_ENDED,
                LivePhase.MENU,
            }:
                return observation
            if observation.turn != previous_turn:
                return observation
            if (
                retry_end_turn
                and time.monotonic() >= next_retry
                and "end_turn_pending" not in observation.visible_warnings
                and self._normal_end_turn_visible()
            ):
                self.executor.execute(Action.end_turn(), observation)
                next_retry = time.monotonic() + retry_interval
            self.sleep(self.poll_interval)
        return None

    def _normal_end_turn_visible(self) -> bool:
        if self.bridge is None:
            return False
        try:
            return any(
                "BottomHudContainer/EndTurnButton" in row["path"]
                and row["interactable"]
                and (
                    (
                        label := " ".join(
                            str(row.get("label", ""))
                            .replace("\\n", " ")
                            .split()
                        ).casefold()
                    )
                    and not label.startswith(("playing", "waiting", "undo", "撤销"))
                )
                for row in self.bridge.ui()
            )
        except Exception:
            return False

    def wait_for_change(
        self,
        previous_snapshot: str,
        *,
        timeout: float,
    ) -> GameObservation | None:
        deadline = time.monotonic() + timeout
        while time.monotonic() <= deadline:
            if self._wait_for_control() == "stop_requested":
                return None
            observation = self.source.observe()
            if (
                observation is not None
                and observation.snapshot_id != previous_snapshot
            ):
                return observation
            self.sleep(self.poll_interval)
        return None

    def wait_for_match_end(
        self,
        *,
        timeout: float,
    ) -> GameObservation | None:
        from snapbot.live.observation import LivePhase

        deadline = time.monotonic() + timeout
        while time.monotonic() <= deadline:
            if self._wait_for_control() == "stop_requested":
                return None
            observation = self.source.observe()
            if (
                observation is not None
                and observation.phase
                in {LivePhase.MATCH_ENDED, LivePhase.MENU}
            ):
                return observation
            self.sleep(self.poll_interval)
        return None


def mode_league_id(source) -> str | None:
    reader = getattr(source, "reader", None)
    if reader is None:
        return None
    state = reader.read("GameState.json")
    if state is None or not isinstance(state.payload, dict):
        return None
    stack = [state.payload]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            value = node.get("LeagueDefId")
            if value:
                return str(value)
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return None
