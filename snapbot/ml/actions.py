"""Canonical, fixed-size action space shared by engine, IL and the live client.

Layout: ``hand_slot * 3 + location`` for the first ``HAND_SLOTS * LOCATIONS``
entries, then ``END_TURN``, ``SNAP`` and ``RETREAT``.
"""

from __future__ import annotations

from typing import Any, Mapping

from snapbot.cards import Registry, default_registry, location_lane_capacity
from snapbot.engine.state import BOARD_LOCATIONS, LANE_CAPACITY
from snapbot.types import Action, ActionType

HAND_SLOTS = 12
LOCATIONS = BOARD_LOCATIONS
END_TURN_INDEX = HAND_SLOTS * LOCATIONS
SNAP_INDEX = END_TURN_INDEX + 1
RETREAT_INDEX = END_TURN_INDEX + 2
CANDIDATE_COUNT = RETREAT_INDEX + 1


def action_index(observation: Mapping[str, Any], action: Action) -> int | None:
    """Map an :class:`Action` to its canonical index, using hand order."""

    pending = observation.get("pending_choice")
    if pending:
        candidates = [int(eid) for eid in pending.get("candidates", ())]
        if pending.get("allow_skip"):
            candidates.append(-1)
        try:
            return candidates.index(int(action.card_eid))
        except (TypeError, ValueError):
            return None
    if action.type is ActionType.MOVE:
        for index, move in enumerate(observation.get("available_moves", ())):
            if (
                move.get("eid") == action.card_eid
                and move.get("location") == action.location
            ):
                return CANDIDATE_COUNT + index
        return None
    if action.type is ActionType.ACTIVATE:
        moves = list(observation.get("available_moves", ()))
        for index, activate in enumerate(
            observation.get("available_activates", ())
        ):
            if activate.get("eid") == action.card_eid:
                return CANDIDATE_COUNT + len(moves) + index
        return None
    if action.type is ActionType.END_TURN:
        return END_TURN_INDEX
    if action.type is ActionType.SNAP:
        return SNAP_INDEX
    if action.type is ActionType.RETREAT:
        return RETREAT_INDEX
    hand = list(observation.get("hand", []))
    for slot, card in enumerate(hand):
        exact_eid = (
            action.card_eid is not None
            and card.get("eid") == action.card_eid
        )
        fallback_def_id = (
            action.card_eid is None
            and card.get("def_id") == action.card_def_id
        )
        if exact_eid or fallback_def_id:
            if action.location is None:
                return None
            if slot >= HAND_SLOTS:
                overflow_index = (
                    CANDIDATE_COUNT
                    + len(observation.get("available_moves", ()))
                    + len(observation.get("available_activates", ()))
                    + (slot - HAND_SLOTS) * LOCATIONS
                    + int(action.location)
                )
                return overflow_index
            return slot * LOCATIONS + int(action.location)
    return None


def index_to_action(observation: Mapping[str, Any], index: int) -> Action | None:
    pending = observation.get("pending_choice")
    if pending:
        candidates = [int(eid) for eid in pending.get("candidates", ())]
        if pending.get("allow_skip"):
            candidates.append(-1)
        if 0 <= index < len(candidates):
            return Action.choose(candidates[index])
        return None
    if index >= CANDIDATE_COUNT:
        dynamic_index = index - CANDIDATE_COUNT
        moves = list(observation.get("available_moves", ()))
        if dynamic_index < len(moves):
            move = moves[dynamic_index]
            return Action.move(int(move["eid"]), int(move["location"]))
        activate_index = dynamic_index - len(moves)
        activates = list(observation.get("available_activates", ()))
        if activate_index < len(activates):
            activate = activates[activate_index]
            return Action.activate(
                int(activate["eid"]),
                str(activate["def_id"]) if activate.get("def_id") else None,
            )
        overflow_index = activate_index - len(activates)
        hand = list(observation.get("hand", []))
        slot, location = divmod(overflow_index, LOCATIONS)
        slot += HAND_SLOTS
        if slot >= len(hand):
            return None
        card = hand[slot]
        return Action.play(
            int(card["eid"]),
            location,
            str(card["def_id"]),
        )
    if index == END_TURN_INDEX:
        return Action.end_turn()
    if index == SNAP_INDEX:
        return Action.snap()
    if index == RETREAT_INDEX:
        return Action.retreat()
    if not 0 <= index < END_TURN_INDEX:
        return None
    slot, location = divmod(index, LOCATIONS)
    hand = list(observation.get("hand", []))
    if slot >= len(hand):
        return None
    card = hand[slot]
    return Action.play(int(card["eid"]), location, str(card["def_id"]))


def legal_mask(
    observation: Mapping[str, Any],
    registry: Registry | None = None,
) -> list[bool]:
    registry = registry or default_registry()
    pending = observation.get("pending_choice")
    if pending:
        count = len(pending.get("candidates", ()))
        if pending.get("allow_skip"):
            count += 1
        return [True] * count
    mask = [False] * CANDIDATE_COUNT
    hand = list(observation.get("hand", []))
    energy = int(observation.get("energy", 0))
    board = observation.get("board") or [[], []]
    our_lanes = board[0] if len(board) > 0 else []
    locations = observation.get("locations") or []
    lane_capacities = [
        (
            location_lane_capacity(
                registry,
                str(locations[index].get("def_id", "")),
                default=LANE_CAPACITY,
            )
            if index < len(locations)
            else LANE_CAPACITY
        )
        for index in range(LOCATIONS)
    ]
    for slot, card in enumerate(hand[:HAND_SLOTS]):
        for location in range(LOCATIONS):
            if int(card.get("cost", 99)) > energy:
                continue
            if (
                location < len(our_lanes)
                and len(our_lanes[location]) >= lane_capacities[location]
            ):
                continue
            if location < len(locations) and locations[location].get("blocked"):
                continue
            mask[slot * LOCATIONS + location] = True
    # The live controller must expose a play whenever one is available.
    # Keep the training mask on the same contract so PPO cannot learn an
    # end-turn shortcut that deployment never offers.
    mask[END_TURN_INDEX] = not any(mask[:END_TURN_INDEX])
    if int(observation.get("snaps_left", 0)) > 0 and not observation.get("finished", False):
        mask[SNAP_INDEX] = True
    if not observation.get("finished", False):
        mask[RETREAT_INDEX] = True
    mask.extend([True] * len(observation.get("available_moves", ())))
    mask.extend([True] * len(observation.get("available_activates", ())))
    for card in hand[HAND_SLOTS:]:
        for location in range(LOCATIONS):
            mask.append(
                int(card.get("cost", 99)) <= energy
                and (
                    location >= len(our_lanes)
                    or len(our_lanes[location]) < lane_capacities[location]
                )
                and not (
                    location < len(locations)
                    and locations[location].get("blocked")
                )
            )
    return mask


def observation_hand_and_actions(observation: Mapping[str, Any]) -> tuple[list[str], list[Action]]:
    """Convenience helper used by recorded-data conversion."""

    hand = [str(card.get("def_id")) for card in observation.get("hand", [])]
    actions: list[Action] = []
    mask = legal_mask(observation)
    for index, allowed in enumerate(mask):
        if not allowed:
            continue
        action = index_to_action(observation, index)
        if action is not None:
            actions.append(action)
    return hand, actions
