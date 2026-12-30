"""Card trigger/effect interpreter.

Card specs in ``snapbot/cards/data/implemented.json`` are declarative: an event
plus a list of ops. This module implements the ops. Adding a new card should
normally mean adding DSL, not adding Python, unless it needs a genuinely new
mechanic.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping

from snapbot.engine.state import (
    BOARD_LOCATIONS,
    HAND_LIMIT,
    LANE_CAPACITY,
    MatchState,
)


@dataclass
class EffectContext:
    source_eid: int
    event: str
    location: int | None
    player: int | None
    old_location: int | None = None
    moved: int | None = None
    trigger_card: int | None = None
    trigger_params: Mapping[str, Any] | None = None

    @property
    def owner(self) -> int:
        raise RuntimeError("owner is resolved from the source card")


def _owner(state: MatchState, ctx: EffectContext) -> int:
    return state.cards[ctx.source_eid].owner


def _effective_def_id(state: MatchState, eid: int) -> str:
    card = state.cards[eid]
    return card.copied_def_id or card.def_id


def _mark_stolen_power(state: MatchState, eid: int, amount: int) -> None:
    if amount <= 0:
        return
    card = state.cards[eid]
    card.flags["stolen_power_total"] = (
        int(card.flags.get("stolen_power_total", 0)) + amount
    )


# ---------------------------------------------------------------------------
# Trigger discovery
# ---------------------------------------------------------------------------
def triggered_sources(
    state: MatchState,
    event: str,
    *,
    card: int | None = None,
    location: int | None = None,
    player: int | None = None,
    moved: int | None = None,
) -> list[int]:
    sources: list[int] = []

    def end_of_turn_zone_allowed(eid: int) -> bool:
        spec = state._spec_of(eid)
        text = spec.text.casefold()
        hand_only = (
            "discard this from your hand" in text
            or "runs from your hand" in text
        )
        hand_or_play = "(if in hand or in play)" in text
        zone = state.cards[eid].zone
        if hand_only:
            return zone == "hand"
        if hand_or_play:
            return zone in {"board", "hand"}
        return zone == "board"

    def has_trigger(eid: int) -> Mapping[str, Any] | None:
        spec = state._spec_of(eid)
        if state.cards[eid].no_ability or any(st.get("op") == "remove_abilities" for st in spec.statics):
            return None
        for trigger in spec.triggers:
            if trigger.get("event") != event:
                continue
            if event == "objective" and state.cards[eid].flags.get(
                "objective_done"
            ):
                continue
            params = trigger.get("params") or {}
            if event == "after_you_play":
                if player is not None and state.cards[eid].owner != player:
                    continue
                if params.get("here_only") and location is not None and state.cards[eid].location != location:
                    continue
                if params.get("exclude_trigger_card") and card is not None and eid == card:
                    continue
                if (
                    card is not None
                    and "min_power" in params
                    and (
                        state._spec_of(card).power
                        + state.cards[card].power_delta
                    )
                    < int(params["min_power"])
                ):
                    continue
                if (
                    card is not None
                    and "min_cost" in params
                    and state.declared_cost(card) < int(params["min_cost"])
                ):
                    continue
            if event == "when_card_played_here":
                if params.get("here_only") and location is not None and state.cards[eid].location != location:
                    continue
                if params.get("exclude_trigger_card") and card is not None and eid == card:
                    continue
                if (
                    params.get("owner_matches_event")
                    and player is not None
                    and state.cards[eid].owner != player
                ):
                    continue
                if params.get("opponent_card") and player is not None and state.cards[eid].owner == player:
                    continue
                if params.get("requires_ongoing") and card is not None:
                    card_spec = state._spec_of(card)
                    if "ongoing" not in card_spec.keywords:
                        continue
                if params.get("requires_character") and card is not None:
                    if state._spec_of(card).is_skill:
                        continue
                if params.get("once_per_game") and state.cards[eid].flags.get(
                    "used_once_per_game"
                ):
                    continue
            return trigger
        return None

    if event == "on_reveal":
        candidates = [card] if card is not None else []
    elif event in (
        "on_destroyed",
        "on_discarded",
        "on_self_drawn",
        "on_returned_to_hand",
        "on_card_merged",
        "game_start",
    ):
        candidates = [card] if card is not None else []
    elif event == "when_card_moved_here":
        candidates = []
        if moved is not None and state.cards[moved].location is not None:
            candidates = [
                eid
                for eid in state.all_board_cards()
                if state.cards[eid].location == state.cards[moved].location
            ]
    elif event == "on_self_moved":
        candidates = [card] if card is not None else []
    elif event == "after_you_play":
        candidates = list(state.all_board_cards())
    elif event == "when_any_card_moved":
        candidates = list(state.all_board_cards())
    elif event == "when_card_played_here":
        candidates = list(state.all_board_cards())
    elif event == "after_card_resolved":
        candidates = list(state.all_board_cards())
    elif event == "after_any_card_destroyed":
        candidates = list(state.cards)
    elif event == "game_end":
        candidates = list(state.cards)
    elif event == "end_of_turn":
        candidates = list(state.all_board_cards()) + [
            eid for player in state.players for eid in player.hand
        ]
    elif event == "on_any_card_drawn":
        candidates = list(state.all_board_cards())
    elif event == "card_entered_hand":
        candidates = list(state.all_board_cards())
    elif event == "objective":
        candidates = list(state.all_board_cards()) + [
            eid
            for player in state.players
            for eid in player.hand + player.deck
        ]
    elif event == "permanent_power_increased":
        candidates = list(state.all_board_cards()) + [
            eid
            for player in state.players
            for eid in player.hand + player.deck
        ]
    elif event == "pre_card_resolved":
        candidates = list(state.all_board_cards()) + [
            eid for player in state.players for eid in player.hand
        ]
    elif event == "after_you_discard":
        discarded_owner = state.cards[card].owner if card is not None else None
        candidates = [
            eid
            for eid in state.all_board_cards()
            if discarded_owner is not None
            and state.cards[eid].owner == discarded_owner
        ]
    else:
        candidates = list(state.all_board_cards())

    for eid in candidates:
        if eid is None:
            continue
        card_state = state.cards[eid]
        if card_state.zone not in ("board", "destroyed", "discard", "hand", "deck"):
            continue
        if event == "end_of_turn" and not end_of_turn_zone_allowed(eid):
            continue
        trigger = has_trigger(eid)
        if trigger is None:
            continue
        if event == "on_reveal":
            if state.location_effect(card_state.location, "location_block_on_reveal"):
                continue
            # Cosmo blocks On Reveal abilities at his location.
            if any(
                any(
                    st.get("op") == "block_on_reveal_here"
                    for st in state._spec_of(o).statics
                )
                and state.is_ability_active(o)
                for o in state.all_board_cards()
                if state.cards[o].location == card_state.location
            ):
                continue
        if event not in {
            "on_destroyed",
            "on_discarded",
            "on_self_drawn",
            "on_returned_to_hand",
            "on_card_merged",
            "card_entered_hand",
            "after_any_card_destroyed",
            "objective",
            "permanent_power_increased",
            "game_end",
        } and not state.is_card_text_active(eid):
            # game_start triggers happen before cards are on the board
            if event != "game_start" and not (
                event in ("end_of_turn", "pre_card_resolved")
                and card_state.zone == "hand"
            ) and not (
                event == "objective"
                and card_state.zone in {"hand", "deck"}
            ) and not (
                event == "permanent_power_increased"
                and card_state.zone in {"hand", "deck"}
            ):
                continue
        sources.append(eid)
    return sources


def _hand_entry_snapshot(
    state: MatchState,
) -> tuple[dict[int, set[int]], dict[int, str], dict[int, int]]:
    hands = {
        owner: set(state.players[owner].hand) for owner in range(2)
    }
    zones = {eid: card.zone for eid, card in state.cards.items()}
    power_deltas = {
        eid: card.power_delta for eid, card in state.cards.items()
    }
    return hands, zones, power_deltas


def _fire_hand_entry_events(
    state: MatchState,
    before_hands: dict[int, set[int]],
    before_zones: dict[int, str],
) -> None:
    for owner in range(2):
        for eid in list(state.players[owner].hand):
            if eid in before_hands[owner]:
                continue
            if before_zones.get(eid) == "deck":
                continue
            state.fire_trigger(
                "card_entered_hand",
                card=eid,
                player=owner,
            )


def _fire_effect_events(
    state: MatchState,
    before_hands: dict[int, set[int]],
    before_zones: dict[int, str],
    before_power_deltas: dict[int, int],
) -> None:
    owns_power_dispatch = not state.flags.get(
        "_dispatching_power_events"
    )
    power_increases = (
        [
            (eid, card.power_delta - before_power_deltas.get(eid, 0))
            for eid, card in state.cards.items()
            if card.power_delta > before_power_deltas.get(eid, 0)
        ]
        if owns_power_dispatch
        else []
    )
    if owns_power_dispatch:
        state.flags["_dispatching_power_events"] = True
    try:
        _fire_hand_entry_events(state, before_hands, before_zones)
        for eid, amount in power_increases:
            card = state.cards[eid]
            card.flags["last_permanent_power_increase"] = amount
            state.fire_trigger(
                "permanent_power_increased",
                card=eid,
                player=card.owner,
            )
    finally:
        if owns_power_dispatch:
            state.flags.pop("_dispatching_power_events", None)


def run_effects(
    state: MatchState,
    source_eid: int,
    event: str,
    *,
    location: int | None = None,
    player: int | None = None,
    old_location: int | None = None,
    moved: int | None = None,
    trigger_card: int | None = None,
) -> None:
    spec = state._spec_of(source_eid)
    if event == "on_reveal":
        source_card = state.cards[source_eid]
        if state.location_effect(
            source_card.location, "location_block_on_reveal"
        ):
            return
        for other in state.all_board_cards():
            if other == source_eid or state.cards[other].location != source_card.location:
                continue
            has_cosmo = any(
                static.get("op") == "block_on_reveal_here"
                for static in state._spec_of(other).statics
            )
            if has_cosmo and state.is_ability_active(other):
                return
    outer = state._effect_depth == 0
    before = _hand_entry_snapshot(state) if outer else None
    state._effect_depth += 1
    try:
        for trigger in spec.triggers:
            if trigger.get("event") != event:
                continue
            ctx = EffectContext(
                source_eid=source_eid,
                event=event,
                location=location if location is not None else state.cards[source_eid].location,
                player=player,
                old_location=old_location,
                moved=moved,
                trigger_card=trigger_card,
                trigger_params=trigger.get("params") or {},
            )
            if not _check_condition(state, ctx, trigger.get("condition")):
                continue
            if event == "objective":
                state.cards[source_eid].flags["objective_done"] = True
            for effect in trigger.get("effects", ()):
                handler = EFFECTS.get(str(effect.get("op")))
                if handler is None:
                    raise KeyError(f"unknown effect op: {effect.get('op')!r} on {spec.card_def_id}")
                handler(state, ctx, effect)
        if event != "objective":
            state.resolve_objectives()
    finally:
        state._effect_depth -= 1
    if outer and before is not None:
        _fire_effect_events(state, *before)


def run_effects_list(
    state: MatchState,
    source_eid: int,
    effects: Iterable[Mapping[str, Any]],
    *,
    event: str = "location_play",
    location: int | None = None,
    player: int | None = None,
    moved: int | None = None,
    trigger_card: int | None = None,
) -> None:
    outer = state._effect_depth == 0
    before = _hand_entry_snapshot(state) if outer else None
    state._effect_depth += 1
    try:
        ctx = EffectContext(
            source_eid=source_eid,
            event=event,
            location=location if location is not None else state.cards[source_eid].location,
            player=player,
            moved=moved,
            trigger_card=trigger_card,
            trigger_params={},
        )
        for effect in effects:
            handler = EFFECTS.get(str(effect.get("op")))
            if handler is None:
                raise KeyError(f"unknown effect op: {effect.get('op')!r}")
            handler(state, ctx, effect)
        state.resolve_objectives()
    finally:
        state._effect_depth -= 1
    if outer and before is not None:
        _fire_effect_events(state, *before)


def _check_condition(state: MatchState, ctx: EffectContext, condition: Mapping[str, Any] | None) -> bool:
    if not condition:
        return True
    op = condition.get("op")
    card = state.cards[ctx.source_eid]
    player = state.players[card.owner]
    location = ctx.location if ctx.location is not None else card.location
    if op == "always":
        return True
    if op == "opponent_played_here_this_turn":
        opponent = state.players[1 - card.owner]
        return location is not None and bool(opponent.plays_by_location[location])
    if op == "opponent_did_not_play_here_and_source_not_played_this_turn":
        opponent = state.players[1 - card.owner]
        return (
            location is not None
            and card.played_turn != state.turn
            and not opponent.plays_by_location[location]
        )
    if op == "played_here_this_turn":
        return location is not None and bool(player.plays_by_location[location])
    if op == "is_middle_location":
        return location == 1
    if op == "side_full_here":
        if condition.get("source_location"):
            location = card.location
        return location is not None and len(player.lanes[location]) >= LANE_CAPACITY
    if op == "only_card_here":
        return location is not None and len(player.lanes[location]) == 1
    if op == "hand_size_at_most":
        return len(player.hand) <= int(condition.get("n", 1))
    if op == "hand_full":
        return len(player.hand) >= 7
    if op == "enemy_cards_here_at_least":
        opponent = state.players[1 - card.owner]
        return location is not None and len(opponent.lanes[location]) >= int(condition.get("n", 4))
    if op == "played_exactly_this_turn":
        return player.cards_played_this_turn == int(condition.get("n", 0))
    if op == "played_exactly_with_no_energy":
        return (
            player.cards_played_this_turn == int(condition.get("n", 1))
            and player.energy == 0
        )
    if op == "winning_here":
        return location is not None and state.lane_winner(location) == card.owner
    if op == "owner_wins_marked_location":
        marked = card.flags.get("marked_location")
        return (
            marked is not None
            and state.lane_winner(int(marked)) == card.owner
        )
    if op == "trigger_card_is_self":
        return ctx.trigger_card == ctx.source_eid
    if op == "losing_here":
        return location is not None and state.lane_winner(location) == 1 - card.owner
    if op == "opponent_unspent_energy":
        return state.players[1 - card.owner].energy > 0
    if op == "energy_at_least":
        return player.energy >= int(condition.get("n", 0))
    if op == "played_one_cost_this_turn":
        return any(
            state.declared_cost(eid) == int(condition.get("cost", 1))
            for eid in state.players[card.owner].plays_in_order
        )
    if op == "power_at_least":
        return state.card_power(ctx.source_eid) >= int(condition.get("n", 1))
    if op == "cards_in_play_with_cost_at_least":
        return sum(
            state.cards[eid].owner == card.owner
            and state.declared_cost(eid) >= int(condition.get("cost", 1))
            for eid in state.all_board_cards()
        ) >= int(condition.get("n", 1))
    if op == "distinct_other_powers_at_least":
        powers = {
            state.card_power(eid)
            for eid in state.all_board_cards()
            if state.cards[eid].owner == card.owner
            and eid != ctx.source_eid
        }
        return len(powers) >= int(condition.get("n", 1))
    if op == "owner_cards_destroyed_at_least":
        count = sum(
            entry.get("event") == "destroy"
            and entry.get("owner") == card.owner
            for entry in state.log
        )
        return count >= int(condition.get("n", 1))
    if op == "no_ability_cards_in_play_at_least":
        count = 0
        for eid in state.all_board_cards():
            if state.cards[eid].owner != card.owner:
                continue
            spec = state._spec_of(eid)
            if not spec.triggers and not spec.statics and not spec.keywords:
                count += 1
        return count >= int(condition.get("n", 1))
    if op == "ended_unspent_energy_streak_at_least":
        required = int(condition.get("n", 1))
        values = player.ended_unspent_energy
        return len(values) >= required and all(
            value > 0 for value in values[-required:]
        )
    if op == "played_created_cost_at_least":
        total = 0
        for entry in state.log:
            if entry.get("event") != "play" or entry.get("player") != card.owner:
                continue
            eid = entry.get("eid")
            if eid in state.cards and state.cards[eid].created_turn is not None:
                total += state.declared_cost(eid)
        return total >= int(condition.get("n", 1))
    if op == "played_on_reveal_count_at_least":
        count = sum(
            state._spec_of(eid).has_keyword("on_reveal")
            for eid in player.plays_in_order
        )
        return count >= int(condition.get("n", 1))
    if op == "total_power_reduction_in_play_at_least":
        total = sum(
            max(0, -state.cards[eid].power_delta)
            for eid in state.all_board_cards()
            if state.cards[eid].revealed
        )
        return total >= int(condition.get("n", 1))
    if op == "skip_watch_due":
        watch = card.flags.get("skip_watch")
        if not watch or int(watch.get("turn", -1)) != state.turn:
            return False
        location = int(watch["location"])
        return not bool(player.plays_by_location[location])
    if op == "event_card_owner_matches":
        event_eid = ctx.trigger_card
        if event_eid is None or event_eid not in state.cards:
            return False
        event_card = state.cards[event_eid]
        if event_card.owner != card.owner:
            return False
        event_spec = state._spec_of(event_eid)
        if (
            "kind" in condition
            and event_spec.card_class != condition["kind"]
        ):
            return False
        if condition.get("on_reveal") and not event_spec.has_keyword(
            "on_reveal"
        ):
            return False
        if "cost" in condition and event_spec.cost != int(condition["cost"]):
            return False
        if (
            "min_cost" in condition
            and event_spec.cost < int(condition["min_cost"])
        ):
            return False
        if (
            "min_power" in condition
            and event_spec.power + event_card.power_delta
            < int(condition["min_power"])
        ):
            return False
        if condition.get("once") and card.flags.get("trigger_consumed"):
            return False
        return True
    if op == "event_card_opponent_at_source_location":
        event_eid = ctx.trigger_card
        if (
            event_eid is None
            or event_eid not in state.cards
            or event_eid == ctx.source_eid
        ):
            return False
        event_card = state.cards[event_eid]
        return (
            event_card.owner != card.owner
            and event_card.zone == "board"
            and event_card.location == card.location
        )
    if op == "event_card_owner_at_source_location":
        event_eid = ctx.trigger_card
        if (
            event_eid is None
            or event_eid not in state.cards
            or event_eid == ctx.source_eid
        ):
            return False
        event_card = state.cards[event_eid]
        return (
            event_card.owner == card.owner
            and event_card.zone == "board"
            and event_card.location == card.location
        )
    if op == "self_in_back_row":
        return state.row_of_card(ctx.source_eid) == "back"
    if op == "self_in_front_row":
        return state.row_of_card(ctx.source_eid) == "front"
    if op == "full_front_row_each_location":
        return all(
            sum(
                1
                for eid in state.players[card.owner].lanes[location]
                if state.row_of_card(eid) == "front"
            )
            >= 2
            for location in range(BOARD_LOCATIONS)
        )
    if op == "owner_has_discarded_and_destroyed":
        return any(
            entry.get("event") == "discard"
            and entry.get("owner", card.owner) == card.owner
            for entry in state.log
        ) and any(
            entry.get("event") == "destroy"
            and entry.get("owner") == card.owner
            for entry in state.log
        )
    if op == "owner_spent_all_energy":
        return (
            state.players[card.owner].max_energy > 0
            and state.players[card.owner].energy == 0
        )
    if op == "event_card_at_source_location_with_cost":
        event_eid = ctx.trigger_card
        if (
            event_eid is None
            or event_eid not in state.cards
            or event_eid == ctx.source_eid
        ):
            return False
        event_card = state.cards[event_eid]
        return (
            event_card.zone == "board"
            and event_card.location == card.location
            and state._spec_of(event_eid).cost
            in {int(value) for value in condition.get("costs", ())}
        )
    if op == "spent_all_energy_previous_turns":
        return all(value == 0 for value in player.ended_unspent_energy)
    if op == "event_card_same_owner_at_source_location_with_higher_power":
        event_eid = ctx.trigger_card
        if (
            event_eid is None
            or event_eid not in state.cards
            or event_eid == ctx.source_eid
        ):
            return False
        event_card = state.cards[event_eid]
        return (
            event_card.owner == card.owner
            and event_card.zone == "board"
            and event_card.location == card.location
            and state.card_power(event_eid) > state.card_power(ctx.source_eid)
        )
    if op == "owner_other_card_moved_here_first_time_this_turn":
        moved_eid = ctx.moved
        if (
            moved_eid is None
            or moved_eid not in state.cards
            or moved_eid == ctx.source_eid
        ):
            return False
        moved_card = state.cards[moved_eid]
        return (
            moved_card.owner == card.owner
            and moved_card.location == card.location
            and card.flags.get("hercules_last_turn") != state.turn
        )
    if op == "moved_enemy_card_first_time_this_turn":
        moved_eid = ctx.moved
        if moved_eid is None or moved_eid not in state.cards:
            return False
        moved = state.cards[moved_eid]
        return (
            moved.owner != card.owner
            and moved.revealed
            and card.flags.get("scream_last_turn") != state.turn
        )
    if op == "winning_here_with_on_reveal":
        if location is None or state.lane_winner(location) != card.owner:
            return False
        return any(
            state.cards[eid].owner == card.owner
            and state.cards[eid].revealed
            and state._spec_of(eid).has_keyword("on_reveal")
            for eid in state.players[card.owner].lanes[location]
        )
    if op == "owner_has_unspent_energy":
        return player.energy > 0
    if op == "owner_cards_with_stolen_power_at_least":
        count = sum(
            1
            for eid, other in state.cards.items()
            if other.owner == card.owner
            and int(other.flags.get("stolen_power_total", 0)) > 0
        )
        return count >= int(condition.get("n", 3))
    if op == "destroyed_own_other_card":
        destroyed_eid = ctx.trigger_card
        if (
            destroyed_eid is None
            or destroyed_eid not in state.cards
            or destroyed_eid == ctx.source_eid
        ):
            return False
        destroyed = state.cards[destroyed_eid]
        if destroyed.owner != card.owner:
            return False
        if condition.get("on_reveal"):
            return state._spec_of(destroyed_eid).has_keyword("on_reveal")
        return True
    raise KeyError(f"unknown condition op: {op}")


# ---------------------------------------------------------------------------
# Target selectors
# ---------------------------------------------------------------------------
def _hand_card_power(state: MatchState, eid: int) -> int:
    spec = state._spec_of(eid)
    base = state.cards[eid].flags.get("base_power_override")
    return (int(base) if base is not None else spec.power) + state.cards[eid].power_delta


def _select(state: MatchState, ctx: EffectContext, target: str, params: Mapping[str, Any]) -> list[int]:
    source = state.cards[ctx.source_eid]
    owner = source.owner
    opponent = 1 - owner
    location = ctx.location if ctx.location is not None else source.location
    if target == "self":
        return [ctx.source_eid]
    if target == "trigger_card":
        return [ctx.trigger_card] if ctx.trigger_card is not None else []
    if target == "your_cards":
        return [eid for eid in state.all_board_cards() if state.cards[eid].owner == owner]
    if target == "all_cards":
        return list(state.all_board_cards())
    if target == "your_other_cards":
        return [eid for eid in state.all_board_cards() if state.cards[eid].owner == owner and eid != ctx.source_eid]
    if target == "your_hand":
        return list(state.players[owner].hand)
    if target == "opponent_hand":
        return list(state.players[opponent].hand)
    if target == "hand_lowest_power":
        hand = state.players[owner].hand
        if not hand:
            return []
        lowest = min(
            state._spec_of(eid).power + state.cards[eid].power_delta
            for eid in hand
        )
        return [
            eid
            for eid in hand
            if state._spec_of(eid).power + state.cards[eid].power_delta
            == lowest
        ][:1]
    if target == "opponent_hand_lowest_power":
        hand = state.players[opponent].hand
        if not hand:
            return []
        lowest = min(
            state._spec_of(eid).power + state.cards[eid].power_delta
            for eid in hand
        )
        return [
            eid
            for eid in hand
            if state._spec_of(eid).power + state.cards[eid].power_delta
            == lowest
        ][:1]
    if target == "hand_even_cost":
        candidates = [
            eid
            for eid in state.players[owner].hand
            if state.cost_of(eid) % 2 == 0
        ]
        return [state.rng.choice(candidates)] if candidates else []
    if target == "opponent_hand_even_cost":
        candidates = [
            eid
            for eid in state.players[opponent].hand
            if state.cost_of(eid) % 2 == 0
        ]
        return [state.rng.choice(candidates)] if candidates else []
    if target == "all_hands_even_cost":
        return [
            eid
            for player_state in state.players
            for eid in player_state.hand
            if state.cost_of(eid) % 2 == 0
        ]
    if target == "opponent_hand_random":
        hand = state.players[opponent].hand
        return [state.rng.choice(hand)] if hand else []
    if target == "unrevealed_enemy_cards_here":
        if location is None:
            return []
        return [
            eid
            for eid in state.players[opponent].lanes[location]
            if not state.cards[eid].revealed
        ]
    if target == "end_of_turn_cards_here":
        if location is None:
            return []
        return [
            eid
            for eid in state.players[0].lanes[location]
            + state.players[1].lanes[location]
            if state._spec_of(eid).has_keyword("end_of_turn")
        ]
    if target == "opponent_hand_cost_ge":
        minimum = int(params.get("cost", 0))
        return [
            eid
            for eid in state.players[opponent].hand
            if state.declared_cost(eid) >= minimum
        ]
    if target == "your_ongoing_cards_deck":
        return [
            eid
            for eid in state.players[owner].deck
            if "ongoing" in state._spec_of(eid).keywords
        ]
    if target == "your_deck":
        return list(state.players[owner].deck)
    if target == "opponent_deck":
        return list(state.players[opponent].deck)
    if target == "your_deck_cost_eq":
        required_cost = int(params.get("cost", -1))
        return [
            eid
            for eid in state.players[owner].deck
            if state.declared_cost(eid) == required_cost
        ]
    if target == "hand_random":
        hand = state.players[owner].hand
        return [state.rng.choice(hand)] if hand else []
    if target == "hand_random_positive_then_zero":
        hand = state.players[owner].hand
        positive = [
            eid for eid in hand if state.declared_cost(eid) > 0
        ]
        zero = [eid for eid in hand if state.declared_cost(eid) == 0]
        candidates = positive or zero
        return [state.rng.choice(candidates)] if candidates else []
    if target == "your_cards_here":
        return [eid for eid in state.players[owner].lanes[location]] if location is not None else []
    if target == "your_other_cards_here":
        if location is None:
            return []
        return [eid for eid in state.players[owner].lanes[location] if eid != ctx.source_eid]
    if target == "your_highest_power_here":
        if location is None:
            return []
        candidates = list(state.players[owner].lanes[location])
        if not candidates:
            return []
        best = max(state.card_power(eid) for eid in candidates)
        return [eid for eid in candidates if state.card_power(eid) == best]
    if target == "your_other_card_here_random":
        if location is None:
            return []
        candidates = [
            eid for eid in state.players[owner].lanes[location] if eid != ctx.source_eid
        ]
        return [state.rng.choice(candidates)] if candidates else []
    if target == "other_card_here_random":
        if location is None:
            return []
        candidates = [
            eid
            for eid in (
                state.players[0].lanes[location]
                + state.players[1].lanes[location]
            )
            if eid != ctx.source_eid
        ]
        return [state.rng.choice(candidates)] if candidates else []
    if target == "enemy_cards_here":
        if location is None:
            return []
        return list(state.players[opponent].lanes[location])
    if target == "enemy_card_here_random":
        if location is None:
            return []
        candidates = state.players[opponent].lanes[location]
        return [state.rng.choice(candidates)] if candidates else []
    if target == "enemy_lowest_power_here":
        if location is None:
            return []
        candidates = list(state.players[opponent].lanes[location])
        if not candidates:
            return []
        lowest = min(state.card_power(eid) for eid in candidates)
        return [eid for eid in candidates if state.card_power(eid) == lowest][:1]
    if target == "enemy_card_here_min_power":
        if location is None:
            return []
        candidates = [
            eid
            for eid in state.players[opponent].lanes[location]
            if state.card_power(eid) >= int(params.get("min_power", 10))
        ]
        return [state.rng.choice(candidates)] if candidates else []
    if target == "your_card_here_less_power_random":
        if location is None:
            return []
        source_power = state.card_power(ctx.source_eid)
        candidates = [
            eid
            for eid in state.players[owner].lanes[location]
            if state.card_power(eid) < source_power
        ]
        return [state.rng.choice(candidates)] if candidates else []
    if target == "all_enemy_cards":
        return [
            eid
            for eid in state.all_board_cards()
            if state.cards[eid].owner == opponent
        ]
    if target == "enemy_cards_highest_power_here":
        if location is None:
            return []
        candidates = sorted(
            state.players[opponent].lanes[location],
            key=state.card_power,
            reverse=True,
        )
        return candidates[: int(params.get("count", len(candidates)))]
    if target == "lowest_power_enemy_here":
        location = ctx.location if ctx.location is not None else state.cards[ctx.source_eid].location
        if location is None:
            return []
        candidates = list(state.players[opponent].lanes[location])
        if not candidates:
            return []
        lowest = min(state.card_power(eid) for eid in candidates)
        return [
            eid for eid in candidates if state.card_power(eid) == lowest
        ][:1]
    if target == "enemy_card_here_random":
        location = ctx.location if ctx.location is not None else state.cards[ctx.source_eid].location
        if location is None:
            return []
        candidates = list(state.players[opponent].lanes[location])
        return [state.rng.choice(candidates)] if candidates else []
    if target == "all_cards_here":
        if location is None:
            return []
        return list(state.players[0].lanes[location]) + list(state.players[1].lanes[location])
    if target == "all_other_cards":
        return [
            eid for eid in state.all_board_cards() if eid != ctx.source_eid
        ]
    if target == "your_cards_cost_eq":
        required_cost = int(params.get("cost", -1))
        return [
            eid
            for eid in state.all_board_cards()
            if state.cards[eid].owner == owner
            and state.declared_cost(eid) == required_cost
        ]
    if target == "your_other_cards_cost_eq":
        required_cost = int(params.get("cost", -1))
        return [
            eid
            for eid in state.all_board_cards()
            if eid != ctx.source_eid
            and state.cards[eid].owner == owner
            and state.declared_cost(eid) == required_cost
        ]
    if target == "all_ongoing_here":
        if location is None:
            return []
        return [
            eid
            for eid in list(state.players[0].lanes[location]) + list(state.players[1].lanes[location])
            if "ongoing" in state._spec_of(eid).keywords
        ]
    if target == "deck_top":
        deck = state.players[owner].deck
        return [deck[0]] if deck else []
    if target == "hand_rightmost":
        hand = state.players[owner].hand
        return [hand[-1]] if hand else []
    if target == "hand_leftmost":
        hand = state.players[owner].hand
        return [hand[0]] if hand else []
    if target == "hand_highest_cost":
        hand = state.players[owner].hand
        if not hand:
            return []
        best = max(state.cost_of(eid) for eid in hand)
        return [eid for eid in hand if state.cost_of(eid) == best]
    if target == "hand_highest_power_character":
        candidates = [
            eid
            for eid in state.players[owner].hand
            if state._spec_of(eid).is_character
        ]
        if not candidates:
            return []
        best = max(_hand_card_power(state, eid) for eid in candidates)
        tied = [
            eid
            for eid in candidates
            if _hand_card_power(state, eid) == best
        ]
        return [state.rng.choice(tied)]
    if target == "hand_lowest_cost":
        hand = state.players[owner].hand
        if not hand:
            return []
        best = min(state.cost_of(eid) for eid in hand)
        tied = [eid for eid in hand if state.cost_of(eid) == best]
        return [state.rng.choice(tied)]
    if target == "hand_odd_cost":
        hand = [eid for eid in state.players[owner].hand if state.cost_of(eid) % 2 == 1]
        return [state.rng.choice(hand)] if hand else []
    if target == "opponent_deck_lowest_cost":
        deck = state.players[opponent].deck
        if not deck:
            return []
        best = min(state.cost_of(eid) for eid in deck)
        return [eid for eid in deck if state.cost_of(eid) == best][:1]
    if target == "opponent_deck_random":
        deck = state.players[opponent].deck
        return [state.rng.choice(deck)] if deck else []
    if target == "opponent_deck_top":
        deck = state.players[opponent].deck
        return [deck[0]] if deck else []
    if target == "opponent_hand_highest_cost":
        hand = state.players[opponent].hand
        if not hand:
            return []
        best = max(state.cost_of(eid) for eid in hand)
        return [eid for eid in hand if state.cost_of(eid) == best][:1]
    if target == "opponent_hand_lowest_cost":
        hand = state.players[opponent].hand
        if not hand:
            return []
        best = min(state.cost_of(eid) for eid in hand)
        tied = [eid for eid in hand if state.cost_of(eid) == best]
        return [state.rng.choice(tied)]
    if target == "opponent_play_here":
        if location is None:
            return []
        return list(state.players[opponent].plays_by_location[location])
    if target == "enemy_cards_cost_in":
        costs = set(params.get("costs", ()))
        candidates = [
            eid
            for eid in state.all_board_cards()
            if state.cards[eid].owner == opponent
            and state.declared_cost(eid) in costs
        ]
        return [state.rng.choice(candidates)] if candidates else []
    if target == "your_highest_power_other":
        candidates = [eid for eid in state.all_board_cards() if state.cards[eid].owner == owner and eid != ctx.source_eid]
        if not candidates:
            return []
        best = max(state.card_power(eid) for eid in candidates)
        return [eid for eid in candidates if state.card_power(eid) == best]
    if target == "highest_power_enemy":
        candidates = [
            eid
            for eid in state.all_board_cards()
            if state.cards[eid].owner == opponent and state.cards[eid].revealed
        ]
        if not candidates:
            return []
        best = max(state.card_power(eid) for eid in candidates)
        return [
            state.rng.choice(
                [eid for eid in candidates if state.card_power(eid) == best]
            )
        ]
    if target == "owner_named_card":
        wanted = re.sub(r"[^a-z0-9]+", "", str(params.get("card_def_id", "")).casefold())
        return [
            eid
            for eid, card in state.cards.items()
            if card.owner == owner
            and card.zone in ("board", "hand", "deck")
            and re.sub(r"[^a-z0-9]+", "", card.def_id.casefold()) == wanted
        ]
    raise KeyError(f"unknown target selector: {target}")


# ---------------------------------------------------------------------------
# Effect ops
# ---------------------------------------------------------------------------
def _op_modify_power(state: MatchState, ctx: EffectContext, params: Mapping[str, Any]) -> None:
    amount = int(params.get("amount", 0))
    for eid in _select(state, ctx, str(params.get("target", "self")), params):
        if amount < 0 and state.is_immovable(eid):
            continue
        state.change_power(eid, amount)
    state.invalidate_power()


def _op_phastos_buff_deck(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    for eid in state.players[owner].deck:
        if state.rng.randrange(2) == 0:
            state.cards[eid].cost_delta -= 1
        else:
            state.cards[eid].power_delta += 2
    state.invalidate_power()


def _op_buff_own_ongoing_cards(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    amount = int(params.get("amount", 0))
    for eid in state.all_board_cards():
        spec = state._spec_of(eid)
        if (
            state.cards[eid].owner == owner
            and eid != ctx.source_eid
            and "ongoing" in spec.keywords
        ):
            state.cards[eid].power_delta += amount
    state.invalidate_power()


def _op_buff_last_character_each_player_last_turn(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    amount = int(params.get("amount", 0))
    for player in state.players:
        eid = player.flags.get("previous_last_character_played")
        if eid in state.cards and state.cards[int(eid)].zone == "board":
            state.cards[int(eid)].power_delta += amount
    state.invalidate_power()


def _op_high_evolutionary_unlock(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    evolved = {
        "Wasp": "EvolvedWasp",
        "Shocker": "EvolvedShocker",
        "MistyKnight": "EvolvedMistyKnight",
        "Cyclops": "EvolvedCyclops",
        "TheThing": "EvolvedTheThing",
        "Hulk": "EvolvedHulk",
        "Abomination": "EvolvedAbomination",
    }
    owner = _owner(state, ctx)
    owner_state = state.players[owner]
    for eid in [*owner_state.hand, *owner_state.deck]:
        card = state.cards[eid]
        replacement = evolved.get(card.def_id)
        if replacement is None:
            continue
        base = state._raw_spec_of(eid)
        if base.triggers or base.statics or base.keywords:
            continue
        card.copied_def_id = replacement


def _op_jane_foster_judge(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    count = int(params.get("count", 4))
    amount = int(params.get("amount", 1))
    passes = 2 if state.is_quickdraw_active(ctx.source_eid) else 1
    for _ in range(passes):
        candidates = [
            eid
            for eid in state.all_board_cards()
            if eid != ctx.source_eid
            and state._spec_of(eid).is_character
        ]
        for eid in state.rng.sample(candidates, min(count, len(candidates))):
            signed = amount if state.cards[eid].owner == owner else -amount
            if signed < 0 and state.is_immovable(eid):
                continue
            state.cards[eid].power_delta += signed
    state.invalidate_power()


def _op_psylocke_quickdraw_hand_cost(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    minimum = 0 if state.is_quickdraw_active(ctx.source_eid) else int(
        params.get("min_cost", 5)
    )
    amount = int(params.get("amount", -1))
    for eid in state.players[owner].hand:
        if state.declared_cost(eid) >= minimum:
            state.cards[eid].cost_delta += amount


def _op_red_hulk_quickdraw_power(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    location = ctx.location
    if location is None:
        return
    enemy_count = len(
        state.players[1 - _owner(state, ctx)].lanes[location]
    )
    amount = int(params.get("amount", 1))
    if not state.is_quickdraw_active(ctx.source_eid):
        amount = -amount
    state.cards[ctx.source_eid].power_delta += amount * enemy_count
    state.invalidate_power()


def _op_red_wolf_quickdraw_self_and_hand(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    amount = int(params.get("amount", 1))
    hand = state.players[owner].hand
    state.cards[ctx.source_eid].power_delta += amount * len(hand)
    if state.is_quickdraw_active(ctx.source_eid):
        for eid in hand:
            state.cards[eid].power_delta += amount
    state.invalidate_power()


def _op_thanos_mark_quickdraw(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    state.players[owner].flags["thanos_infinity_quickdraw"] = True
    state.players[owner].flags.setdefault("loaded_infinity_shots", [])


INFINITY_SHOT_FIRE_ORDER = (
    "SpaceShot",
    "RealityShot",
    "TimeShot",
    "MindShot",
    "PowerShot",
    "SoulShot",
)


def _op_fire_loaded_infinity_shots(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    player = state.players[owner]
    shots = list(player.flags.get("loaded_infinity_shots", ()))
    player.flags["loaded_infinity_shots"] = []
    source = state.cards[ctx.source_eid]
    location = ctx.location
    shot_order = {
        shot: index for index, shot in enumerate(INFINITY_SHOT_FIRE_ORDER)
    }
    for shot in sorted(shots, key=lambda item: shot_order.get(item, 99)):
        state.log.append(
            {
                "event": "infinity_shot_fired",
                "player": owner,
                "shot": shot,
                "turn": state.turn,
                "location": location,
            }
        )
        if shot == "MindShot":
            state.draw(owner, 1, post_staging=True)
        elif shot == "PowerShot":
            source.power_delta += 3
        elif shot == "TimeShot":
            for eid in player.hand:
                state.cards[eid].cost_delta -= 1
        elif shot == "SpaceShot":
            source.power_delta += 1
            source.flags["moveable_turn"] = state.turn + 1
        elif shot == "SoulShot" and location is not None:
            enemies = state.players[1 - owner].lanes[location]
            if enemies:
                weakest = min(state.card_power(eid) for eid in enemies)
                target = next(
                    eid
                    for eid in enemies
                    if state.card_power(eid) == weakest
                )
                state.destroy(target, cause="infinity_shot")
        elif shot == "RealityShot" and location is not None:
            candidates = [
                eid
                for eid in state.players[owner].lanes[location]
                if eid != ctx.source_eid
            ]
            if candidates:
                lowest = min(state.cost_of(eid) for eid in candidates)
                target = next(
                    eid for eid in candidates if state.cost_of(eid) == lowest
                )
                if not state.lane_capacity_reached(owner, location):
                    copied = state.new_card(
                        state.cards[target].def_id,
                        owner,
                        "board",
                        location=location,
                        created=True,
                    )
                    copy_state = state.cards[copied]
                    original = state.cards[target]
                    copy_state.power_delta = original.power_delta
                    copy_state.cost_delta = original.cost_delta
                    copy_state.revealed = True
                    state.players[owner].lanes[location].append(copied)
    state.invalidate_power()


def _op_space_shot(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    card = state.cards[ctx.source_eid]
    card.power_delta += int(params.get("amount", 1))
    card.flags["moveable_turn"] = state.turn + 1
    state.invalidate_power()


def _op_reality_shot(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location
    if location is None:
        return
    candidates = [
        eid
        for eid in state.players[source.owner].lanes[location]
        if eid != ctx.source_eid
    ]
    if not candidates or state.lane_capacity_reached(source.owner, location):
        return
    lowest = min(state.declared_cost(eid) for eid in candidates)
    target = next(
        eid for eid in candidates if state.declared_cost(eid) == lowest
    )
    copied = state.new_card(
        state.cards[target].def_id,
        source.owner,
        "board",
        location=location,
        created=True,
    )
    copy_state = state.cards[copied]
    original = state.cards[target]
    copy_state.power_delta = original.power_delta
    copy_state.cost_delta = original.cost_delta
    copy_state.revealed = True
    state.players[source.owner].lanes[location].append(copied)
    state.invalidate_power()


def _op_soul_shot(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    location = ctx.location
    if location is None:
        return
    enemies = state.players[1 - _owner(state, ctx)].lanes[location]
    if not enemies:
        return
    weakest = min(state.card_power(eid) for eid in enemies)
    target = next(eid for eid in enemies if state.card_power(eid) == weakest)
    state.destroy(target, cause="infinity_shot")


def _op_block_opponent_next_bonus_energy(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    state.players[1 - _owner(state, ctx)].flags[
        "block_next_bonus_energy"
    ] = True


def _op_afflict_random_enemies_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    location = ctx.location
    if location is None:
        return
    candidates = [
        eid
        for eid in state.players[1 - owner].lanes[location]
        if state.cards[eid].revealed
    ]
    count = min(len(candidates), int(params.get("count", 1)))
    amount = int(params.get("amount", -1))
    for eid in state.rng.sample(candidates, count):
        if amount < 0 and state.is_immovable(eid):
            continue
        state.cards[eid].power_delta += amount
    state.invalidate_power()


def _op_afflict_random_enemies_here_per_unspent_energy(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    location = ctx.location
    if location is None:
        return
    candidates = [
        eid
        for eid in state.players[1 - owner].lanes[location]
        if state.cards[eid].revealed
    ]
    count = min(
        len(candidates),
        max(0, state.players[owner].energy) + 1,
    )
    amount = int(params.get("amount", -1))
    for eid in state.rng.sample(candidates, count):
        if amount < 0 and state.is_immovable(eid):
            continue
        state.cards[eid].power_delta += amount
    state.invalidate_power()


def _op_modify_power_per_snap(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    amount = int(params.get("amount", 0)) * state.stake_snaps
    for eid in _select(state, ctx, str(params.get("target", "self")), params):
        state.cards[eid].power_delta += amount
    state.invalidate_power()


def _op_buff_last_character_per_two_card_turn(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    target = next(
        (
            eid
            for eid in reversed(state.players[source.owner].plays_in_order)
            if eid != ctx.source_eid
            and state.cards[eid].zone == "board"
            and state._spec_of(eid).is_character
        ),
        None,
    )
    if target is None:
        return
    plays_by_turn: dict[int, int] = {}
    for entry in state.log:
        if (
            entry.get("event") == "play"
            and entry.get("player") == source.owner
        ):
            turn = int(entry.get("turn", -1))
            plays_by_turn[turn] = plays_by_turn.get(turn, 0) + 1
    count = sum(amount >= 2 for amount in plays_by_turn.values())
    state.cards[target].power_delta += count * int(
        params.get("amount", 0)
    )
    state.invalidate_power()


def _op_gain_next_turn_energy_per_unspent_turn(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    count = sum(
        value > 0
        for value in state.players[owner].ended_unspent_energy
    )
    state.players[owner].flags["energy_next_turn"] = int(
        state.players[owner].flags.get("energy_next_turn", 0)
    ) + count * int(params.get("amount", 0))


def _op_vampire_killmonger_steals_opponent_hand_power(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    killmonger = next(
        (
            eid
            for eid in state.all_board_cards()
            if state.cards[eid].owner == owner
            and state.cards[eid].def_id == "VampireKillmonger"
            and state.is_ability_active(eid)
        ),
        None,
    )
    hand = [
        eid
        for eid in state.players[1 - owner].hand
        if state._spec_of(eid).is_character
    ]
    if killmonger is None or not hand:
        return
    target = state.rng.choice(hand)
    amount = int(params.get("amount", 0))
    state.cards[target].power_delta -= amount
    state.cards[killmonger].power_delta += amount
    state.invalidate_power()


def _op_boost_trigger_card_by_source_power(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    if ctx.trigger_card is None or ctx.trigger_card not in state.cards:
        return
    amount = state.card_power(ctx.source_eid)
    state.cards[ctx.trigger_card].power_delta += amount
    state.invalidate_power()


def _op_multiply_power(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    factor = int(params.get("factor", 2))
    for eid in _select(state, ctx, str(params.get("target", "self")), params):
        card = state.cards[eid]
        current = (
            state.card_power(eid)
            if card.zone == "board" and card.revealed
            else state.registry.card(card.def_id).power + card.power_delta
        )
        state.cards[eid].power_delta += current * (factor - 1)
    state.invalidate_power()


def _op_double_self_once_on_trigger(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    card = state.cards[ctx.source_eid]
    current = (
        state.card_power(ctx.source_eid)
        if card.zone == "board" and card.revealed
        else state._spec_of(ctx.source_eid).power + card.power_delta
    )
    card.power_delta += current
    card.flags["trigger_consumed"] = True
    state.invalidate_power()


def _op_set_power(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    target_power = int(params.get("amount", 0))
    for eid in _select(state, ctx, str(params.get("target", "self")), params):
        card = state.cards[eid]
        current = (
            state.card_power(eid)
            if card.zone == "board" and card.revealed
            else state.registry.card(card.def_id).power + card.power_delta
        )
        state.cards[eid].power_delta += target_power - current
    state.invalidate_power()


def _op_destroy(state: MatchState, ctx: EffectContext, params: Mapping[str, Any]) -> None:
    targets = _select(state, ctx, str(params.get("target", "self")), params)
    max_cost = params.get("max_cost")
    if max_cost is not None:
        targets = [
            eid
            for eid in targets
            if state.declared_cost(eid) <= int(max_cost)
        ]
    max_power = params.get("max_power")
    if max_power is not None:
        targets = [
            eid for eid in targets if state.card_power(eid) <= int(max_power)
        ]
    count = int(params.get("count", len(targets)) or 0)
    for eid in targets[:count] if count else []:
        state.destroy(eid, cause=ctx.event)


def _op_discard_to_destroy_random_enemy(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    if not state.players[owner].hand:
        return
    victim = state.rng.choice(state.players[owner].hand)
    state.discard(victim, cause="gambit")
    enemies = [
        eid
        for eid in state.all_board_cards()
        if state.cards[eid].owner != owner
    ]
    if enemies:
        state.destroy(state.rng.choice(enemies), cause="gambit")


def _op_discard_lowest_character_and_reduce_self(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    candidates = [
        eid
        for eid in state.players[owner].hand
        if state._spec_of(eid).is_character
    ]
    if not candidates:
        return
    power = lambda eid: (
        state._spec_of(eid).power + state.cards[eid].power_delta
    )
    lowest = min(power(eid) for eid in candidates)
    target = state.rng.choice(
        [eid for eid in candidates if power(eid) == lowest]
    )
    lost_power = max(0, power(target))
    if state.discard(target, cause="ghost_first_rider") and lost_power:
        state.cards[ctx.source_eid].power_delta -= lost_power
        state.invalidate_power()


def _op_move_highest_enemy_here_or_destroy(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    opponent = 1 - source.owner
    enemies = list(state.players[opponent].lanes[location])
    if not enemies:
        return
    highest = max(state.card_power(eid) for eid in enemies)
    target = next(eid for eid in enemies if state.card_power(eid) == highest)
    destinations = [
        destination
        for destination in range(BOARD_LOCATIONS)
        if destination != location
        and not state.lane_capacity_reached(opponent, destination)
    ]
    if destinations:
        state.move_card(target, state.rng.choice(destinations))
        return
    if state.destroy(target, cause="cannonball"):
        rock = state.new_card("Rock", opponent, "board", location=location, created=True)
        state.cards[rock].revealed = True
        state.cards[rock].turn_resolved = state.turn
        state.players[opponent].lanes[location].append(rock)


def _op_destroy_other_here(state: MatchState, ctx: EffectContext, params: Mapping[str, Any]) -> None:
    location = ctx.location if ctx.location is not None else state.cards[ctx.source_eid].location
    if location is None:
        return
    owner = _owner(state, ctx)
    victims = [eid for eid in list(state.players[owner].lanes[location]) if eid != ctx.source_eid]
    destroyed = 0
    for eid in victims:
        if state.destroy(eid, cause="destroy_other_here"):
            destroyed += 1
    buff_per = int(params.get("buff_per", 0))
    if buff_per:
        state.cards[ctx.source_eid].power_delta += buff_per * destroyed
        state.invalidate_power()


def _op_destroy_first_other_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    target = next(
        (
            eid
            for eid in state.players[source.owner].lanes[location]
            if eid != ctx.source_eid
        ),
        None,
    )
    if target is not None:
        state.destroy(target, cause="zombie_venom")


def _op_destroy_other_here_and_move_losing(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    gained = 0
    for eid in list(state.players[source.owner].lanes[location]):
        if eid == ctx.source_eid or not state.cards[eid].revealed:
            continue
        if state.destroy(eid, cause="zombie_captain_marvel"):
            gained += int(params.get("amount", 3))
    source.power_delta += gained
    destinations = [
        destination
        for destination in range(BOARD_LOCATIONS)
        if destination != location
        and state.lane_winner(destination) == 1 - source.owner
        and not state.lane_capacity_reached(source.owner, destination)
    ]
    if destinations:
        state.move_card(ctx.source_eid, state.rng.choice(destinations))
    state.invalidate_power()


def _op_destroy_lowest_power_at_other_locations(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    victims: list[int] = []
    for other_location in range(BOARD_LOCATIONS):
        if other_location == location:
            continue
        candidates = list(state.players[owner].lanes[other_location])
        if not candidates:
            continue
        lowest = min(state.card_power(eid) for eid in candidates)
        victims.append(
            state.rng.choice(
                [eid for eid in candidates if state.card_power(eid) == lowest]
            )
        )
    for eid in victims:
        state.destroy(eid, cause="tombstone")


def _op_destroy_random_created_enemy_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    candidates = [
        eid
        for eid in state.players[1 - source.owner].lanes[location]
        if state.cards[eid].revealed
        and state.cards[eid].created_turn is not None
    ]
    if candidates:
        state.destroy(state.rng.choice(candidates), cause="cobra")


def _op_destroy_random_weaker_enemy_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    source_power = state.card_power(ctx.source_eid)
    candidates = [
        eid
        for eid in state.players[1 - source.owner].lanes[location]
        if state.cards[eid].revealed and state.card_power(eid) < source_power
    ]
    if candidates:
        state.destroy(state.rng.choice(candidates), cause="danger")


def _op_silence_random_enemy_character_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    max_cost = int(params.get("max_cost", 3))
    candidates = [
        eid
        for eid in state.players[1 - source.owner].lanes[location]
        if state.cards[eid].revealed
        and state._spec_of(eid).is_character
        and state.declared_cost(eid) <= max_cost
    ]
    if candidates:
        state.cards[state.rng.choice(candidates)].no_ability = True
        state.invalidate_power()


def _front_enemy_cards_here(
    state: MatchState,
    owner: int,
    location: int,
) -> list[int]:
    return sorted(
        (
            eid
            for eid in state.players[1 - owner].lanes[location]
            if state.cards[eid].revealed
            and state.row_of_card(eid) == "front"
        ),
        key=state.slot_index_of,
    )


def _op_silence_first_front_enemy_cards_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    for eid in _front_enemy_cards_here(
        state, source.owner, location
    )[: int(params.get("count", 2))]:
        state.cards[eid].no_ability = True


def _op_steal_all_power_from_random_front_enemy_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    candidates = _front_enemy_cards_here(state, source.owner, location)
    if not candidates:
        return
    target = state.rng.choice(candidates)
    amount = state.card_power(target)
    state.cards[target].power_delta -= amount
    source.power_delta += amount
    _mark_stolen_power(state, ctx.source_eid, amount)
    state.invalidate_power()


def _op_gain_power_of_random_front_enemy_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    candidates = _front_enemy_cards_here(state, source.owner, location)
    if not candidates:
        return
    source.power_delta += state.card_power(
        state.rng.choice(candidates)
    )
    state.invalidate_power()


def _op_afflict_front_row_enemies_all_locations(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    amount = int(params.get("amount", -2))
    for location in range(BOARD_LOCATIONS):
        for eid in state.players[1 - owner].lanes[location]:
            if (
                state.cards[eid].revealed
                and state.row_of_card(eid) == "front"
            ):
                state.cards[eid].power_delta += amount
    state.invalidate_power()


def _op_silence_random_character_in_opponent_hand(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    candidates = [
        eid
        for eid in state.players[1 - owner].hand
        if state._spec_of(eid).is_character
    ]
    if candidates:
        state.cards[state.rng.choice(candidates)].no_ability = True
        state.invalidate_power()


def _op_destroy_highest_here_to_afflict_random_enemy(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    candidates = [
        eid
        for eid in state.players[source.owner].lanes[location]
        if state.cards[eid].revealed
    ]
    if not candidates:
        return
    highest = max(state.card_power(eid) for eid in candidates)
    target = state.rng.choice(
        [eid for eid in candidates if state.card_power(eid) == highest]
    )
    power = max(0, state.card_power(target))
    if not state.destroy(target, cause="fastball_special") or not power:
        return
    enemies = [
        eid
        for eid in state.players[1 - source.owner].lanes[location]
        if state.cards[eid].revealed
    ]
    if enemies:
        enemy = state.rng.choice(enemies)
        if not state.is_immovable(enemy):
            state.cards[enemy].power_delta -= power
            state.invalidate_power()


def _op_discard(state: MatchState, ctx: EffectContext, params: Mapping[str, Any]) -> None:
    targets = _select(state, ctx, str(params.get("target", "hand_rightmost")), params)
    count = int(params.get("count", 1))
    for eid in targets[:count]:
        state.discard(eid, cause="discard")


def _op_move(state: MatchState, ctx: EffectContext, params: Mapping[str, Any]) -> None:
    targets = _select(state, ctx, str(params.get("target", "self")), params)
    for eid in targets:
        card = state.cards[eid]
        if card.zone != "board" or card.location is None:
            continue
        if "location" in params and params["location"] == "self_location":
            destination = ctx.location if ctx.location is not None else state.cards[ctx.source_eid].location
        elif "location" in params and params["location"] == "middle":
            destination = 1
        else:
            destination = card.location + int(params.get("direction", 0))
        if destination is None or not (0 <= destination < BOARD_LOCATIONS):
            continue
        state.move_card(eid, destination)


def _op_add_to_hand(state: MatchState, ctx: EffectContext, params: Mapping[str, Any]) -> None:
    owner = _owner(state, ctx)
    count = int(params.get("count", 1))
    power_delta = int(params.get("power_delta", 0))
    source = str(params.get("source", "card_def"))
    opponent = 1 - owner
    for _ in range(count):
        if source == "card_def":
            new_eid = state.new_card(str(params["card_def_id"]), owner, "hand", created=True)
            state.players[owner].hand.append(new_eid)
            state.cards[new_eid].power_delta += power_delta
        elif source == "deck_top":
            state.draw(owner, 1)
        elif source == "opponent_play_here":
            plays = _select(state, ctx, "opponent_play_here", params)
            if not plays:
                return
            template = state.cards[state.rng.choice(plays)]
            new_eid = state.new_card(template.def_id, owner, "hand", created=True)
            state.players[owner].hand.append(new_eid)
        elif source == "opponent_hand_highest_cost":
            targets = _select(state, ctx, "opponent_hand_highest_cost", params)
            if not targets:
                return
            new_eid = state.new_card(state.cards[targets[0]].def_id, owner, "hand", created=True)
            state.players[owner].hand.append(new_eid)
        elif source == "opponent_deck_random":
            deck = state.players[opponent].deck
            if not deck:
                return
            new_eid = state.new_card(state.cards[state.rng.choice(deck)].def_id, owner, "hand", created=True)
            state.players[owner].hand.append(new_eid)
        elif source == "random_card":
            costs = [int(value) for value in params.get("costs", ())] or [None]
            count = int(params.get("count", 1))
            for cost in costs:
                candidates = [
                    spec
                    for spec in state.registry.cards.values()
                    if not spec.token and (cost is None or spec.cost == cost)
                ]
                if not candidates:
                    continue
                for _ in range(count):
                    spec = state.rng.choice(candidates)
                    new_eid = state.new_card(
                        spec.card_def_id, owner, "hand", created=True
                    )
                    state.players[owner].hand.append(new_eid)
            return
        else:
            raise KeyError(f"unknown add_to_hand source: {source}")


def _op_add_to_deck(state: MatchState, ctx: EffectContext, params: Mapping[str, Any]) -> None:
    owner = _owner(state, ctx)
    count = int(params.get("count", 1))
    for _ in range(count):
        eid = state.new_card(
            str(params["card_def_id"]), owner, "deck", created=True
        )
        deck = state.players[owner].deck
        if params.get("shuffle", True):
            deck.insert(state.rng.randrange(len(deck) + 1), eid)
        else:
            deck.append(eid)


def _op_buff_leftmost_hand(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    if not state.players[owner].hand:
        return
    eid = state.players[owner].hand[0]
    state.cards[eid].power_delta += int(params.get("amount", 0))
    if state.declared_cost(eid) >= 5:
        state.cards[eid].cost_delta -= 1
    state.invalidate_power()


def _op_split_cost_reduction_own_deck(
    state: MatchState,
    ctx: EffectContext,
    params: Mapping[str, Any],
) -> None:
    owner = _owner(state, ctx)
    remaining = max(0, int(params.get("amount", 0)))
    while remaining:
        candidates = [
            eid
            for eid in state.players[owner].deck
            if state.cost_of(eid) > 0
        ]
        if not candidates:
            break
        state.cards[state.rng.choice(candidates)].cost_delta -= 1
        remaining -= 1
def _op_set_power_to_card_in_front(
    state: MatchState,
    ctx: EffectContext,
    params: Mapping[str, Any],
) -> None:
    target = state.card_in_front_of(ctx.source_eid)
    if target is None or not state.cards[target].revealed:
        return
    source = state.cards[ctx.source_eid]
    difference = state.card_power(target) - state.card_power(
        ctx.source_eid
    )
    if difference > 0:
        source.power_delta += difference
        state.invalidate_power()


def _op_copy_highest_cost_on_reveal_and_ongoing(
    state: MatchState,
    ctx: EffectContext,
    params: Mapping[str, Any],
) -> None:
    source = state.cards[ctx.source_eid]
    candidates = [
        eid
        for eid in state.players[source.owner].lanes[0]
        + state.players[source.owner].lanes[1]
        + state.players[source.owner].lanes[2]
        if eid != ctx.source_eid
        and state.cards[eid].revealed
        and not state.cards[eid].no_ability
    ]
    on_reveal = [
        eid
        for eid in candidates
        if state._spec_of(eid).has_keyword("on_reveal")
    ]
    if on_reveal:
        highest = max(state.declared_cost(eid) for eid in on_reveal)
        target = state.rng.choice(
            [eid for eid in on_reveal if state.declared_cost(eid) == highest]
        )
        chain = state.flags.setdefault("_copy_doomsday_chain", set())
        if ctx.source_eid not in chain:
            source.copied_def_id = _effective_def_id(state, target)
            try:
                chain.add(ctx.source_eid)
                run_effects(
                    state,
                    ctx.source_eid,
                    "on_reveal",
                    location=ctx.location,
                    player=source.owner,
                )
            finally:
                chain.discard(ctx.source_eid)
                if not chain:
                    state.flags.pop("_copy_doomsday_chain", None)
                state.invalidate_power()
    ongoing = [
        eid
        for eid in candidates
        if "ongoing" in state._spec_of(eid).keywords
    ]
    if ongoing:
        highest = max(state.declared_cost(eid) for eid in ongoing)
        target = state.rng.choice(
            [
                eid
                for eid in ongoing
                if state.declared_cost(eid) == highest
            ]
        )
        source.copied_def_id = _effective_def_id(state, target)
    state.invalidate_power()


def _op_return_to_hand(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    for eid in _select(state, ctx, str(params.get("target", "self")), params):
        card = state.cards[eid]
        if len(state.players[card.owner].hand) >= 7:
            continue
        if card.zone == "board" and card.location is not None:
            state.players[card.owner].lanes[card.location].remove(eid)
        elif card.zone == "destroyed" and eid in state.players[card.owner].destroyed:
            state.players[card.owner].destroyed.remove(eid)
        elif card.zone == "discard" and eid in state.players[card.owner].discard:
            state.players[card.owner].discard.remove(eid)
        elif card.zone == "hand" and eid in state.players[card.owner].hand:
            state.players[card.owner].hand.remove(eid)
        else:
            continue
        card.zone = "hand"
        card.location = None
        state.players[card.owner].hand.append(eid)
        state.invalidate_power()
        state.fire_trigger(
            "on_returned_to_hand",
            card=eid,
            player=card.owner,
        )


def _op_beast_return_other_revealed_here_next_turn_cost(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    amount = int(params.get("amount", 1))
    for eid in list(state.players[source.owner].lanes[location]):
        card = state.cards[eid]
        if (
            eid == ctx.source_eid
            or not card.revealed
            or len(state.players[source.owner].hand) >= 7
        ):
            continue
        state.players[source.owner].lanes[location].remove(eid)
        card.zone = "hand"
        card.location = None
        state.players[source.owner].hand.append(eid)
        card.flags.setdefault("temporary_cost_deltas", []).append(
            {
                "amount": -amount,
                "starts_turn": state.turn + 1,
                "expires_turn": state.turn + 1,
            }
        )
        state.fire_trigger(
            "on_returned_to_hand",
            card=eid,
            player=source.owner,
        )
    state.invalidate_power()


def _op_add_ebony_blade_from_discarded_card(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    if source.flags.get("created_ebony_blade"):
        return
    if ctx.trigger_card is None or ctx.trigger_card not in state.cards:
        return
    if len(state.players[source.owner].hand) >= 7:
        return
    discarded = state.cards[ctx.trigger_card]
    discarded_power = (
        state._spec_of(ctx.trigger_card).power + discarded.power_delta
    )
    eid = state.new_card("EbonyBlade", source.owner, "hand", created=True)
    blade = state.cards[eid]
    blade.power_delta = discarded_power - state._spec_of(eid).power
    state.players[source.owner].hand.append(eid)
    source.flags["created_ebony_blade"] = True
    state.invalidate_power()


def _op_add_random_main_card_to_hand_adjusted(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    if len(state.players[owner].hand) >= 7:
        return
    required_cost = int(params.get("cost", 6))
    candidates = [
        spec
        for spec in state.registry.cards.values()
        if spec.released
        and spec.ranked_legal
        and not spec.token
        and spec.cost == required_cost
    ]
    if not candidates:
        return
    spec = state.rng.choice(candidates)
    eid = state.new_card(spec.card_def_id, owner, "hand", created=True)
    card = state.cards[eid]
    card.cost_delta += int(params.get("cost_delta", 0))
    card.power_delta += int(params.get("power_delta", 0))
    state.players[owner].hand.append(eid)
    state.invalidate_power()


def _op_add_random_character_to_hand(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    if len(state.players[owner].hand) >= HAND_LIMIT:
        return
    candidates = [
        spec
        for spec in state.registry.cards.values()
        if spec.released
        and spec.ranked_legal
        and not spec.token
        and spec.kind == "character"
    ]
    if not candidates:
        return
    spec = state.rng.choice(candidates)
    eid = state.new_card(spec.card_def_id, owner, "hand", created=True)
    state.cards[eid].power_delta += int(params.get("power_delta", 0))
    state.players[owner].hand.append(eid)
    state.invalidate_power()


def _op_add_random_min_cost_with_delayed_discount(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    if len(state.players[owner].hand) >= 7:
        return
    candidates = [
        spec
        for spec in state.registry.cards.values()
        if spec.released
        and spec.ranked_legal
        and not spec.token
        and spec.cost >= int(params.get("min_cost", 4))
    ]
    if not candidates:
        return
    spec = state.rng.choice(candidates)
    eid = state.new_card(spec.card_def_id, owner, "hand", created=True)
    state.players[owner].hand.append(eid)
    source_location = (
        ctx.location
        if ctx.location is not None
        else state.cards[ctx.source_eid].location
    )
    if source_location is None:
        return
    state.flags.setdefault("delayed_card_discounts", []).append(
        {
            "card_eid": eid,
            "owner": owner,
            "location": source_location,
            "due_turn": state.turn + 1,
            "amount": int(params.get("cost_delta", -3)),
        }
    )


def _op_add_named_cards_to_hand(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    for def_id in params.get("card_def_ids", ()):
        if len(state.players[owner].hand) >= 7:
            break
        eid = state.new_card(
            str(def_id), owner, "hand", created=True
        )
        state.players[owner].hand.append(eid)


def _op_add_distinct_random_tokens_to_hand(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    pool = list(params.get("card_def_ids", ()))
    state.rng.shuffle(pool)
    for def_id in pool[: int(params.get("count", 0))]:
        if len(state.players[owner].hand) >= 7:
            break
        eid = state.new_card(
            str(def_id), owner, "hand", created=True
        )
        state.players[owner].hand.append(eid)


def _op_arm_next_played_card_move_to_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    state.flags.setdefault("grapple_watches", []).append(
        {
            "source_eid": ctx.source_eid,
            "owner": source.owner,
            "location": location,
        }
    )


def _op_draw_stones_from_deck(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    stone_ids = {
        "PowerStone",
        "TimeStone",
        "SpaceStone",
        "SoulStone",
        "RealityStone",
        "MindStone",
    }
    deck = state.players[owner].deck
    candidates = [
        eid for eid in deck if state.cards[eid].def_id in stone_ids
    ]
    state.rng.shuffle(candidates)
    for eid in candidates[: int(params.get("count", 0))]:
        if len(state.players[owner].hand) >= 7:
            break
        deck.remove(eid)
        state.cards[eid].zone = "hand"
        state.players[owner].hand.append(eid)
        state.fire_trigger("on_self_drawn", card=eid, player=owner)
        state.fire_trigger("on_any_card_drawn", card=eid, player=owner)


def _op_steal_power_from_trigger_card(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    if ctx.trigger_card is None or ctx.trigger_card not in state.cards:
        return
    source = state.cards[ctx.source_eid]
    target = state.cards[ctx.trigger_card]
    amount = int(params.get("amount", 1))
    target.power_delta -= amount
    source.power_delta += amount
    state.invalidate_power()


def _op_delay_all_cards_played_next_turn_until_game_end(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    state.flags["delay_all_reveals_turn"] = state.turn + 1


def _op_add_random_main_card_from_deck_here_hidden(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None or state.lane_capacity_reached(source.owner, location):
        return
    candidates = [
        eid
        for eid in state.players[source.owner].deck
        if state.declared_cost(eid) <= int(params.get("max_cost", 3))
        and not state._spec_of(eid).token
    ]
    if not candidates:
        return
    eid = state.rng.choice(candidates)
    state.players[source.owner].deck.remove(eid)
    card = state.cards[eid]
    card.zone = "board"
    card.location = location
    card.revealed = False
    card.turn_resolved = None
    card.flags["reveal_at_game_end"] = True
    state.flags.setdefault("game_end_reveal_queue", []).append(eid)
    state.players[source.owner].lanes[location].append(eid)
    state.assign_reveal_order(eid)
    state.invalidate_power()


def grow_zombie_horde(
    state: MatchState,
    owner: int,
    amount: int,
    *,
    origin_eid: int | None = None,
) -> list[int]:
    hordes = [
        eid
        for eid in state.all_board_cards()
        if state.cards[eid].owner == owner
        and state.cards[eid].def_id == "ZombieHorde"
    ]
    if hordes:
        for eid in hordes:
            state.cards[eid].power_delta += amount
        state.invalidate_power()
        return hordes

    origin_location = None
    if origin_eid is not None and origin_eid in state.cards:
        origin_location = state.cards[origin_eid].location
    candidates = [
        location
        for location in range(BOARD_LOCATIONS)
        if not state.lane_capacity_reached(owner, location)
    ]
    if not candidates:
        return []
    if origin_location in candidates:
        location = origin_location
    else:
        location = state.rng.choice(candidates)
    eid = state.new_card(
        "ZombieHorde",
        owner,
        "board",
        location=location,
        created=True,
    )
    card = state.cards[eid]
    card.revealed = True
    card.turn_resolved = state.turn
    card.power_delta += amount
    state.players[owner].lanes[location].append(eid)
    state.invalidate_power()
    return [eid]


def _op_grow_zombie_horde(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    grow_zombie_horde(
        state,
        _owner(state, ctx),
        int(params.get("amount", 0)),
        origin_eid=ctx.source_eid,
    )


def _op_grow_zombie_horde_and_self_by_its_power(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    hordes = grow_zombie_horde(
        state,
        _owner(state, ctx),
        int(params.get("amount", 0)),
        origin_eid=ctx.source_eid,
    )
    if hordes:
        state.cards[ctx.source_eid].power_delta += max(
            state.card_power(eid) for eid in hordes
        )
        state.invalidate_power()


def _op_grow_zombie_horde_per_right_location(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    count = len(state.players[owner].lanes[2])
    grow_zombie_horde(
        state,
        owner,
        count * int(params.get("amount", 1)),
        origin_eid=ctx.source_eid,
    )


def _op_buff_random_created_cards(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    candidates = [
        eid
        for eid in state.all_board_cards()
        if state.cards[eid].owner == owner
        and state.cards[eid].created_turn is not None
    ]
    for eid in state.rng.sample(
        candidates, min(len(candidates), int(params.get("count", 0)))
    ):
        state.cards[eid].power_delta += int(params.get("amount", 1))
    state.invalidate_power()


def _named_owner_card(
    state: MatchState, owner: int, def_id: str
) -> int | None:
    return next(
        (
            eid
            for eid in state.all_board_cards()
            if state.cards[eid].owner == owner
            and state.cards[eid].def_id == def_id
            and state.cards[eid].revealed
        ),
        None,
    )


def _op_double_named_card_power(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    target = _named_owner_card(
        state, _owner(state, ctx), str(params["card_def_id"])
    )
    if target is None:
        return
    state.cards[target].power_delta += state.card_power(target)
    state.invalidate_power()


def _op_add_drone_here_with_named_card_power(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    target = _named_owner_card(
        state, source.owner, str(params["card_def_id"])
    )
    if target is None or location is None:
        return
    if state.lane_capacity_reached(source.owner, location):
        return
    eid = state.new_card(
        "Drone", source.owner, "board", location=location, created=True
    )
    card = state.cards[eid]
    card.revealed = True
    card.turn_resolved = state.turn
    card.power_delta = state.card_power(target) - state._spec_of(eid).power
    state.players[source.owner].lanes[location].append(eid)
    state.invalidate_power()


def _op_move_lowest_enemy_here_to_named_card(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    source_location = (
        ctx.location if ctx.location is not None else source.location
    )
    target = _named_owner_card(
        state, source.owner, str(params["card_def_id"])
    )
    if source_location is None or target is None:
        return
    destination = state.cards[target].location
    if destination is None:
        return
    enemies = [
        eid
        for eid in state.players[1 - source.owner].lanes[source_location]
        if state.cards[eid].revealed
    ]
    if not enemies:
        return
    lowest = min(state.card_power(eid) for eid in enemies)
    candidate = next(
        eid for eid in enemies if state.card_power(eid) == lowest
    )
    if not state.lane_capacity_reached(
        state.cards[candidate].owner, destination
    ):
        state.move_card(candidate, destination)


def _op_zombie_horde_steals_random_power_from_opponent_hand(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    hordes = grow_zombie_horde(
        state, owner, 0, origin_eid=ctx.source_eid
    )
    hand = [
        eid
        for eid in state.players[1 - owner].hand
        if state._spec_of(eid).is_character
    ]
    if not hordes or not hand:
        return
    amount = int(params.get("amount", 1))
    target = state.rng.choice(hand)
    state.cards[target].power_delta -= amount
    for eid in hordes:
        state.cards[eid].power_delta += amount
    state.invalidate_power()


def _op_trigger_this_location_effect(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    location = ctx.location
    if location is None:
        location = state.cards[ctx.source_eid].location
    if location is None:
        return
    from snapbot.engine.rules import apply_location_reveal

    apply_location_reveal(state, location)


def _op_silence_locations_through_next_turn(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    state.flags["locations_silenced_until_turn"] = state.turn + 1
    state.invalidate_power()


def _op_weapon_x_wolverine_rage(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    amount = int(source.flags.get("weapon_x_rage_amount", 1))
    count = int(source.flags.get("weapon_x_rage_count", 0)) + 1
    source.power_delta += amount
    source.flags["weapon_x_rage_count"] = count
    if count % 3 == 0:
        source.flags["weapon_x_rage_amount"] = amount + 1
    state.invalidate_power()


def _op_blink_swap_last_played_with_deck_cost_at_least(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    previous_eid = next(
        (
            eid
            for eid in reversed(state.players[source.owner].plays_in_order)
            if eid != ctx.source_eid
        ),
        None,
    )
    if previous_eid is None:
        return
    previous = state.cards[previous_eid]
    if (
        previous.zone != "board"
        or previous.location is None
        or previous.owner != source.owner
    ):
        return
    minimum_cost = state.declared_cost(previous_eid)
    deck = state.players[source.owner].deck
    candidates = [
        eid for eid in deck if state.cost_of(eid) >= minimum_cost
    ]
    if not candidates:
        return
    replacement_eid = state.rng.choice(candidates)
    location = previous.location
    state.players[source.owner].lanes[location].remove(previous_eid)
    previous.zone = "deck"
    previous.location = None
    deck.append(previous_eid)
    deck.remove(replacement_eid)
    replacement = state.cards[replacement_eid]
    replacement.zone = "board"
    replacement.location = location
    replacement.revealed = True
    replacement.turn_resolved = state.turn
    state.players[source.owner].lanes[location].append(replacement_eid)
    state.assign_reveal_order(replacement_eid)
    state.rng.shuffle(deck)
    state.invalidate_power()


def _op_steal_random_power_from_opponent_hand(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    hand = [
        eid
        for eid in state.players[1 - source.owner].hand
        if state._spec_of(eid).is_character
    ]
    if not hand:
        return
    hits: dict[int, int] = {}
    for _ in range(int(params.get("amount", 0))):
        target = state.rng.choice(hand)
        hits[target] = hits.get(target, 0) + 1
    for eid, amount in hits.items():
        state.cards[eid].power_delta -= amount
        source.power_delta += amount
    state.invalidate_power()


def _op_return_with_doubled_power(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    eid = ctx.source_eid
    card = state.cards[eid]
    base = state.registry.card(card.def_id).power
    current = base + card.power_delta
    card.power_delta = current * 2 - base
    _op_return_to_hand(state, ctx, {"target": "self"})


def _op_return_with_zero_cost(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    eid = ctx.source_eid
    card = state.cards[eid]
    base = state.registry.card(card.def_id).cost
    card.cost_delta = -base
    _op_return_to_hand(state, ctx, {"target": "self"})


def _op_return_with_bonus_power(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    state.cards[ctx.source_eid].power_delta += int(params.get("amount", 0))
    _op_return_to_hand(state, ctx, {"target": "self"})


def _op_return_other_here_buff_per_returned(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    targets = [
        eid
        for eid in list(state.players[source.owner].lanes[location])
        if eid != ctx.source_eid
    ]
    returned = 0
    for eid in targets:
        card = state.cards[eid]
        state.players[card.owner].lanes[location].remove(eid)
        card.zone = "hand"
        card.location = None
        state.players[card.owner].hand.append(eid)
        returned += 1
    source.power_delta += returned * int(params.get("amount", 0))
    state.invalidate_power()


def _op_return_with_cost_delta(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    state.cards[ctx.source_eid].cost_delta += int(params.get("amount", 0))
    _op_return_to_hand(state, ctx, {"target": "self"})


def _op_return_and_buff_self_and_random_play(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    amount = int(params.get("amount", 0))
    _op_return_to_hand(state, ctx, {"target": "self"})
    state.cards[ctx.source_eid].power_delta += amount
    candidates = [
        eid
        for eid in state.all_board_cards()
        if state.cards[eid].owner == owner and eid != ctx.source_eid
    ]
    if candidates:
        state.cards[state.rng.choice(candidates)].power_delta += amount
    state.invalidate_power()


def _op_add_zero_cost_copies(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    count = int(params.get("count", 1))
    for _ in range(count):
        eid = state.new_card(source.def_id, source.owner, "hand", created=True)
        state.cards[eid].cost_delta = -state.registry.card(source.def_id).cost
        state.players[source.owner].hand.append(eid)


def _op_draw_or_buff_if_losing_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    if source.location is not None and state.lane_winner(source.location) == source.owner:
        state.draw(source.owner, int(params.get("count", 1)))
    else:
        source.power_delta += int(params.get("amount", 0))
        state.invalidate_power()


def _op_add_copy_to_other_locations(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    owner = source.owner
    origin = ctx.location
    for location in range(BOARD_LOCATIONS):
        if location == origin or state.lane_capacity_reached(owner, location):
            continue
        eid = state.new_card(source.def_id, owner, "board", location=location, created=True)
        created = state.cards[eid]
        created.revealed = True
        created.turn_resolved = state.turn
        state.players[owner].lanes[location].append(eid)
    state.invalidate_power()


def _op_destroy_other_locations(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    for eid in list(state.players[source.owner].lanes[0] + state.players[source.owner].lanes[1] + state.players[source.owner].lanes[2]):
        if state.cards[eid].location != source.location:
            state.destroy(eid, cause="other_locations")


def _op_destroy_other_locations_entities(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if (
        location is None
        or state.lane_winner(location) != source.owner
        or len(state.players[source.owner].lanes[location]) != 1
    ):
        return
    for target in range(BOARD_LOCATIONS):
        if target == location:
            continue
        for owner in range(2):
            for eid in list(state.players[owner].lanes[target]):
                state.destroy(eid, cause="location_destroyed")
        state.locations[target] = type(state.locations[target])(
            def_id="Ruins",
            revealed=True,
            replaced_turn=state.turn,
        )
    state.invalidate_power()


def _op_destroy_other_here_and_gain_power(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    if source.location is None:
        return
    gained = 0
    for eid in list(state.players[source.owner].lanes[source.location]):
        if eid == ctx.source_eid:
            continue
        gained += state.card_power(eid)
        state.destroy(eid, cause="consume")
    source.power_delta += gained
    state.invalidate_power()


def _op_draw(state: MatchState, ctx: EffectContext, params: Mapping[str, Any]) -> None:
    owner = _owner(state, ctx)
    count = int(params.get("count", 1))
    if params.get("recipient") == "opponent":
        state.draw(1 - owner, count)
    elif params.get("both_players"):
        state.draw(0, count)
        state.draw(1, count)
    else:
        state.draw(owner, count)


def _op_draw_named_card_from_deck(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    state.draw(
        _owner(state, ctx),
        1,
        forced_def_id=str(params["card_def_id"]),
    )


def _op_draw_random_created_card(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    candidates = [
        eid
        for eid in state.players[owner].deck
        if state.cards[eid].created_turn is not None
    ]
    if not candidates:
        return
    eid = state.rng.choice(candidates)
    state.players[owner].deck.remove(eid)
    card = state.cards[eid]
    card.zone = "hand"
    state.players[owner].hand.append(eid)
    for location in range(BOARD_LOCATIONS):
        if not state.locations[location].revealed:
            continue
        power_effect = state.location_effect(location, "location_draw_power")
        if power_effect:
            card.power_delta += int(power_effect.get("amount", 0))
        cost_effect = state.location_effect(location, "location_draw_cost_delta")
        if cost_effect:
            card.cost_delta += int(cost_effect.get("amount", 0))
    state.fire_trigger("on_self_drawn", card=eid, player=owner)
    state.fire_trigger("on_any_card_drawn", card=eid, player=owner)


def _op_draw_all_cost_eq(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    required_cost = int(params.get("cost", 0))
    targets = [
        eid
        for eid in list(state.players[owner].deck)
        if state.cost_of(eid) == required_cost
    ]
    for eid in targets:
        state.players[owner].deck.remove(eid)
        state.cards[eid].zone = "hand"
        state.players[owner].hand.append(eid)


def _op_draw_card_min_power(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    deck = state.players[owner].deck
    if len(state.players[owner].hand) >= HAND_LIMIT:
        return
    minimum = int(params.get("min_power", 10))
    target = next(
        (
            eid
            for eid in deck
            if state._spec_of(eid).power + state.cards[eid].power_delta >= minimum
        ),
        None,
    )
    if target is None:
        return
    deck.remove(target)
    state.cards[target].zone = "hand"
    state.players[owner].hand.append(target)
    state.fire_trigger("on_self_drawn", card=target, player=owner)
    state.fire_trigger("on_any_card_drawn", card=target, player=owner)


def _draw_matching_card(
    state: MatchState,
    owner: int,
    predicate,
) -> int | None:
    deck = state.players[owner].deck
    target = next((eid for eid in deck if predicate(eid)), None)
    if target is None:
        return None
    deck.remove(target)
    state.cards[target].zone = "hand"
    state.players[owner].hand.append(target)
    state.fire_trigger("on_self_drawn", card=target, player=owner)
    state.fire_trigger("on_any_card_drawn", card=target, player=owner)
    return target


def _op_location_draw_on_reveal_each(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    for owner in range(2):
        _draw_matching_card(
            state,
            owner,
            lambda eid: state._spec_of(eid).has_keyword("on_reveal"),
        )


def _op_knights_vow_hand_adjust(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    hand = [
        eid
        for eid in state.players[owner].hand
        if state._spec_of(eid).is_character
    ]
    high = max(
        (eid for eid in hand if state.declared_cost(eid) >= 4),
        key=state.declared_cost,
        default=None,
    )
    low = max(
        (eid for eid in hand if state.declared_cost(eid) <= 3),
        key=state.declared_cost,
        default=None,
    )
    if high is not None:
        state.cards[high].cost_delta += int(params.get("cost_delta", -1))
    if low is not None:
        state.cards[low].power_delta += int(params.get("power", 3))
    state.invalidate_power()


def _op_gain_energy(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    amount = int(params.get("amount", 1))
    state.players[owner].energy += amount
    state.players[owner].max_energy += amount


def _op_discard_fixed_for_energy(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    hand = list(state.players[owner].hand)
    required = int(params.get("count", 2))
    if len(hand) < required:
        return
    state.rng.shuffle(hand)
    discarded = 0
    for eid in hand[:required]:
        discarded += int(state.discard(eid, cause="corvus_glaive"))
    if discarded == required:
        amount = int(params.get("energy", 1))
        state.players[owner].energy += amount
        state.players[owner].max_energy += amount


def _op_gain_energy_next_turn(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    players = (0, 1) if params.get("both_players") else (_owner(state, ctx),)
    for owner in players:
        player = state.players[owner]
        player.flags["energy_next_turn"] = (
            int(player.flags.get("energy_next_turn", 0)) + int(params.get("amount", 1))
        )


def _op_set_max_energy_to_self_power(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    player = state.players[owner]
    target = max(0, state.card_power(ctx.source_eid))
    player.max_energy = target
    player.energy = min(player.energy, target)


def _op_lose_max_energy(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    player = state.players[_owner(state, ctx)]
    amount = int(params.get("amount", 1))
    player.max_energy = max(0, player.max_energy - amount)
    player.energy = min(player.energy, player.max_energy)


def _op_steal_energy(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    opponent = state.players[1 - owner]
    amount = min(int(params.get("amount", 1)), max(0, opponent.energy))
    opponent.energy -= amount
    state.players[owner].energy += amount


def _op_switch_sides(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    card = state.cards[ctx.source_eid]
    if card.zone != "board" or card.location is None:
        return
    old_owner = card.owner
    new_owner = 1 - old_owner
    if state.lane_capacity_reached(new_owner, card.location):
        return
    state.players[old_owner].lanes[card.location].remove(ctx.source_eid)
    state.players[new_owner].lanes[card.location].append(ctx.source_eid)
    card.owner = new_owner
    state.invalidate_power()


def _op_switch_lowest_power_other_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    candidates = [
        eid
        for eid in state.players[source.owner].lanes[location]
        if eid != ctx.source_eid
    ]
    if not candidates:
        return
    lowest = min(state.card_power(eid) for eid in candidates)
    target = state.rng.choice(
        [eid for eid in candidates if state.card_power(eid) == lowest]
    )
    opponent = 1 - source.owner
    if state.lane_capacity_reached(opponent, location):
        return
    state.players[source.owner].lanes[location].remove(target)
    state.players[opponent].lanes[location].append(target)
    state.cards[target].owner = opponent
    state.invalidate_power()


def _op_switch_negative_cards_or_destroy(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    for eid in list(
        state.players[owner].lanes[0]
        + state.players[owner].lanes[1]
        + state.players[owner].lanes[2]
    ):
        card = state.cards[eid]
        if state.card_power(eid) >= 0 or card.location is None:
            continue
        if state.lane_capacity_reached(1 - owner, card.location):
            state.destroy(eid, cause="annihilus")
            continue
        state.players[owner].lanes[card.location].remove(eid)
        card.owner = 1 - owner
        state.players[card.owner].lanes[card.location].append(eid)
    state.invalidate_power()


def _op_destroy_self_if_full_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    card = state.cards[ctx.source_eid]
    if card.location is not None and state.lane_capacity_reached(card.owner, card.location):
        state.destroy(ctx.source_eid, cause="full_here")


def _op_request_choice(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    candidates = _select(state, ctx, str(params.get("target", "your_hand")), params)
    operation = str(params.get("operation") or "")
    if not candidates or operation not in {"discard", "destroy", "move", "buff"}:
        return
    state.request_choice(
        player=owner,
        op=operation,
        candidates=candidates,
        prompt=str(params.get("prompt") or "Choose a card"),
        allow_skip=bool(params.get("allow_skip", False)),
        location=ctx.location,
        params=params,
    )


def _op_follow_moved_card(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    if ctx.moved is None or int(ctx.moved) == ctx.source_eid or ctx.location is None:
        return
    source = state.cards[ctx.source_eid]
    if source.flags.get("followed_turn") == state.turn:
        return
    if state.move_card(ctx.source_eid, ctx.location):
        source.flags["followed_turn"] = state.turn
        source.power_delta += int(params.get("amount", 2))
        state.invalidate_power()


def _op_buff_and_return_last_moved(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    flags = state.players[owner].flags
    eid = flags.get("last_moved_eid")
    previous = flags.get("last_move_from")
    if (
        eid is None
        or eid not in state.cards
        or previous is None
        or state.cards[eid].zone != "board"
    ):
        return
    state.cards[eid].power_delta += int(params.get("amount", 1))
    state.move_card(eid, int(previous))
    state.invalidate_power()


def _op_move_other_here_right(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    location = ctx.location if ctx.location is not None else state.cards[ctx.source_eid].location
    if location is None:
        return
    owner = _owner(state, ctx)
    moved = 0
    for eid in list(state.players[owner].lanes[location]):
        if eid == ctx.source_eid:
            continue
        if location + 1 < BOARD_LOCATIONS and state.move_card(eid, location + 1):
            moved += 1
    amount = int(params.get("amount_per_moved", 0)) * moved
    if amount:
        state.cards[ctx.source_eid].power_delta += amount
        state.invalidate_power()


def _op_move_enemy_played_here_away(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    location = ctx.location if ctx.location is not None else state.cards[ctx.source_eid].location
    if location is None:
        return
    owner = _owner(state, ctx)
    opponent = 1 - owner
    for eid in list(state.players[opponent].plays_by_location[location]):
        card = state.cards[eid]
        destinations = [
            target
            for target in range(BOARD_LOCATIONS)
            if target != location and not state.lane_capacity_reached(opponent, target)
        ]
        if not destinations:
            continue
        state.move_card(eid, state.rng.choice(destinations))


def _op_move_with_random_enemy(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    enemies = [
        eid
        for eid in state.players[1 - source.owner].lanes[location]
        if state.cards[eid].revealed
    ]
    enemy = state.rng.choice(enemies) if enemies else None
    destinations = [
        destination
        for destination in range(BOARD_LOCATIONS)
        if destination != location
        and not state.lane_capacity_reached(source.owner, destination)
    ]
    combined = [
        destination
        for destination in destinations
        if enemy is None
        or not state.lane_capacity_reached(
            state.cards[enemy].owner, destination
        )
    ]
    candidates = combined or destinations
    if not candidates:
        return
    destination = state.rng.choice(candidates)
    if not state.move_card(ctx.source_eid, destination):
        return
    if enemy is not None:
        state.move_card(enemy, destination)


def _op_move_last_opponent_played_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    if source.location is None:
        return
    opponent = 1 - source.owner
    played = state.players[opponent].plays_in_order
    if not played:
        return
    target = played[-1]
    card = state.cards[target]
    if card.zone != "board" or card.location is None:
        return
    if card.location == source.location:
        return
    if state.lane_capacity_reached(opponent, source.location):
        return
    state.move_card(target, source.location)


def _op_grant_moveable(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owners = (0, 1) if params.get("both_players") else (_owner(state, ctx),)
    location = ctx.location if ctx.location is not None else state.cards[ctx.source_eid].location
    if location is None:
        return
    for owner in owners:
        state.players[owner].flags.setdefault("moveable_grants", []).append(
            {
                "destination": location,
                "starts_turn": state.turn + 1,
                "expires_turn": state.turn + int(params.get("turns", 1)),
                "amount": int(params.get("amount", 1)),
            }
        )


def _op_grant_moveable_here_next_turn(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    location = (
        ctx.location
        if ctx.location is not None
        else state.cards[ctx.source_eid].location
    )
    if location is None:
        return
    for owner in (0, 1):
        for eid in state.players[owner].lanes[location]:
            state.cards[eid].flags["moveable_turn"] = state.turn + 1


def _op_add_to_another_location(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    source_location = ctx.location if ctx.location is not None else state.cards[ctx.source_eid].location
    candidates = [
        location
        for location in range(BOARD_LOCATIONS)
        if location != source_location and not state.lane_capacity_reached(owner, location)
    ]
    if not candidates:
        return
    location = state.rng.choice(candidates)
    eid = state.new_card(
        str(params["card_def_id"]), owner, "board", location=location, created=True
    )
    created = state.cards[eid]
    created.revealed = True
    created.turn_resolved = state.turn
    state.players[owner].lanes[location].append(eid)
    state.invalidate_power()


def _op_add_random_character_to_each_location(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    cost = int(params.get("cost", 1))
    candidates = [
        spec
        for spec in state.registry.cards.values()
        if spec.kind == "character" and not spec.token and spec.cost == cost
    ]
    if not candidates:
        return
    for location in range(BOARD_LOCATIONS):
        if state.lane_capacity_reached(owner, location):
            continue
        spec = state.rng.choice(candidates)
        eid = state.new_card(
            spec.card_def_id, owner, "board", location=location, created=True
        )
        created = state.cards[eid]
        created.revealed = True
        created.turn_resolved = state.turn
        state.players[owner].lanes[location].append(eid)
    state.invalidate_power()


def _op_askanison_spawn_one_cost_card_at_another_location(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    source_location = (
        ctx.location if ctx.location is not None else source.location
    )
    candidates = [
        spec
        for spec in state.registry.cards.values()
        if spec.kind == "character"
        and not spec.token
        and spec.cost == int(params.get("base_cost", 1))
    ]
    locations = [
        location
        for location in range(BOARD_LOCATIONS)
        if location != source_location
        and not state.lane_capacity_reached(source.owner, location)
    ]
    if not candidates or not locations:
        return
    location = state.rng.choice(locations)
    spec = state.rng.choice(candidates)
    eid = state.new_card(
        spec.card_def_id, source.owner, "board", location=location, created=True
    )
    assigned_cost = int(
        source.flags.get(
            "askanison_created_cost", int(params.get("base_cost", 1))
        )
    )
    state.cards[eid].cost_delta = assigned_cost - spec.cost
    state.cards[eid].revealed = True
    state.cards[eid].turn_resolved = state.turn
    state.players[source.owner].lanes[location].append(eid)
    state.invalidate_power()


def _op_increment_askanison_created_cost(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    source.flags["askanison_created_cost"] = (
        int(
            source.flags.get(
                "askanison_created_cost", int(params.get("base_cost", 1))
            )
        )
        + 1
    )


def _op_buff_random_card_at_each_other_location(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    source_location = (
        ctx.location if ctx.location is not None else source.location
    )
    amount = int(params.get("amount", 1))
    for location in range(BOARD_LOCATIONS):
        if location == source_location:
            continue
        candidates = [
            eid
            for eid in state.players[source.owner].lanes[location]
            if state.cards[eid].revealed
        ]
        if candidates:
            state.cards[state.rng.choice(candidates)].power_delta += amount
    state.invalidate_power()


def _op_buff_random_card_at_each_location(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    amount = int(params.get("amount", 1))
    for location in range(BOARD_LOCATIONS):
        candidates = [
            eid
            for eid in state.players[owner].lanes[location]
            if state.cards[eid].revealed
        ]
        if candidates:
            state.cards[state.rng.choice(candidates)].power_delta += amount
    state.invalidate_power()


def _op_buff_other_here_and_move_right(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None or location + 1 >= BOARD_LOCATIONS:
        return
    for eid in list(state.players[source.owner].lanes[location]):
        if eid == ctx.source_eid or not state.cards[eid].revealed:
            continue
        state.cards[eid].power_delta += int(params.get("amount", 1))
        state.move_card(eid, location + 1)
    state.invalidate_power()


def _op_buff_other_here_and_hand(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    amount = int(params.get("amount", 1))
    if location is not None:
        for eid in state.players[source.owner].lanes[location]:
            if eid != ctx.source_eid:
                state.cards[eid].power_delta += amount
    for eid in state.players[source.owner].hand:
        state.cards[eid].power_delta += amount
    state.invalidate_power()


def _op_move_self_random(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    if source.location is None:
        return
    destinations = [
        location
        for location in range(BOARD_LOCATIONS)
        if location != source.location and not state.lane_capacity_reached(source.owner, location)
    ]
    if destinations:
        state.move_card(ctx.source_eid, state.rng.choice(destinations))


def _op_move_self_to_trigger_card_and_buff(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    trigger_eid = ctx.trigger_card
    source = state.cards[ctx.source_eid]
    if (
        trigger_eid is None
        or trigger_eid not in state.cards
        or state.cards[trigger_eid].location is None
        or state.cards[trigger_eid].location == source.location
    ):
        return
    destination = state.cards[trigger_eid].location
    if state.move_card(ctx.source_eid, destination):
        source.power_delta += int(params.get("amount", 0))
        state.invalidate_power()


def _op_move_trigger_card_to_other_location(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    trigger_eid = ctx.trigger_card
    if trigger_eid is None or trigger_eid not in state.cards:
        return
    card = state.cards[trigger_eid]
    if card.location is None:
        return
    destinations = [
        location
        for location in range(BOARD_LOCATIONS)
        if location != card.location
        and not state.lane_capacity_reached(card.owner, location)
    ]
    if destinations:
        state.move_card(trigger_eid, state.rng.choice(destinations))


def _op_move_moved_card_random_once_per_turn(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    moved_eid = ctx.moved
    if moved_eid is None or moved_eid not in state.cards:
        return
    source.flags["hercules_last_turn"] = state.turn
    moved = state.cards[moved_eid]
    if moved.location is None:
        return
    destinations = [
        location
        for location in range(BOARD_LOCATIONS)
        if location != moved.location
        and not state.lane_capacity_reached(moved.owner, location)
    ]
    if destinations:
        state.move_card(moved_eid, state.rng.choice(destinations))


def _op_put_random_hand_card_into_old_location(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    if source.flags.get("redwing_used"):
        return
    old_location = ctx.old_location
    hand = state.players[source.owner].hand
    if (
        old_location is None
        or not hand
        or state.lane_capacity_reached(source.owner, old_location)
    ):
        return
    source.flags["redwing_used"] = True
    eid = state.rng.choice(hand)
    hand.remove(eid)
    card = state.cards[eid]
    card.zone = "board"
    card.location = old_location
    card.revealed = False
    card.turn_resolved = None
    state.players[source.owner].lanes[old_location].append(eid)
    state.assign_reveal_order(eid)
    state.invalidate_power()


def _op_buff_random_other_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    if source.location is None:
        return
    candidates = [
        eid
        for eid in state.players[source.owner].lanes[source.location]
        if eid != ctx.source_eid
    ]
    if candidates:
        state.cards[state.rng.choice(candidates)].power_delta += int(params.get("amount", 0))
        state.invalidate_power()


def _op_modify_and_move_highest_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    if source.location is None:
        return
    candidates = list(state.players[source.owner].lanes[source.location])
    if not candidates:
        return
    highest = max(state.card_power(eid) for eid in candidates)
    target = next(eid for eid in candidates if state.card_power(eid) == highest)
    state.cards[target].power_delta += int(params.get("amount", 0))
    state.invalidate_power()
    if source.location + 1 < BOARD_LOCATIONS:
        state.move_card(target, source.location + 1)


def _op_modify_power_per_other_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    if source.location is None:
        return
    count = max(0, len(state.players[source.owner].lanes[source.location]) - 1)
    source.power_delta += int(params.get("amount", 0)) * count
    state.invalidate_power()


def _op_modify_power_per_unspent_energy(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    source.power_delta += max(0, state.players[source.owner].energy)
    state.invalidate_power()


def _op_modify_power_per_enemy_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    opponent = state.players[1 - source.owner]
    source.power_delta += len(opponent.lanes[location]) * int(
        params.get("amount", 0)
    )
    state.invalidate_power()


def _op_afflict_random_enemy_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    opponent = 1 - source.owner
    candidates = list(state.players[opponent].lanes[location])
    if candidates:
        state.cards[state.rng.choice(candidates)].power_delta += int(
            params.get("amount", 0)
        )
        state.invalidate_power()


def _op_afflict_random_enemy_here_and_move_right(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    enemies = [
        eid
        for eid in state.players[1 - source.owner].lanes[location]
        if state.cards[eid].revealed
    ]
    if not enemies:
        return
    target = state.rng.choice(enemies)
    state.cards[target].power_delta += int(params.get("amount", -1))
    state.invalidate_power()
    if location + 1 < BOARD_LOCATIONS:
        state.move_card(target, location + 1)


def _op_afflict_random_enemy_here_equal_self_power(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    enemies = [
        eid
        for eid in state.players[1 - source.owner].lanes[location]
        if state.cards[eid].revealed
    ]
    amount = max(0, state.card_power(ctx.source_eid))
    if enemies and amount:
        target = state.rng.choice(enemies)
        if not state.is_immovable(target):
            state.cards[target].power_delta -= amount
            state.invalidate_power()


def _op_afflict_highest_cost_enemy(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    enemies = [
        eid
        for eid in state.all_board_cards()
        if state.cards[eid].owner != owner and state.cards[eid].revealed
    ]
    if not enemies:
        return
    highest = max(state.declared_cost(eid) for eid in enemies)
    target = state.rng.choice(
        [eid for eid in enemies if state.declared_cost(eid) == highest]
    )
    amount = int(params.get("amount", -1))
    if amount < 0 and state.is_immovable(target):
        return
    state.cards[target].power_delta += amount
    state.invalidate_power()


def _op_steal_from_random_enemy_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    enemies = [
        eid
        for eid in state.players[1 - source.owner].lanes[location]
        if state.cards[eid].revealed
    ]
    if not enemies:
        return
    target = state.rng.choice(enemies)
    stolen = min(int(params.get("amount", 1)), max(0, state.card_power(target)))
    state.cards[target].power_delta -= stolen
    source.power_delta += stolen
    _mark_stolen_power(state, ctx.source_eid, stolen)
    state.invalidate_power()


def _op_steal_power_from_highest_enemy_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    opponent = 1 - source.owner
    candidates = list(state.players[opponent].lanes[location])
    if not candidates:
        return
    highest = max(state.card_power(eid) for eid in candidates)
    target = next(eid for eid in candidates if state.card_power(eid) == highest)
    amount = min(int(params.get("amount", 0)), max(0, highest))
    state.cards[target].power_delta -= amount
    source.power_delta += amount
    _mark_stolen_power(state, ctx.source_eid, amount)
    state.invalidate_power()


def _op_afflict_moved_enemy(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    if ctx.moved is None:
        return
    moved = state.cards[ctx.moved]
    if moved.owner == state.cards[ctx.source_eid].owner:
        return
    moved.power_delta += int(params.get("amount", 0))
    state.invalidate_power()


def _op_steal_power_from_moved_card(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    moved_eid = ctx.moved
    if moved_eid is None or moved_eid not in state.cards:
        return
    source = state.cards[ctx.source_eid]
    source.flags["scream_last_turn"] = state.turn
    moved = state.cards[moved_eid]
    stolen = min(int(params.get("amount", 1)), max(0, state.card_power(moved_eid)))
    moved.power_delta -= stolen
    source.power_delta += stolen
    _mark_stolen_power(state, ctx.source_eid, stolen)
    state.invalidate_power()


def _op_invert_lowest_power_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    location = ctx.location if ctx.location is not None else state.cards[ctx.source_eid].location
    if location is None:
        return
    candidates = [
        eid
        for eid in state.players[0].lanes[location]
        + state.players[1].lanes[location]
        if state.cards[eid].revealed
        and state._spec_of(eid).is_character
    ]
    if not candidates:
        return
    lowest = min(state.card_power(eid) for eid in candidates)
    for eid in candidates:
        if state.card_power(eid) != lowest:
            continue
        current = state.card_power(eid)
        state.cards[eid].power_delta -= current * 2
    state.invalidate_power()


def _op_buff_self_for_distinct_power_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    powers = {
        state.card_power(eid)
        for eid in state.players[0].lanes[location]
        + state.players[1].lanes[location]
        if eid != ctx.source_eid and state.cards[eid].revealed
    }
    source.power_delta += len(powers) * int(params.get("amount", 1))
    state.invalidate_power()


def _op_buff_cards_at_turn_side(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    location = 0 if state.turn % 2 == 1 else BOARD_LOCATIONS - 1
    amount = int(params.get("amount", 1))
    for eid in state.players[owner].lanes[location]:
        if state.cards[eid].revealed:
            state.cards[eid].power_delta += amount
    state.invalidate_power()


def _op_buff_self_per_bonus_energy(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    player = state.players[owner]
    bonus = max(0, player.max_energy - min(6, state.turn))
    state.cards[ctx.source_eid].power_delta += (
        bonus * int(params.get("amount", 1))
    )
    state.invalidate_power()


def _op_gain_energy_if_increased_power_in_play(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    if any(
        state.cards[eid].owner == owner
        and state.cards[eid].revealed
        and state.cards[eid].power_delta > 0
        for eid in state.all_board_cards()
    ):
        state.players[owner].energy += int(params.get("amount", 1))
        state.players[owner].max_energy += int(params.get("amount", 1))


def _op_buff_hand_if_winning_else_move_self(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is not None and state.lane_winner(location) == owner:
        for eid in state.players[owner].hand:
            state.cards[eid].power_delta += int(params.get("amount", 1))
    else:
        _op_move_self_random(state, ctx, params)
    state.invalidate_power()


def _op_reduce_random_hand_cost_per_unspent_energy(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    for _ in range(max(0, state.players[owner].energy)):
        candidates = [
            eid
            for eid in state.players[owner].hand
            if state.cost_of(eid) > 0
        ]
        if not candidates:
            break
        state.cards[state.rng.choice(candidates)].cost_delta -= 1
    state.invalidate_power()


def _op_zero_one_cost_through_next_turn(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    state.players[_owner(state, ctx)].flags["one_cost_zero_until_turn"] = (
        state.turn + 1
    )
    state.invalidate_power()


def _op_buff_self_per_high_cost_here_and_hand(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    minimum = int(params.get("minimum_cost", 5))
    candidates = state.players[source.owner].hand + [
        eid
        for eid in state.players[source.owner].lanes[location]
        if state.cards[eid].revealed
    ]
    count = sum(state.declared_cost(eid) >= minimum for eid in candidates)
    source.power_delta += count * int(params.get("amount", 1))
    state.invalidate_power()


def _op_buff_end_of_turn_cards(state: MatchState, ctx: EffectContext, params: Mapping[str, Any]) -> None:
    owner = _owner(state, ctx)
    amount = int(params.get("amount", 1))
    for eid in state.all_board_cards():
        if (
            state.cards[eid].owner == owner
            and state.cards[eid].revealed
            and state._spec_of(eid).has_keyword("end_of_turn")
        ):
            state.cards[eid].power_delta += amount
    state.invalidate_power()


def _op_activate_other_cards_here_without_consuming(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    chain = state.flags.setdefault("_jocasta_activation_chain", set())
    root_depth = state.flags.setdefault(
        "_jocasta_activation_root_depth",
        state._effect_depth,
    )
    try:
        if ctx.source_eid in chain:
            return
        chain.add(ctx.source_eid)
        for eid in list(state.players[source.owner].lanes[location]):
            if eid in chain or not state.cards[eid].revealed:
                continue
            if any(
                trigger.get("event") == "activate"
                for trigger in state._spec_of(eid).triggers
            ):
                chain.add(eid)
                run_effects(
                    state,
                    eid,
                    "activate",
                    location=location,
                    player=source.owner,
                )
    finally:
        if state._effect_depth <= int(root_depth):
            state.flags.pop("_jocasta_activation_chain", None)
            state.flags.pop("_jocasta_activation_root_depth", None)


def _op_repeat_end_of_turn_this_turn(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    player = state.players[_owner(state, ctx)]
    player.flags["end_of_turn_repeats"] = (
        int(player.flags.get("end_of_turn_repeats", 0))
        + int(params.get("amount", 1))
    )


def _op_buff_random_moveable_hand_if_moved(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    if not any(
        state.cards[eid].owner == owner
        and state.cards[eid].moved_this_turn
        for eid in state.all_board_cards()
    ):
        return
    candidates = [
        eid
        for eid in state.players[owner].hand
        if any(
            static.get("op") == "moveable"
            for static in state._spec_of(eid).statics
        )
    ]
    if candidates:
        target = state.rng.choice(candidates)
        state.cards[target].cost_delta -= int(params.get("cost_amount", 1))
        state.cards[target].power_delta += int(params.get("power_amount", 1))
        state.invalidate_power()


def _op_afflict_other_here_then_destroy_nonpositive(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    cards = (
        state.players[0].lanes[location]
        + state.players[1].lanes[location]
    )
    for eid in list(cards):
        if eid != ctx.source_eid and state.cards[eid].revealed:
            state.cards[eid].power_delta += int(params.get("amount", -1))
    state.invalidate_power()
    for eid in list(cards):
        if (
            eid != ctx.source_eid
            and state.cards[eid].owner == source.owner
            and state.cards[eid].zone == "board"
            and state.card_power(eid) <= 0
        ):
            state.destroy(eid, cause="hellcow_fractured_frontier")


def _op_buff_self_or_double_once_if_full(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if (
        location is not None
        and state.lane_capacity_reached(source.owner, location)
        and not source.flags.get("once_per_game_full_double")
    ):
        source.flags["once_per_game_full_double"] = True
        current = state.card_power(ctx.source_eid)
        source.power_delta += current
    else:
        source.power_delta += int(params.get("amount", 1))
    state.invalidate_power()


def _op_move_self_if_snapped(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    if any(state.turn in player.snapped_turns for player in state.players):
        _op_move_self_random(state, ctx, params)


def _op_reduce_cost_or_buff_random_hand(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    hand = state.players[owner].hand
    if not hand:
        return
    target = state.rng.choice(hand)
    if state.rng.random() < 0.5:
        state.cards[target].cost_delta -= int(params.get("cost_amount", 1))
    else:
        state.cards[target].power_delta += int(params.get("power_amount", 1))
    state.invalidate_power()


def _op_buff_self_and_two_hand_if_highest_power(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    own_cards = [
        eid
        for eid in state.all_board_cards()
        if state.cards[eid].owner == owner
    ]
    all_cards = [
        eid for eid in state.all_board_cards() if state.cards[eid].revealed
    ]
    if not own_cards or not all_cards:
        return
    if max(state.card_power(eid) for eid in own_cards) < max(
        state.card_power(eid) for eid in all_cards
    ):
        return
    amount = int(params.get("amount", 1))
    state.cards[ctx.source_eid].power_delta += amount
    candidates = [
        eid
        for eid in state.players[owner].hand
        if state._spec_of(eid).is_character
    ]
    state.rng.shuffle(candidates)
    for eid in candidates[: int(params.get("count", 2))]:
        state.cards[eid].power_delta += amount
    state.invalidate_power()


def _op_buff_weaker_characters_in_hand(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    threshold = state.card_power(ctx.source_eid)
    amount = int(params.get("amount", 1))
    for eid in state.players[owner].hand:
        if (
            state._spec_of(eid).is_character
            and _hand_card_power(state, eid) < threshold
        ):
            state.cards[eid].power_delta += amount
    state.invalidate_power()


def _op_buff_self_once_full_destroy_weaker_enemy(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    source.power_delta += int(params.get("amount", 1))
    if (
        location is None
        or not state.lane_capacity_reached(source.owner, location)
        or source.flags.get("once_per_game_full_destroy")
    ):
        state.invalidate_power()
        return
    source.flags["once_per_game_full_destroy"] = True
    enemy_power = state.card_power(ctx.source_eid)
    candidates = [
        eid
        for eid in state.players[1 - source.owner].lanes[location]
        if state.cards[eid].revealed and state.card_power(eid) < enemy_power
    ]
    if candidates:
        state.destroy(state.rng.choice(candidates), cause="the_thing")
    state.invalidate_power()


def _op_ares_deck_compare(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    count = int(params.get("count", 3))
    own_total = sum(
        state._spec_of(eid).power + state.cards[eid].power_delta
        for eid in state.players[owner].deck[:count]
    )
    enemy_total = sum(
        state._spec_of(eid).power + state.cards[eid].power_delta
        for eid in state.players[1 - owner].deck[:count]
    )
    if own_total > enemy_total:
        state.cards[ctx.source_eid].power_delta += int(params.get("amount", 0))
        state.invalidate_power()


def _op_steal_from_each_other_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    amount = int(params.get("amount", 0))
    gained = 0
    for eid in (
        state.players[0].lanes[location]
        + state.players[1].lanes[location]
    ):
        if eid == ctx.source_eid:
            continue
        current = max(0, state.card_power(eid))
        stolen = min(amount, current)
        state.cards[eid].power_delta -= stolen
        gained += stolen
    source.power_delta += gained
    _mark_stolen_power(state, ctx.source_eid, gained)
    state.invalidate_power()


def _op_steal_from_first_deck_character_per_winning_location(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    opponent_deck = state.players[1 - source.owner].deck
    target = next(
        (
            eid
            for eid in opponent_deck
            if state._spec_of(eid).is_character
        ),
        None,
    )
    if target is None:
        return
    winning_locations = sum(
        state.lane_winner(location) == source.owner
        for location in range(BOARD_LOCATIONS)
    )
    amount = int(params.get("amount", 1)) * winning_locations
    if amount <= 0:
        return
    target_power = state._spec_of(target).power + state.cards[target].power_delta
    stolen = min(amount, max(0, target_power))
    state.cards[target].power_delta -= stolen
    source.power_delta += stolen
    state.invalidate_power()


def _op_steal_from_random_enemy_here_per_distinct_own_cost(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    distinct_costs = {
        state.declared_cost(eid)
        for eid in state.all_board_cards()
        if state.cards[eid].owner == source.owner and state.cards[eid].revealed
    }
    enemies = [
        eid
        for eid in state.players[1 - source.owner].lanes[location]
        if state.cards[eid].revealed
    ]
    if not enemies:
        return
    amount = int(params.get("amount", 1))
    for _ in distinct_costs:
        target = state.rng.choice(enemies)
        target_power = state.card_power(target)
        stolen = min(amount, max(0, target_power))
        state.cards[target].power_delta -= stolen
        source.power_delta += stolen
    state.invalidate_power()


def _op_power_per_other_played_this_turn(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    count = max(0, state.players[source.owner].cards_played_this_turn - 1)
    source.power_delta += count * int(params.get("amount", 0))
    state.invalidate_power()


def _op_buff_cards_played_this_turn(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    amount = int(params.get("amount", 0))
    for card in state.cards.values():
        if card.owner == source.owner and card.played_this_turn:
            card.power_delta += amount
    state.invalidate_power()


def _op_set_power_to_previous_played(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    plays = state.players[source.owner].plays_in_order
    try:
        index = plays.index(ctx.source_eid)
    except ValueError:
        return
    if index == 0:
        return
    target = plays[index - 1]
    target_power = max(0, state.card_power(target))
    source.power_delta += target_power - (
        state._spec_of(ctx.source_eid).power + source.power_delta
    )
    state.invalidate_power()


def _op_power_per_increased_other(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    count = sum(
        1
        for eid in state.all_board_cards()
        if eid != ctx.source_eid
        and state.cards[eid].owner == source.owner
        and state.cards[eid].power_delta > 0
    )
    source.power_delta += count * int(params.get("amount", 0))
    state.invalidate_power()


def _op_steal_from_opponent_deck_top(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    opponent = 1 - source.owner
    deck = state.players[opponent].deck
    if not deck:
        return
    target = deck[0]
    current = state._spec_of(target).power + state.cards[target].power_delta
    stolen = min(int(params.get("amount", 0)), max(0, current))
    state.cards[target].power_delta -= stolen
    source.power_delta += stolen
    state.invalidate_power()


def _op_steal_power_from_cards(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    amount = int(params.get("amount", 1))
    targets = _select(state, ctx, str(params["target"]), params)
    for eid in targets:
        state.cards[eid].power_delta -= amount
    if targets:
        state.cards[ctx.source_eid].power_delta += amount * len(targets)
        state.invalidate_power()


def _op_set_opponent_deck_top_cost_until(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    deck = state.players[1 - owner].deck
    if not deck:
        return
    state.cards[deck[0]].flags["cost_override"] = {
        "cost": int(params.get("cost", 6)),
        "until_turn": int(params.get("until_turn", 6)),
    }


def _op_copy_deck_top_text(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    deck = state.players[owner].deck
    if not deck:
        return
    state.cards[ctx.source_eid].copied_def_id = _effective_def_id(
        state, deck[0]
    )


def _op_copy_bottom_enemy_deck_text(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    deck = state.players[1 - source.owner].deck
    if not deck:
        return
    target = state.cards[deck[-1]]
    target.revealed = True
    source.copied_def_id = _effective_def_id(state, deck[-1])


def _op_steal_text_random_enemy_activate_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    candidates = [
        eid
        for eid in state.players[1 - source.owner].lanes[location]
        if state.cards[eid].revealed
        and any(
            trigger.get("event") == "activate"
            for trigger in state._spec_of(eid).triggers
        )
    ]
    if not candidates:
        return
    target = state.rng.choice(candidates)
    source.copied_def_id = _effective_def_id(state, target)
    state.cards[target].no_ability = True
    state.invalidate_power()


def _op_copy_random_on_reveal_here_text(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    candidates = [
        eid
        for eid in state.players[source.owner].lanes[location]
        if eid != ctx.source_eid
        and state.cards[eid].revealed
        and state._spec_of(eid).has_keyword("on_reveal")
    ]
    if candidates:
        source.copied_def_id = _effective_def_id(
            state, state.rng.choice(candidates)
        )


def _op_copy_text_same_location_revealed_this_turn(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    candidates = [
        eid
        for eid in state.players[source.owner].lanes[location]
        if eid != ctx.source_eid
        and state.cards[eid].revealed
        and state.cards[eid].turn_resolved == state.turn
    ]
    if candidates:
        source.copied_def_id = _effective_def_id(
            state, state.rng.choice(candidates)
        )


def _op_copy_text_last_played_on_reveal(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    target = _last_played_before_source(state, ctx.source_eid)
    if target is None:
        return
    spec = state._spec_of(target)
    if spec.has_keyword("on_reveal"):
        state.cards[ctx.source_eid].copied_def_id = _effective_def_id(
            state, target
        )


def _op_copy_text_random_on_reveal_hand(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    candidates = [
        eid
        for eid in state.players[owner].hand
        if state._spec_of(eid).has_keyword("on_reveal")
    ]
    if candidates:
        state.cards[ctx.source_eid].copied_def_id = _effective_def_id(
            state, state.rng.choice(candidates)
        )


def _op_copy_text_from_deck_by_unspent_energy(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    required_cost = state.players[owner].energy
    target = next(
        (
            eid
            for eid in state.players[owner].deck
            if state._spec_of(eid).is_character
            and state.declared_cost(eid) == required_cost
        ),
        None,
    )
    if target is not None:
        state.cards[ctx.source_eid].copied_def_id = _effective_def_id(
            state, target
        )
        state.invalidate_power()


def _op_use_highest_cost_on_reveal_in_hand(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    candidates = [
        eid
        for eid in state.players[owner].hand
        if state._spec_of(eid).has_keyword("on_reveal")
    ]
    if not candidates:
        return
    highest = max(state.declared_cost(eid) for eid in candidates)
    target = state.rng.choice(
        [eid for eid in candidates if state.declared_cost(eid) == highest]
    )
    source = state.cards[ctx.source_eid]
    source.copied_def_id = _effective_def_id(state, target)
    try:
        run_effects(
            state,
            ctx.source_eid,
            "on_reveal",
            location=ctx.location,
            player=owner,
        )
    finally:
        source.copied_def_id = None
        state.invalidate_power()


def _op_copy_text_last_played_ongoing(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    target = _last_played_before_source(state, ctx.source_eid)
    if target is None:
        return
    spec = state._spec_of(target)
    if "ongoing" in spec.keywords:
        state.cards[ctx.source_eid].copied_def_id = _effective_def_id(
            state, target
        )


def _op_add_to_opponent_hand(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = 1 - _owner(state, ctx)
    for _ in range(int(params.get("count", 1))):
        if len(state.players[owner].hand) >= 7:
            break
        eid = state.new_card(str(params["card_def_id"]), owner, "hand", created=True)
        state.players[owner].hand.append(eid)


def _op_move_enemy_cost_in_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    costs = {int(value) for value in params.get("costs", ())}
    opponent = 1 - source.owner
    for eid in list(
        state.players[opponent].lanes[0]
        + state.players[opponent].lanes[1]
        + state.players[opponent].lanes[2]
    ):
        if state.declared_cost(eid) not in costs:
            continue
        state.move_card(eid, location)


def _op_buff_alone_cards_other_locations(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    source_location = ctx.location if ctx.location is not None else source.location
    if source_location is None:
        return
    for location in range(BOARD_LOCATIONS):
        if location == source_location:
            continue
        lane = state.players[source.owner].lanes[location]
        if len(lane) == 1:
            state.cards[lane[0]].power_delta += int(params.get("amount", 0))
    state.invalidate_power()


def _op_copy_lowest_cost_other_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    if source.location is None:
        return
    candidates = [
        eid
        for eid in state.players[source.owner].lanes[source.location]
        if eid != ctx.source_eid
    ]
    if not candidates:
        return
    lowest = min(state.cost_of(eid) for eid in candidates)
    target = next(eid for eid in candidates if state.cost_of(eid) == lowest)
    copied = state.new_card(
        state.cards[target].def_id,
        source.owner,
        "hand",
        created=True,
    )
    state.players[source.owner].hand.append(copied)


def _op_copy_source_to_hand(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    copied = state.new_card(source.def_id, source.owner, "hand", created=True)
    state.players[source.owner].hand.append(copied)


def _op_copy_opening_hand_to_hand(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    for def_id in state.players[owner].flags.get(
        "opening_hand_def_ids", ()
    ):
        if len(state.players[owner].hand) >= 7:
            break
        eid = state.new_card(
            str(def_id), owner, "hand", created=True
        )
        state.players[owner].hand.append(eid)


def _op_copy_source_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    if source.location is None or state.lane_capacity_reached(source.owner, source.location):
        return
    copied = state.new_card(
        source.def_id,
        source.owner,
        "board",
        location=source.location,
        created=True,
    )
    created = state.cards[copied]
    created.revealed = True
    created.turn_resolved = state.turn
    state.players[source.owner].lanes[source.location].append(copied)
    state.invalidate_power()


def _op_play_deck_top_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    location = ctx.location if ctx.location is not None else state.cards[ctx.source_eid].location
    deck = state.players[owner].deck
    if location is None or not deck or state.lane_capacity_reached(owner, location):
        return
    eid = deck.pop(0)
    card = state.cards[eid]
    card.zone = "board"
    card.location = location
    state.players[owner].lanes[location].append(eid)
    state.invalidate_power()
    from snapbot.engine.rules import resolve_card_now

    resolve_card_now(state, eid)


def _put_hand_card_on_board(
    state: MatchState,
    eid: int,
    owner: int,
    location: int,
    *,
    revealed: bool = True,
) -> bool:
    if state.lane_capacity_reached(owner, location):
        return False
    state.players[owner].hand.remove(eid)
    card = state.cards[eid]
    card.zone = "board"
    card.location = location
    card.revealed = revealed
    card.turn_resolved = None
    state.players[owner].lanes[location].append(eid)
    if revealed:
        from snapbot.engine.rules import resolve_card_now

        resolve_card_now(state, eid)
    return True


def _op_play_random_hand_card_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    hand = state.players[owner].hand
    location = ctx.location if ctx.location is not None else state.cards[ctx.source_eid].location
    if not hand or location is None:
        return
    _put_hand_card_on_board(state, state.rng.choice(hand), owner, location)
    state.invalidate_power()


def _op_play_random_cost_hand_to_other_locations(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    source_location = ctx.location if ctx.location is not None else state.cards[ctx.source_eid].location
    if source_location is None:
        return
    costs = {int(value) for value in params.get("costs", ())}
    for location in range(BOARD_LOCATIONS):
        if location == source_location or state.lane_capacity_reached(owner, location):
            continue
        candidates = [
            eid
            for eid in state.players[owner].hand
            if state.declared_cost(eid) in costs
        ]
        if not candidates:
            break
        _put_hand_card_on_board(
            state, state.rng.choice(candidates), owner, location
        )
    state.invalidate_power()


def _op_copy_random_deck_to_hand_set(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    deck = state.players[owner].deck
    if not deck or len(state.players[owner].hand) >= 7:
        return
    original = state.cards[state.rng.choice(deck)]
    eid = state.new_card(original.def_id, owner, "hand", created=True)
    copied = state.cards[eid]
    copied.cost_delta = int(params.get("cost", 3)) - state.declared_cost(eid)
    copied.power_delta = int(params.get("power", 4)) - state._spec_of(eid).power
    state.players[owner].hand.append(eid)


def _op_banish_top_deck_reward(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    deck = state.players[source.owner].deck
    if not deck:
        return
    eid = deck.pop(0)
    card = state.cards[eid]
    base_cost = state._spec_of(eid).cost
    card.zone = "removed"
    card.location = None
    if base_cost >= int(params.get("cost", 4)):
        state.players[source.owner].flags["energy_next_turn"] = (
            int(state.players[source.owner].flags.get("energy_next_turn", 0))
            + int(params.get("energy", 2))
        )
    else:
        source.power_delta += int(params.get("power", 4))
    state.invalidate_power()


def _op_copy_lowest_cost_opponent_hand(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    hand = state.players[1 - owner].hand
    if not hand:
        return
    lowest = min(state.cost_of(eid) for eid in hand)
    candidates = [eid for eid in hand if state.cost_of(eid) == lowest]
    source = state.rng.choice(candidates)
    eid = state.new_card(
        state.cards[source].def_id, owner, "hand", created=True
    )
    state.cards[eid].power_delta += int(params.get("amount", 0))
    state.players[owner].hand.append(eid)


def _op_pull_lowest_power_opponent_hand_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    opponent = 1 - owner
    location = ctx.location if ctx.location is not None else state.cards[ctx.source_eid].location
    hand = state.players[opponent].hand
    if (
        location is None
        or not hand
        or state.lane_capacity_reached(opponent, location)
    ):
        return
    lowest = min(
        state._spec_of(eid).power + state.cards[eid].power_delta
        for eid in hand
    )
    candidates = [
        eid
        for eid in hand
        if state._spec_of(eid).power + state.cards[eid].power_delta
        == lowest
    ]
    eid = state.rng.choice(candidates)
    hand.remove(eid)
    card = state.cards[eid]
    card.zone = "board"
    card.location = location
    card.revealed = False
    state.players[opponent].lanes[location].append(eid)
    state.assign_reveal_order(eid)
    state.invalidate_power()


def _op_destroy_other_here_copy_other_locations(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    location = ctx.location if ctx.location is not None else state.cards[ctx.source_eid].location
    if location is None:
        return
    candidates = [
        eid
        for eid in state.players[owner].lanes[location]
        if eid != ctx.source_eid
    ]
    if not candidates:
        return
    target = state.rng.choice(candidates)
    def_id = state.cards[target].def_id
    power_delta = state.cards[target].power_delta
    if not state.destroy(target, cause="arnim_zola"):
        return
    for destination in range(BOARD_LOCATIONS):
        if destination == location or state.lane_capacity_reached(owner, destination):
            continue
        eid = state.new_card(
            def_id, owner, "board", location=destination, created=True
        )
        state.cards[eid].revealed = True
        state.cards[eid].turn_resolved = state.turn
        state.cards[eid].power_delta = power_delta
        state.players[owner].lanes[destination].append(eid)
    state.invalidate_power()


def _op_move_source_random(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    _op_move_self_random(state, ctx, params)


def _op_copy_source_to_opponent_hand(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    opponent = 1 - source.owner
    copied = state.new_card(source.def_id, opponent, "hand", created=True)
    state.players[opponent].hand.append(copied)


def _op_copy_source_other_location(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    if source.location is None:
        return
    candidates = [
        location
        for location in range(BOARD_LOCATIONS)
        if location != source.location and not state.lane_capacity_reached(source.owner, location)
    ]
    if not candidates:
        return
    location = state.rng.choice(candidates)
    copied = state.new_card(
        source.def_id, source.owner, "board", location=location, created=True
    )
    created = state.cards[copied]
    created.revealed = True
    created.turn_resolved = state.turn
    state.players[source.owner].lanes[location].append(copied)


def _op_copy_source_exact_other_location(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    if source.location is None:
        return
    candidates = [
        location
        for location in range(BOARD_LOCATIONS)
        if location != source.location
        and not state.lane_capacity_reached(source.owner, location)
    ]
    if not candidates:
        return
    location = state.rng.choice(candidates)
    copied = state.new_card(
        source.def_id, source.owner, "board", location=location, created=True
    )
    clone = state.cards[copied]
    clone.power_delta = source.power_delta
    clone.cost_delta = source.cost_delta
    clone.no_ability = source.no_ability
    clone.created_turn = state.turn
    clone.revealed = True
    clone.turn_resolved = state.turn
    state.players[source.owner].lanes[location].append(copied)
    state.invalidate_power()


def _op_fill_here_with_copies(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    if source.location is None:
        return
    while not state.lane_capacity_reached(source.owner, source.location):
        _op_copy_source_here(state, ctx, params)


def _op_modify_hand_cost(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    amount = int(params.get("amount", 0))
    for eid in state.players[owner].hand:
        state.cards[eid].cost_delta += amount
    state.invalidate_power()


def _op_modify_cost(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    amount = int(params.get("amount", 0))
    for eid in _select(state, ctx, str(params.get("target", "self")), params):
        if "maximum" in params:
            room = max(
                0,
                int(params["maximum"]) - state.cost_of(eid),
            )
            state.cards[eid].cost_delta += min(amount, room)
        else:
            state.cards[eid].cost_delta += amount
    state.invalidate_power()


def _op_set_cost_and_power(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    for eid in _select(state, ctx, str(params.get("target", "self")), params):
        card = state.cards[eid]
        spec = state._spec_of(eid)
        card.cost_delta = -spec.cost
        card.power_delta = -spec.power
    state.invalidate_power()


def _op_buff_owner_card_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    if source.location is None:
        return
    wanted = str(params.get("card_def_id", ""))
    for eid in state.players[source.owner].lanes[source.location]:
        if state.cards[eid].def_id == wanted:
            state.cards[eid].power_delta += int(params.get("amount", 0))
            state.invalidate_power()
            return


def _op_first_exactly_two_draw(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None or len(state.players[source.owner].lanes[location]) != int(
        params.get("count", 2)
    ):
        return
    key = f"abbey_draw:{location}"
    if state.flags.get(key):
        return
    state.flags[key] = True
    state.draw(source.owner, int(params.get("draw", 1)))


def _op_first_fill_gain_max_energy(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if (
        location is None
        or not state.lane_capacity_reached(source.owner, location)
        or not state.claim_first_fill(location, source.owner)
    ):
        return
    amount = int(params.get("amount", 3))
    state.players[source.owner].max_energy += amount
    state.players[source.owner].energy += amount


def _op_first_fill_add_random_card_cost_zero(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    location = ctx.location if ctx.location is not None else state.cards[ctx.source_eid].location
    if (
        location is None
        or len(state.players[owner].lanes[location]) < LANE_CAPACITY
    ):
        return
    candidates = [
        spec
        for spec in state.registry.cards.values()
        if spec.released
        and spec.ranked_legal
        and not spec.token
        and spec.cost == int(params.get("cost", 6))
    ]
    if not candidates:
        return
    if not state.claim_first_fill(location, owner):
        return
    spec = state.rng.choice(candidates)
    eid = state.new_card(spec.card_def_id, owner, "hand", created=True)
    state.cards[eid].cost_delta = -spec.cost
    state.players[owner].hand.append(eid)


def _op_first_fill_buff_other_locations(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None or not state.lane_capacity_reached(source.owner, location):
        return
    key = f"clubhouse:{location}:{source.owner}"
    if state.flags.get(key):
        return
    state.flags[key] = True
    for target in range(BOARD_LOCATIONS):
        if target == location:
            continue
        for eid in state.players[source.owner].lanes[target]:
            state.cards[eid].power_delta += int(params.get("amount", 1))
    state.invalidate_power()


def _op_buff_random_card_at_each_full_location(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    amount = int(params.get("amount", 1))
    for location in range(BOARD_LOCATIONS):
        if not state.lane_capacity_reached(owner, location):
            continue
        candidates = [
            eid
            for eid in state.players[owner].lanes[location]
            if state.cards[eid].revealed
        ]
        if candidates:
            state.cards[state.rng.choice(candidates)].power_delta += amount
    state.invalidate_power()


def _op_copy_hand(state: MatchState, ctx: EffectContext, params: Mapping[str, Any]) -> None:
    owner = _owner(state, ctx)
    originals = list(state.players[owner].hand)
    available_slots = max(
        0,
        HAND_LIMIT - len(originals),
    )
    for eid in originals[:available_slots]:
        template = state.cards[eid]
        new_eid = state.new_card(template.def_id, owner, "hand", created=True)
        state.players[owner].hand.append(new_eid)


def _last_played_before_source(
    state: MatchState, source_eid: int
) -> int | None:
    source = state.cards[source_eid]
    for eid in reversed(state.players[source.owner].plays_in_order):
        if eid == source_eid:
            continue
        card = state.cards[eid]
        if card.owner == source.owner and card.zone == "board":
            return eid
    return None


def _op_copy_last_played_to_hand(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source_eid = _last_played_before_source(state, ctx.source_eid)
    if source_eid is None:
        return
    original = state.cards[source_eid]
    owner = _owner(state, ctx)
    eid = state.new_card(original.def_id, owner, "hand", created=True)
    copied = state.cards[eid]
    copied.cost_delta = original.cost_delta
    copied.power_delta = original.power_delta
    state.players[owner].hand.append(eid)


def _op_move_last_played_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source_eid = _last_played_before_source(state, ctx.source_eid)
    location = ctx.location if ctx.location is not None else state.cards[ctx.source_eid].location
    if source_eid is None or location is None:
        return
    state.move_card(source_eid, location)


def _op_set_top_deck_costs(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    target_cost = int(params.get("amount", 1))
    for player in state.players:
        if not player.deck:
            continue
        eid = player.deck[0]
        state.cards[eid].cost_delta = target_cost - state.declared_cost(eid)


def _op_add_to_other_locations(state: MatchState, ctx: EffectContext, params: Mapping[str, Any]) -> None:
    owner = _owner(state, ctx)
    source_location = ctx.location if ctx.location is not None else state.cards[ctx.source_eid].location
    def_id = str(params["card_def_id"])
    count = int(params.get("count", 1))
    for location in range(BOARD_LOCATIONS):
        if location == source_location:
            continue
        if state.additions_blocked(location):
            continue
        for _ in range(count):
            if state.lane_capacity_reached(owner, location):
                break
            eid = state.new_card(def_id, owner, "board", location=location, created=True)
            state.cards[eid].revealed = True
            state.cards[eid].turn_resolved = state.turn
            state.players[owner].lanes[location].append(eid)
    state.invalidate_power()


def _op_add_to_random_location(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    locations = [
        location
        for location in range(BOARD_LOCATIONS)
        if not state.lane_capacity_reached(owner, location)
        and not state.additions_blocked(location)
    ]
    if not locations:
        return
    location = state.rng.choice(locations)
    eid = state.new_card(
        str(params["card_def_id"]),
        owner,
        "board",
        location=location,
        created=True,
    )
    state.cards[eid].revealed = True
    state.cards[eid].turn_resolved = state.turn
    state.players[owner].lanes[location].append(eid)
    state.invalidate_power()


def _op_add_to_self_location(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    location = ctx.location if ctx.location is not None else state.cards[ctx.source_eid].location
    if (
        location is None
        or state.lane_capacity_reached(owner, location)
        or state.additions_blocked(location)
    ):
        return
    eid = state.new_card(
        str(params["card_def_id"]),
        owner,
        "board",
        location=location,
        created=True,
    )
    state.cards[eid].revealed = True
    state.cards[eid].turn_resolved = state.turn
    state.players[owner].lanes[location].append(eid)
    state.invalidate_power()


def _op_add_named_to_location(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner_mode = str(params.get("owner", "self"))
    owner = _owner(state, ctx)
    if owner_mode == "opponent":
        owner = 1 - owner
    location = int(params["location"])
    if (
        state.lane_capacity_reached(owner, location)
        or state.additions_blocked(location)
    ):
        return
    eid = state.new_card(
        str(params["card_def_id"]),
        owner,
        "board",
        location=location,
        created=True,
    )
    state.cards[eid].revealed = True
    state.cards[eid].turn_resolved = state.turn
    state.players[owner].lanes[location].append(eid)
    state.invalidate_power()


def _op_create_tokens_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    owner_mode = str(params.get("owner", "self"))
    if owner_mode not in {"self", "opponent"}:
        raise ValueError(f"unknown token owner mode: {owner_mode!r}")
    owner = source.owner if owner_mode == "self" else 1 - source.owner
    location = ctx.location if ctx.location is not None else source.location
    if location is None or state.additions_blocked(location):
        return
    current_power = (
        state.card_power(ctx.source_eid)
        if bool(params.get("copy_current_power", False))
        else None
    )
    for _ in range(int(params.get("count", 1))):
        if state.lane_capacity_reached(owner, location):
            break
        eid = state.new_card(
            str(params["card_def_id"]),
            owner,
            "board",
            location=location,
            created=True,
        )
        created = state.cards[eid]
        created.revealed = True
        created.turn_resolved = state.turn
        if current_power is not None:
            created.power_delta = current_power - state._spec_of(eid).power
        state.players[owner].lanes[location].append(eid)
    state.invalidate_power()


def _op_replace_self_with_named(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    owner = source.owner
    location = ctx.location
    if location is None or state.lane_capacity_reached(owner, location):
        return
    if ctx.source_eid in state.players[owner].destroyed:
        state.players[owner].destroyed.remove(ctx.source_eid)
    source.zone = "banished"
    eid = state.new_card(
        str(params["card_def_id"]),
        owner,
        "board",
        location=location,
        created=True,
    )
    state.cards[eid].revealed = True
    state.cards[eid].turn_resolved = state.turn
    state.players[owner].lanes[location].append(eid)
    state.invalidate_power()


def _op_replace_self_with_hand_or_deck(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    owner = source.owner
    location = ctx.location
    if location is None or state.lane_capacity_reached(owner, location):
        return
    required_cost = int(params.get("cost", -1))
    candidates = [
        eid
        for eid in state.players[owner].hand + state.players[owner].deck
        if state.declared_cost(eid) == required_cost
    ]
    if not candidates:
        return
    replacement = state.rng.choice(candidates)
    replacement_card = state.cards[replacement]
    if replacement_card.zone == "hand":
        state.players[owner].hand.remove(replacement)
    else:
        state.players[owner].deck.remove(replacement)
    if ctx.source_eid in state.players[owner].destroyed:
        state.players[owner].destroyed.remove(ctx.source_eid)
    source.zone = "banished"
    replacement_card.zone = "board"
    replacement_card.location = location
    replacement_card.revealed = True
    replacement_card.turn_resolved = state.turn
    replacement_card.power_delta += int(params.get("power", 0))
    state.players[owner].lanes[location].append(replacement)
    state.assign_reveal_order(replacement)
    state.invalidate_power()


def _op_replace_location(state: MatchState, ctx: EffectContext, params: Mapping[str, Any]) -> None:
    from snapbot.engine.rules import apply_location_reveal, choose_replacement_location

    location = ctx.location if ctx.location is not None else state.cards[ctx.source_eid].location
    if location is None:
        return
    mode = str(params.get("mode", "random"))
    new_def = choose_replacement_location(state, mode=mode)
    if new_def is None:
        return
    state.locations[location] = type(state.locations[location])(def_id=new_def, revealed=True, replaced_turn=state.turn)
    state.discarded_location_deck.append(new_def)
    apply_location_reveal(state, location)
    state.invalidate_power()


def _op_replace_location_named(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    from snapbot.engine.rules import apply_location_reveal

    location = ctx.location if ctx.location is not None else state.cards[ctx.source_eid].location
    if location is None or state.turn > 5:
        return
    state.locations[location] = type(state.locations[location])(
        def_id=str(params["location_def_id"]), revealed=True
    )
    apply_location_reveal(state, location)


def _op_copy_location_to_others(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    from snapbot.engine.rules import apply_location_reveal

    location = ctx.location if ctx.location is not None else state.cards[ctx.source_eid].location
    if location is None:
        return
    def_id = state.locations[location].def_id
    for target in range(BOARD_LOCATIONS):
        if target == location:
            continue
        state.locations[target] = type(state.locations[target])(
            def_id=def_id, revealed=True
        )
        apply_location_reveal(state, target)


def _op_swap_other_locations(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    location = ctx.location if ctx.location is not None else state.cards[ctx.source_eid].location
    if location is None:
        return
    others = [index for index in range(BOARD_LOCATIONS) if index != location]
    if len(others) < 2:
        return
    first, second = others
    state.locations[first], state.locations[second] = (
        state.locations[second],
        state.locations[first],
    )


def _op_flood_location(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    location = ctx.location if ctx.location is not None else state.cards[ctx.source_eid].location
    if location is not None:
        state.locations[location] = type(state.locations[location])(
            def_id="Flooded", revealed=True
        )


def _op_remove_abilities(state: MatchState, ctx: EffectContext, params: Mapping[str, Any]) -> None:
    for eid in _select(state, ctx, str(params.get("target", "all_ongoing_here")), params):
        state.cards[eid].no_ability = True
    state.invalidate_power()


def _op_buff_random_other_cards(state: MatchState, ctx: EffectContext, params: Mapping[str, Any]) -> None:
    targets = _select(state, ctx, "your_other_cards", params)
    count = min(int(params.get("count", 1)), len(targets))
    for eid in state.rng.sample(targets, count) if count else []:
        state.cards[eid].power_delta += int(params.get("amount", 0))
    state.invalidate_power()


def _op_buff_own_moved_this_turn(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    for player in state.players:
        for lane in player.lanes:
            for eid in lane:
                if state.cards[eid].owner != owner or not state.cards[eid].moved_this_turn:
                    continue
                state.cards[eid].power_delta += int(params.get("amount", 0))
    state.invalidate_power()


def _op_buff_random_hand_repeated(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    hand = list(state.players[owner].hand)
    if not hand:
        return
    amount = int(params.get("amount", 0))
    for _ in range(int(params.get("count", 3))):
        state.rng.shuffle(hand)
        state.cards[hand[0]].power_delta += amount


def _op_discard_leftmost_and_add_same_cost(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    hand = state.players[owner].hand
    if not hand:
        return
    discarded = hand[0]
    cost = state.declared_cost(discarded)
    if not state.discard(discarded, cause="red_shift"):
        return
    candidates = [
        spec
        for spec in state.registry.cards.values()
        if spec.cost == cost and not spec.token
    ]
    if not candidates:
        return
    spec = state.rng.choice(candidates)
    created = state.new_card(spec.card_def_id, owner, "hand", created=True)
    state.players[owner].hand.append(created)


def _op_buff_random_characters_in_hand_and_lock(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    candidates = [
        eid
        for eid in state.players[owner].hand
        if state._spec_of(eid).is_character
    ]
    state.rng.shuffle(candidates)
    amount = int(params.get("amount", 1))
    for eid in candidates[: int(params.get("count", 2))]:
        state.cards[eid].power_delta += amount
        state.cards[eid].flags["cannot_play_turn"] = state.turn + 1
    state.invalidate_power()


def _op_buff_random_one_cost_cards(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    candidates = [
        eid
        for eid in (
            state.players[owner].lanes[0]
            + state.players[owner].lanes[1]
            + state.players[owner].lanes[2]
        )
        if state.cards[eid].revealed
        and state.declared_cost(eid) == int(params.get("cost", 1))
    ]
    state.rng.shuffle(candidates)
    for eid in candidates[: int(params.get("count", 3))]:
        state.cards[eid].power_delta += int(params.get("amount", 1))
    state.invalidate_power()


def _op_buff_random_other_per_hand_card(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    hand = list(state.players[owner].hand)
    candidates = [
        eid
        for eid in state.all_board_cards()
        if state.cards[eid].owner == owner
        and eid != ctx.source_eid
        and state.cards[eid].revealed
    ]
    if not hand or not candidates:
        return
    amount = int(params.get("amount", 1))
    for _ in hand:
        state.cards[state.rng.choice(candidates)].power_delta += amount
    state.invalidate_power()


def _op_buff_random_character_per_cost(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    amount = int(params.get("amount", 1))
    for cost in (int(value) for value in params.get("costs", ())):
        candidates = [
            eid
            for eid in state.all_board_cards()
            if state.cards[eid].owner == owner
            and state.cards[eid].revealed
            and state._spec_of(eid).is_character
            and state.declared_cost(eid) == cost
        ]
        if candidates:
            state.cards[state.rng.choice(candidates)].power_delta += amount
    state.invalidate_power()


def _op_reduce_random_hand_costs_by_play_cost_variety(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    amount = int(params.get("amount", 1))
    for owner in (0, 1):
        distinct_costs = {
            state.declared_cost(eid)
            for eid in state.all_board_cards()
            if state.cards[eid].owner == owner and state.cards[eid].revealed
        }
        for _ in range(len(distinct_costs)):
            candidates = [
                eid
                for eid in state.players[owner].hand
                if state.cost_of(eid) > 0
            ]
            if not candidates:
                break
            state.cards[state.rng.choice(candidates)].cost_delta -= amount
    state.invalidate_power()


def _op_afflict_random_enemies_per_unspent_energy(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    opponent = 1 - owner
    enemies = [
        eid
        for eid in state.all_board_cards()
        if state.cards[eid].owner == opponent and state.cards[eid].revealed
    ]
    count = min(len(enemies), max(0, state.players[owner].energy) + 1)
    amount = int(params.get("amount", -1))
    for eid in state.rng.sample(enemies, count):
        if amount < 0 and state.is_immovable(eid):
            continue
        state.cards[eid].power_delta += amount
    state.invalidate_power()


def _op_discard_low_cost_and_afflict_distinct_enemies(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    max_cost = int(params.get("max_cost", 1))
    discarded = 0
    for eid in list(state.players[owner].hand):
        if state.cost_of(eid) <= max_cost:
            discarded += int(state.discard(eid, cause="bullseye"))
    enemies = [
        eid
        for eid in state.all_board_cards()
        if state.cards[eid].owner != owner and state.cards[eid].revealed
    ]
    amount = int(params.get("amount", -2))
    for eid in state.rng.sample(enemies, min(discarded, len(enemies))):
        if amount < 0 and state.is_immovable(eid):
            continue
        state.cards[eid].power_delta += amount
    state.invalidate_power()


def _op_buff_self_and_enable_next_turn_move(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    card = state.cards[ctx.source_eid]
    card.power_delta += int(params.get("amount", 1))
    card.flags["moveable_turn"] = state.turn + 1
    state.invalidate_power()


def _op_put_created_card_from_hand_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None or state.lane_capacity_reached(source.owner, location):
        return
    candidates = [
        eid
        for eid in state.players[source.owner].hand
        if state.cards[eid].created_in_hand
    ]
    if not candidates:
        return
    eid = state.rng.choice(candidates)
    state.players[source.owner].hand.remove(eid)
    card = state.cards[eid]
    card.zone = "board"
    card.location = location
    card.revealed = True
    card.turn_resolved = state.turn
    state.players[source.owner].lanes[location].append(eid)
    state.assign_reveal_order(eid)
    state.invalidate_power()


def _op_put_random_hand_card_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None or state.lane_capacity_reached(source.owner, location):
        return
    hand = state.players[source.owner].hand
    if not hand:
        return
    eid = state.rng.choice(hand)
    hand.remove(eid)
    card = state.cards[eid]
    card.zone = "board"
    card.location = location
    card.revealed = True
    card.turn_resolved = state.turn
    state.players[source.owner].lanes[location].append(eid)
    state.assign_reveal_order(eid)
    state.invalidate_power()


def _op_copy_other_revealed_here_to_hand(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    assigned_cost = int(params.get("cost", 2))
    assigned_power = int(params.get("power", 3))
    for eid in list(state.players[source.owner].lanes[location]):
        card = state.cards[eid]
        if eid == ctx.source_eid or not card.revealed:
            continue
        copied = state.new_card(card.def_id, source.owner, "hand", created=True)
        copied_card = state.cards[copied]
        copied_card.cost_delta = assigned_cost - state._spec_of(copied).cost
        copied_card.power_delta = assigned_power - state._spec_of(copied).power
        state.players[source.owner].hand.append(copied)


def _op_copy_and_activate_card_in_front(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    front = state.card_in_front_of(ctx.source_eid)
    if front is None or not state.cards[front].revealed:
        return
    source = state.cards[ctx.source_eid]
    chain = state.flags.setdefault(
        "_copy_activate_front_chain", set()
    )
    root_depth = state.flags.setdefault(
        "_copy_activate_front_root_depth",
        state._effect_depth,
    )
    if ctx.source_eid in chain:
        return
    source.copied_def_id = _effective_def_id(state, front)
    try:
        chain.add(ctx.source_eid)
        run_effects(
            state,
            ctx.source_eid,
            "on_reveal",
            location=source.location,
            player=source.owner,
        )
    finally:
        if state._effect_depth <= int(root_depth):
            state.flags.pop("_copy_activate_front_chain", None)
            state.flags.pop(
                "_copy_activate_front_root_depth",
                None,
            )


def _op_add_rocks_buffed_per_front_characters(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    count = sum(
        1
        for eid in state.all_board_cards()
        if state.cards[eid].owner == owner
        and state.row_of_card(eid) == "front"
        and state._spec_of(eid).is_character
    )
    for _ in range(int(params.get("count", 2))):
        if len(state.players[owner].hand) >= 7:
            break
        eid = state.new_card("Rock", owner, "hand", created=True)
        state.cards[eid].power_delta += count * int(
            params.get("amount", 1)
        )
        state.players[owner].hand.append(eid)


def _op_morph_self_to_named(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    card = state.cards[ctx.source_eid]
    card.def_id = str(params["card_def_id"])
    card.copied_def_id = None
    state.invalidate_power()


def _op_swap_lowest_front_row_card_with_deck(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    front_cards = [
        eid
        for eid in state.all_board_cards()
        if state.cards[eid].owner == source.owner
        and state.row_of_card(eid) == "front"
        and state._spec_of(eid).is_character
    ]
    if not front_cards:
        return
    deck = state.players[source.owner].deck
    replacements = [
        eid for eid in deck if not state._spec_of(eid).token
    ]
    if not replacements:
        return
    lowest = min(state.card_power(eid) for eid in front_cards)
    target = state.rng.choice(
        [eid for eid in front_cards if state.card_power(eid) == lowest]
    )
    replacement = state.rng.choice(replacements)
    target_card = state.cards[target]
    location = target_card.location
    slot_index = target_card.slot_index
    if location is None:
        return
    state.players[source.owner].lanes[location].remove(target)
    target_card.zone = "deck"
    target_card.location = None
    deck.append(target)
    deck.remove(replacement)
    replacement_card = state.cards[replacement]
    replacement_card.zone = "board"
    replacement_card.location = location
    replacement_card.slot_index = slot_index
    replacement_card.revealed = True
    replacement_card.turn_resolved = state.turn
    state.players[source.owner].lanes[location].append(replacement)
    state.assign_reveal_order(replacement)
    state.rng.shuffle(deck)
    state.invalidate_power()


def _op_recruit_lowest_cost_opponent_deck_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    opponent = state.players[1 - source.owner]
    if location is None or not opponent.deck or state.lane_capacity_reached(source.owner, location):
        return
    lowest = min(state.cost_of(eid) for eid in opponent.deck)
    candidates = [eid for eid in opponent.deck if state.cost_of(eid) == lowest]
    eid = state.rng.choice(candidates)
    opponent.deck.remove(eid)
    card = state.cards[eid]
    card.owner = source.owner
    card.zone = "board"
    card.location = location
    card.revealed = True
    card.turn_resolved = state.turn
    state.players[source.owner].lanes[location].append(eid)
    state.assign_reveal_order(eid)
    state.invalidate_power()


def _op_shuffle_into_opponent_deck(state: MatchState, ctx: EffectContext, params: Mapping[str, Any]) -> None:
    owner = 1 - _owner(state, ctx)
    count = int(params.get("count", 1))
    for _ in range(count):
        eid = state.new_card(str(params["card_def_id"]), owner, "deck", created=True)
        deck = state.players[owner].deck
        position = state.rng.randrange(len(deck) + 1)
        deck.insert(position, eid)


def _op_shuffle_rocks_into_losing_decks(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    losses = [0, 0]
    for location in range(BOARD_LOCATIONS):
        winner = state.lane_winner(location)
        if winner is None:
            continue
        losses[1 - winner] += 1
    for owner, count in enumerate(losses):
        for _ in range(count):
            rock = state.new_card("Rock", owner, "deck", created=True)
            deck = state.players[owner].deck
            deck.insert(state.rng.randrange(len(deck) + 1), rock)


def _op_banish(state: MatchState, ctx: EffectContext, params: Mapping[str, Any]) -> None:
    for eid in _select(state, ctx, str(params.get("target", "opponent_deck_lowest_cost")), params):
        card = state.cards[eid]
        if card.zone == "deck":
            state.players[card.owner].deck.remove(eid)
            card.zone = "removed"
            state.log.append({"event": "banish", "eid": eid, "turn": state.turn})


def _op_swap_cost_power_deck(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    for eid in state.players[owner].deck:
        card = state.cards[eid]
        spec = state._spec_of(eid)
        card.cost_delta = spec.power - spec.cost
        card.power_delta = spec.cost - spec.power
    state.invalidate_power()


def _op_reset_power_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    location = ctx.location if ctx.location is not None else state.cards[ctx.source_eid].location
    if location is None:
        return
    for owner in range(2):
        for eid in state.players[owner].lanes[location]:
            state.cards[eid].power_delta = 0
    state.invalidate_power()


def _op_arm_watch_here(state: MatchState, ctx: EffectContext, params: Mapping[str, Any]) -> None:
    card = state.cards[ctx.source_eid]
    card.flags["watch"] = {
        "turn": state.turn + 1,
        "location": ctx.location,
        "amount": int(params.get("amount", 0)),
    }


def _op_arm_skip_watch_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    card = state.cards[ctx.source_eid]
    card.flags["skip_watch"] = {
        "turn": state.turn + 1,
        "location": ctx.location,
        "amount": int(params.get("amount", 0)),
    }


def _op_clear_skip_watch(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    state.cards[ctx.source_eid].flags.pop("skip_watch", None)


def _op_arm_next_card(state: MatchState, ctx: EffectContext, params: Mapping[str, Any]) -> None:
    owner = _owner(state, ctx)
    player = state.players[owner]
    kind = str(params.get("kind", "power"))
    if kind == "power":
        player.flags["next_card_power"] = player.flags.get("next_card_power", 0) + int(params.get("amount", 0))
    elif kind == "move_left":
        player.flags["next_card_move_left"] = True
    else:
        raise KeyError(f"unknown next card kind: {kind}")


def _op_arm_next_card_no_ability(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    state.players[_owner(state, ctx)].flags["next_card_no_ability"] = True


def _op_arm_next_card_power_from_self(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    state.players[_owner(state, ctx)].flags["next_card_power_source"] = (
        ctx.source_eid
    )


def _op_arm_next_card_bonus_and_move_right(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    state.players[_owner(state, ctx)].flags["next_card_arana_source"] = (
        ctx.source_eid
    )


def _op_arm_next_card_destroy_for_source(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    state.players[_owner(state, ctx)].flags["next_card_destroy_for_source"] = (
        ctx.source_eid
    )


def _op_arm_next_character_swap(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    state.players[_owner(state, ctx)].flags["next_card_lockjaw_swap"] = True


def _op_limit_all_card_costs_through_next_turn(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    state.flags["max_card_cost"] = int(params.get("maximum", 4))
    state.flags["max_card_cost_until_turn"] = state.turn + 1


def _op_regenerate(state: MatchState, ctx: EffectContext, params: Mapping[str, Any]) -> None:
    card = state.cards[ctx.source_eid]
    if card.flags.get("regenerated"):
        return
    owner = card.owner
    free = [loc for loc in range(BOARD_LOCATIONS) if not state.lane_capacity_reached(owner, loc)]
    if not free:
        return
    location = state.rng.choice(free)
    eid = state.new_card(card.def_id, owner, "board", location=location, created=True)
    new_card = state.cards[eid]
    new_card.revealed = True
    new_card.turn_resolved = state.turn
    new_card.power_delta += int(params.get("amount", 0))
    new_card.flags["regenerated"] = True
    state.players[owner].lanes[location].append(eid)
    state.invalidate_power()


def _op_run_from_hand_to_random_location(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    if source.zone != "hand" or source.location is not None:
        return
    owner = source.owner
    destinations = [
        location
        for location in range(BOARD_LOCATIONS)
        if not state.lane_capacity_reached(owner, location)
    ]
    if not destinations:
        return
    location = state.rng.choice(destinations)
    state.players[owner].hand.remove(ctx.source_eid)
    source.zone = "board"
    source.location = location
    source.revealed = True
    source.turn_resolved = state.turn
    state.players[owner].lanes[location].append(ctx.source_eid)
    state.assign_reveal_order(ctx.source_eid)
    state.invalidate_power()


def _op_return_graveyards_to_hand_buffed(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    amount = int(params.get("amount", 0))
    for zone_name in ("discard", "destroyed"):
        zone = getattr(state.players[owner], zone_name)
        for eid in list(zone):
            zone.remove(eid)
            card = state.cards[eid]
            card.zone = "hand"
            card.location = None
            card.power_delta += amount
            state.players[owner].hand.append(eid)
    state.invalidate_power()


def _op_destroy_trigger_and_mark_once(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    if ctx.trigger_card is None:
        return
    state.cards[ctx.source_eid].flags["used_once_per_game"] = True
    state.destroy(ctx.trigger_card, cause="negasonic")


def _op_shuffle_lowest_power_here_for_energy(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    candidates = [
        eid
        for eid in state.players[source.owner].lanes[location]
        if eid != ctx.source_eid
    ]
    if not candidates:
        return
    lowest = min(state.card_power(eid) for eid in candidates)
    target = next(
        eid for eid in candidates if state.card_power(eid) == lowest
    )
    card = state.cards[target]
    state.players[source.owner].lanes[location].remove(target)
    card.zone = "deck"
    card.location = None
    state.players[source.owner].deck.append(target)
    state.rng.shuffle(state.players[source.owner].deck)
    state.players[source.owner].flags["energy_next_turn"] = (
        int(state.players[source.owner].flags.get("energy_next_turn", 0))
        + int(params.get("energy", 2))
    )
    state.invalidate_power()


def _op_repeat_other_on_reveal_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    chain = state.flags.setdefault("_repeat_on_reveal_chain", set())
    root_depth = state.flags.setdefault(
        "_repeat_on_reveal_root_depth",
        state._effect_depth,
    )
    if ctx.source_eid in chain:
        return
    targets = [
        eid
        for eid in list(state.players[source.owner].lanes[location])
        if eid != ctx.source_eid
        and state.cards[eid].revealed
        and state._spec_of(eid).has_keyword("on_reveal")
    ]
    try:
        chain.add(ctx.source_eid)
        for eid in targets:
            if eid in chain:
                continue
            chain.add(eid)
            run_effects(
                state,
                eid,
                "on_reveal",
                location=location,
                player=source.owner,
            )
    finally:
        if state._effect_depth <= int(root_depth):
            state.flags.pop("_repeat_on_reveal_chain", None)
            state.flags.pop("_repeat_on_reveal_root_depth", None)


def _op_repeat_other_on_reveal_here_and_destroy(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    chain = state.flags.setdefault("_repeat_on_reveal_chain", set())
    root_depth = state.flags.setdefault(
        "_repeat_on_reveal_root_depth",
        state._effect_depth,
    )
    if ctx.source_eid in chain:
        return
    targets = [
        eid
        for eid in list(state.players[source.owner].lanes[location])
        if eid != ctx.source_eid
        and state.cards[eid].revealed
        and state._spec_of(eid).has_keyword("on_reveal")
    ]
    try:
        chain.add(ctx.source_eid)
        for eid in targets:
            if eid in chain:
                continue
            chain.add(eid)
            run_effects(
                state,
                eid,
                "on_reveal",
                location=location,
                player=source.owner,
            )
            state.destroy(eid, cause="misery")
    finally:
        if state._effect_depth <= int(root_depth):
            state.flags.pop("_repeat_on_reveal_chain", None)
            state.flags.pop("_repeat_on_reveal_root_depth", None)


def _op_transform_others_to_highest_power_copy(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    candidates = [
        eid
        for eid in state.players[source.owner].lanes[location]
        if eid != ctx.source_eid and state.cards[eid].revealed
    ]
    if not candidates:
        return
    highest = max(state.card_power(eid) for eid in candidates)
    template = state.rng.choice(
        [eid for eid in candidates if state.card_power(eid) == highest]
    )
    model = state.cards[template]
    for eid in candidates:
        if eid == template:
            continue
        card = state.cards[eid]
        card.def_id = model.def_id
        card.copied_def_id = model.copied_def_id
        card.power_delta = model.power_delta
        card.cost_delta = model.cost_delta
        card.no_ability = model.no_ability
        card.flags = dict(model.flags)
    state.invalidate_power()


def _op_morph_into_random_opponent_hand(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    hand = state.players[1 - owner].hand
    if not hand:
        return
    target = state.cards[state.rng.choice(hand)]
    card = state.cards[ctx.source_eid]
    card.def_id = target.def_id
    card.copied_def_id = None
    card.power_delta = target.power_delta
    card.cost_delta = target.cost_delta
    card.no_ability = target.no_ability
    state.invalidate_power()


def _transform_to_random_character_cost(
    state: MatchState, eid: int, cost: int
) -> None:
    candidates = [
        spec
        for spec in state.registry.cards.values()
        if spec.kind == "character" and not spec.token and spec.cost == cost
    ]
    if not candidates:
        return
    spec = state.rng.choice(candidates)
    card = state.cards[eid]
    card.def_id = spec.card_def_id
    card.copied_def_id = None
    card.power_delta = 0
    card.cost_delta = 0
    card.no_ability = False


def _morph_trigger_card_to_random_card(
    state: MatchState,
    ctx: EffectContext,
    *,
    cost: int,
    kind: str | None = None,
    exclude_source: bool = False,
) -> None:
    trigger_eid = ctx.trigger_card or ctx.source_eid
    card = state.cards[trigger_eid]
    if card.zone != "board" or not card.revealed:
        return
    candidates = [
        spec
        for spec in state.registry.cards.values()
        if spec.released
        and spec.ranked_legal
        and not spec.token
        and spec.cost == cost
        and (kind is None or spec.kind == kind)
        and (not exclude_source or spec.card_def_id != card.def_id)
    ]
    if not candidates:
        return
    replacement = state.rng.choice(candidates)
    card.def_id = replacement.card_def_id
    card.copied_def_id = None
    card.power_delta = 0
    card.cost_delta = 0
    card.no_ability = False
    state.invalidate_power()


def _op_transform_trigger_card_to_random_cost(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    _morph_trigger_card_to_random_card(
        state,
        ctx,
        cost=int(params.get("cost", 6)),
    )


def _op_transform_trigger_card_to_random_same_cost_character(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    trigger_eid = ctx.trigger_card or ctx.source_eid
    card = state.cards[trigger_eid]
    if not state._spec_of(trigger_eid).is_character:
        return
    _morph_trigger_card_to_random_card(
        state,
        ctx,
        cost=state._spec_of(trigger_eid).cost,
        kind="character",
        exclude_source=True,
    )


def _op_steal_power_from_random_revealed_enemy(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    trigger_eid = ctx.trigger_card or ctx.source_eid
    source = state.cards[trigger_eid]
    enemies = [
        eid
        for eid in state.all_board_cards()
        if state.cards[eid].owner != source.owner
        and state.cards[eid].revealed
    ]
    if not enemies:
        return
    target = state.cards[state.rng.choice(enemies)]
    amount = int(params.get("amount", 1))
    target.power_delta -= amount
    source.power_delta += amount
    state.invalidate_power()


def _op_add_trigger_card_power_to_owner_deck_top(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    trigger_eid = ctx.trigger_card or ctx.source_eid
    source = state.cards[trigger_eid]
    deck = state.players[source.owner].deck
    if not deck:
        return
    state.cards[deck[0]].power_delta += state.card_power(trigger_eid)
    state.invalidate_power()


def _op_swap_trigger_card_with_random_owner_deck_card(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    card = state.cards[ctx.source_eid]
    if (
        card.zone != "board"
        or card.location is None
        or card.location != ctx.location
    ):
        return
    player = state.players[card.owner]
    candidates = [
        eid for eid in player.deck if state.cards[eid].zone == "deck"
    ]
    if not candidates:
        return
    incoming = state.rng.choice(candidates)
    location = card.location
    player.lanes[location].remove(ctx.source_eid)
    card.zone = "deck"
    card.location = None
    card.slot_index = None
    player.deck.append(ctx.source_eid)
    player.deck.remove(incoming)
    incoming_card = state.cards[incoming]
    incoming_card.zone = "board"
    incoming_card.location = location
    incoming_card.slot_index = state._next_slot_index(
        incoming_card.owner, location
    )
    player.lanes[location].append(incoming)
    state.mark_card_resolved(incoming)
    state.rng.shuffle(player.deck)
    run_effects(
        state,
        incoming,
        "on_reveal",
        location=location,
        player=card.owner,
    )
    state.invalidate_power()


def _op_transform_lowest_power_here_cost_plus_one(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    candidates = [
        eid
        for eid in state.players[0].lanes[location]
        + state.players[1].lanes[location]
        if state.cards[eid].revealed and state._spec_of(eid).is_character
    ]
    if not candidates:
        return
    lowest = min(state.card_power(eid) for eid in candidates)
    target = state.rng.choice(
        [eid for eid in candidates if state.card_power(eid) == lowest]
    )
    _transform_to_random_character_cost(
        state, target, state.declared_cost(target) + 1
    )
    state.invalidate_power()


def _op_transform_other_characters_here_cost_plus_one(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    for eid in list(state.players[source.owner].lanes[location]):
        if eid == ctx.source_eid or not state.cards[eid].revealed:
            continue
        if not state._spec_of(eid).is_character:
            continue
        _transform_to_random_character_cost(
            state, eid, state.declared_cost(eid) + 1
        )
    state.invalidate_power()


def _op_replace_hand_text_same_cost(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    for eid in state.players[owner].hand:
        cost = state.declared_cost(eid)
        candidates = [
            spec
            for spec in state.registry.cards.values()
            if spec.cost == cost
            and spec.card_class == state._spec_of(eid).card_class
            and spec.card_def_id != state.cards[eid].def_id
        ]
        if candidates:
            state.cards[eid].copied_def_id = state.rng.choice(
                candidates
            ).card_def_id
    state.invalidate_power()


def _op_steal_text_random_enemy_ongoing_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    candidates = [
        eid
        for eid in state.players[1 - source.owner].lanes[location]
        if state.cards[eid].revealed
        and "ongoing" in state._spec_of(eid).keywords
    ]
    if not candidates:
        return
    target = state.rng.choice(candidates)
    source.copied_def_id = _effective_def_id(state, target)
    state.cards[target].no_ability = True
    state.invalidate_power()


def _op_steal_text_highest_cost_opponent_hand(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    hand = state.players[1 - owner].hand
    if not hand:
        return
    highest = max(state.declared_cost(eid) for eid in hand)
    target = state.rng.choice(
        [eid for eid in hand if state.declared_cost(eid) == highest]
    )
    state.cards[ctx.source_eid].copied_def_id = _effective_def_id(
        state, target
    )
    state.cards[target].no_ability = True
    state.invalidate_power()


def _op_copy_random_ongoing_text_to_other_characters_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    ongoing = [
        eid
        for eid in state.players[source.owner].lanes[location]
        if eid != ctx.source_eid
        and state.cards[eid].revealed
        and "ongoing" in state._spec_of(eid).keywords
    ]
    if not ongoing:
        return
    copied_def_id = _effective_def_id(state, state.rng.choice(ongoing))
    for eid in state.players[source.owner].lanes[location]:
        if eid == ctx.source_eid or not state.cards[eid].revealed:
            continue
        if state._spec_of(eid).is_character:
            state.cards[eid].copied_def_id = copied_def_id
    state.invalidate_power()


def _op_mysterio_add_illusion(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    locations = [
        location
        for location in range(BOARD_LOCATIONS)
        if location != source.location
        and not state.lane_capacity_reached(source.owner, location)
    ]
    if not locations:
        return
    location = state.rng.choice(locations)
    eid = state.new_card(
        "MysterioIllusion",
        source.owner,
        "board",
        location=location,
        created=True,
    )
    state.cards[eid].revealed = True
    state.cards[eid].turn_resolved = state.turn
    state.cards[eid].flags["mysterio_source"] = ctx.source_eid
    state.players[source.owner].lanes[location].append(eid)
    state.invalidate_power()


def _op_mysterio_swap_illusion_power(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    candidates = [
        eid
        for eid in state.players[source.owner].lanes[0]
        + state.players[source.owner].lanes[1]
        + state.players[source.owner].lanes[2]
        if state.cards[eid].flags.get("mysterio_source") == ctx.source_eid
    ]
    if not candidates:
        return
    target_eid = state.rng.choice(candidates)
    source_power = state.card_power(ctx.source_eid)
    target_power = state.card_power(target_eid)
    source.power_delta += target_power - source_power
    state.cards[target_eid].power_delta += source_power - target_power
    state.invalidate_power()


def _op_gladiator_add_random_enemy_deck_card(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    opponent = 1 - source.owner
    if location is None or not state.players[opponent].deck:
        return
    if state.lane_capacity_reached(opponent, location):
        return
    deck = state.players[opponent].deck
    eid = state.rng.choice(deck)
    deck.remove(eid)
    card = state.cards[eid]
    card.zone = "board"
    card.location = location
    card.revealed = True
    card.turn_resolved = state.turn
    state.players[opponent].lanes[location].append(eid)
    state.assign_reveal_order(eid)
    run_effects(state, eid, "on_reveal", location=location, player=opponent)
    if state.card_power(eid) < state.card_power(ctx.source_eid):
        state.destroy(eid, cause="gladiator")
    state.invalidate_power()


def _op_grandmaster_move_and_repeat_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None or location == 1:
        return
    candidates = [
        eid
        for eid in state.players[source.owner].lanes[location]
        if eid != ctx.source_eid
        and state.cards[eid].revealed
        and state._spec_of(eid).has_keyword("on_reveal")
        and not state.lane_capacity_reached(source.owner, 1)
    ]
    if not candidates:
        return
    target = state.rng.choice(candidates)
    if state.move_card(target, 1):
        run_effects(
            state,
            target,
            "on_reveal",
            location=1,
            player=source.owner,
        )


def _op_leader_copy_highest_power_played_this_turn(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    opponent = state.players[1 - source.owner]
    played = [
        eid
        for eid in opponent.plays_in_order
        if eid in state.cards
    ]
    if not played:
        return
    powers = {
        eid: (
            state.card_power(eid)
            if state.cards[eid].zone == "board" and state.cards[eid].revealed
            else state._spec_of(eid).power + state.cards[eid].power_delta
        )
        for eid in played
    }
    highest = max(powers.values())
    for original in played:
        if powers[original] != highest:
            continue
        original_card = state.cards[original]
        location = (
            original_card.location
            if original_card.location is not None
            else original_card.previous_location
        )
        if (
            location is None
            or state.lane_capacity_reached(source.owner, location)
        ):
            continue
        copied = state.new_card(
            original_card.def_id,
            source.owner,
            "board",
            location=location,
            created=True,
        )
        clone = state.cards[copied]
        clone.power_delta = original_card.power_delta
        clone.cost_delta = original_card.cost_delta
        clone.copied_def_id = original_card.copied_def_id
        clone.no_ability = original_card.no_ability
        clone.revealed = True
        clone.turn_resolved = state.turn
        state.players[source.owner].lanes[location].append(copied)
    state.invalidate_power()


def _op_arm_next_double_at_self_location(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    if source.location is not None:
        state.players[source.owner].flags[
            "next_card_double_location"
        ] = source.location


def _op_buff_characters_here(state: MatchState, ctx: EffectContext, params: Mapping[str, Any]) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    amount = int(params.get("amount", 1))
    for eid in state.players[source.owner].lanes[location]:
        if state._spec_of(eid).is_character:
            state.cards[eid].power_delta += amount
    state.invalidate_power()


def _merge_into(state: MatchState, source_eid: int, target_eid: int) -> None:
    source = state.cards[source_eid]
    target = state.cards[target_eid]
    if source.zone != "board" or target.zone != "board" or source.location is None:
        return
    amount = state.card_power(source_eid)
    target.power_delta += amount
    target.flags.setdefault("merged_cards", []).append(source.def_id)
    source.flags["merged_into"] = target_eid
    state.players[source.owner].lanes[source.location].remove(source_eid)
    source.zone = "merged"
    source.location = None
    state.invalidate_power()
    state.fire_trigger(
        "on_card_merged",
        card=source_eid,
        location=target.location,
        player=source.owner,
    )
    state.fire_trigger(
        "on_card_merged",
        card=target_eid,
        location=target.location,
        player=source.owner,
    )


def merge_side_into_symbiote(
    state: MatchState,
    owner: int,
    location: int,
) -> bool:
    cards = [
        eid
        for eid in state.players[owner].lanes[location]
        if state.cards[eid].revealed
    ]
    if len(cards) < 2:
        return False
    symbiote = state.new_card(
        "Symbiote",
        owner,
        "board",
        location=location,
        created=True,
    )
    state.cards[symbiote].revealed = True
    state.mark_card_resolved(symbiote)
    state.players[owner].lanes[location].append(symbiote)
    for eid in cards:
        if state.cards[eid].zone == "board":
            _merge_into(state, eid, symbiote)
    state.invalidate_power()
    return True


def _op_merge_side_into_symbiote(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    location = ctx.location
    if location is None:
        return
    revealed = sum(
        state.cards[eid].revealed
        for eid in state.players[owner].lanes[location]
    )
    if revealed < LANE_CAPACITY:
        return
    merge_side_into_symbiote(state, owner, location)


def _op_copy_random_ongoing_abilities(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    candidates = sorted(
        spec.card_def_id
        for spec in state.registry.cards.values()
        if spec.released
        and spec.ranked_legal
        and spec.card_def_id != state.cards[ctx.source_eid].def_id
        and "ongoing" in spec.keywords
        and any(
            static.get("op")
            not in {
                "copy_all_enemy_ongoing",
                "copy_own_low_cost_ongoing_here",
                "random_ongoing_copies",
            }
            for static in spec.statics
        )
    )
    count = min(len(candidates), int(params.get("count", 3)))
    state.cards[ctx.source_eid].flags[
        "random_ongoing_card_def_ids"
    ] = state.rng.sample(candidates, count)


def _op_add_guardians_to_hand(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    guardians = [
        "Mantis",
        "RocketRaccoon",
        "Starlord",
        "Groot",
        "Drax",
        "Gamora",
    ]
    owner = _owner(state, ctx)
    player = state.players[owner]
    count = max(
        0,
        min(
            len(guardians),
            int(params.get("count", 1)),
            7 - len(player.hand),
        ),
    )
    for def_id in state.rng.sample(guardians, count):
        eid = state.new_card(def_id, owner, "hand", created=True)
        player.hand.append(eid)


def _op_add_random_incantation(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    player = state.players[owner]
    if len(player.hand) >= 7:
        return
    def_id = state.rng.choice(
        ["OmniversalPresence", "OnceAndFuture", "Polymorph"]
    )
    eid = state.new_card(def_id, owner, "hand", created=True)
    player.hand.append(eid)


def _op_add_extremely_random_skill(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    player = state.players[owner]
    if len(player.hand) >= 7:
        return
    candidates = sorted(
        spec.card_def_id
        for spec in state.registry.cards.values()
        if spec.released
        and spec.ranked_legal
        and spec.is_skill
    )
    if not candidates:
        return
    def_id = state.rng.choice(candidates)
    eid = state.new_card(def_id, owner, "hand", created=True)
    state.cards[eid].flags["cost_override"] = {
        "cost": 0,
        "until_turn": state.turn,
    }
    player.hand.append(eid)


def _op_dormammu_begin_ritual(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    player = state.players[owner]
    source = state.cards[ctx.source_eid]
    if source.zone == "deck" and ctx.source_eid in player.deck:
        player.deck.remove(ctx.source_eid)
    source.zone = "removed"
    source.location = None
    player.flags["dormammu_eid"] = ctx.source_eid
    if len(player.hand) < 7:
        ritual = state.new_card(
            "SummoningRitual01Dormammu",
            owner,
            "hand",
            created=True,
        )
        player.hand.append(ritual)


def _op_dormammu_ritual(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    player = state.players[owner]
    location = ctx.location
    dormammu_eid = player.flags.get("dormammu_eid")
    if location is None or dormammu_eid not in state.cards:
        return
    dormammu = state.cards[int(dormammu_eid)]
    step = int(params.get("step", 1))
    if step == 1:
        candidates = list(player.destroyed)
        if candidates:
            highest = max(state._spec_of(eid).power + state.cards[eid].power_delta for eid in candidates)
            target = next(
                eid
                for eid in candidates
                if state._spec_of(eid).power + state.cards[eid].power_delta
                == highest
            )
            dormammu.power_delta += max(0, highest)
            player.destroyed.remove(target)
            state.cards[target].zone = "merged"
            state.cards[target].location = None
        next_def = "SummoningRitual02Dormammu"
    elif step == 2:
        for eid in (
            state.players[0].lanes[location]
            + state.players[1].lanes[location]
        ):
            if eid == ctx.source_eid:
                continue
            stolen = min(1, max(0, state.card_power(eid)))
            state.cards[eid].power_delta -= stolen
            dormammu.power_delta += stolen
        next_def = "SummoningRitual03Dormammu"
    else:
        candidates = [
            eid
            for eid in state.players[owner].lanes[location]
            if eid != ctx.source_eid
            and state._spec_of(eid).is_character
        ]
        if len(candidates) < 2:
            return
        for eid in state.rng.sample(candidates, 2):
            state.destroy(eid, cause="summoning_ritual")
        if not state.lane_capacity_reached(owner, location):
            dormammu.zone = "board"
            dormammu.location = location
            dormammu.revealed = True
            state.mark_card_resolved(int(dormammu_eid))
            state.players[owner].lanes[location].append(int(dormammu_eid))
        player.flags.pop("dormammu_eid", None)
        next_def = None
    if next_def and len(player.hand) < 7:
        ritual = state.new_card(next_def, owner, "hand", created=True)
        player.hand.append(ritual)
    state.invalidate_power()


def _op_agatha_game_start(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    player = state.players[owner]
    source = state.cards[ctx.source_eid]
    if source.zone == "deck" and ctx.source_eid in player.deck:
        player.deck.remove(ctx.source_eid)
    source.zone = "hand"
    source.location = None
    if ctx.source_eid not in player.hand:
        player.hand.append(ctx.source_eid)
    player.flags["agatha_autoplay_even_turns"] = True


def _op_herbie_choose_program(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    card = state.cards[ctx.source_eid]
    if card.flags.get("used_activate"):
        return
    card.flags["herbie_program"] = state.rng.randrange(1, 5)


def _op_herbie_activate(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    owner = source.owner
    program = int(source.flags.get("herbie_program", 1))
    if program == 1:
        state.players[owner].flags["energy_next_turn"] = (
            int(state.players[owner].flags.get("energy_next_turn", 0)) + 2
        )
    elif program == 2:
        for location in range(BOARD_LOCATIONS):
            if location == source.location:
                continue
            candidates = list(state.players[owner].lanes[location])
            if not candidates:
                continue
            state.cards[state.rng.choice(candidates)].power_delta += 2
    elif program == 3 and source.location is not None:
        if not state.lane_capacity_reached(owner, source.location):
            rock = state.new_card(
                "Rock",
                owner,
                "board",
                location=source.location,
                created=True,
            )
            state.cards[rock].revealed = True
            state.cards[rock].power_delta = 4
            state.mark_card_resolved(rock)
            state.players[owner].lanes[source.location].append(rock)
    elif program == 4:
        source.power_delta += state.card_power(ctx.source_eid)
    source.flags.pop("herbie_program", None)
    state.invalidate_power()


def _op_kang_replace(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    player = state.players[owner]
    source = state.cards[ctx.source_eid]
    if ctx.source_eid in player.deck:
        player.deck.remove(ctx.source_eid)
    source.zone = "removed"
    source.location = None
    candidates = [
        spec.card_def_id
        for spec in state.registry.cards.values()
        if spec.released
        and spec.ranked_legal
        and not spec.token
        and spec.cost >= int(params.get("min_cost", 3))
        and spec.card_def_id != "Kang"
    ]
    if not candidates:
        return
    for _ in range(int(params.get("count", 4))):
        eid = state.new_card("Kang", owner, "deck", created=True)
        state.cards[eid].copied_def_id = state.rng.choice(candidates)
        player.deck.append(eid)
    state.rng.shuffle(player.deck)


def _op_zombie_choose_characters(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    candidates = [
        eid
        for eid in state.players[owner].deck
        if eid != ctx.source_eid
        and state._spec_of(eid).is_character
    ]
    count = min(len(candidates), int(params.get("count", 6)))
    state.cards[ctx.source_eid].flags[
        "zombie_selected_eids"
    ] = state.rng.sample(candidates, count)


def _op_zombie_transform_selected(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    selected = state.cards[ctx.source_eid].flags.get(
        "zombie_selected_eids", ()
    )
    for eid in selected:
        if eid not in state.cards:
            continue
        state.cards[eid].def_id = "ZombieGalacti"
        state.cards[eid].copied_def_id = None
    state.invalidate_power()


def _op_sinister_six_game_start(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    player = state.players[owner]
    if ctx.source_eid in player.deck:
        player.deck.remove(ctx.source_eid)
    source = state.cards[ctx.source_eid]
    source.zone = "removed"
    source.location = None
    player.flags["sinister_six_source_eid"] = ctx.source_eid
    player.flags["sinister_evil_eids"] = []


def _op_rama_tut_use_past_on_reveals(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    cutoff = float(params.get("released_before", 0))
    candidates = [
        spec
        for spec in state.registry.cards.values()
        if spec.released
        and spec.ranked_legal
        and spec.card_def_id != "RamaTut"
        and spec.release_timestamps
        and min(spec.release_timestamps) <= cutoff
        and spec.has_keyword("on_reveal")
    ]
    count = min(len(candidates), int(params.get("count", 3)))
    if not count:
        return
    selected = state.rng.sample(candidates, count)
    nested_ctx = EffectContext(
        source_eid=ctx.source_eid,
        event="on_reveal",
        location=ctx.location,
        player=ctx.player,
    )
    for spec in selected:
        for trigger in spec.triggers:
            if trigger.get("event") != "on_reveal":
                continue
            if not _check_condition(
                state, nested_ctx, trigger.get("condition")
            ):
                continue
            for effect in trigger.get("effects", ()):
                handler = EFFECTS.get(str(effect.get("op")))
                if handler is None:
                    raise KeyError(
                        f"unknown Rama-Tut copied effect: "
                        f"{effect.get('op')!r}"
                    )
                handler(state, nested_ctx, effect)


def _op_arm_nico_spell(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    state.refresh_nico_spells(owner)
    spell = state.players[owner].flags.get(
        "nico_hand_spells",
        {},
    ).pop(ctx.source_eid, None)
    if spell is None:
        spell = state.rng.randrange(1, 8)
    state.players[owner].flags["nico_spell_pending"] = {
        "source_eid": ctx.source_eid,
        "spell": spell,
    }


def _op_techno_organic_infect_and_copy(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location
    if location is None:
        return
    for eid in state.players[source.owner].lanes[location]:
        if eid != ctx.source_eid:
            state.cards[eid].copied_def_id = (
                "TechnoOrganicVirusInfection"
            )
    owner = source.owner
    if len(state.players[owner].hand) < 7:
        copied = state.new_card(
            source.def_id, owner, "hand", created=True
        )
        state.cards[copied].power_delta = source.power_delta
        state.cards[copied].cost_delta = source.cost_delta
        state.players[owner].hand.append(copied)


def _op_prowler_add_thief_tools(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    player = state.players[owner]
    tools = ["FlightHarness", "RemoteMines", "VibroShockGauntlets"]
    count = max(0, min(2, 7 - len(player.hand)))
    for def_id in state.rng.sample(tools, count):
        eid = state.new_card(def_id, owner, "hand", created=True)
        if player.moved_last_turn:
            state.cards[eid].cost_delta = -state.declared_cost(eid)
        player.hand.append(eid)


def _op_buff_highest_here_and_move_right(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    location = ctx.location
    if location is None:
        return
    candidates = [
        eid
        for eid in state.players[owner].lanes[location]
        if eid != ctx.source_eid
    ]
    if not candidates:
        return
    highest = max(state.card_power(eid) for eid in candidates)
    target = next(
        eid for eid in candidates if state.card_power(eid) == highest
    )
    state.cards[target].power_delta += int(params.get("amount", 1))
    if location + 1 < BOARD_LOCATIONS:
        state.move_card(target, location + 1)
    state.invalidate_power()


def _op_spiderman_noir_top_character(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    owner = source.owner
    deck = state.players[owner].deck
    target = next(
        (
            eid
            for eid in deck
            if state._spec_of(eid).is_character
        ),
        None,
    )
    if target is None:
        return
    target_power = int(params.get("power", 8))
    state.cards[target].power_delta += (
        target_power - state._spec_of(target).power
        - state.cards[target].power_delta
    )
    other_total_cost = sum(
        state.declared_cost(eid)
        for eid in state.players[owner].lanes[
            ctx.location if ctx.location is not None else source.location
        ]
        if eid != ctx.source_eid
    ) if ctx.location is not None else 0
    if (
        other_total_cost == int(params.get("target_total_cost", 8))
        and ctx.location is not None
        and not state.lane_capacity_reached(owner, ctx.location)
    ):
        deck.remove(target)
        card = state.cards[target]
        card.zone = "board"
        card.location = ctx.location
        card.revealed = True
        state.mark_card_resolved(target)
        state.players[owner].lanes[ctx.location].append(target)
    state.invalidate_power()


def _op_destroy_play_and_revive_if_snapped(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    owner = source.owner
    location = ctx.location
    if location is None or source.zone != "board":
        return
    prior_destroyed = [
        eid
        for eid in state.players[owner].destroyed
        if eid != ctx.source_eid
    ]
    state.destroy(ctx.source_eid, cause="valley_of_the_baby_hand")
    if (
        state.turn not in state.players[owner].snapped_turns
        or not prior_destroyed
        or state.lane_capacity_reached(owner, location)
    ):
        return
    revived = state.rng.choice(prior_destroyed)
    state.players[owner].destroyed.remove(revived)
    card = state.cards[revived]
    card.zone = "board"
    card.location = location
    card.revealed = True
    state.mark_card_resolved(revived)
    state.players[owner].lanes[location].append(revived)
    state.invalidate_power()


def _op_spdr_merge_and_grant_moveable(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    candidates = [
        eid
        for eid in state.players[source.owner].lanes[location]
        if eid != ctx.source_eid and state.cards[eid].revealed
    ]
    if not candidates:
        return
    target_eid = state.rng.choice(candidates)
    _merge_into(state, ctx.source_eid, target_eid)
    state.cards[target_eid].flags["moveable_turn"] = state.turn + 1


def _op_phoenix_revive_random_destroyed_and_merge(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None or state.lane_capacity_reached(source.owner, location):
        return
    candidates = [
        eid
        for eid in state.players[source.owner].destroyed
        if state.cards[eid].previous_zone in ("board", "deck")
    ]
    if not candidates:
        return
    revived = state.rng.choice(candidates)
    if not state.resurrect(revived, location):
        return
    _merge_into(state, ctx.source_eid, revived)
    state.cards[revived].flags["permanent_moveable"] = True


def _op_strange_supreme_buff_from_merge(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    target_eid = (
        ctx.source_eid
        if source.zone == "board"
        else source.flags.get("merged_into")
    )
    if target_eid is None:
        return
    target = state.cards.get(int(target_eid))
    if target is None or target.zone != "board":
        return
    target.power_delta += int(params.get("amount", 2))
    state.invalidate_power()


def _op_merge_random_created_card_into_self(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    if source.zone != "board":
        return
    candidates = [
        eid
        for eid in state.all_board_cards()
        if eid != ctx.source_eid
        and state.cards[eid].owner == source.owner
        and state.cards[eid].revealed
        and state.cards[eid].created_turn is not None
    ]
    if candidates:
        _merge_into(state, state.rng.choice(candidates), ctx.source_eid)


def _surge_buff_top_deck_card(state: MatchState, source_eid: int) -> None:
    source = state.cards[source_eid]
    deck = state.players[source.owner].deck
    if not deck:
        source.flags.pop("surge_target_eid", None)
        return
    target_eid = deck[0]
    state.cards[target_eid].cost_delta -= 1
    state.cards[target_eid].power_delta += 1
    source.flags["surge_target_eid"] = target_eid
    state.invalidate_power()


def _op_surge_buff_top_deck_card(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    _surge_buff_top_deck_card(state, ctx.source_eid)


def _op_surge_retrigger_if_target_resolved(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    if ctx.trigger_card is None:
        return
    source = state.cards[ctx.source_eid]
    target = state.cards[ctx.trigger_card]
    if (
        source.zone != "board"
        or target.owner != source.owner
        or target.played_turn != state.turn
        or source.flags.get("surge_target_eid") != ctx.trigger_card
    ):
        return
    _surge_buff_top_deck_card(state, ctx.source_eid)


def _op_shuffle_started_in_deck_base_costs(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    candidates = [
        eid
        for eid in state.players[owner].deck
        if state.cards[eid].started_in_deck
    ]
    if not candidates:
        return
    costs = [
        state.declared_cost(eid)
        for eid in candidates
    ]
    state.rng.shuffle(costs)
    for eid, cost in zip(candidates, costs):
        state.cards[eid].flags["base_cost_override"] = cost


def _op_mole_man_banish_top_and_create_rocks(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    player = state.players[owner]
    if not player.deck:
        return
    banished = player.deck.pop(0)
    banished_card = state.cards[banished]
    base_power = state._spec_of(banished).cost
    banished_card.zone = "banished"
    banished_card.location = None
    for _ in range(2):
        if len(player.hand) >= 7:
            break
        eid = state.new_card("Rock", owner, "hand", created=True)
        state.cards[eid].flags["base_power_override"] = base_power
        player.hand.append(eid)
    state.invalidate_power()


def _op_doctor_octopus_leftmost_hand_to_deck_random_character_buff_both(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    player = state.players[owner]
    if not player.hand:
        return
    moved = player.hand.pop(0)
    moved_card = state.cards[moved]
    moved_card.zone = "deck"
    player.deck.insert(0, moved)
    candidates = [
        spec
        for spec in state.registry.cards.values()
        if spec.released
        and spec.ranked_legal
        and not spec.token
        and spec.kind == "character"
    ]
    if not candidates:
        return
    created = state.new_card(
        state.rng.choice(candidates).card_def_id,
        owner,
        "hand",
        created=True,
    )
    player.hand.append(created)
    amount = int(params.get("amount", 3))
    moved_card.power_delta += amount
    state.cards[created].power_delta += amount
    state.invalidate_power()


def _op_zombie_black_cat_discard_another_and_jump_to_fewest(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    player = state.players[source.owner]
    candidates = [
        eid
        for eid in player.hand
        if any(
            trigger.get("event") == "on_discarded"
            for trigger in state._spec_of(eid).triggers
        )
    ]
    if candidates:
        state.discard(state.rng.choice(candidates), cause="zombie_black_cat")
    available = [
        location
        for location in range(BOARD_LOCATIONS)
        if not state.lane_capacity_reached(source.owner, location)
    ]
    if not available:
        return
    fewest = min(len(player.lanes[location]) for location in available)
    tied = [
        location
        for location in available
        if len(player.lanes[location]) == fewest
    ]
    state.resurrect(source.eid, state.rng.choice(tied))


def _op_drax_buff_and_move_to_greater_power(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    if source.zone != "board" or source.location is None:
        return
    opponent_cards = [
        eid
        for eid in state.all_board_cards()
        if state.cards[eid].owner != source.owner
        and state.cards[eid].revealed
        and state.cards[eid].played_turn == state.turn
        and state._spec_of(eid).is_character
        and state.card_power(eid) > state.card_power(source.eid)
    ]
    if not opponent_cards:
        return
    source.power_delta += int(params.get("amount", 3))
    state.invalidate_power()
    destinations = [
        eid
        for eid in opponent_cards
        if state.cards[eid].location != source.location
        and state.cards[eid].location is not None
        and _drax_would_win_after_move(state, source.eid, state.cards[eid].location)
    ]
    if destinations:
        state.move_card(
            source.eid,
            state.cards[state.rng.choice(destinations)].location,
        )


def _drax_would_win_after_move(
    state: MatchState, source_eid: int, destination: int
) -> bool:
    clone = copy.deepcopy(state)
    source = clone.cards[source_eid]
    if source.location is None:
        return False
    clone.players[source.owner].lanes[source.location].remove(source_eid)
    source.location = destination
    clone.players[source.owner].lanes[destination].append(source_eid)
    clone.invalidate_power()
    return clone.lane_winner(destination) == source.owner


def _op_replace_deck_with_opponent_starting_deck_minus_one(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    player = state.players[owner]
    opponent = state.players[1 - owner]
    for eid in player.deck:
        state.cards[eid].zone = "banished"
        state.cards[eid].location = None
    player.deck.clear()
    for def_id in opponent.flags.get("starting_deck_def_ids", ()):
        eid = state.new_card(str(def_id), owner, "deck", created=True)
        state.cards[eid].cost_delta -= 1
        player.deck.append(eid)
    state.rng.shuffle(player.deck)


def _op_aurora_buff_each_ability_type_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]

    def matches(eid: int, ability_type: str) -> bool:
        spec = state._spec_of(eid)
        if ability_type == "ongoing":
            return "ongoing" in spec.keywords
        if ability_type == "on_reveal":
            return spec.has_keyword("on_reveal")
        if ability_type == "end_of_turn":
            return spec.has_keyword("end_of_turn")
        return any(
            trigger.get("event") == ability_type
            for trigger in spec.triggers
        )

    amount = int(params.get("amount", 2))
    for ability_type in (
        "on_reveal",
        "ongoing",
        "activate",
        "end_of_turn",
    ):
        for location in range(BOARD_LOCATIONS):
            candidates = [
                eid
                for eid in state.players[source.owner].lanes[location]
                if eid != ctx.source_eid
                and state.cards[eid].revealed
                and matches(eid, ability_type)
            ]
            if candidates:
                state.cards[state.rng.choice(candidates)].power_delta += amount
    state.invalidate_power()


def _op_galactus_choose_herald(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    if ctx.trigger_card is None:
        return
    source = state.cards[ctx.source_eid]
    target = state.cards[ctx.trigger_card]
    if (
        source.zone not in ("hand", "board")
        or source.flags.get("herald_eid") is not None
        or target.owner != source.owner
        or not state._spec_of(ctx.trigger_card).is_character
    ):
        return
    if source.zone == "board":
        source.revealed = True
    source.flags["herald_eid"] = ctx.trigger_card


def _op_galactus_gain_power_if_winning_herald(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    herald_eid = source.flags.get("herald_eid")
    if herald_eid is None:
        return
    herald = state.cards.get(int(herald_eid))
    if (
        herald is None
        or herald.owner != source.owner
        or herald.zone != "board"
        or herald.location is None
        or state.lane_winner(herald.location) != source.owner
    ):
        return
    amount = int(params.get("amount", 2))
    source.power_delta += amount
    source.flags["galactus_bonus_power"] = int(
        source.flags.get("galactus_bonus_power", 0)
    ) + amount
    state.invalidate_power()


def _op_punisher_mark_empty_location(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    empty = [
        location
        for location in range(BOARD_LOCATIONS)
        if not state.players[source.owner].lanes[location]
    ]
    if empty:
        source.flags["marked_location"] = state.rng.choice(empty)
        if source.zone == "hand":
            source.revealed = True


def _op_gain_max_energy_only(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    state.players[owner].max_energy += int(params.get("amount", 1))


def _op_return_sanctum_discard_if_full(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    location = ctx.location if ctx.location is not None else state.cards[ctx.source_eid].location
    if (
        location is None
        or len(state.players[owner].lanes[location]) < LANE_CAPACITY
        or len(state.players[owner].hand) >= 7
    ):
        return
    location_state = state.locations[location]
    key = f"sanctum_discard_{owner}"
    eid = location_state.flags.get(key)
    if eid is None:
        return
    card = state.cards.get(int(eid))
    if card is None or card.zone != "discard":
        return
    if int(eid) in state.players[owner].discard:
        state.players[owner].discard.remove(int(eid))
    card.zone = "hand"
    card.location = None
    card.power_delta += int(params.get("amount", 5))
    state.players[owner].hand.append(int(eid))
    location_state.flags.pop(key, None)
    state.fire_trigger(
        "on_returned_to_hand",
        card=int(eid),
        player=owner,
    )


def _op_clea_add_flames(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    if source.zone not in {"hand", "board"} or len(state.players[source.owner].hand) >= 7:
        return
    eid = state.new_card(
        "FlamesOfTheFaltine",
        source.owner,
        "hand",
        created=True,
    )
    state.players[source.owner].hand.append(eid)


def _op_sub_mariner_add_one_cost(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    if source.zone not in {"hand", "board"} or len(state.players[source.owner].hand) >= 7:
        return
    candidates = [
        spec
        for spec in state.registry.cards.values()
        if spec.released
        and spec.ranked_legal
        and not spec.token
        and spec.kind == "character"
        and spec.cost == 1
    ]
    if not candidates:
        return
    eid = state.new_card(
        state.rng.choice(candidates).card_def_id,
        source.owner,
        "hand",
        created=True,
    )
    state.cards[eid].power_delta += int(
        source.flags.get("last_permanent_power_increase", 0)
    )
    state.players[source.owner].hand.append(eid)


def _op_venus_additional_buff(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    if source.zone != "board" or ctx.trigger_card is None:
        return
    target = state.cards[ctx.trigger_card]
    if target.owner != source.owner or target.zone != "board":
        return
    target.power_delta += int(params.get("amount", 1))
    state.invalidate_power()


def _op_madame_web_grant_moveable(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    if (
        source.zone != "board"
        or source.location is None
        or source.flags.get("madame_web_last_turn") == state.turn
    ):
        return
    candidates = [
        eid
        for eid in state.players[source.owner].lanes[source.location]
        if eid != ctx.source_eid
    ]
    if not candidates:
        return
    source.flags["madame_web_last_turn"] = state.turn
    state.cards[state.rng.choice(candidates)].flags["moveable_turn"] = state.turn


def _op_web_sling_grant_moveable(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    candidates = [
        eid
        for eid in state.players[source.owner].lanes[location]
        if eid != ctx.source_eid
    ]
    if not candidates:
        return
    target = state.cards[state.rng.choice(candidates)]
    target.flags["moveable_turn"] = state.turn + 1
    target.flags["move_bonus_for_turn"] = int(params.get("move_bonus", 1))


def _op_khonshu_return_next_phase(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    if source.zone != "discard":
        return
    owner = source.owner
    if ctx.source_eid in state.players[owner].discard:
        state.players[owner].discard.remove(ctx.source_eid)
    source.zone = "hand"
    source.location = None
    source.def_id = str(params["next_def_id"])
    source.power_delta = 0
    source.cost_delta = 0
    state.players[owner].hand.append(ctx.source_eid)


def _op_resurrect_discarded_character_other_location_set_base_power(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    if source.zone != "board" or source.location is None:
        return
    characters = [
        eid
        for eid in state.players[source.owner].discard
        if eid != ctx.source_eid and state._spec_of(eid).is_character
    ]
    destinations = [
        location
        for location in range(BOARD_LOCATIONS)
        if location != source.location
        and not state.lane_capacity_reached(source.owner, location)
    ]
    if not characters or not destinations:
        return
    eid = state.rng.choice(characters)
    location = state.rng.choice(destinations)
    if not state.resurrect(eid, location):
        return
    state.cards[eid].flags["base_power_override"] = int(params["power"])
    state.cards[eid].power_delta = 0
    state.invalidate_power()


def _op_shang_chi_add_ten_rings(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    owner = source.owner
    if source.flags.get("ten_rings_added"):
        return
    source.flags["ten_rings_added"] = True
    eid = state.new_card(
        "TenRings",
        owner,
        "hand",
        created=True,
    )
    state.players[owner].hand.append(eid)


def _op_shang_chi_upgrade_ten_rings(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    for card in state.cards.values():
        if card.owner == owner and card.def_id == "TenRings":
            card.def_id = "TenRingsUpgrade"
            card.power_delta = 0
            card.cost_delta = 0
    state.invalidate_power()


def _op_buff_all_other_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    amount = int(params.get("amount", 1))
    for eid in state.players[source.owner].lanes[location]:
        if eid != ctx.source_eid:
            state.cards[eid].power_delta += amount
    state.invalidate_power()


def _op_merge_self_into_random_ally_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    candidates = [
        eid
        for eid in state.players[source.owner].lanes[location]
        if eid != ctx.source_eid and state.cards[eid].revealed
    ]
    if candidates:
        _merge_into(state, ctx.source_eid, state.rng.choice(candidates))


def _op_merge_lowest_cost_other_into_self_and_copy(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    candidates = [
        eid
        for eid in state.players[source.owner].lanes[location]
        if eid != ctx.source_eid and state.cards[eid].revealed
    ]
    if not candidates:
        return
    lowest = min(state.cost_of(eid) for eid in candidates)
    target = state.rng.choice(
        [eid for eid in candidates if state.cost_of(eid) == lowest]
    )
    copied_def_id = _effective_def_id(state, target)
    _merge_into(state, target, ctx.source_eid)
    source.copied_def_id = copied_def_id
    run_effects(
        state,
        ctx.source_eid,
        "on_reveal",
        location=location,
        player=source.owner,
    )


def _op_merge_self_into_trigger_card(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    if ctx.trigger_card is not None:
        _merge_into(state, ctx.source_eid, ctx.trigger_card)


def _op_copy_leftmost_hand_adjust(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    if not state.players[owner].hand:
        return
    original = state.cards[state.players[owner].hand[0]]
    eid = state.new_card(original.def_id, owner, "hand", created=True)
    copied = state.cards[eid]
    copied.cost_delta = original.cost_delta + int(params.get("cost_delta", 0))
    copied.power_delta = original.power_delta + int(params.get("power_delta", 0))
    state.players[owner].hand.append(eid)


def _op_merge_last_card_into_self_and_double(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    target = _last_played_before_source(state, ctx.source_eid)
    if target is None:
        return
    _merge_into(state, target, ctx.source_eid)
    source = state.cards[ctx.source_eid]
    current = state.card_power(ctx.source_eid)
    source.power_delta += current
    state.invalidate_power()


def _op_merge_deck_until_power(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    required = int(params.get("min_power", 13))
    gained = 0
    for eid in list(state.players[source.owner].deck):
        if gained >= required:
            break
        card = state.cards[eid]
        gained += state._spec_of(eid).power + card.power_delta
        state.players[source.owner].deck.remove(eid)
        card.zone = "merged"
        source.flags.setdefault("merged_cards", []).append(card.def_id)
    source.power_delta += gained
    state.invalidate_power()


def _op_resurrect_highest_enemy_graveyard_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None or state.lane_capacity_reached(source.owner, location):
        return
    opponent = state.players[1 - source.owner]
    candidates = [
        eid
        for eid in opponent.discard + opponent.destroyed
        if state.cards[eid].zone in {"discard", "destroyed"}
    ]
    if not candidates:
        return
    highest = max(
        state._spec_of(eid).power + state.cards[eid].power_delta
        for eid in candidates
    )
    target = state.rng.choice(
        [
            eid
            for eid in candidates
            if state._spec_of(eid).power + state.cards[eid].power_delta
            == highest
        ]
    )
    zone = (
        opponent.discard
        if state.cards[target].zone == "discard"
        else opponent.destroyed
    )
    zone.remove(target)
    state.cards[target].owner = source.owner
    state.resurrect(target, location)


def _op_resurrect_random_destroyed_here_buffed(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    candidates = [
        eid
        for eid in state.players[source.owner].destroyed
        if state.cards[eid].zone == "destroyed"
    ]
    if not candidates:
        return
    target = state.rng.choice(candidates)
    if state.resurrect(target, location):
        state.cards[target].power_delta += int(params.get("amount", 0))
        state.invalidate_power()


def _op_destroy_random_enemies_up_to_total_cost(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    budget = int(params.get("total_cost", 3))
    enemies = [
        eid
        for eid in state.all_board_cards()
        if state.cards[eid].owner != owner and state.cards[eid].revealed
    ]
    state.rng.shuffle(enemies)
    spent = 0
    for eid in enemies:
        cost = state.declared_cost(eid)
        if cost <= 0 or spent + cost > budget:
            continue
        if state.destroy(eid, cause="gambit_horseman"):
            spent += cost
        if spent >= budget:
            break


def _resurrect_at_source_location(
    state: MatchState,
    ctx: EffectContext,
    candidates: list[int],
    *,
    power_multiplier: int = 1,
) -> int | None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None or not candidates:
        return None
    target = state.rng.choice(candidates)
    return target if state.resurrect(
        target,
        location,
        power_multiplier=power_multiplier,
    ) else None


def _op_resurrect_random_discard_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    candidates = [
        eid
        for eid in state.players[owner].discard
        if state.cards[eid].zone == "discard"
    ]
    _resurrect_at_source_location(state, ctx, candidates)


def _op_resurrect_random_three_cost_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    candidates = [
        eid
        for eid in state.players[owner].discard + state.players[owner].destroyed
        if state.cards[eid].zone in {"discard", "destroyed"}
        and state.declared_cost(eid) == 3
    ]
    _resurrect_at_source_location(state, ctx, candidates)


def _op_resurrect_destroyed_last_turn_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    candidates = [
        eid
        for eid in state.players[owner].destroyed
        if state.cards[eid].zone == "destroyed"
        and state.cards[eid].destroyed_turn == state.turn - 1
    ]
    _resurrect_at_source_location(state, ctx, candidates)


def _op_resurrect_discarded_by_cost(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    by_cost: dict[int, list[int]] = {}
    for eid in state.players[owner].discard:
        if state.cards[eid].zone != "discard":
            continue
        by_cost.setdefault(state.declared_cost(eid), []).append(eid)
    for candidates in by_cost.values():
        destinations = [
            location
            for location in range(BOARD_LOCATIONS)
            if not state.lane_capacity_reached(owner, location)
        ]
        if not destinations:
            return
        state.resurrect(state.rng.choice(candidates), state.rng.choice(destinations))


def _op_resurrect_all_destroyed_random_locations(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    candidates = [
        eid
        for eid in list(state.players[owner].destroyed)
        if state.cards[eid].zone == "destroyed"
        and not state._spec_of(eid).is_skill
    ]
    for eid in candidates:
        destinations = [
            location
            for location in range(BOARD_LOCATIONS)
            if not state.lane_capacity_reached(owner, location)
        ]
        if not destinations:
            break
        state.resurrect(eid, state.rng.choice(destinations))


def _op_banish_to_resurrect_highest_here(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    location = ctx.location if ctx.location is not None else source.location
    if location is None:
        return
    if (
        source.zone != "board"
        or source.location != location
        or ctx.source_eid not in state.players[source.owner].lanes[location]
    ):
        return
    candidates = [
        eid
        for eid in state.players[source.owner].destroyed
        if state.cards[eid].zone == "destroyed"
        and state.cards[eid].previous_location == location
        and state.cards[eid].previous_revealed
    ]
    if not candidates:
        return
    highest = max(
        state._spec_of(eid).power + state.cards[eid].power_delta
        for eid in candidates
    )
    tied = [
        eid
        for eid in candidates
        if state._spec_of(eid).power + state.cards[eid].power_delta == highest
    ]
    state.players[source.owner].lanes[location].remove(ctx.source_eid)
    source.zone = "banished"
    source.location = None
    state.invalidate_power()
    if state.lane_capacity_reached(source.owner, location):
        return
    state.resurrect(
        state.rng.choice(tied),
        location,
        power_multiplier=int(params.get("power_multiplier", 2)),
    )


def _op_add_copy_to_old_location(state: MatchState, ctx: EffectContext, params: Mapping[str, Any]) -> None:
    card = state.cards[ctx.source_eid]
    old_location = ctx.old_location
    if old_location is None or state.lane_capacity_reached(card.owner, old_location):
        return
    eid = state.new_card(card.def_id, card.owner, "board", location=old_location, created=True)
    new_card = state.cards[eid]
    new_card.revealed = card.revealed
    new_card.turn_resolved = card.turn_resolved
    state.players[card.owner].lanes[old_location].append(eid)
    state.invalidate_power()


def _op_opening_hand(state: MatchState, ctx: EffectContext, params: Mapping[str, Any]) -> None:
    state.cards[ctx.source_eid].flags["opening_hand"] = True


def _op_copy_random_six_cost_text(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    candidates = [
        spec
        for spec in state.registry.cards.values()
        if spec.cost == 6
        and not spec.token
        and spec.card_def_id != source.def_id
    ]
    if candidates:
        source.copied_def_id = state.rng.choice(candidates).card_def_id
        state.invalidate_power()


def _op_arishem_add_twelve_cards(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    player = state.players[owner]
    existing = {state.cards[eid].def_id for eid in player.deck}
    candidates = [
        spec
        for spec in state.registry.cards.values()
        if not spec.token and spec.card_def_id not in existing
    ]
    state.rng.shuffle(candidates)
    for spec in candidates[: int(params.get("count", 12))]:
        eid = state.new_card(
            spec.card_def_id, owner, "deck", created=True
        )
        player.deck.append(eid)
    state.rng.shuffle(player.deck)
    player.flags["arishem_energy_turn"] = int(params.get("turn", 3))


def _op_shuffle_cards_into_deck(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    player = state.players[owner]
    for def_id in params.get("card_def_ids", ()):
        eid = state.new_card(str(def_id), owner, "deck", created=True)
        player.deck.append(eid)
    state.rng.shuffle(player.deck)


def _op_buff_owner_card_and_put_in_hand_if_not_in_play(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    player = state.players[owner]
    wanted = str(params["card_def_id"]).casefold()
    for eid, card in state.cards.items():
        if card.owner != owner or card.def_id.casefold() != wanted:
            continue
        card.power_delta += int(params.get("amount", 0))
        if card.zone == "deck" and eid in player.deck:
            player.deck.remove(eid)
        elif card.zone == "destroyed" and eid in player.destroyed:
            player.destroyed.remove(eid)
        elif card.zone == "discard" and eid in player.discard:
            player.discard.remove(eid)
        elif card.zone in ("board", "hand"):
            continue
        else:
            continue
        card.zone = "hand"
        card.location = None
        card.revealed = True
        player.hand.append(eid)
    state.invalidate_power()


def _op_see_unrevealed_locations(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    state.players[_owner(state, ctx)].flags[
        "see_unrevealed_locations"
    ] = True


def _op_fill_hand_random(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    cost_delta = int(params.get("cost_delta", 0))
    candidates = [
        spec
        for spec in state.registry.cards.values()
        if not spec.token and spec.released and spec.ranked_legal
    ]
    while len(state.players[owner].hand) < 7 and candidates:
        spec = state.rng.choice(candidates)
        eid = state.new_card(spec.card_def_id, owner, "hand", created=True)
        state.players[owner].hand.append(eid)
        state.cards[eid].cost_delta += cost_delta


def _op_jump_to_lowest_power_location(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    destinations = [
        location
        for location in range(BOARD_LOCATIONS)
        if not state.lane_capacity_reached(owner, location)
    ]
    if not destinations:
        return
    lowest = min(state.lane_power(owner, location) for location in destinations)
    location = next(
        location
        for location in destinations
        if state.lane_power(owner, location) == lowest
    )
    card = state.cards[ctx.source_eid]
    if card.zone == "discard" and ctx.source_eid in state.players[owner].discard:
        state.players[owner].discard.remove(ctx.source_eid)
    card.zone = "board"
    card.location = location
    card.revealed = True
    card.turn_resolved = state.turn
    state.players[owner].lanes[location].append(ctx.source_eid)
    state.assign_reveal_order(ctx.source_eid)
    state.invalidate_power()


def _op_draw_on_turn(state: MatchState, ctx: EffectContext, params: Mapping[str, Any]) -> None:
    state.cards[ctx.source_eid].flags["draw_on_turn"] = int(params.get("turn", 0))


def _op_angel_replace_destroyed_card(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    if source.flags.get("angel_used") or source.zone not in {"hand", "deck"}:
        return
    location = ctx.location
    if location is None or state.lane_capacity_reached(source.owner, location):
        return
    player = state.players[source.owner]
    if source.zone == "hand" and ctx.source_eid in player.hand:
        player.hand.remove(ctx.source_eid)
    elif source.zone == "deck" and ctx.source_eid in player.deck:
        player.deck.remove(ctx.source_eid)
    else:
        return
    source.zone = "board"
    source.location = location
    source.revealed = False
    source.turn_resolved = None
    source.flags["angel_used"] = True
    player.lanes[location].append(ctx.source_eid)
    state.assign_reveal_order(ctx.source_eid)
    state.invalidate_power()


def _op_use_destroyed_card_on_reveal(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    destroyed_eid = ctx.trigger_card
    source = state.cards[ctx.source_eid]
    if (
        source.zone != "board"
        or destroyed_eid is None
        or destroyed_eid not in state.cards
        or destroyed_eid == ctx.source_eid
    ):
        return
    previous = source.copied_def_id
    source.copied_def_id = _effective_def_id(state, destroyed_eid)
    try:
        run_effects(
            state,
            ctx.source_eid,
            "on_reveal",
            location=source.location,
            player=source.owner,
        )
    finally:
        source.copied_def_id = previous
        state.invalidate_power()


def _op_split_negative_power_among_enemies(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    enemies = [
        eid
        for eid in state.all_board_cards()
        if state.cards[eid].owner != source.owner
        and state.cards[eid].revealed
    ]
    if not enemies:
        return
    for _ in range(abs(int(params.get("amount", -7)))):
        state.cards[state.rng.choice(enemies)].power_delta -= 1
    state.invalidate_power()


def _op_chance_transform_self(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    card = state.cards[ctx.source_eid]
    if card.zone != "board" or state.rng.random() >= float(
        params.get("chance", 0.0)
    ):
        return
    card.def_id = str(params["card_def_id"])
    card.power_delta = 0
    card.cost_delta = 0
    card.revealed = True
    state.invalidate_power()


def _op_increase_all_costs_next_turn(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    state.flags["cost_increase_turn"] = state.turn + 1
    state.flags["cost_increase_amount"] = int(params.get("amount", 1))
    state.flags["cost_increase_maximum"] = int(params.get("maximum", 6))


def _simulate_end_game_move(
    state: MatchState, eid: int, destination: int
) -> int | None:
    card = state.cards[eid]
    source = card.location
    if source is None or state.lane_capacity_reached(card.owner, destination):
        return None
    state.players[card.owner].lanes[source].remove(eid)
    state.players[card.owner].lanes[destination].append(eid)
    card.location = destination
    state.invalidate_power()
    winner, _ = state.compute_result()
    state.players[card.owner].lanes[destination].remove(eid)
    state.players[card.owner].lanes[source].append(eid)
    card.location = source
    state.invalidate_power()
    return winner


def _move_at_game_end(state: MatchState, eid: int, destination: int) -> None:
    card = state.cards[eid]
    source = card.location
    if source is None or state.lane_capacity_reached(card.owner, destination):
        return
    state.players[card.owner].lanes[source].remove(eid)
    state.players[card.owner].lanes[destination].append(eid)
    card.location = destination
    card.previous_location = source
    state.invalidate_power()


def _op_move_self_to_winning_game_location(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    card = state.cards[ctx.source_eid]
    if card.zone != "board" or card.location is None:
        return
    if state.compute_result()[0] == card.owner:
        return
    candidates = [
        location
        for location in range(BOARD_LOCATIONS)
        if location != card.location
    ]
    state.rng.shuffle(candidates)
    for destination in candidates:
        if _simulate_end_game_move(state, ctx.source_eid, destination) == card.owner:
            _move_at_game_end(state, ctx.source_eid, destination)
            return


def _op_move_self_to_losing_game_location(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    card = state.cards[ctx.source_eid]
    if card.zone != "board" or card.location is None:
        return
    current_winner = state.compute_result()[0]
    if current_winner is not None and current_winner != card.owner:
        return
    candidates = [
        location
        for location in range(BOARD_LOCATIONS)
        if location != card.location
    ]
    state.rng.shuffle(candidates)
    for destination in candidates:
        winner = _simulate_end_game_move(state, ctx.source_eid, destination)
        if winner is not None and winner != card.owner:
            _move_at_game_end(state, ctx.source_eid, destination)
            return


def _op_discard_random_and_gain_power(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    if source.zone != "board" or not state.players[source.owner].hand:
        return
    eid = state.rng.choice(state.players[source.owner].hand)
    gained = state._spec_of(eid).power + state.cards[eid].power_delta
    if state.discard(eid, cause="dracula"):
        source.power_delta += gained
        state.invalidate_power()


def _op_jump_from_deck_to_lowest_power_location(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    source = state.cards[ctx.source_eid]
    if source.zone != "deck" or ctx.source_eid not in state.players[source.owner].deck:
        return
    destinations = [
        location
        for location in range(BOARD_LOCATIONS)
        if not state.lane_capacity_reached(source.owner, location)
    ]
    if not destinations:
        return
    lowest = min(
        state.lane_power(source.owner, location) for location in destinations
    )
    location = state.rng.choice(
        [
            destination
            for destination in destinations
            if state.lane_power(source.owner, destination) == lowest
        ]
    )
    state.players[source.owner].deck.remove(ctx.source_eid)
    source.zone = "board"
    source.location = location
    source.revealed = True
    source.turn_resolved = state.turn
    state.players[source.owner].lanes[location].append(ctx.source_eid)
    state.assign_reveal_order(ctx.source_eid)
    state.invalidate_power()


EFFECTS: dict[str, Callable[[MatchState, EffectContext, Mapping[str, Any]], None]] = {
    "modify_power": _op_modify_power,
    "phastos_buff_deck": _op_phastos_buff_deck,
    "buff_own_ongoing_cards": _op_buff_own_ongoing_cards,
    "buff_last_character_each_player_last_turn": (
        _op_buff_last_character_each_player_last_turn
    ),
    "high_evolutionary_unlock": _op_high_evolutionary_unlock,
    "jane_foster_judge": _op_jane_foster_judge,
    "psylocke_quickdraw_hand_cost": _op_psylocke_quickdraw_hand_cost,
    "red_hulk_quickdraw_power": _op_red_hulk_quickdraw_power,
    "red_wolf_quickdraw_self_and_hand": (
        _op_red_wolf_quickdraw_self_and_hand
    ),
    "thanos_mark_quickdraw": _op_thanos_mark_quickdraw,
    "fire_loaded_infinity_shots": _op_fire_loaded_infinity_shots,
    "space_shot": _op_space_shot,
    "reality_shot": _op_reality_shot,
    "soul_shot": _op_soul_shot,
    "block_opponent_next_bonus_energy": (
        _op_block_opponent_next_bonus_energy
    ),
    "afflict_random_enemies_here": _op_afflict_random_enemies_here,
    "afflict_random_enemies_here_per_unspent_energy": (
        _op_afflict_random_enemies_here_per_unspent_energy
    ),
    "modify_power_per_snap": _op_modify_power_per_snap,
    "buff_last_character_per_two_card_turn": (
        _op_buff_last_character_per_two_card_turn
    ),
    "gain_next_turn_energy_per_unspent_turn": (
        _op_gain_next_turn_energy_per_unspent_turn
    ),
    "vampire_killmonger_steals_opponent_hand_power": (
        _op_vampire_killmonger_steals_opponent_hand_power
    ),
    "boost_trigger_card_by_source_power": _op_boost_trigger_card_by_source_power,
    "multiply_power": _op_multiply_power,
    "double_self_once_on_trigger": _op_double_self_once_on_trigger,
    "set_power": _op_set_power,
    "destroy": _op_destroy,
    "destroy_first_other_here": _op_destroy_first_other_here,
    "discard_to_destroy_random_enemy": _op_discard_to_destroy_random_enemy,
    "discard_lowest_character_and_reduce_self": _op_discard_lowest_character_and_reduce_self,
    "move_highest_enemy_here_or_destroy": _op_move_highest_enemy_here_or_destroy,
    "destroy_other_here": _op_destroy_other_here,
    "destroy_other_here_and_move_losing": _op_destroy_other_here_and_move_losing,
    "destroy_lowest_power_at_other_locations": _op_destroy_lowest_power_at_other_locations,
    "destroy_random_created_enemy_here": _op_destroy_random_created_enemy_here,
    "destroy_random_weaker_enemy_here": _op_destroy_random_weaker_enemy_here,
    "silence_random_enemy_character_here": _op_silence_random_enemy_character_here,
    "silence_first_front_enemy_cards_here": (
        _op_silence_first_front_enemy_cards_here
    ),
    "steal_all_power_from_random_front_enemy_here": (
        _op_steal_all_power_from_random_front_enemy_here
    ),
    "gain_power_of_random_front_enemy_here": (
        _op_gain_power_of_random_front_enemy_here
    ),
    "afflict_front_row_enemies_all_locations": (
        _op_afflict_front_row_enemies_all_locations
    ),
    "silence_random_character_in_opponent_hand": _op_silence_random_character_in_opponent_hand,
    "destroy_highest_here_to_afflict_random_enemy": _op_destroy_highest_here_to_afflict_random_enemy,
    "discard": _op_discard,
    "move": _op_move,
    "add_to_hand": _op_add_to_hand,
    "add_to_deck": _op_add_to_deck,
    "buff_leftmost_hand": _op_buff_leftmost_hand,
    "split_cost_reduction_own_deck": _op_split_cost_reduction_own_deck,
    "set_power_to_card_in_front": _op_set_power_to_card_in_front,
    "copy_highest_cost_on_reveal_and_ongoing": (
        _op_copy_highest_cost_on_reveal_and_ongoing
    ),
    "return_to_hand": _op_return_to_hand,
    "beast_return_other_revealed_here_next_turn_cost": (
        _op_beast_return_other_revealed_here_next_turn_cost
    ),
    "add_ebony_blade_from_discarded_card": (
        _op_add_ebony_blade_from_discarded_card
    ),
    "add_random_main_card_to_hand_adjusted": (
        _op_add_random_main_card_to_hand_adjusted
    ),
    "add_random_character_to_hand": _op_add_random_character_to_hand,
    "add_random_min_cost_with_delayed_discount": (
        _op_add_random_min_cost_with_delayed_discount
    ),
    "add_named_cards_to_hand": _op_add_named_cards_to_hand,
    "add_distinct_random_tokens_to_hand": (
        _op_add_distinct_random_tokens_to_hand
    ),
    "arm_next_played_card_move_to_here": (
        _op_arm_next_played_card_move_to_here
    ),
    "draw_stones_from_deck": _op_draw_stones_from_deck,
    "steal_power_from_trigger_card": _op_steal_power_from_trigger_card,
    "delay_all_cards_played_next_turn_until_game_end": (
        _op_delay_all_cards_played_next_turn_until_game_end
    ),
    "add_random_main_card_from_deck_here_hidden": (
        _op_add_random_main_card_from_deck_here_hidden
    ),
    "grow_zombie_horde": _op_grow_zombie_horde,
    "grow_zombie_horde_and_self_by_its_power": (
        _op_grow_zombie_horde_and_self_by_its_power
    ),
    "grow_zombie_horde_per_right_location": (
        _op_grow_zombie_horde_per_right_location
    ),
    "buff_random_created_cards": _op_buff_random_created_cards,
    "double_named_card_power": _op_double_named_card_power,
    "add_drone_here_with_named_card_power": (
        _op_add_drone_here_with_named_card_power
    ),
    "move_lowest_enemy_here_to_named_card": (
        _op_move_lowest_enemy_here_to_named_card
    ),
    "zombie_horde_steals_random_power_from_opponent_hand": (
        _op_zombie_horde_steals_random_power_from_opponent_hand
    ),
    "trigger_this_location_effect": _op_trigger_this_location_effect,
    "silence_locations_through_next_turn": (
        _op_silence_locations_through_next_turn
    ),
    "weapon_x_wolverine_rage": _op_weapon_x_wolverine_rage,
    "blink_swap_last_played_with_deck_cost_at_least": (
        _op_blink_swap_last_played_with_deck_cost_at_least
    ),
    "steal_random_power_from_opponent_hand": (
        _op_steal_random_power_from_opponent_hand
    ),
    "return_with_doubled_power": _op_return_with_doubled_power,
    "return_with_zero_cost": _op_return_with_zero_cost,
    "return_with_bonus_power": _op_return_with_bonus_power,
    "return_other_here_buff_per_returned": _op_return_other_here_buff_per_returned,
    "return_with_cost_delta": _op_return_with_cost_delta,
    "return_and_buff_self_and_random_play": _op_return_and_buff_self_and_random_play,
    "add_zero_cost_copies": _op_add_zero_cost_copies,
    "draw_or_buff_if_losing_here": _op_draw_or_buff_if_losing_here,
    "add_copy_to_other_locations": _op_add_copy_to_other_locations,
    "destroy_other_locations": _op_destroy_other_locations,
    "destroy_other_locations_entities": _op_destroy_other_locations_entities,
    "destroy_other_here_and_gain_power": _op_destroy_other_here_and_gain_power,
    "draw": _op_draw,
    "draw_named_card_from_deck": _op_draw_named_card_from_deck,
    "draw_random_created_card": _op_draw_random_created_card,
    "draw_all_cost_eq": _op_draw_all_cost_eq,
    "draw_card_min_power": _op_draw_card_min_power,
    "location_draw_on_reveal_each": _op_location_draw_on_reveal_each,
    "knights_vow_hand_adjust": _op_knights_vow_hand_adjust,
    "gain_energy": _op_gain_energy,
    "discard_fixed_for_energy": _op_discard_fixed_for_energy,
    "gain_energy_next_turn": _op_gain_energy_next_turn,
    "set_max_energy_to_self_power": _op_set_max_energy_to_self_power,
    "lose_max_energy": _op_lose_max_energy,
    "steal_energy": _op_steal_energy,
    "switch_sides": _op_switch_sides,
    "switch_lowest_power_other_here": _op_switch_lowest_power_other_here,
    "switch_negative_cards_or_destroy": _op_switch_negative_cards_or_destroy,
    "destroy_self_if_full_here": _op_destroy_self_if_full_here,
    "request_choice": _op_request_choice,
    "copy_hand": _op_copy_hand,
    "copy_last_played_to_hand": _op_copy_last_played_to_hand,
    "move_last_played_here": _op_move_last_played_here,
    "set_top_deck_costs": _op_set_top_deck_costs,
    "add_to_other_locations": _op_add_to_other_locations,
    "add_to_random_location": _op_add_to_random_location,
    "add_to_self_location": _op_add_to_self_location,
    "add_named_to_location": _op_add_named_to_location,
    "create_tokens_here": _op_create_tokens_here,
    "replace_self_with_named": _op_replace_self_with_named,
    "replace_self_with_hand_or_deck": _op_replace_self_with_hand_or_deck,
    "replace_location": _op_replace_location,
    "replace_location_named": _op_replace_location_named,
    "copy_location_to_others": _op_copy_location_to_others,
    "swap_other_locations": _op_swap_other_locations,
    "flood_location": _op_flood_location,
    "remove_abilities": _op_remove_abilities,
    "buff_random_other_cards": _op_buff_random_other_cards,
    "buff_own_moved_this_turn": _op_buff_own_moved_this_turn,
    "buff_random_hand_repeated": _op_buff_random_hand_repeated,
    "discard_leftmost_and_add_same_cost": _op_discard_leftmost_and_add_same_cost,
    "buff_random_characters_in_hand_and_lock": _op_buff_random_characters_in_hand_and_lock,
    "buff_random_one_cost_cards": _op_buff_random_one_cost_cards,
    "buff_random_other_per_hand_card": _op_buff_random_other_per_hand_card,
    "buff_weaker_characters_in_hand": _op_buff_weaker_characters_in_hand,
    "buff_random_character_per_cost": _op_buff_random_character_per_cost,
    "reduce_random_hand_costs_by_play_cost_variety": _op_reduce_random_hand_costs_by_play_cost_variety,
    "afflict_random_enemies_per_unspent_energy": _op_afflict_random_enemies_per_unspent_energy,
    "discard_low_cost_and_afflict_distinct_enemies": _op_discard_low_cost_and_afflict_distinct_enemies,
    "buff_self_and_enable_next_turn_move": _op_buff_self_and_enable_next_turn_move,
    "put_created_card_from_hand_here": _op_put_created_card_from_hand_here,
    "put_random_hand_card_here": _op_put_random_hand_card_here,
    "copy_other_revealed_here_to_hand": _op_copy_other_revealed_here_to_hand,
    "copy_and_activate_card_in_front": (
        _op_copy_and_activate_card_in_front
    ),
    "add_rocks_buffed_per_front_characters": (
        _op_add_rocks_buffed_per_front_characters
    ),
    "morph_self_to_named": _op_morph_self_to_named,
    "swap_lowest_front_row_card_with_deck": (
        _op_swap_lowest_front_row_card_with_deck
    ),
    "recruit_lowest_cost_opponent_deck_here": _op_recruit_lowest_cost_opponent_deck_here,
    "shuffle_into_opponent_deck": _op_shuffle_into_opponent_deck,
    "shuffle_rocks_into_losing_decks": _op_shuffle_rocks_into_losing_decks,
    "banish": _op_banish,
    "swap_cost_power_deck": _op_swap_cost_power_deck,
    "reset_power_here": _op_reset_power_here,
    "arm_watch_here": _op_arm_watch_here,
    "arm_skip_watch_here": _op_arm_skip_watch_here,
    "clear_skip_watch": _op_clear_skip_watch,
    "arm_next_card": _op_arm_next_card,
    "arm_next_card_no_ability": _op_arm_next_card_no_ability,
    "arm_next_card_power_from_self": _op_arm_next_card_power_from_self,
    "arm_next_card_bonus_and_move_right": _op_arm_next_card_bonus_and_move_right,
    "arm_next_card_destroy_for_source": _op_arm_next_card_destroy_for_source,
    "arm_next_character_swap": _op_arm_next_character_swap,
    "limit_all_card_costs_through_next_turn": _op_limit_all_card_costs_through_next_turn,
    "regenerate": _op_regenerate,
    "run_from_hand_to_random_location": _op_run_from_hand_to_random_location,
    "return_graveyards_to_hand_buffed": _op_return_graveyards_to_hand_buffed,
    "destroy_trigger_and_mark_once": _op_destroy_trigger_and_mark_once,
    "shuffle_lowest_power_here_for_energy": _op_shuffle_lowest_power_here_for_energy,
    "repeat_other_on_reveal_here": _op_repeat_other_on_reveal_here,
    "repeat_other_on_reveal_here_and_destroy": _op_repeat_other_on_reveal_here_and_destroy,
    "transform_others_to_highest_power_copy": _op_transform_others_to_highest_power_copy,
    "morph_into_random_opponent_hand": _op_morph_into_random_opponent_hand,
    "transform_trigger_card_to_random_cost": _op_transform_trigger_card_to_random_cost,
    "transform_trigger_card_to_random_same_cost_character": (
        _op_transform_trigger_card_to_random_same_cost_character
    ),
    "steal_power_from_random_revealed_enemy": (
        _op_steal_power_from_random_revealed_enemy
    ),
    "add_trigger_card_power_to_owner_deck_top": (
        _op_add_trigger_card_power_to_owner_deck_top
    ),
    "swap_trigger_card_with_random_owner_deck_card": (
        _op_swap_trigger_card_with_random_owner_deck_card
    ),
    "transform_lowest_power_here_cost_plus_one": _op_transform_lowest_power_here_cost_plus_one,
    "transform_other_characters_here_cost_plus_one": _op_transform_other_characters_here_cost_plus_one,
    "replace_hand_text_same_cost": _op_replace_hand_text_same_cost,
    "steal_text_random_enemy_ongoing_here": _op_steal_text_random_enemy_ongoing_here,
    "steal_text_highest_cost_opponent_hand": _op_steal_text_highest_cost_opponent_hand,
    "copy_random_ongoing_text_to_other_characters_here": _op_copy_random_ongoing_text_to_other_characters_here,
    "mysterio_add_illusion": _op_mysterio_add_illusion,
    "mysterio_swap_illusion_power": _op_mysterio_swap_illusion_power,
    "gladiator_add_random_enemy_deck_card": _op_gladiator_add_random_enemy_deck_card,
    "grandmaster_move_and_repeat_here": _op_grandmaster_move_and_repeat_here,
    "leader_copy_highest_power_played_this_turn": _op_leader_copy_highest_power_played_this_turn,
    "arm_next_double_at_self_location": _op_arm_next_double_at_self_location,
    "buff_characters_here": _op_buff_characters_here,
    "merge_self_into_random_ally_here": _op_merge_self_into_random_ally_here,
    "merge_side_into_symbiote": _op_merge_side_into_symbiote,
    "copy_random_ongoing_abilities": _op_copy_random_ongoing_abilities,
    "add_guardians_to_hand": _op_add_guardians_to_hand,
    "add_random_incantation": _op_add_random_incantation,
    "add_extremely_random_skill": _op_add_extremely_random_skill,
    "dormammu_begin_ritual": _op_dormammu_begin_ritual,
    "dormammu_ritual": _op_dormammu_ritual,
    "agatha_game_start": _op_agatha_game_start,
    "herbie_choose_program": _op_herbie_choose_program,
    "herbie_activate": _op_herbie_activate,
    "kang_replace": _op_kang_replace,
    "zombie_choose_characters": _op_zombie_choose_characters,
    "zombie_transform_selected": _op_zombie_transform_selected,
    "sinister_six_game_start": _op_sinister_six_game_start,
    "rama_tut_use_past_on_reveals": (
        _op_rama_tut_use_past_on_reveals
    ),
    "arm_nico_spell": _op_arm_nico_spell,
    "techno_organic_infect_and_copy": (
        _op_techno_organic_infect_and_copy
    ),
    "prowler_add_thief_tools": _op_prowler_add_thief_tools,
    "buff_highest_here_and_move_right": (
        _op_buff_highest_here_and_move_right
    ),
    "spiderman_noir_top_character": _op_spiderman_noir_top_character,
    "destroy_play_and_revive_if_snapped": (
        _op_destroy_play_and_revive_if_snapped
    ),
    "spdr_merge_and_grant_moveable": _op_spdr_merge_and_grant_moveable,
    "phoenix_revive_random_destroyed_and_merge": (
        _op_phoenix_revive_random_destroyed_and_merge
    ),
    "strange_supreme_buff_from_merge": (
        _op_strange_supreme_buff_from_merge
    ),
    "merge_random_created_card_into_self": (
        _op_merge_random_created_card_into_self
    ),
    "surge_buff_top_deck_card": _op_surge_buff_top_deck_card,
    "surge_retrigger_if_target_resolved": (
        _op_surge_retrigger_if_target_resolved
    ),
    "shuffle_started_in_deck_base_costs": (
        _op_shuffle_started_in_deck_base_costs
    ),
    "mole_man_banish_top_and_create_rocks": (
        _op_mole_man_banish_top_and_create_rocks
    ),
    "doctor_octopus_leftmost_hand_to_deck_random_character_buff_both": (
        _op_doctor_octopus_leftmost_hand_to_deck_random_character_buff_both
    ),
    "zombie_black_cat_discard_another_and_jump_to_fewest": (
        _op_zombie_black_cat_discard_another_and_jump_to_fewest
    ),
    "drax_buff_and_move_to_greater_power": (
        _op_drax_buff_and_move_to_greater_power
    ),
    "replace_deck_with_opponent_starting_deck_minus_one": (
        _op_replace_deck_with_opponent_starting_deck_minus_one
    ),
    "aurora_buff_each_ability_type_here": (
        _op_aurora_buff_each_ability_type_here
    ),
    "galactus_choose_herald": _op_galactus_choose_herald,
    "galactus_gain_power_if_winning_herald": (
        _op_galactus_gain_power_if_winning_herald
    ),
    "punisher_mark_empty_location": _op_punisher_mark_empty_location,
    "gain_max_energy_only": _op_gain_max_energy_only,
    "return_sanctum_discard_if_full": (
        _op_return_sanctum_discard_if_full
    ),
    "clea_add_flames": _op_clea_add_flames,
    "sub_mariner_add_one_cost": _op_sub_mariner_add_one_cost,
    "venus_additional_buff": _op_venus_additional_buff,
    "madame_web_grant_moveable": _op_madame_web_grant_moveable,
    "web_sling_grant_moveable": _op_web_sling_grant_moveable,
    "khonshu_return_next_phase": _op_khonshu_return_next_phase,
    "resurrect_discarded_character_other_location_set_base_power": (
        _op_resurrect_discarded_character_other_location_set_base_power
    ),
    "shang_chi_add_ten_rings": _op_shang_chi_add_ten_rings,
    "shang_chi_upgrade_ten_rings": _op_shang_chi_upgrade_ten_rings,
    "buff_all_other_here": _op_buff_all_other_here,
    "merge_lowest_cost_other_into_self_and_copy": _op_merge_lowest_cost_other_into_self_and_copy,
    "merge_self_into_trigger_card": _op_merge_self_into_trigger_card,
    "copy_leftmost_hand_adjust": _op_copy_leftmost_hand_adjust,
    "merge_last_card_into_self_and_double": _op_merge_last_card_into_self_and_double,
    "merge_deck_until_power": _op_merge_deck_until_power,
    "resurrect_highest_enemy_graveyard_here": _op_resurrect_highest_enemy_graveyard_here,
    "resurrect_random_destroyed_here_buffed": _op_resurrect_random_destroyed_here_buffed,
    "destroy_random_enemies_up_to_total_cost": _op_destroy_random_enemies_up_to_total_cost,
    "resurrect_random_discard_here": _op_resurrect_random_discard_here,
    "resurrect_random_three_cost_here": _op_resurrect_random_three_cost_here,
    "resurrect_destroyed_last_turn_here": _op_resurrect_destroyed_last_turn_here,
    "resurrect_discarded_by_cost": _op_resurrect_discarded_by_cost,
    "resurrect_all_destroyed_random_locations": _op_resurrect_all_destroyed_random_locations,
    "banish_to_resurrect_highest_here": _op_banish_to_resurrect_highest_here,
    "add_copy_to_old_location": _op_add_copy_to_old_location,
    "opening_hand": _op_opening_hand,
    "copy_random_six_cost_text": _op_copy_random_six_cost_text,
    "arishem_add_twelve_cards": _op_arishem_add_twelve_cards,
    "shuffle_cards_into_deck": _op_shuffle_cards_into_deck,
    "buff_owner_card_and_put_in_hand_if_not_in_play": (
        _op_buff_owner_card_and_put_in_hand_if_not_in_play
    ),
    "see_unrevealed_locations": _op_see_unrevealed_locations,
    "fill_hand_random": _op_fill_hand_random,
    "jump_to_lowest_power_location": _op_jump_to_lowest_power_location,
    "draw_on_turn": _op_draw_on_turn,
    "follow_moved_card": _op_follow_moved_card,
    "buff_and_return_last_moved": _op_buff_and_return_last_moved,
    "move_other_here_right": _op_move_other_here_right,
    "move_enemy_played_here_away": _op_move_enemy_played_here_away,
    "move_with_random_enemy": _op_move_with_random_enemy,
    "move_last_opponent_played_here": _op_move_last_opponent_played_here,
    "grant_moveable": _op_grant_moveable,
    "grant_moveable_here_next_turn": _op_grant_moveable_here_next_turn,
    "add_to_another_location": _op_add_to_another_location,
    "add_random_character_to_each_location": _op_add_random_character_to_each_location,
    "askanison_spawn_one_cost_card_at_another_location": _op_askanison_spawn_one_cost_card_at_another_location,
    "increment_askanison_created_cost": _op_increment_askanison_created_cost,
    "buff_random_card_at_each_other_location": _op_buff_random_card_at_each_other_location,
    "buff_random_card_at_each_location": _op_buff_random_card_at_each_location,
    "buff_other_here_and_move_right": _op_buff_other_here_and_move_right,
    "buff_other_here_and_hand": _op_buff_other_here_and_hand,
    "move_self_random": _op_move_self_random,
    "move_self_to_trigger_card_and_buff": (
        _op_move_self_to_trigger_card_and_buff
    ),
    "move_trigger_card_to_other_location": (
        _op_move_trigger_card_to_other_location
    ),
    "move_moved_card_random_once_per_turn": (
        _op_move_moved_card_random_once_per_turn
    ),
    "put_random_hand_card_into_old_location": (
        _op_put_random_hand_card_into_old_location
    ),
    "buff_random_other_here": _op_buff_random_other_here,
    "buff_owner_card_here": _op_buff_owner_card_here,
    "first_exactly_two_draw": _op_first_exactly_two_draw,
    "first_fill_gain_max_energy": _op_first_fill_gain_max_energy,
    "first_fill_add_random_card_cost_zero": (
        _op_first_fill_add_random_card_cost_zero
    ),
    "first_fill_buff_other_locations": _op_first_fill_buff_other_locations,
    "buff_random_card_at_each_full_location": _op_buff_random_card_at_each_full_location,
    "modify_and_move_highest_here": _op_modify_and_move_highest_here,
    "modify_power_per_other_here": _op_modify_power_per_other_here,
    "modify_power_per_unspent_energy": _op_modify_power_per_unspent_energy,
    "modify_power_per_enemy_here": _op_modify_power_per_enemy_here,
    "afflict_random_enemy_here": _op_afflict_random_enemy_here,
    "afflict_random_enemy_here_and_move_right": _op_afflict_random_enemy_here_and_move_right,
    "afflict_random_enemy_here_equal_self_power": _op_afflict_random_enemy_here_equal_self_power,
    "afflict_highest_cost_enemy": _op_afflict_highest_cost_enemy,
    "steal_from_random_enemy_here": _op_steal_from_random_enemy_here,
    "steal_power_from_highest_enemy_here": _op_steal_power_from_highest_enemy_here,
    "afflict_moved_enemy": _op_afflict_moved_enemy,
    "steal_power_from_moved_card": _op_steal_power_from_moved_card,
    "invert_lowest_power_here": _op_invert_lowest_power_here,
    "buff_self_for_distinct_power_here": _op_buff_self_for_distinct_power_here,
    "buff_cards_at_turn_side": _op_buff_cards_at_turn_side,
    "buff_self_per_bonus_energy": _op_buff_self_per_bonus_energy,
    "gain_energy_if_increased_power_in_play": _op_gain_energy_if_increased_power_in_play,
    "buff_hand_if_winning_else_move_self": _op_buff_hand_if_winning_else_move_self,
    "reduce_random_hand_cost_per_unspent_energy": _op_reduce_random_hand_cost_per_unspent_energy,
    "zero_one_cost_through_next_turn": _op_zero_one_cost_through_next_turn,
    "buff_self_per_high_cost_here_and_hand": _op_buff_self_per_high_cost_here_and_hand,
    "buff_end_of_turn_cards": _op_buff_end_of_turn_cards,
    "activate_other_cards_here_without_consuming": _op_activate_other_cards_here_without_consuming,
    "repeat_end_of_turn_this_turn": _op_repeat_end_of_turn_this_turn,
    "buff_random_moveable_hand_if_moved": _op_buff_random_moveable_hand_if_moved,
    "afflict_other_here_then_destroy_nonpositive": _op_afflict_other_here_then_destroy_nonpositive,
    "buff_self_or_double_once_if_full": _op_buff_self_or_double_once_if_full,
    "move_self_if_snapped": _op_move_self_if_snapped,
    "reduce_cost_or_buff_random_hand": _op_reduce_cost_or_buff_random_hand,
    "buff_self_and_two_hand_if_highest_power": _op_buff_self_and_two_hand_if_highest_power,
    "buff_self_once_full_destroy_weaker_enemy": _op_buff_self_once_full_destroy_weaker_enemy,
    "ares_deck_compare": _op_ares_deck_compare,
    "steal_from_each_other_here": _op_steal_from_each_other_here,
    "steal_from_first_deck_character_per_winning_location": _op_steal_from_first_deck_character_per_winning_location,
    "steal_from_random_enemy_here_per_distinct_own_cost": _op_steal_from_random_enemy_here_per_distinct_own_cost,
    "power_per_other_played_this_turn": _op_power_per_other_played_this_turn,
    "buff_cards_played_this_turn": _op_buff_cards_played_this_turn,
    "set_power_to_previous_played": _op_set_power_to_previous_played,
    "power_per_increased_other": _op_power_per_increased_other,
    "steal_from_opponent_deck_top": _op_steal_from_opponent_deck_top,
    "steal_power_from_cards": _op_steal_power_from_cards,
    "set_opponent_deck_top_cost_until": _op_set_opponent_deck_top_cost_until,
    "copy_deck_top_text": _op_copy_deck_top_text,
    "copy_bottom_enemy_deck_text": _op_copy_bottom_enemy_deck_text,
    "steal_text_random_enemy_activate_here": (
        _op_steal_text_random_enemy_activate_here
    ),
    "copy_random_on_reveal_here_text": _op_copy_random_on_reveal_here_text,
    "angel_replace_destroyed_card": _op_angel_replace_destroyed_card,
    "use_destroyed_card_on_reveal": _op_use_destroyed_card_on_reveal,
    "split_negative_power_among_enemies": (
        _op_split_negative_power_among_enemies
    ),
    "chance_transform_self": _op_chance_transform_self,
    "increase_all_costs_next_turn": _op_increase_all_costs_next_turn,
    "move_self_to_winning_game_location": (
        _op_move_self_to_winning_game_location
    ),
    "move_self_to_losing_game_location": (
        _op_move_self_to_losing_game_location
    ),
    "discard_random_and_gain_power": _op_discard_random_and_gain_power,
    "jump_from_deck_to_lowest_power_location": (
        _op_jump_from_deck_to_lowest_power_location
    ),
    "copy_text_same_location_revealed_this_turn": _op_copy_text_same_location_revealed_this_turn,
    "copy_text_last_played_on_reveal": _op_copy_text_last_played_on_reveal,
    "copy_text_random_on_reveal_hand": _op_copy_text_random_on_reveal_hand,
    "copy_text_from_deck_by_unspent_energy": _op_copy_text_from_deck_by_unspent_energy,
    "use_highest_cost_on_reveal_in_hand": _op_use_highest_cost_on_reveal_in_hand,
    "copy_text_last_played_ongoing": _op_copy_text_last_played_ongoing,
    "add_to_opponent_hand": _op_add_to_opponent_hand,
    "move_enemy_cost_in_here": _op_move_enemy_cost_in_here,
    "buff_alone_cards_other_locations": _op_buff_alone_cards_other_locations,
    "copy_lowest_cost_other_here": _op_copy_lowest_cost_other_here,
    "play_deck_top_here": _op_play_deck_top_here,
    "play_random_hand_card_here": _op_play_random_hand_card_here,
    "play_random_cost_hand_to_other_locations": _op_play_random_cost_hand_to_other_locations,
    "copy_random_deck_to_hand_set": _op_copy_random_deck_to_hand_set,
    "banish_top_deck_reward": _op_banish_top_deck_reward,
    "copy_lowest_cost_opponent_hand": _op_copy_lowest_cost_opponent_hand,
    "pull_lowest_power_opponent_hand_here": _op_pull_lowest_power_opponent_hand_here,
    "destroy_other_here_copy_other_locations": _op_destroy_other_here_copy_other_locations,
    "copy_source_to_hand": _op_copy_source_to_hand,
    "copy_opening_hand_to_hand": _op_copy_opening_hand_to_hand,
    "copy_source_here": _op_copy_source_here,
    "move_source_random": _op_move_source_random,
    "copy_source_to_opponent_hand": _op_copy_source_to_opponent_hand,
    "copy_source_other_location": _op_copy_source_other_location,
    "copy_source_exact_other_location": _op_copy_source_exact_other_location,
    "fill_here_with_copies": _op_fill_here_with_copies,
    "modify_hand_cost": _op_modify_hand_cost,
    "modify_cost": _op_modify_cost,
    "set_cost_and_power": _op_set_cost_and_power,
}
