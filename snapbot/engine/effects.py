"""Card trigger/effect interpreter.

Card specs in ``snapbot/cards/data/implemented.json`` are declarative: an event
plus a list of ops. This module implements the ops. Adding a new card should
normally mean adding DSL, not adding Python, unless it needs a genuinely new
mechanic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping

from snapbot.engine.state import BOARD_LOCATIONS, LANE_CAPACITY, MatchState


@dataclass
class EffectContext:
    source_eid: int
    event: str
    location: int | None
    player: int | None
    old_location: int | None = None
    moved: int | None = None
    trigger_params: Mapping[str, Any] | None = None

    @property
    def owner(self) -> int:
        raise RuntimeError("owner is resolved from the source card")


def _owner(state: MatchState, ctx: EffectContext) -> int:
    return state.cards[ctx.source_eid].owner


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

    def has_trigger(eid: int) -> Mapping[str, Any] | None:
        spec = state.registry.card(state.cards[eid].def_id)
        if state.cards[eid].no_ability or any(st.get("op") == "remove_abilities" for st in spec.statics):
            return None
        for trigger in spec.triggers:
            if trigger.get("event") != event:
                continue
            params = trigger.get("params") or {}
            if event == "after_you_play":
                if player is not None and state.cards[eid].owner != player:
                    continue
                if params.get("here_only") and location is not None and state.cards[eid].location != location:
                    continue
            return trigger
        return None

    if event == "on_reveal":
        candidates = [card] if card is not None else []
    elif event in ("on_destroyed", "on_discarded", "game_start"):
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
    elif event == "end_of_turn":
        candidates = list(state.all_board_cards())
    else:
        candidates = list(state.all_board_cards())

    for eid in candidates:
        if eid is None:
            continue
        card_state = state.cards[eid]
        if card_state.zone not in ("board", "destroyed", "discard", "hand", "deck"):
            continue
        trigger = has_trigger(eid)
        if trigger is None:
            continue
        if event == "on_reveal":
            if state.location_effect(card_state.location, "location_block_on_reveal"):
                continue
            # Cosmo blocks On Reveal abilities at his location.
            if any(
                any(st.get("op") == "block_on_reveal_here" for st in state.registry.card(state.cards[o].def_id).statics)
                and state.is_ability_active(o)
                for o in state.all_board_cards()
                if state.cards[o].location == card_state.location
            ):
                continue
        if event != "on_destroyed" and event != "on_discarded" and not state.is_ability_active(eid):
            # game_start triggers happen before cards are on the board
            if event != "game_start":
                continue
        sources.append(eid)
    return sources


def run_effects(
    state: MatchState,
    source_eid: int,
    event: str,
    *,
    location: int | None = None,
    player: int | None = None,
    old_location: int | None = None,
    moved: int | None = None,
) -> None:
    spec = state.registry.card(state.cards[source_eid].def_id)
    if event == "on_reveal":
        source_card = state.cards[source_eid]
        for other in state.all_board_cards():
            if other == source_eid or state.cards[other].location != source_card.location:
                continue
            has_cosmo = any(
                static.get("op") == "block_on_reveal_here"
                for static in state.registry.card(state.cards[other].def_id).statics
            )
            if has_cosmo and state.is_ability_active(other):
                return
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
            trigger_params=trigger.get("params") or {},
        )
        if not _check_condition(state, ctx, trigger.get("condition")):
            continue
        for effect in trigger.get("effects", ()):
            handler = EFFECTS.get(str(effect.get("op")))
            if handler is None:
                raise KeyError(f"unknown effect op: {effect.get('op')!r} on {spec.card_def_id}")
            handler(state, ctx, effect)


def run_effects_list(
    state: MatchState,
    source_eid: int,
    effects: Iterable[Mapping[str, Any]],
    *,
    event: str = "location_play",
    location: int | None = None,
    player: int | None = None,
    moved: int | None = None,
) -> None:
    ctx = EffectContext(
        source_eid=source_eid,
        event=event,
        location=location if location is not None else state.cards[source_eid].location,
        player=player,
        moved=moved,
        trigger_params={},
    )
    for effect in effects:
        handler = EFFECTS.get(str(effect.get("op")))
        if handler is None:
            raise KeyError(f"unknown effect op: {effect.get('op')!r}")
        handler(state, ctx, effect)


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
    if op == "played_here_this_turn":
        return location is not None and bool(player.plays_by_location[location])
    if op == "is_middle_location":
        return location == 1
    if op == "side_full_here":
        return location is not None and len(player.lanes[location]) >= LANE_CAPACITY
    if op == "only_card_here":
        return location is not None and len(player.lanes[location]) == 1
    if op == "hand_size_at_most":
        return len(player.hand) <= int(condition.get("n", 1))
    if op == "enemy_cards_here_at_least":
        opponent = state.players[1 - card.owner]
        return location is not None and len(opponent.lanes[location]) >= int(condition.get("n", 4))
    raise KeyError(f"unknown condition op: {op}")


# ---------------------------------------------------------------------------
# Target selectors
# ---------------------------------------------------------------------------
def _select(state: MatchState, ctx: EffectContext, target: str, params: Mapping[str, Any]) -> list[int]:
    source = state.cards[ctx.source_eid]
    owner = source.owner
    opponent = 1 - owner
    location = ctx.location if ctx.location is not None else source.location
    if target == "self":
        return [ctx.source_eid]
    if target == "your_cards":
        return [eid for eid in state.all_board_cards() if state.cards[eid].owner == owner]
    if target == "all_cards":
        return list(state.all_board_cards())
    if target == "your_other_cards":
        return [eid for eid in state.all_board_cards() if state.cards[eid].owner == owner and eid != ctx.source_eid]
    if target == "your_hand":
        return list(state.players[owner].hand)
    if target == "hand_random":
        hand = state.players[owner].hand
        return [state.rng.choice(hand)] if hand else []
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
    if target == "all_cards_here":
        if location is None:
            return []
        return list(state.players[0].lanes[location]) + list(state.players[1].lanes[location])
    if target == "all_ongoing_here":
        if location is None:
            return []
        return [
            eid
            for eid in list(state.players[0].lanes[location]) + list(state.players[1].lanes[location])
            if "ongoing" in state.registry.card(state.cards[eid].def_id).keywords
        ]
    if target == "deck_top":
        deck = state.players[owner].deck
        return [deck[0]] if deck else []
    if target == "hand_rightmost":
        hand = state.players[owner].hand
        return [hand[-1]] if hand else []
    if target == "hand_highest_cost":
        hand = state.players[owner].hand
        if not hand:
            return []
        best = max(state.cost_of(eid) for eid in hand)
        return [eid for eid in hand if state.cost_of(eid) == best]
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
    if target == "opponent_hand_highest_cost":
        hand = state.players[opponent].hand
        if not hand:
            return []
        best = max(state.cost_of(eid) for eid in hand)
        return [eid for eid in hand if state.cost_of(eid) == best][:1]
    if target == "opponent_play_here":
        if location is None:
            return []
        return list(state.players[opponent].plays_by_location[location])
    if target == "your_highest_power_other":
        candidates = [eid for eid in state.all_board_cards() if state.cards[eid].owner == owner and eid != ctx.source_eid]
        if not candidates:
            return []
        best = max(state.card_power(eid) for eid in candidates)
        return [eid for eid in candidates if state.card_power(eid) == best]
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
        state.cards[eid].power_delta += amount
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
        targets = [eid for eid in targets if state.cost_of(eid) <= int(max_cost)]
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
        else:
            destination = card.location + int(params.get("direction", 0))
        if destination is None or not (0 <= destination < BOARD_LOCATIONS):
            continue
        state.move_card(eid, destination)


def _op_add_to_hand(state: MatchState, ctx: EffectContext, params: Mapping[str, Any]) -> None:
    owner = _owner(state, ctx)
    count = int(params.get("count", 1))
    source = str(params.get("source", "card_def"))
    opponent = 1 - owner
    for _ in range(count):
        if source == "card_def":
            new_eid = state.new_card(str(params["card_def_id"]), owner, "hand", created=True)
            state.players[owner].hand.append(new_eid)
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
            for cost in costs:
                candidates = [
                    spec
                    for spec in state.registry.cards.values()
                    if not spec.token and (cost is None or spec.cost == cost)
                ]
                if not candidates:
                    continue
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
    if state.cost_of(eid) >= 5:
        state.cards[eid].cost_delta -= 1
    state.invalidate_power()


def _op_return_to_hand(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    for eid in _select(state, ctx, str(params.get("target", "self")), params):
        card = state.cards[eid]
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
    if params.get("both_players"):
        state.draw(0, count)
        state.draw(1, count)
    else:
        state.draw(owner, count)


def _op_gain_energy(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    amount = int(params.get("amount", 1))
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


def _op_grant_moveable(
    state: MatchState, ctx: EffectContext, params: Mapping[str, Any]
) -> None:
    owner = _owner(state, ctx)
    location = ctx.location if ctx.location is not None else state.cards[ctx.source_eid].location
    if location is None:
        return
    state.players[owner].flags.setdefault("moveable_grants", []).append(
        {
            "destination": location,
            "starts_turn": state.turn + 1,
            "expires_turn": state.turn + int(params.get("turns", 1)),
            "amount": int(params.get("amount", 1)),
        }
    )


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
        state.cards[eid].cost_delta += amount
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


def _op_copy_hand(state: MatchState, ctx: EffectContext, params: Mapping[str, Any]) -> None:
    owner = _owner(state, ctx)
    originals = list(state.players[owner].hand)
    for eid in originals:
        template = state.cards[eid]
        new_eid = state.new_card(template.def_id, owner, "hand", created=True)
        state.players[owner].hand.append(new_eid)


def _op_add_to_other_locations(state: MatchState, ctx: EffectContext, params: Mapping[str, Any]) -> None:
    owner = _owner(state, ctx)
    source_location = ctx.location if ctx.location is not None else state.cards[ctx.source_eid].location
    def_id = str(params["card_def_id"])
    count = int(params.get("count", 1))
    for location in range(BOARD_LOCATIONS):
        if location == source_location:
            continue
        for _ in range(count):
            if state.lane_capacity_reached(owner, location):
                break
            eid = state.new_card(def_id, owner, "board", location=location, created=True)
            state.players[owner].lanes[location].append(eid)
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


def _op_shuffle_into_opponent_deck(state: MatchState, ctx: EffectContext, params: Mapping[str, Any]) -> None:
    owner = 1 - _owner(state, ctx)
    count = int(params.get("count", 1))
    for _ in range(count):
        eid = state.new_card(str(params["card_def_id"]), owner, "deck", created=True)
        deck = state.players[owner].deck
        position = state.rng.randrange(len(deck) + 1)
        deck.insert(position, eid)


def _op_banish(state: MatchState, ctx: EffectContext, params: Mapping[str, Any]) -> None:
    for eid in _select(state, ctx, str(params.get("target", "opponent_deck_lowest_cost")), params):
        card = state.cards[eid]
        if card.zone == "deck":
            state.players[card.owner].deck.remove(eid)
            card.zone = "removed"
            state.log.append({"event": "banish", "eid": eid, "turn": state.turn})


def _op_arm_watch_here(state: MatchState, ctx: EffectContext, params: Mapping[str, Any]) -> None:
    card = state.cards[ctx.source_eid]
    card.flags["watch"] = {
        "turn": state.turn + 1,
        "location": ctx.location,
        "amount": int(params.get("amount", 0)),
    }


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


def _op_draw_on_turn(state: MatchState, ctx: EffectContext, params: Mapping[str, Any]) -> None:
    state.cards[ctx.source_eid].flags["draw_on_turn"] = int(params.get("turn", 0))


EFFECTS: dict[str, Callable[[MatchState, EffectContext, Mapping[str, Any]], None]] = {
    "modify_power": _op_modify_power,
    "multiply_power": _op_multiply_power,
    "set_power": _op_set_power,
    "destroy": _op_destroy,
    "discard_to_destroy_random_enemy": _op_discard_to_destroy_random_enemy,
    "move_highest_enemy_here_or_destroy": _op_move_highest_enemy_here_or_destroy,
    "destroy_other_here": _op_destroy_other_here,
    "discard": _op_discard,
    "move": _op_move,
    "add_to_hand": _op_add_to_hand,
    "add_to_deck": _op_add_to_deck,
    "buff_leftmost_hand": _op_buff_leftmost_hand,
    "return_to_hand": _op_return_to_hand,
    "return_with_doubled_power": _op_return_with_doubled_power,
    "return_with_zero_cost": _op_return_with_zero_cost,
    "return_with_bonus_power": _op_return_with_bonus_power,
    "add_zero_cost_copies": _op_add_zero_cost_copies,
    "draw_or_buff_if_losing_here": _op_draw_or_buff_if_losing_here,
    "add_copy_to_other_locations": _op_add_copy_to_other_locations,
    "destroy_other_locations": _op_destroy_other_locations,
    "destroy_other_here_and_gain_power": _op_destroy_other_here_and_gain_power,
    "draw": _op_draw,
    "gain_energy": _op_gain_energy,
    "gain_energy_next_turn": _op_gain_energy_next_turn,
    "switch_sides": _op_switch_sides,
    "destroy_self_if_full_here": _op_destroy_self_if_full_here,
    "request_choice": _op_request_choice,
    "copy_hand": _op_copy_hand,
    "add_to_other_locations": _op_add_to_other_locations,
    "replace_location": _op_replace_location,
    "remove_abilities": _op_remove_abilities,
    "buff_random_other_cards": _op_buff_random_other_cards,
    "shuffle_into_opponent_deck": _op_shuffle_into_opponent_deck,
    "banish": _op_banish,
    "arm_watch_here": _op_arm_watch_here,
    "arm_next_card": _op_arm_next_card,
    "regenerate": _op_regenerate,
    "add_copy_to_old_location": _op_add_copy_to_old_location,
    "opening_hand": _op_opening_hand,
    "draw_on_turn": _op_draw_on_turn,
    "follow_moved_card": _op_follow_moved_card,
    "move_other_here_right": _op_move_other_here_right,
    "move_enemy_played_here_away": _op_move_enemy_played_here_away,
    "grant_moveable": _op_grant_moveable,
    "add_to_another_location": _op_add_to_another_location,
    "move_self_random": _op_move_self_random,
    "buff_random_other_here": _op_buff_random_other_here,
    "buff_owner_card_here": _op_buff_owner_card_here,
    "modify_and_move_highest_here": _op_modify_and_move_highest_here,
    "modify_power_per_other_here": _op_modify_power_per_other_here,
    "copy_lowest_cost_other_here": _op_copy_lowest_cost_other_here,
    "copy_source_to_hand": _op_copy_source_to_hand,
    "copy_source_here": _op_copy_source_here,
    "move_source_random": _op_move_source_random,
    "copy_source_to_opponent_hand": _op_copy_source_to_opponent_hand,
    "copy_source_other_location": _op_copy_source_other_location,
    "fill_here_with_copies": _op_fill_here_with_copies,
    "modify_hand_cost": _op_modify_hand_cost,
    "modify_cost": _op_modify_cost,
}
