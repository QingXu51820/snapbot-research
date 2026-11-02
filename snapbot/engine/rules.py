"""Turn structure, reveal order and end-of-match rules.

Everything here is a *documented default* that the recorder calibrates against
real matches (see ``snapbot.collectors.calibration``). If the live client
disagrees, change :class:`RuleSpec` rather than special-casing the engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from snapbot.cards import Registry, default_registry
from snapbot.engine.state import BOARD_LOCATIONS, LANE_CAPACITY, LocationInPlay, MatchState


@dataclass(frozen=True)
class RuleSpec:
    initial_hand: int = 3
    draw_per_turn: int = 1
    max_energy: int = 6
    base_turns: int = 6
    lane_capacity: int = LANE_CAPACITY
    retreat_divisor: int = 2
    stake_per_snap: int = 2
    max_stake: int = 8
    one_snap_per_player: bool = True


def build_locations(registry: Registry, rng) -> tuple[list[LocationInPlay], list[str]]:
    keys = sorted(registry.locations)
    rng.shuffle(keys)
    played = keys[:BOARD_LOCATIONS]
    remaining = keys[BOARD_LOCATIONS:]
    return [LocationInPlay(def_id=key) for key in played], remaining


def choose_replacement_location(state: MatchState, mode: str = "random") -> str | None:
    if mode == "ruins":
        return "Ruins"
    if not state.location_deck:
        return "Ruins"
    index = state.rng.randrange(len(state.location_deck))
    return state.location_deck.pop(index)


def new_match(
    deck0: Sequence[str],
    deck1: Sequence[str],
    *,
    seed: int = 0,
    registry: Registry | None = None,
    rules: RuleSpec | None = None,
) -> MatchState:
    registry = registry or default_registry()
    rules = rules or RuleSpec()
    state = MatchState(seed=seed, registry=registry)
    state.total_turns = rules.base_turns
    state.locations, state.location_deck = build_locations(registry, state.rng)
    for index, deck in enumerate((deck0, deck1)):
        player = state.players[index]
        player.deck = [state.new_card(def_id, index, "deck") for def_id in deck]
        state.rng.shuffle(player.deck)
        player.max_energy = 0
    state.turn = 0
    # Game Start triggers run before the initial draw; they only inspect the deck.
    from snapbot.engine.effects import run_effects

    for index in range(2):
        for eid in list(state.players[index].deck):
            spec = registry.card(state.cards[eid].def_id)
            if any(trigger.get("event") == "game_start" for trigger in spec.triggers):
                run_effects(state, eid, "game_start")
    for index in range(2):
        opening = [eid for eid in state.players[index].deck if state.cards[eid].flags.get("opening_hand")]
        for eid in opening:
            state.players[index].deck.remove(eid)
            state.cards[eid].zone = "hand"
            state.players[index].hand.append(eid)
        state.draw(index, max(0, rules.initial_hand - len(state.players[index].hand)))
    start_turn(state, rules)
    return state


def start_turn(state: MatchState, rules: RuleSpec | None = None) -> None:
    rules = rules or RuleSpec()
    state.turn += 1
    for player in state.players:
        player.reset_turn()
        player.max_energy = min(rules.max_energy, state.turn)
        player.energy = player.max_energy
        bonus = int(player.flags.pop("energy_next_turn", 0))
        player.energy += bonus
        player.max_energy += bonus
    location = state.turn - 1
    if 0 <= location < BOARD_LOCATIONS:
        state.locations[location].revealed = True
        apply_location_reveal(state, location)
    for index in range(2):
        forced = None
        if state.turn == 2 and any(state.cards[eid].def_id == "Domino" for eid in state.players[index].deck):
            forced = "Domino"
        state.draw(index, rules.draw_per_turn, forced_def_id=forced)
    state.fire_trigger("start_of_turn")
    state.invalidate_power()
    if state.turn == 1:
        winner = state.rng.randrange(2)
        state.players[0].priority = winner == 0
        state.players[1].priority = winner == 1


def apply_location_reveal(state: MatchState, location: int) -> None:
    loc = state.locations[location]
    spec = state.registry.location(loc.def_id)
    for effect in spec.effects:
        op = effect.get("op")
        if op == "location_extra_turn":
            state.total_turns = max(state.total_turns, 7)
        elif op == "location_reveal_energy":
            for player in state.players:
                player.energy += int(effect.get("amount", 0))
        elif op == "location_reveal_draw":
            for index in range(2):
                state.draw(index, int(effect.get("count", 1)))
        elif op == "location_add_to_each":
            def_id = str(effect.get("card_def_id", "Squirrel"))
            for owner in range(2):
                for lane_index in range(BOARD_LOCATIONS):
                    if state.lane_capacity_reached(owner, lane_index):
                        continue
                    eid = state.new_card(def_id, owner, "board", location=lane_index, created=True)
                    new_card = state.cards[eid]
                    new_card.revealed = True
                    new_card.turn_resolved = state.turn
                    state.players[owner].lanes[lane_index].append(eid)
        elif op == "location_discard_each":
            for index in range(2):
                hand = state.players[index].hand
                if hand:
                    state.discard(state.rng.choice(hand), cause="location")
        elif op == "location_draw_one_cost":
            for index in range(2):
                targets = [eid for eid in state.players[index].deck if state.cost_of(eid) == 1]
                if targets:
                    eid = state.rng.choice(targets)
                    state.players[index].deck.remove(eid)
                    state.cards[eid].zone = "hand"
                    state.players[index].hand.append(eid)
        elif op == "location_transform_turn":
            state.flags.setdefault("transform_turn", []).append((location, int(effect.get("turn", 4))))
        elif op == "location_end_game_after_turn":
            state.flags.setdefault("end_game_after_turn", []).append(int(effect.get("turn", 4)))
    state.invalidate_power()


def resolve_turn(state: MatchState, rules: RuleSpec | None = None) -> None:
    rules = rules or RuleSpec()
    from snapbot.engine.effects import run_effects, triggered_sources

    for eid in reveal_order(state):
        card = state.cards[eid]
        if card.zone != "board":
            continue
        card.revealed = True
        card.turn_resolved = state.turn
        state.invalidate_power()
        repeats = 1
        if card.location is not None:
            repeats += sum(
                1
                for other in state.players[card.owner].lanes[card.location]
                if other != eid
                and state.is_ability_active(other)
                and any(
                    static.get("op") == "repeat_on_reveal_here"
                    for static in state.registry.card(
                        state.cards[other].def_id
                    ).statics
                )
            )
        for _ in range(repeats):
            run_effects(
                state,
                eid,
                "on_reveal",
                location=card.location,
                player=card.owner,
            )

    state.invalidate_power()

    _resolve_scheduled_location_effects(state)
    for eid in list(triggered_sources(state, "end_of_turn")):
        run_effects(state, eid, "end_of_turn", location=state.cards[eid].location)

    for location in range(BOARD_LOCATIONS):
        amount = state.location_effect_amount(location, "location_end_turn_power")
        if not amount:
            continue
        for owner in range(2):
            for eid in list(state.players[owner].lanes[location]):
                if amount < 0 and state.is_immovable(eid):
                    continue
                state.cards[eid].power_delta += amount
    state.invalidate_power()

    power = (state.total_power(0), state.total_power(1))
    if power[0] != power[1]:
        state.players[0].priority = power[0] > power[1]
        state.players[1].priority = power[1] > power[0]
    elif state.players[0].priority == state.players[1].priority:
        winner = state.rng.randrange(2)
        state.players[0].priority = winner == 0
        state.players[1].priority = winner == 1

    for player in state.players:
        for eid in list(player.hand) + list(player.deck):
            state.cards[eid].played_this_turn = False
        for lane in player.lanes:
            for eid in lane:
                state.cards[eid].moved_this_turn = False
                state.cards[eid].moves_this_turn = 0

    for turn_limit in state.flags.get("end_game_after_turn", []):
        if state.turn >= int(turn_limit):
            state.finish()
            return

    transforms = [entry for entry in state.flags.get("transform_turn", []) if entry[1] == state.turn + 1]
    for location, _turn in transforms:
        new_def = choose_replacement_location(state)
        if new_def:
            state.locations[location] = LocationInPlay(def_id=new_def, revealed=True, replaced_turn=state.turn + 1)
            apply_location_reveal(state, location)

    if state.turn >= state.total_turns:
        state.finish()
        return
    for player in state.players:
        player.moved_last_turn = any(
            state.cards[eid].moved_this_turn for lane in player.lanes for eid in lane
        )
        player.played_last_turn = player.cards_played_this_turn
        player.unspent_energy_last_turn = player.energy
    start_turn(state, rules)


def _resolve_scheduled_location_effects(state: MatchState) -> None:
    for location in range(BOARD_LOCATIONS):
        effect = state.location_effect(location, "location_scheduled_effect")
        if not effect or int(effect.get("turn", -1)) != state.turn:
            continue
        for operation in effect.get("effects", ()):
            op = operation.get("op")
            amount = int(operation.get("amount", 0))
            if op == "destroy_all_here":
                for owner in range(2):
                    for eid in list(state.players[owner].lanes[location]):
                        state.destroy(eid, cause="location_schedule")
            elif op == "set_power_here":
                for owner in range(2):
                    for eid in list(state.players[owner].lanes[location]):
                        current = state.card_power(eid)
                        state.cards[eid].power_delta += amount - current
                state.invalidate_power()
            elif op == "modify_power_here":
                for owner in range(2):
                    for eid in list(state.players[owner].lanes[location]):
                        state.cards[eid].power_delta += amount
                state.invalidate_power()
            elif op == "move_all_right":
                for owner in range(2):
                    for source in (1, 0):
                        if source + 1 >= BOARD_LOCATIONS:
                            continue
                        for eid in list(state.players[owner].lanes[source]):
                            state.move_card(eid, source + 1)
            elif op == "destroy_losing_side":
                winner = state.lane_winner(location)
                if winner is None:
                    continue
                loser = 1 - winner
                for eid in list(state.players[loser].lanes[location]):
                    state.destroy(eid, cause="location_schedule")
            elif op == "draw_winning_here":
                winner = state.lane_winner(location)
                if winner is not None:
                    state.draw(winner, amount)


def reveal_order(state: MatchState) -> list[int]:
    """Priority player's first card, then the opponent's, alternating."""

    if state.players[0].priority and not state.players[1].priority:
        first = 0
    elif state.players[1].priority and not state.players[0].priority:
        first = 1
    else:
        first = 0
    plays = [
        [eid for eid in state.players[owner].plays_in_order if state.cards[eid].zone == "board"]
        for owner in range(2)
    ]
    order: list[int] = []
    for index in range(max((len(plays[0]), len(plays[1])))):
        for owner in (first, 1 - first):
            if index < len(plays[owner]):
                order.append(plays[owner][index])
    return order
