"""Turn structure, reveal order and end-of-match rules.

Everything here is a *documented default* that the recorder calibrates against
real matches (see ``snapbot.collectors.calibration``). If the live client
disagrees, change :class:`RuleSpec` rather than special-casing the engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from snapbot.cards import Registry, default_registry
from snapbot.engine.state import (
    BOARD_LOCATIONS,
    HAND_LIMIT,
    LANE_CAPACITY,
    LocationInPlay,
    MatchState,
)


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


# These sets are the executable coverage contract for timing-sensitive
# location rules. If an OTA adds a location operation in one of these phases,
# the active-catalogue coverage test fails until the resolver handles it.
LOCATION_END_TURN_OPS = frozenset(
    {
        "location_end_turn_add_if_none_in_hand",
        "location_end_turn_buff_each_hand",
        "location_end_turn_buff_exactly_two_played",
        "location_end_turn_buff_front_row",
        "location_end_turn_copy_opponent_deck_top_per_snapper",
        "location_end_turn_destroy_all_if_multiple",
        "location_end_turn_destroy_lowest_and_replace_per_snapper",
        "location_end_turn_fight",
        "location_end_turn_grow_horde",
        "location_end_turn_highest_cost_power",
        "location_end_turn_lowest_power",
        "location_end_turn_move_highest_per_snapper",
        "location_end_turn_move_per_snapper",
        "location_end_turn_move_random_movable_card_here",
        "location_end_turn_other_location_power",
        "location_end_turn_power",
        "location_end_turn_reduce_each_hand_cost",
        "location_skip_destroy_cards_here",
    }
)

SCHEDULED_LOCATION_OPS = frozenset(
    {
        "add_card_from_each_hand",
        "add_named_to_losing_side",
        "add_named_to_winning_side",
        "add_random_card_each_side_here",
        "add_random_min_cost_each_side",
        "buff_winning_side_here",
        "destroy_all_but_highest_cost_here",
        "destroy_all_here",
        "destroy_losing_side",
        "destroy_random_revealed_here_distribute_power_same_side",
        "destroy_random_revealed_here_replace_higher_cost",
        "draw_if_winning_else_grow_horde",
        "draw_winning_here",
        "end_game",
        "flood_other_locations",
        "gain_energy_each",
        "grant_max_energy_winner",
        "merge_all_here_into_symbiote",
        "modify_power_here",
        "move_all_here_random_other",
        "move_all_right",
        "reduce_hand_cost_if_power_here",
        "repeat_on_reveal_all_revealed_here",
        "replace_other_location_named",
        "resurrect_owner_destroyed_cards_from_location_or_deck_here",
        "return_all_here_double_power",
        "ruin_random_location",
        "set_power_here",
        "shuffle_hand_draw",
        "shuffle_location_positions",
        "split_power_among_all_here",
        "switch_all_cards_here",
        "transform_all_here",
        "transform_all_revealed_here_random",
        "transform_into_other_location",
    }
)

RELATIVE_LOCATION_OPS = frozenset(
    {
        "add_card_from_each_hand",
        "add_zero_power_copy_from_each_hand",
    }
)


def build_locations(
    registry: Registry,
    rng,
    location_pool: Sequence[str] | None = None,
) -> tuple[list[LocationInPlay], list[str]]:
    if location_pool:
        keys = sorted(
            {
                spec.def_id
                for def_id in location_pool
                if (spec := registry.try_location(def_id)) is not None
            }
        )
    else:
        keys = sorted(registry.locations)
    if not keys:
        raise ValueError("location pool has no executable locations")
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
    location_def_ids: Sequence[str] | None = None,
    location_pool: Sequence[str] | None = None,
) -> MatchState:
    registry = registry or default_registry()
    rules = rules or RuleSpec()
    state = MatchState(seed=seed, registry=registry)
    state.total_turns = rules.base_turns
    if location_def_ids:
        selected = list(location_def_ids[:BOARD_LOCATIONS])
        selected.extend(
            def_id
            for def_id in sorted(registry.locations)
            if def_id not in selected
        )
        state.locations = [
            LocationInPlay(def_id=def_id)
            for def_id in selected[:BOARD_LOCATIONS]
        ]
        state.location_deck = selected[BOARD_LOCATIONS:]
    else:
        state.locations, state.location_deck = build_locations(
            registry,
            state.rng,
            location_pool,
        )
    state.flags["initial_location_def_ids"] = [
        location.def_id for location in state.locations
    ]
    for index, deck in enumerate((deck0, deck1)):
        player = state.players[index]
        player.flags["starting_deck_def_ids"] = list(deck)
        player.deck = [
            state.new_card(def_id, index, "deck") for def_id in deck
        ]
        for eid in player.deck:
            state.cards[eid].started_in_deck = True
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
        state.players[index].flags["opening_hand_def_ids"] = [
            state.cards[eid].def_id
            for eid in state.players[index].hand
        ]
    start_turn(state, rules)
    return state


def start_turn(state: MatchState, rules: RuleSpec | None = None) -> None:
    rules = rules or RuleSpec()
    state.flags["post_staging"] = False
    state.turn += 1
    for player in state.players:
        player.reset_turn()
        player.flags.pop("skip_turn", None)
        player.max_energy = min(rules.max_energy, state.turn)
        player.energy = player.max_energy
        bonus = int(player.flags.pop("energy_next_turn", 0))
        blocked = bool(player.flags.pop("block_next_bonus_energy", False))
        if not (blocked and bonus > 0):
            player.energy += bonus
            player.max_energy += bonus
        arishem_turn = int(player.flags.get("arishem_energy_turn", -1))
        if (
            arishem_turn >= 0
            and state.turn >= arishem_turn
            and not player.flags.get("arishem_energy_granted")
        ):
            player.max_energy += 1
            player.energy += 1
            player.flags["arishem_energy_granted"] = True
    location = state.turn - 1
    if 0 <= location < BOARD_LOCATIONS:
        state.locations[location].revealed = True
        state.locations[location].revealed_turn = state.turn
        apply_location_reveal(state, location)
    if state.turn == 2 and any(
        (effect := state.location_effect(location, "location_skip_turn"))
        and int(effect.get("turn", -1)) == state.turn
        for location in range(BOARD_LOCATIONS)
    ):
        for player in state.players:
            player.energy = 0
            player.flags["skip_turn"] = True
    for source_location in list(
        state.flags.get("replace_other_location_each_turn", ())
    ):
        candidates = [
            target
            for target in range(BOARD_LOCATIONS)
            if target != source_location
        ]
        if not candidates:
            continue
        target = state.rng.choice(candidates)
        new_def = choose_replacement_location(state, mode="random")
        if new_def is None:
            continue
        state.locations[target] = LocationInPlay(
            def_id=new_def,
            revealed=True,
            replaced_turn=state.turn,
        )
        apply_location_reveal(state, target)
    for entry in state.flags.get("moveable_to_location_turn", ()):
        if int(entry.get("turn", -1)) != state.turn:
            continue
        for player in state.players:
            player.flags.setdefault("moveable_grants", []).append(
                {
                    "destination": int(entry["location"]),
                    "starts_turn": state.turn,
                    "expires_turn": state.turn,
                    "amount": 1,
                }
            )
    for entry in state.flags.get("moveable_here_turn", ()):
        if int(entry.get("turn", -1)) != state.turn:
            continue
        location = int(entry["location"])
        for player in state.players:
            for eid in player.lanes[location]:
                state.cards[eid].flags["moveable_turn"] = state.turn
    for player_index, player in enumerate(state.players):
        for location_index in range(BOARD_LOCATIONS):
            if not state.locations[location_index].revealed:
                continue
            lane = player.lanes[location_index]
            if (
                effect := state.location_effect(
                    location_index, "location_energy_if_empty"
                )
            ) and not lane:
                player.energy += int(effect.get("amount", 1))
            if (
                effect := state.location_effect(
                    location_index, "location_energy_if_side_full"
                )
            ) and len(lane) >= LANE_CAPACITY:
                player.energy += int(effect.get("amount", 1))
            if (
                effect := state.location_effect(
                    location_index, "location_energy_if_winning"
                )
            ) and state.lane_winner(location_index) == player_index:
                player.energy += int(effect.get("amount", 1))
            if (
                effect := state.location_effect(
                    location_index, "location_energy_if_snapped"
                )
            ) and player.snaps > 0:
                player.energy += int(effect.get("amount", 1))
            if effect := state.location_effect(
                location_index, "location_energy_if_power_at_least"
            ):
                if state.lane_power(player_index, location_index) >= int(
                    effect.get("min_power", 0)
                ):
                    player.energy += int(effect.get("amount", 1))
    for index in range(2):
        if state.players[index].flags.get("skip_turn"):
            continue
        forced = None
        if state.turn == 2 and any(state.cards[eid].def_id == "Domino" for eid in state.players[index].deck):
            forced = "Domino"
        state.draw(index, rules.draw_per_turn, forced_def_id=forced)
    for location in range(BOARD_LOCATIONS):
        effect = state.location_effect(
            location, "location_start_turn_swap_hands"
        )
        if effect and int(effect.get("turn", -1)) == state.turn:
            first_hand, second_hand = state.players[0].hand, state.players[1].hand
            state.players[0].hand, state.players[1].hand = second_hand, first_hand
            for eid in state.players[0].hand:
                state.cards[eid].owner = 0
            for eid in state.players[1].hand:
                state.cards[eid].owner = 1
            state.invalidate_power()
    state.fire_trigger("start_of_turn")
    state.refresh_nico_spells(0)
    state.refresh_nico_spells(1)
    state.invalidate_power()
    if state.turn == 1:
        winner = state.rng.randrange(2)
        state.players[0].priority = winner == 0
        state.players[1].priority = winner == 1
    state.flags["post_staging"] = True


def apply_location_reveal(state: MatchState, location: int) -> None:
    loc = state.locations[location]
    if loc.revealed_turn is None:
        loc.revealed_turn = state.turn
    if state.turn <= int(
        state.flags.get("locations_silenced_until_turn", -1)
    ):
        return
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
        elif op == "location_reveal_fill_each_side":
            def_id = str(effect.get("card_def_id", "Rock"))
            count = int(effect.get("count", 1))
            for owner in range(2):
                for _ in range(count):
                    if state.lane_capacity_reached(owner, location):
                        break
                    eid = state.new_card(
                        def_id,
                        owner,
                        "board",
                        location=location,
                        created=True,
                    )
                    state.players[owner].lanes[location].append(eid)
        elif op == "location_draw_then_banish_decks":
            for index in range(2):
                state.draw(index, int(effect.get("count", 3)))
                for eid in state.players[index].deck:
                    state.cards[eid].zone = "removed"
                    state.cards[eid].location = None
                state.players[index].deck.clear()
        elif op == "location_shuffle_rocks_each_deck":
            for index in range(2):
                for _ in range(int(effect.get("count", 4))):
                    eid = state.new_card(
                        str(effect.get("card_def_id", "Rock")),
                        index,
                        "deck",
                        created=True,
                    )
                    state.players[index].deck.append(eid)
                state.rng.shuffle(state.players[index].deck)
        elif op == "location_add_random_card_each_hand":
            candidates = [
                spec
                for spec in state.registry.cards.values()
                if spec.released and spec.ranked_legal and not spec.token
            ]
            for index in range(2):
                if len(state.players[index].hand) >= 7 or not candidates:
                    continue
                spec = state.rng.choice(candidates)
                eid = state.new_card(spec.card_def_id, index, "hand", created=True)
                state.players[index].hand.append(eid)
        elif op == "location_copy_random_opponent_hand":
            originals: list[int | None] = []
            for index in range(2):
                opponent_hand = state.players[1 - index].hand
                originals.append(
                    state.rng.choice(opponent_hand) if opponent_hand else None
                )
            for index, original_eid in enumerate(originals):
                if original_eid is None:
                    continue
                original = state.cards[original_eid]
                eid = state.new_card(original.def_id, index, "hand", created=True)
                copied = state.cards[eid]
                copied.cost_delta = original.cost_delta
                copied.power_delta = original.power_delta
                state.players[index].hand.append(eid)
        elif op == "location_add_random_high_power_card_each_hand":
            minimum = int(effect.get("min_power", 10))
            candidates = [
                spec
                for spec in state.registry.cards.values()
                if spec.released
                and spec.ranked_legal
                and not spec.token
                and spec.power >= minimum
            ]
            for index in range(2):
                if len(state.players[index].hand) >= 7 or not candidates:
                    continue
                spec = state.rng.choice(candidates)
                eid = state.new_card(spec.card_def_id, index, "hand", created=True)
                state.players[index].hand.append(eid)
        elif op == "location_add_series_one_zero_cost_each_hand":
            candidates = [
                spec
                for spec in state.registry.cards.values()
                if spec.released
                and spec.ranked_legal
                and not spec.token
                and spec.series == "1"
            ]
            for index in range(2):
                if len(state.players[index].hand) >= 7 or not candidates:
                    continue
                spec = state.rng.choice(candidates)
                eid = state.new_card(spec.card_def_id, index, "hand", created=True)
                state.cards[eid].cost_delta = -spec.cost
                state.players[index].hand.append(eid)
        elif op == "location_replace_decks_random":
            count = int(effect.get("count", 10))
            candidates = [
                spec
                for spec in state.registry.cards.values()
                if spec.released and spec.ranked_legal and not spec.token
            ]
            for index in range(2):
                for eid in state.players[index].deck:
                    state.cards[eid].zone = "banished"
                    state.cards[eid].location = None
                state.players[index].deck.clear()
                for _ in range(count):
                    if not candidates:
                        break
                    spec = state.rng.choice(candidates)
                    eid = state.new_card(spec.card_def_id, index, "deck", created=True)
                    state.players[index].deck.append(eid)
                state.rng.shuffle(state.players[index].deck)
        elif op == "location_shuffle_entire_board":
            order = list(range(BOARD_LOCATIONS))
            state.rng.shuffle(order)
            destination = {source: target for target, source in enumerate(order)}
            state.locations = [state.locations[index] for index in order]
            for player in state.players:
                player.lanes = [player.lanes[index] for index in order]
            for card in state.cards.values():
                if card.location is not None:
                    card.location = destination[card.location]
            state.invalidate_power()
        elif op == "location_replace_other_each_turn":
            state.flags.setdefault("replace_other_location_each_turn", []).append(location)
        elif op == "location_moveable_to_here_on_turn":
            state.flags.setdefault("moveable_to_location_turn", []).append(
                {
                    "location": location,
                    "turn": int(effect.get("turn", 6)),
                }
            )
        elif op == "location_moveable_here_on_turn":
            state.flags.setdefault("moveable_here_turn", []).append(
                {
                    "location": location,
                    "turn": int(effect.get("turn", 5)),
                }
            )
        elif op == "location_schedule_after_this_turn":
            state.flags.setdefault("scheduled_location_effects", []).append(
                {
                    "location": location,
                    "turn": state.turn,
                    "effects": list(effect.get("effects", ())),
                }
            )
        elif op == "location_fill_each_hand_random":
            candidates = [
                spec
                for spec in state.registry.cards.values()
                if spec.released and spec.ranked_legal and not spec.token
            ]
            for index in range(2):
                while len(state.players[index].hand) < 7 and candidates:
                    spec = state.rng.choice(candidates)
                    eid = state.new_card(spec.card_def_id, index, "hand", created=True)
                    state.players[index].hand.append(eid)
        elif op == "location_swap_leftmost_cards":
            first = state.players[0].hand[0] if state.players[0].hand else None
            second = state.players[1].hand[0] if state.players[1].hand else None
            if first is not None:
                state.players[0].hand.remove(first)
                state.cards[first].owner = 1
                state.players[1].hand.append(first)
            if second is not None:
                state.players[1].hand.remove(second)
                state.cards[second].owner = 0
                state.players[0].hand.append(second)
        elif op == "location_draw_opponent_deck_each":
            for index in range(2):
                opponent = state.players[1 - index]
                for _ in range(int(effect.get("count", 2))):
                    if (
                        not opponent.deck
                        or len(state.players[index].hand) >= HAND_LIMIT
                    ):
                        break
                    eid = opponent.deck.pop(0)
                    card = state.cards[eid]
                    card.owner = index
                    card.zone = "hand"
                    state.players[index].hand.append(eid)
                    state.fire_trigger("on_self_drawn", card=eid, player=index)
                    state.fire_trigger("on_any_card_drawn", card=eid, player=index)
        elif op == "location_destroy_other_locations":
            for target in range(BOARD_LOCATIONS):
                if target == location:
                    continue
                for owner in range(2):
                    for eid in list(state.players[owner].lanes[target]):
                        state.destroy(eid, cause="location_destroyed")
                state.locations[target] = LocationInPlay(
                    def_id="Ruins",
                    revealed=True,
                    replaced_turn=state.turn,
                )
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
        elif op == "location_add_named_each_side":
            def_id = str(effect["card_def_id"])
            for owner in range(2):
                if state.lane_capacity_reached(owner, location):
                    continue
                eid = state.new_card(
                    def_id,
                    owner,
                    "board",
                    location=location,
                    created=True,
                )
                card = state.cards[eid]
                card.revealed = True
                card.turn_resolved = state.turn
                state.players[owner].lanes[location].append(eid)
        elif op == "location_reveal_add_named_here_and_hand":
            here_def_id = str(effect["here"])
            hand_def_id = str(effect["hand"])
            for owner in range(2):
                if len(state.players[owner].hand) < 7:
                    hand_eid = state.new_card(
                        hand_def_id,
                        owner,
                        "hand",
                        created=True,
                    )
                    state.players[owner].hand.append(hand_eid)
                if state.lane_capacity_reached(owner, location):
                    continue
                eid = state.new_card(
                    here_def_id,
                    owner,
                    "board",
                    location=location,
                    created=True,
                )
                state.players[owner].lanes[location].append(eid)
                state.mark_card_resolved(eid)
        elif op == "location_reveal_add_named_to_hand_each_player":
            def_id = str(effect["card_def_id"])
            for owner in range(2):
                for _ in range(int(effect.get("count", 1))):
                    if len(state.players[owner].hand) >= 7:
                        break
                    eid = state.new_card(
                        def_id,
                        owner,
                        "hand",
                        created=True,
                    )
                    state.players[owner].hand.append(eid)
        elif op == "location_reveal_add_guardian_each_player":
            guardians = [
                "Mantis",
                "RocketRaccoon",
                "Starlord",
                "Groot",
                "Drax",
                "Gamora",
            ]
            for owner in range(2):
                if len(state.players[owner].hand) >= 7:
                    continue
                def_id = state.rng.choice(guardians)
                eid = state.new_card(
                    def_id, owner, "hand", created=True
                )
                state.players[owner].hand.append(eid)
        elif op == "location_reveal_add_random_food_fight_each_player":
            food_fight = [
                "Alioth",
                "Beast",
                "Cosmo",
                "Death",
                "DevilDinosaur",
                "Dracula",
                "DrDoom",
                "JeffTheBabyLandShark",
                "Leech",
                "MoonGirl",
                "Nebula",
                "SheHulk",
                "X23",
            ]
            for owner in range(2):
                if len(state.players[owner].hand) >= 7:
                    continue
                # Some variants can be absent from a stale local registry;
                # the compiled Ranked snapshot provides the full pool.
                available = [
                    def_id
                    for def_id in food_fight
                    if state.registry.try_card(def_id) is not None
                ]
                if not available:
                    continue
                def_id = state.rng.choice(available)
                eid = state.new_card(
                    def_id, owner, "hand", created=True
                )
                state.players[owner].hand.append(eid)
        elif op == "location_delay_all_reveals_this_turn":
            state.flags["delay_all_reveals_turn"] = state.turn
        elif op == "location_next_draw_copies_last":
            for player in state.players:
                player.flags["time_theater_pending_copy_draw"] = True
        elif op == "location_reveal_add_random_activate_here_each_player":
            candidates = [
                spec
                for spec in state.registry.cards.values()
                if spec.released
                and spec.ranked_legal
                and not spec.token
                and any(
                    trigger.get("event") == "activate"
                    for trigger in spec.triggers
                )
            ]
            state.rng.shuffle(candidates)
            for owner, spec in enumerate(candidates[:2]):
                if state.lane_capacity_reached(owner, location):
                    continue
                eid = state.new_card(
                    spec.card_def_id,
                    owner,
                    "board",
                    location=location,
                    created=True,
                )
                state.players[owner].lanes[location].append(eid)
                state.mark_card_resolved(eid)
        elif op == "location_reveal_discard_random_each_store":
            for owner in range(2):
                hand = state.players[owner].hand
                if not hand:
                    continue
                discarded = state.rng.choice(hand)
                if state.discard(discarded, cause="sanctum_infinitum"):
                    loc.flags[f"sanctum_discard_{owner}"] = discarded
        elif op == "location_add_distinct_random_from_pool_each_player":
            pool = list(effect.get("card_def_ids", ()))
            state.rng.shuffle(pool)
            for owner, def_id in enumerate(pool[:2]):
                if state.lane_capacity_reached(owner, location):
                    continue
                eid = state.new_card(
                    str(def_id),
                    owner,
                    "board",
                    location=location,
                    created=True,
                )
                card = state.cards[eid]
                card.revealed = True
                card.turn_resolved = state.turn
                state.players[owner].lanes[location].append(eid)
        elif op == "location_draw_each_then_drawn_card_steals_enemy_deck":
            drawn: dict[int, int] = {}
            for owner in range(2):
                if len(state.players[owner].hand) >= 7:
                    continue
                cards = state.draw(owner, 1)
                if cards:
                    drawn[owner] = cards[0]
            amount = int(effect.get("amount", 1))
            for owner, eid in drawn.items():
                enemy_deck = list(state.players[1 - owner].deck)
                if not enemy_deck:
                    continue
                for target in enemy_deck:
                    state.cards[target].power_delta -= amount
                state.cards[eid].power_delta += amount * len(enemy_deck)
            state.invalidate_power()
        elif op == "location_discard_replace_same_cost":
            for owner in range(2):
                hand = state.players[owner].hand
                if not hand:
                    continue
                discarded = state.rng.choice(hand)
                original_def = state.cards[discarded].def_id
                cost = state.declared_cost(discarded)
                if not state.discard(
                    discarded, cause="celestial_burial_ground"
                ):
                    continue
                candidates = [
                    candidate
                    for candidate in state.registry.cards.values()
                    if candidate.released
                    and candidate.ranked_legal
                    and not candidate.token
                    and candidate.cost == cost
                ]
                def_id = (
                    state.rng.choice(candidates).card_def_id
                    if candidates
                    else original_def
                )
                eid = state.new_card(
                    def_id, owner, "hand", created=True
                )
                state.players[owner].hand.append(eid)
        elif op == "location_add_cost_from_deck":
            for owner in range(2):
                if state.lane_capacity_reached(owner, location):
                    continue
                candidates = [
                    eid
                    for eid in state.players[owner].deck
                    if state.declared_cost(eid)
                    == int(effect.get("cost", -1))
                ]
                if not candidates:
                    continue
                eid = state.rng.choice(candidates)
                state.players[owner].deck.remove(eid)
                card = state.cards[eid]
                card.zone = "board"
                card.location = location
                card.revealed = True
                card.turn_resolved = state.turn
                state.players[owner].lanes[location].append(eid)
                state.assign_reveal_order(eid)
        elif op == "location_add_lowest_cost_from_each_deck":
            for owner in range(2):
                if state.lane_capacity_reached(owner, location):
                    continue
                deck = state.players[owner].deck
                if not deck:
                    continue
                lowest = min(state.declared_cost(eid) for eid in deck)
                candidates = [
                    eid
                    for eid in deck
                    if state.declared_cost(eid) == lowest
                ]
                eid = state.rng.choice(candidates)
                deck.remove(eid)
                card = state.cards[eid]
                card.zone = "board"
                card.location = location
                card.revealed = True
                card.turn_resolved = state.turn
                state.players[owner].lanes[location].append(eid)
                state.assign_reveal_order(eid)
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
        elif op == "location_draw_bottom":
            for index in range(2):
                for _ in range(int(effect.get("count", 1))):
                    deck = state.players[index].deck
                    if not deck:
                        break
                    eid = deck.pop()
                    state.cards[eid].zone = "hand"
                    state.players[index].hand.append(eid)
        elif op == "location_draw_cost":
            for index in range(2):
                for _ in range(int(effect.get("count", 1))):
                    targets = [
                        eid
                        for eid in state.players[index].deck
                        if state.cost_of(eid) == int(effect.get("cost", -1))
                    ]
                    if not targets:
                        break
                    eid = state.rng.choice(targets)
                    state.players[index].deck.remove(eid)
                    state.cards[eid].zone = "hand"
                    state.players[index].hand.append(eid)
        elif op == "location_copy_highest_cost_deck":
            for index in range(2):
                deck = state.players[index].deck
                if not deck:
                    continue
                highest = max(state.declared_cost(eid) for eid in deck)
                source = next(
                    eid for eid in deck if state.declared_cost(eid) == highest
                )
                eid = state.new_card(
                    state.cards[source].def_id, index, "hand", created=True
                )
                state.players[index].hand.append(eid)
        elif op == "location_copy_highest_cost_opponent_hand":
            for index in range(2):
                hand = state.players[1 - index].hand
                if not hand:
                    continue
                highest = max(state.cost_of(eid) for eid in hand)
                source = next(
                    eid for eid in hand if state.cost_of(eid) == highest
                )
                eid = state.new_card(
                    state.cards[source].def_id, index, "hand", created=True
                )
                state.players[index].hand.append(eid)
        elif op == "location_shuffle_hand_draw":
            count = int(effect.get("count", 1))
            for index in range(2):
                player = state.players[index]
                for eid in list(player.hand):
                    state.cards[eid].zone = "deck"
                    player.deck.append(eid)
                player.hand.clear()
                state.rng.shuffle(player.deck)
                state.draw(index, count)
        elif op == "location_add_random_cost_each_hand":
            cards = [
                spec
                for spec in state.registry.cards.values()
                if spec.cost == int(effect.get("cost", -1))
                and spec.released
                and spec.ranked_legal
            ]
            if cards:
                for index in range(2):
                    template = state.rng.choice(cards)
                    eid = state.new_card(
                        template.card_def_id, index, "hand", created=True
                    )
                    state.players[index].hand.append(eid)
        elif op == "location_modify_each_hand_cost":
            for index in range(2):
                hand = state.players[index].hand
                for eid in state.rng.sample(
                    hand, min(len(hand), int(effect.get("count", 1)))
                ):
                    state.cards[eid].cost_delta += int(
                        effect.get("amount", 0)
                    )
        elif op == "location_modify_each_hand_power":
            for index in range(2):
                for eid in state.players[index].hand:
                    state.cards[eid].power_delta += int(
                        effect.get("amount", 0)
                    )
        elif op == "location_transform_turn":
            state.flags.setdefault("transform_turn", []).append((location, int(effect.get("turn", 4))))
        elif op == "location_end_game_after_turn":
            state.flags.setdefault("end_game_after_turn", []).append(int(effect.get("turn", 4)))
        elif op == "location_reveal_discard_random_draw":
            for index in range(2):
                hand = state.players[index].hand
                if not hand:
                    continue
                discarded = state.rng.choice(hand)
                if state.discard(discarded, cause="weapon_x_facility"):
                    state.draw(index, 1)
        elif op == "location_replace_all_on_reveal":
            candidates = [
                def_id
                for def_id in sorted(state.registry.locations)
                if not any(
                    replacement.get("op")
                    == "location_replace_all_on_reveal"
                    for replacement in state.registry.location(def_id).effects
                )
            ]
            new_defs = [
                state.rng.choice(candidates) for _ in range(BOARD_LOCATIONS)
            ]
            for index, def_id in enumerate(new_defs):
                state.locations[index] = LocationInPlay(
                    def_id=def_id,
                    revealed=True,
                    replaced_turn=state.turn,
                )
                apply_location_reveal(state, index)
        elif op == "location_reveal_gain_energy_limit_one":
            for player in state.players:
                player.energy += int(effect.get("amount", 0))
                player.flags["play_limit_turn"] = state.turn
                player.flags["play_limit_count"] = int(
                    effect.get("play_limit", 1)
                )
        elif op == "location_force_play_here_this_turn":
            state.flags["forced_play_location"] = location
            state.flags["forced_play_turn"] = state.turn
    state.invalidate_power()


def _assign_next_priority(state: MatchState) -> None:
    lane_wins = [0, 0]
    for location in range(BOARD_LOCATIONS):
        winner = state.lane_winner(location)
        if winner is not None:
            lane_wins[winner] += 1
    if lane_wins[0] != lane_wins[1]:
        winner = 0 if lane_wins[0] > lane_wins[1] else 1
    else:
        power = (state.total_power(0), state.total_power(1))
        if power[0] != power[1]:
            winner = 0 if power[0] > power[1] else 1
        else:
            winner = state.rng.randrange(2)
    state.players[0].priority = winner == 0
    state.players[1].priority = winner == 1


def resolve_card_now(state: MatchState, eid: int) -> None:
    """Reveal and resolve one card immediately through the real reveal path.

    The client calls this path from ``Game.MoveCardToZone`` when Jubilee or
    Dragon Lord moves a card from the deck/hand onto the board.  Such cards
    reveal immediately and execute On Reveal, followed by the normal
    after-card-resolved triggers.
    """

    from snapbot.engine.effects import run_effects

    card = state.cards.get(eid)
    if (
        card is None
        or card.zone != "board"
        or card.flags.get("reveal_at_game_end")
    ):
        return
    state.fire_trigger(
        "pre_card_resolved",
        card=eid,
        location=card.location,
        player=card.owner,
    )
    state.mark_card_resolved(eid)
    power_source = card.flags.pop("bonus_on_reveal_from", None)
    if (
        power_source in state.cards
        and state.cards[power_source].zone == "board"
        and state.cards[power_source].revealed
    ):
        card.power_delta += state.card_power(power_source)
    state.invalidate_power()
    repeats = 1
    if card.location is not None:
        if state.location_effect(
            card.location, "location_repeat_on_reveal"
        ):
            repeats += 1
        repeats += sum(
            1
            for other in state.players[card.owner].lanes[card.location]
            if other != eid
            and state.is_ability_active(other)
            and any(
                static.get("op") == "repeat_on_reveal_here"
                or (
                    static.get("op")
                    == "repeat_cost_one_on_reveal_here"
                    and state.cost_of(eid) == 1
                )
                for static in state._spec_of(other).statics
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

    if (
        card.flags.pop("post_resolve_double_power", False)
        and card.zone == "board"
    ):
        card.power_delta += state.card_power(eid)
        state.invalidate_power()

    arana_source = card.flags.pop("post_resolve_arana_source", None)
    if (
        arana_source is not None
        and card.zone == "board"
        and card.location is not None
    ):
        card.power_delta += 1
        if card.location + 1 < BOARD_LOCATIONS:
            state.move_card(eid, card.location + 1)

    destroy_source = card.flags.pop(
        "post_resolve_destroy_for_source", None
    )
    if destroy_source is not None and card.zone == "board":
        power = max(0, state.card_power(eid))
        if state.destroy(eid, cause="kid_omega"):
            source = state.cards.get(destroy_source)
            if (
                source is not None
                and source.zone == "board"
                and source.revealed
            ):
                source.power_delta += power

    if (
        card.flags.pop("post_resolve_lockjaw_swap", False)
        and card.zone == "board"
        and card.location is not None
    ):
        deck = state.players[card.owner].deck
        candidates = [
            candidate
            for candidate in deck
            if state._spec_of(candidate).is_character
        ]
        if candidates:
            incoming = state.rng.choice(candidates)
            location = card.location
            state.players[card.owner].lanes[location].remove(eid)
            card.zone = "deck"
            card.location = None
            deck.append(eid)
            deck.remove(incoming)
            incoming_card = state.cards[incoming]
            incoming_card.zone = "board"
            incoming_card.location = location
            state.mark_card_resolved(incoming)
            state.players[card.owner].lanes[location].append(incoming)
            state.rng.shuffle(deck)
            run_effects(
                state,
                incoming,
                "on_reveal",
                location=location,
                player=card.owner,
            )
    state.fire_trigger(
        "after_card_resolved",
        card=eid,
        location=card.location,
        player=card.owner,
    )
    _resolve_location_after_card_resolved(
        state,
        card=eid,
        location=card.location,
        player=card.owner,
    )
    _resolve_grapple_watch(state, eid)


def resolve_turn(state: MatchState, rules: RuleSpec | None = None) -> None:
    rules = rules or RuleSpec()
    from snapbot.engine.effects import run_effects, triggered_sources

    # Cards put onto the board already revealed do not run On Reveal, but they
    # still need a stable place in the game-wide reveal history for ordering
    # persistent triggers such as End of Turn. Creation eid preserves their
    # relative insertion order.
    for eid in sorted(
        (
            eid
            for eid, card in state.cards.items()
            if card.zone == "board"
            and card.revealed
            and not card.latest_resolution_order
        )
    ):
        state.assign_reveal_order(eid)

    for eid in reveal_order(state):
        card = state.cards[eid]
        if card.zone != "board":
            continue
        if card.flags.get("reveal_at_game_end"):
            continue
        resolve_card_now(state, eid)

    state.invalidate_power()

    # Scheduled and relative location effects at the same timing point share
    # one left-to-right resolution pass. A result produced by the left
    # location is visible to the middle, then to the right.
    for location in range(BOARD_LOCATIONS):
        _resolve_scheduled_location_effects(
            state,
            locations=(location,),
        )
        _resolve_relative_location_effects(
            state,
            locations=(location,),
        )
    for location in range(BOARD_LOCATIONS):
        if not state.locations[location].revealed:
            continue
        if effect := state.location_effect(
            location, "location_skip_destroy_cards_here"
        ):
            def_id = str(effect.get("card_def_id", "Rock"))
            for owner, player in enumerate(state.players):
                if player.cards_played_this_turn:
                    continue
                for eid in list(player.lanes[location]):
                    if state.cards[eid].def_id == def_id:
                        state.destroy(eid, cause=f"skip:{location}")
        horde_growth = state.location_effect(
            location, "location_end_turn_grow_horde"
        )
        if horde_growth:
            from snapbot.engine.effects import grow_zombie_horde

            for owner in range(2):
                grow_zombie_horde(
                    state,
                    owner,
                    int(horde_growth.get("amount", 0)),
                )
        if effect := state.location_effect(
            location, "location_end_turn_buff_front_row"
        ):
            for owner in range(2):
                for eid in state.players[owner].lanes[location]:
                    if state.row_of_card(eid) == "front":
                        state.cards[eid].power_delta += int(
                            effect.get("amount", 0)
                        )
            state.invalidate_power()
        if state.location_effect(location, "location_end_turn_lowest_power"):
            effect = state.location_effect(
                location, "location_end_turn_lowest_power"
            )
            cards = (
                state.players[0].lanes[location]
                + state.players[1].lanes[location]
            )
            if cards:
                lowest = min(state.card_power(eid) for eid in cards)
                for eid in cards:
                    if state.card_power(eid) == lowest:
                        state.cards[eid].power_delta += int(
                            effect.get("amount", 0)
                        )
        if state.location_effect(location, "location_end_turn_highest_cost_power"):
            effect = state.location_effect(
                location, "location_end_turn_highest_cost_power"
            )
            cards = (
                state.players[0].lanes[location]
                + state.players[1].lanes[location]
            )
            if cards:
                highest = max(state.declared_cost(eid) for eid in cards)
                for eid in cards:
                    if state.declared_cost(eid) == highest:
                        state.cards[eid].power_delta += int(
                            effect.get("amount", 0)
                        )
        if state.location_effect(
            location, "location_end_turn_reduce_each_hand_cost"
        ):
            effect = state.location_effect(
                location, "location_end_turn_reduce_each_hand_cost"
            )
            for player in state.players:
                if player.hand:
                    state.cards[state.rng.choice(player.hand)].cost_delta += int(
                        effect.get("amount", -1)
                    )
        if state.location_effect(location, "location_end_turn_buff_each_hand"):
            effect = state.location_effect(
                location, "location_end_turn_buff_each_hand"
            )
            for player in state.players:
                if player.hand:
                    state.cards[state.rng.choice(player.hand)].power_delta += int(
                        effect.get("amount", 1)
                    )
        if state.location_effect(
            location, "location_end_turn_destroy_all_if_multiple"
        ):
            cards = (
                state.players[0].lanes[location]
                + state.players[1].lanes[location]
            )
            if len(cards) > 1:
                for eid in list(cards):
                    state.destroy(eid, cause="location_end_turn")
        if state.location_effect(location, "location_end_turn_fight"):
            cards = (
                state.players[0].lanes[location]
                + state.players[1].lanes[location]
            )
            if cards:
                weakest = min(state.card_power(eid) for eid in cards)
                for eid in list(cards):
                    if state.card_power(eid) == weakest:
                        state.destroy(eid, cause="warrior_falls")
        if state.location_effect(
            location, "location_end_turn_other_location_power"
        ):
            effect = state.location_effect(
                location, "location_end_turn_other_location_power"
            )
            targets = [
                target
                for target in range(BOARD_LOCATIONS)
                if target != location
            ]
            target = state.rng.choice(targets)
            for owner in range(2):
                for eid in state.players[owner].lanes[target]:
                    state.cards[eid].power_delta += int(
                        effect.get("amount", 0)
                    )
        if state.location_effect(
            location, "location_end_turn_add_if_none_in_hand"
        ):
            effect = state.location_effect(
                location, "location_end_turn_add_if_none_in_hand"
            )
            def_id = str(effect.get("card_def_id", "Rock"))
            for owner in range(2):
                if any(
                    state.cards[eid].def_id == def_id
                    for eid in state.players[owner].hand
                ):
                    continue
                eid = state.new_card(def_id, owner, "hand", created=True)
                state.cards[eid].power_delta += int(effect.get("power", 0))
                state.players[owner].hand.append(eid)
        snappers = [
            index
            for index, player in enumerate(state.players)
            if state.turn in player.snapped_turns
        ]
        if state.location_effect(
            location, "location_end_turn_move_per_snapper"
        ):
            for _ in snappers:
                cards = [
                    eid
                    for owner in range(2)
                    for eid in state.players[owner].lanes[location]
                    if state.cards[eid].revealed
                ]
                if not cards:
                    break
                eid = state.rng.choice(cards)
                destinations = [
                    destination
                    for destination in range(BOARD_LOCATIONS)
                    if destination != location
                    and not state.lane_capacity_reached(
                        state.cards[eid].owner, destination
                    )
                ]
                if destinations:
                    state.move_card(eid, state.rng.choice(destinations))
        if state.location_effect(
            location, "location_end_turn_move_highest_per_snapper"
        ):
            for owner in snappers:
                candidates = [
                    eid
                    for eid in state.players[owner].lanes[0]
                    + state.players[owner].lanes[1]
                    + state.players[owner].lanes[2]
                    if state.cards[eid].revealed
                    and state.cards[eid].location != location
                ]
                if not candidates:
                    continue
                highest = max(state.card_power(eid) for eid in candidates)
                for eid in candidates:
                    if (
                        state.card_power(eid) == highest
                        and not state.lane_capacity_reached(owner, location)
                    ):
                        state.move_card(eid, location)
        if state.location_effect(
            location, "location_end_turn_copy_opponent_deck_top_per_snapper"
        ):
            for owner in snappers:
                opponent_deck = state.players[1 - owner].deck
                if not opponent_deck:
                    continue
                top_card = state.cards[opponent_deck[0]]
                copied_def_id = top_card.copied_def_id or top_card.def_id
                eid = state.new_card(
                    copied_def_id, owner, "hand", created=True
                )
                state.players[owner].hand.append(eid)
        if state.location_effect(
            location,
            "location_end_turn_destroy_lowest_and_replace_per_snapper",
        ):
            effect = state.location_effect(
                location,
                "location_end_turn_destroy_lowest_and_replace_per_snapper",
            )
            for owner in snappers:
                candidates = [
                    eid
                    for eid in state.players[owner].lanes[location]
                    if state.cards[eid].revealed
                ]
                if not candidates:
                    continue
                lowest = min(state.cost_of(eid) for eid in candidates)
                tied = [
                    eid for eid in candidates if state.cost_of(eid) == lowest
                ]
                destroyed = state.rng.choice(tied)
                target_cost = state.cost_of(destroyed) + int(
                    effect.get("cost_increase", 1)
                )
                state.destroy(destroyed, cause="weapon_xi_facility")
                replacements = [
                    spec
                    for spec in state.registry.cards.values()
                    if spec.released
                    and spec.ranked_legal
                    and not spec.token
                    and spec.kind == "character"
                    and spec.cost == target_cost
                ]
                if replacements:
                    spec = state.rng.choice(replacements)
                    eid = state.new_card(
                        spec.card_def_id,
                        owner,
                        "board",
                        location=location,
                        created=True,
                    )
                    state.players[owner].lanes[location].append(eid)
        if state.location_effect(
            location, "location_end_turn_buff_exactly_two_played"
        ):
            effect = state.location_effect(
                location, "location_end_turn_buff_exactly_two_played"
            )
            for owner in range(2):
                staged = state.players[owner].plays_by_location[location]
                if len(staged) != int(effect.get("count", 2)):
                    continue
                for eid in staged:
                    state.cards[eid].power_delta += int(
                        effect.get("amount", 2)
                    )
        if state.location_effect(
            location, "location_end_turn_move_random_movable_card_here"
        ):
            candidates = [
                eid
                for owner in range(2)
                for eid in state.players[owner].lanes[0]
                + state.players[owner].lanes[1]
                + state.players[owner].lanes[2]
                if state.cards[eid].revealed
                and state.cards[eid].location != location
                and not state.lane_capacity_reached(owner, location)
            ]
            if candidates:
                state.move_card(state.rng.choice(candidates), location)
        if state.location_effect(
            location, "location_morph_to_flooded_after_reveal_turn"
        ) and state.locations[location].revealed_turn != state.turn:
            state.locations[location] = LocationInPlay(
                def_id="Flooded",
                revealed=True,
                replaced_turn=state.turn,
            )
            apply_location_reveal(state, location)
        amount = state.location_effect_amount(location, "location_end_turn_power")
        if not amount:
            continue
        for owner in range(2):
            for eid in list(state.players[owner].lanes[location]):
                if amount < 0 and state.is_immovable(eid):
                    continue
                state.cards[eid].power_delta += amount
    state.invalidate_power()

    # Location end-of-turn effects resolve left to right before card
    # End of Turn abilities. A card destroyed or moved by a location therefore
    # does not fire its card trigger from the old zone/location, while a card
    # buffed by a location observes that buff immediately.
    end_sources = list(triggered_sources(state, "end_of_turn"))
    source_index = {
        eid: index for index, eid in enumerate(end_sources)
    }
    # Board End of Turn triggers follow this turn's reveal order. Persistent
    # cards retain their original reveal timestamp, while newly played cards
    # receive increasing timestamps in reveal_order() during this turn.
    # Hand-only triggers are not revealed, so they follow in hand order.
    end_sources.sort(
        key=lambda eid: (
            0 if state.cards[eid].zone == "board" else 1,
            int(state.cards[eid].latest_resolution_order or 0),
            source_index[eid],
        )
    )
    for eid in end_sources:
        repeats = 1 + int(
            state.players[state.cards[eid].owner].flags.get(
                "end_of_turn_repeats", 0
            )
        )
        for _ in range(repeats):
            run_effects(
                state,
                eid,
                "end_of_turn",
                location=state.cards[eid].location,
            )
    for player in state.players:
        player.flags.pop("end_of_turn_repeats", None)
    state.invalidate_power()

    if state.flags.pop("end_game_after_current_resolution", False):
        state.finish()
        return

    _assign_next_priority(state)

    _resolve_delayed_card_discounts(state)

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
        player.flags["previous_last_character_played"] = player.flags.pop(
            "last_character_played_this_turn", None
        )
        player.ended_unspent_energy.append(player.energy)
        player.flags["previous_play_locations"] = [
            location
            for location, cards in enumerate(player.plays_by_location)
            if cards
        ]
    start_turn(state, rules)


def _resolve_delayed_card_discounts(state: MatchState) -> None:
    entries = list(state.flags.get("delayed_card_discounts", ()))
    remaining: list[dict[str, int]] = []
    for entry in entries:
        if int(entry.get("due_turn", -1)) != state.turn:
            remaining.append(entry)
            continue
        location = int(entry["location"])
        owner = int(entry["owner"])
        eid = int(entry["card_eid"])
        if (
            eid in state.cards
            and state.lane_winner(location) == owner
        ):
            state.cards[eid].cost_delta += int(entry.get("amount", 0))
    state.flags["delayed_card_discounts"] = remaining


def _resolve_scheduled_location_effects(
    state: MatchState,
    *,
    locations: Sequence[int] | None = None,
) -> None:
    from snapbot.engine.effects import grow_zombie_horde

    selected_locations = (
        tuple(range(BOARD_LOCATIONS))
        if locations is None
        else tuple(locations)
    )
    for location in selected_locations:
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
                    state.draw(winner, int(operation.get("count", amount)))
            elif op == "shuffle_hand_draw":
                for owner in range(2):
                    player = state.players[owner]
                    for eid in list(player.hand):
                        state.cards[eid].zone = "deck"
                        player.deck.append(eid)
                    player.hand.clear()
                    state.rng.shuffle(player.deck)
                    state.draw(owner, int(operation.get("count", 1)))
            elif op == "add_named_to_winning_side":
                winner = state.lane_winner(location)
                if winner is not None and not state.lane_capacity_reached(
                    winner, location
                ):
                    eid = state.new_card(
                        str(operation["card_def_id"]),
                        winner,
                        "board",
                        location=location,
                        created=True,
                    )
                    state.cards[eid].revealed = True
                    state.cards[eid].turn_resolved = state.turn
                    state.players[winner].lanes[location].append(eid)
            elif op == "add_named_to_losing_side":
                winner = state.lane_winner(location)
                if winner is None:
                    continue
                loser = 1 - winner
                if state.lane_capacity_reached(loser, location):
                    continue
                eid = state.new_card(
                    str(operation["card_def_id"]),
                    loser,
                    "board",
                    location=location,
                    created=True,
                )
                state.cards[eid].revealed = True
                state.cards[eid].turn_resolved = state.turn
                state.players[loser].lanes[location].append(eid)
            elif op == "add_named_here_each_player":
                def_id = str(operation["card_def_id"])
                for owner in range(2):
                    if state.lane_capacity_reached(owner, location):
                        continue
                    eid = state.new_card(
                        def_id,
                        owner,
                        "board",
                        location=location,
                        created=True,
                    )
                    state.cards[eid].revealed = True
                    state.cards[eid].turn_resolved = state.turn
                    state.players[owner].lanes[location].append(eid)
            elif op == "replace_other_location_named":
                candidates = [
                    target
                    for target in range(BOARD_LOCATIONS)
                    if target != location
                ]
                if candidates:
                    target = state.rng.choice(candidates)
                    state.locations[target] = LocationInPlay(
                        def_id=str(operation["location_def_id"]),
                        revealed=True,
                        replaced_turn=state.turn,
                    )
                    apply_location_reveal(state, target)
            elif op == "merge_all_here_into_symbiote":
                from snapbot.engine.effects import merge_side_into_symbiote

                for owner in range(2):
                    merge_side_into_symbiote(state, owner, location)
            elif op == "transform_all_here":
                for owner in range(2):
                    for eid in state.players[owner].lanes[location]:
                        card = state.cards[eid]
                        card.def_id = str(operation["card_def_id"])
                        card.power_delta = 0
                        card.cost_delta = 0
                        card.revealed = True
                state.invalidate_power()
            elif op == "grant_max_energy_winner":
                winner = state.lane_winner(location)
                if winner is not None:
                    player = state.players[winner]
                    player.flags["energy_next_turn"] = (
                        int(player.flags.get("energy_next_turn", 0))
                        + int(amount)
                    )
            elif op == "gain_energy_each":
                for owner in range(2):
                    state.players[owner].energy += int(amount)
            elif op == "end_game":
                # "At the end of turn N, end the game" still completes this
                # turn's remaining End of Turn effects before the result is
                # frozen.
                state.flags["end_game_after_current_resolution"] = True
            elif op == "add_random_card_each_side_here":
                candidates = [
                    spec
                    for spec in state.registry.cards.values()
                    if spec.released and spec.ranked_legal and not spec.token
                ]
                for owner in range(2):
                    if not candidates or state.lane_capacity_reached(owner, location):
                        continue
                    spec = state.rng.choice(candidates)
                    eid = state.new_card(
                        spec.card_def_id,
                        owner,
                        "board",
                        location=location,
                        created=True,
                    )
                    state.cards[eid].revealed = True
                    state.cards[eid].turn_resolved = state.turn
                    state.players[owner].lanes[location].append(eid)
            elif op == "ruin_random_location":
                candidates = [
                    target
                    for target in range(BOARD_LOCATIONS)
                    if target != location
                ]
                if candidates:
                    target = state.rng.choice(candidates)
                    state.locations[target] = LocationInPlay(
                        def_id="Ruins",
                        revealed=True,
                        replaced_turn=state.turn,
                    )
            elif op == "transform_into_other_location":
                candidates = [
                    target
                    for target in range(BOARD_LOCATIONS)
                    if target != location
                ]
                if candidates:
                    target = state.rng.choice(candidates)
                    state.locations[location] = LocationInPlay(
                        def_id=state.locations[target].def_id,
                        revealed=True,
                        replaced_turn=state.turn,
                    )
                    apply_location_reveal(state, location)
            elif op == "flood_other_locations":
                for target in range(BOARD_LOCATIONS):
                    if target != location:
                        state.locations[target] = LocationInPlay(
                            "Flooded", revealed=True
                        )
            elif op == "add_card_from_each_hand":
                for owner in range(2):
                    hand = state.players[owner].hand
                    if (
                        not hand
                        or state.lane_capacity_reached(owner, location)
                    ):
                        continue
                    eid = state.rng.choice(hand)
                    hand.remove(eid)
                    card = state.cards[eid]
                    card.zone = "board"
                    card.location = location
                    card.revealed = False
                    state.players[owner].lanes[location].append(eid)
                    state.assign_reveal_order(eid)
            elif op == "return_all_here_double_power":
                for owner in range(2):
                    for eid in list(state.players[owner].lanes[location]):
                        card = state.cards[eid]
                        current = state._spec_of(eid).power + card.power_delta
                        card.power_delta += current
                        state.players[owner].lanes[location].remove(eid)
                        card.zone = "hand"
                        card.location = None
                        state.players[owner].hand.append(eid)
                state.invalidate_power()
            elif op == "switch_all_cards_here":
                originals = [
                    (owner, eid)
                    for owner in range(2)
                    for eid in list(state.players[owner].lanes[location])
                ]
                for owner, eid in originals:
                    state.players[owner].lanes[location].remove(eid)
                    new_owner = 1 - owner
                    state.cards[eid].owner = new_owner
                    state.players[new_owner].lanes[location].append(eid)
                state.invalidate_power()
            elif op == "move_all_here_random_other":
                for owner in range(2):
                    for eid in list(state.players[owner].lanes[location]):
                        destinations = [
                            target
                            for target in range(BOARD_LOCATIONS)
                            if target != location
                            and not state.lane_capacity_reached(owner, target)
                        ]
                        if destinations:
                            state.move_card(eid, state.rng.choice(destinations))
            elif op == "add_random_min_cost_each_side":
                candidates = [
                    spec
                    for spec in state.registry.cards.values()
                    if spec.released
                    and spec.ranked_legal
                    and not spec.token
                    and spec.cost >= int(operation.get("min_cost", 5))
                ]
                for owner in range(2):
                    if (
                        not candidates
                        or state.lane_capacity_reached(owner, location)
                    ):
                        continue
                    spec = state.rng.choice(candidates)
                    eid = state.new_card(
                        spec.card_def_id,
                        owner,
                        "board",
                        location=location,
                        created=True,
                    )
                    state.cards[eid].revealed = True
                    state.cards[eid].turn_resolved = state.turn
                    state.players[owner].lanes[location].append(eid)
            elif op == "destroy_random_revealed_here_replace_higher_cost":
                for owner in range(2):
                    candidates = [
                        eid
                        for eid in state.players[owner].lanes[location]
                        if state.cards[eid].revealed
                    ]
                    if not candidates:
                        continue
                    victim = state.rng.choice(candidates)
                    source_cost = state._spec_of(victim).cost
                    source_def_id = state.cards[victim].def_id
                    if not state.destroy(victim, cause="location_schedule"):
                        continue
                    pool = [
                        spec
                        for spec in state.registry.cards.values()
                        if spec.released
                        and spec.ranked_legal
                        and not spec.token
                    ]
                    higher = [
                        spec for spec in pool if spec.cost > source_cost
                    ]
                    same = [
                        spec for spec in pool if spec.cost == source_cost
                    ]
                    replacements = higher or same
                    replacement = (
                        state.rng.choice(replacements).card_def_id
                        if replacements
                        else source_def_id
                    )
                    eid = state.new_card(
                        replacement,
                        owner,
                        "board",
                        location=location,
                        created=True,
                    )
                    state.players[owner].lanes[location].append(eid)
                    state.mark_card_resolved(eid)
                    from snapbot.engine.effects import run_effects

                    run_effects(
                        state,
                        eid,
                        "on_reveal",
                        location=location,
                        player=owner,
                    )
            elif (
                op
                == "resurrect_owner_destroyed_cards_from_location_or_deck_here"
            ):
                for owner in range(2):
                    candidates = [
                        eid
                        for eid in state.players[owner].destroyed
                        if state.cards[eid].previous_zone in ("board", "deck")
                    ]
                    state.rng.shuffle(candidates)
                    slots = LANE_CAPACITY - len(
                        state.players[owner].lanes[location]
                    )
                    for eid in candidates[: max(0, slots)]:
                        state.resurrect(eid, location)
            elif op == "repeat_on_reveal_all_revealed_here":
                order = (
                    (0, 1)
                    if state.players[0].priority
                    and not state.players[1].priority
                    else (1, 0)
                    if state.players[1].priority
                    and not state.players[0].priority
                    else (0, 1)
                )
                from snapbot.engine.effects import run_effects

                for owner in order:
                    for eid in list(state.players[owner].lanes[location]):
                        if not state.cards[eid].revealed:
                            continue
                        run_effects(
                            state,
                            eid,
                            "on_reveal",
                            location=location,
                            player=owner,
                        )
            elif (
                op
                == "destroy_random_revealed_here_distribute_power_same_side"
            ):
                for owner in range(2):
                    candidates = [
                        eid
                        for eid in state.players[owner].lanes[location]
                        if state.cards[eid].revealed
                    ]
                    if not candidates:
                        continue
                    victim = state.rng.choice(candidates)
                    power = state.card_power(victim)
                    if not state.destroy(victim, cause="essex_lab"):
                        continue
                    remaining = [
                        eid
                        for eid in state.players[owner].lanes[location]
                        if state.cards[eid].revealed
                    ]
                    if not remaining or power == 0:
                        continue
                    sign = 1 if power > 0 else -1
                    for _ in range(abs(power)):
                        state.cards[
                            state.rng.choice(remaining)
                        ].power_delta += sign
                    state.invalidate_power()
            elif op == "transform_all_revealed_here_random":
                candidates = [
                    spec
                    for spec in state.registry.cards.values()
                    if spec.released
                    and spec.ranked_legal
                    and not spec.token
                    and spec.kind == "character"
                ]
                if not candidates:
                    continue
                for owner in range(2):
                    for eid in list(state.players[owner].lanes[location]):
                        if not state.cards[eid].revealed:
                            continue
                        card = state.cards[eid]
                        card.def_id = state.rng.choice(candidates).card_def_id
                        card.power_delta = 0
                        card.cost_delta = 0
                        card.copied_def_id = None
                state.invalidate_power()
            elif op == "reduce_hand_cost_if_power_here":
                power_here = sum(
                    state.card_power(eid)
                    for owner in range(2)
                    for eid in state.players[owner].lanes[location]
                )
                if power_here >= int(operation.get("min_power", 12)):
                    for owner in range(2):
                        for eid in state.players[owner].hand:
                            state.cards[eid].cost_delta += amount
            elif op == "destroy_all_but_highest_cost_here":
                for owner in range(2):
                    lane = list(state.players[owner].lanes[location])
                    if not lane:
                        continue
                    highest = max(state.declared_cost(eid) for eid in lane)
                    for eid in lane:
                        if state.declared_cost(eid) < highest:
                            state.destroy(eid, cause="genosha")
            elif op == "buff_winning_side_here":
                winner = state.lane_winner(location)
                if winner is not None:
                    for eid in state.players[winner].lanes[location]:
                        state.cards[eid].power_delta += amount
                    state.invalidate_power()
            elif op == "shuffle_location_positions":
                state.rng.shuffle(state.locations)
            elif op == "split_power_among_all_here":
                cards = [
                    eid
                    for owner in range(2)
                    for eid in state.players[owner].lanes[location]
                    if state.cards[eid].revealed
                ]
                if cards:
                    for _ in range(amount):
                        state.cards[state.rng.choice(cards)].power_delta += 1
                    state.invalidate_power()
            elif op == "draw_if_winning_else_grow_horde":
                winner = state.lane_winner(location)
                for owner in range(2):
                    if winner == owner:
                        state.draw(owner, 1)
                    else:
                        grow_zombie_horde(state, owner, amount)


def _resolve_location_after_card_resolved(
    state: MatchState,
    *,
    card: int,
    location: int | None,
    player: int,
) -> None:
    if location is None or not (0 <= location < BOARD_LOCATIONS):
        return
    location_state = state.locations[location]
    effect = state.location_effect(location, "location_after_card_resolved")
    if not effect:
        return
    context_key = f"after_card_resolved_player_{player}"
    if effect.get("once_per_player") and location_state.flags.get(context_key):
        return

    from snapbot.engine.effects import run_effects_list

    run_effects_list(
        state,
        card,
        effect.get("effects", ()),
        event="location_after_card_resolved",
        location=location,
        player=player,
    )
    if effect.get("once_per_player"):
        location_state.flags[context_key] = True


def _resolve_grapple_watch(state: MatchState, card_eid: int) -> None:
    watches = list(state.flags.get("grapple_watches", ()))
    if not watches:
        return
    card = state.cards[card_eid]
    remaining: list[dict[str, int]] = []
    for watch in watches:
        source_eid = int(watch["source_eid"])
        source = state.cards.get(source_eid)
        if (
            source is None
            or source.zone != "board"
            or not source.revealed
        ):
            continue
        if source_eid == card_eid or int(watch["owner"]) != card.owner:
            remaining.append(watch)
            continue
        destination = int(watch["location"])
        if (
            card.location != destination
            and card.location is not None
            and not state.lane_capacity_reached(card.owner, destination)
        ):
            state.move_card(card_eid, destination)
    state.flags["grapple_watches"] = remaining


def _resolve_relative_location_effects(
    state: MatchState,
    *,
    locations: Sequence[int] | None = None,
) -> None:
    entries = state.flags.get("scheduled_location_effects", [])
    selected_locations = set(
        range(BOARD_LOCATIONS)
        if locations is None
        else locations
    )
    due = [
        entry
        for entry in entries
        if int(entry.get("turn", -1)) == state.turn
        and int(entry.get("location", -1)) in selected_locations
    ]
    state.flags["scheduled_location_effects"] = [
        entry
        for entry in entries
        if not (
            int(entry.get("turn", -1)) == state.turn
            and int(entry.get("location", -1)) in selected_locations
        )
    ]
    for entry in due:
        location = int(entry["location"])
        for operation in entry.get("effects", ()):
            if operation.get("op") == "add_card_from_each_hand":
                for owner in range(2):
                    hand = state.players[owner].hand
                    if not hand or state.lane_capacity_reached(owner, location):
                        continue
                    eid = state.rng.choice(hand)
                    hand.remove(eid)
                    card = state.cards[eid]
                    card.zone = "board"
                    card.location = location
                    card.revealed = False
                    state.players[owner].lanes[location].append(eid)
                    state.assign_reveal_order(eid)
            elif operation.get("op") == "add_zero_power_copy_from_each_hand":
                for owner in range(2):
                    hand = state.players[owner].hand
                    if not hand or state.lane_capacity_reached(owner, location):
                        continue
                    template = state.rng.choice(hand)
                    eid = state.new_card(
                        state.cards[template].def_id,
                        owner,
                        "board",
                        location=location,
                        created=True,
                    )
                    card = state.cards[eid]
                    card.revealed = True
                    card.turn_resolved = state.turn
                    card.power_delta = int(operation.get("power", 0)) - state._spec_of(eid).power
                    state.players[owner].lanes[location].append(eid)
                state.invalidate_power()


def reveal_order(state: MatchState) -> list[int]:
    """Reveal all priority-player plays, then all opponent plays in play order."""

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
    return [*plays[first], *plays[1 - first]]
