from pathlib import Path

from snapbot.catalog import CatalogStore
from snapbot.cards.registry import Registry
from snapbot.engine.effects import run_effects
from snapbot.engine.rules import (
    _resolve_scheduled_location_effects,
    apply_location_reveal,
    resolve_turn,
)
from snapbot.engine.state import LocationInPlay, MatchState


ROOT = Path(__file__).resolve().parent.parent


def _registry() -> Registry:
    store = CatalogStore(ROOT / "data" / "catalog")
    snapshot = store.load_candidate() or store.load_current()
    assert snapshot is not None
    return Registry.from_snapshot(snapshot)


def _state() -> MatchState:
    state = MatchState(seed=11, registry=_registry())
    state.locations = [
        LocationInPlay("Ruins", revealed=True) for _ in range(3)
    ]
    state.turn = 6
    return state


def test_registry_infers_keywords_when_legacy_data_omits_them() -> None:
    registry = Registry.load()

    assert registry.card("Gorr").has_keyword("ongoing")
    assert not registry.card("Gorr").has_keyword("on_reveal")
    assert registry.card("Mystique").has_keyword("on_reveal")
    assert not registry.card("SirPercyBlackKnight").has_keyword("ongoing")


def _place(
    state: MatchState,
    def_id: str,
    *,
    owner: int = 0,
    location: int = 0,
) -> int:
    eid = state.new_card(def_id, owner, "board", location=location)
    state.cards[eid].revealed = True
    state.cards[eid].turn_resolved = state.turn
    state.players[owner].lanes[location].append(eid)
    return eid


def _hand(
    state: MatchState,
    def_id: str,
    *,
    owner: int = 0,
) -> int:
    eid = state.new_card(def_id, owner, "hand")
    state.players[owner].hand.append(eid)
    return eid


def test_declared_cost_excludes_runtime_deltas_and_uses_cost_override() -> None:
    state = _state()
    hulk = _hand(state, "Hulk")
    state.cards[hulk].cost_delta = -2
    state.cards[hulk].flags["temporary_cost_deltas"] = [
        {"starts_turn": 1, "expires_turn": 6, "amount": -1}
    ]

    assert state.declared_cost(hulk) == 6
    assert state.cost_of(hulk) == 3

    state.cards[hulk].flags["base_cost_override"] = 7
    assert state.declared_cost(hulk) == 7
    assert state.cost_of(hulk) == 4


def test_doomsday_uses_declared_cost_for_copy_targets() -> None:
    state = _state()
    dragon_lord = _place(state, "DragonLord", location=1)
    iron_lad = _place(state, "IronLad", location=1)
    state.cards[dragon_lord].cost_delta = -4
    state.cards[iron_lad].cost_delta = -1
    held = _hand(state, "Hulk")
    doom = _place(state, "DrDoomDoomsday", location=0)

    run_effects(state, doom, "on_reveal", location=0, player=0)

    assert held in state.players[0].lanes[0]
    assert state.cards[doom].copied_def_id == "DragonLord"


def test_doomsday_copies_highest_cost_ongoing_card() -> None:
    state = _state()
    _place(state, "BlueMarvel", location=1)
    _place(state, "Gorr", location=2)
    doom = _place(state, "DrDoomDoomsday", location=0)

    run_effects(state, doom, "on_reveal", location=0, player=0)

    assert state._spec_of(state.players[0].lanes[2][0]).power == 1
    assert state.cards[doom].copied_def_id == "Gorr"


def test_sir_percy_counts_discounted_hand_card_by_declared_cost() -> None:
    state = _state()
    percy = _hand(state, "SirPercyBlackKnight")
    hulk = _hand(state, "Hulk")
    state.cards[hulk].cost_delta = -3
    _hand(state, "Blade")

    assert state.declared_cost(hulk) == 6
    assert state.cost_of(hulk) == 3
    assert state.cost_of(percy) == 5


def test_caliban_uses_declared_cost_for_objective_and_highest_enemy() -> None:
    state = _state()
    caliban = _place(state, "CalibanHorseman", location=0)
    captain_marvel = _place(state, "CaptainMarvel", location=1)
    _place(state, "EnSabahNur", location=1)
    _place(state, "ArthurPendragon", location=2)
    state.cards[captain_marvel].cost_delta = -4

    aero = _place(state, "Aero", owner=1, location=0)
    iron_lad = _place(state, "IronLad", owner=1, location=1)
    state.cards[aero].cost_delta = -4
    state.cards[iron_lad].cost_delta = -1

    run_effects(state, caliban, "objective", location=0, player=0)

    assert state.cards[aero].power_delta == -6
    assert state.cards[iron_lad].power_delta == 0


def test_stryfe_uses_declared_cost_for_highest_on_reveal_in_hand() -> None:
    state = _state()
    stryfe = _place(state, "Stryfe", location=0)
    for _ in range(3):
        played = _place(state, "Drax", location=1)
        state.players[0].plays_in_order.append(played)

    dragon_lord = _hand(state, "DragonLord")
    iron_lad = _hand(state, "IronLad")
    held = _hand(state, "Hulk")
    state.cards[dragon_lord].cost_delta = -4
    state.cards[iron_lad].cost_delta = -1

    state.resolve_objectives()

    assert held in state.players[0].lanes[0]


def test_rogue_scion_uses_declared_cost_for_opponent_hand() -> None:
    state = _state()
    rogue = _place(state, "RogueScionOfDivision", location=0)
    aero = _hand(state, "Aero", owner=1)
    iron_lad = _hand(state, "IronLad", owner=1)
    state.cards[aero].cost_delta = -4
    state.cards[iron_lad].cost_delta = -1

    run_effects(state, rogue, "on_reveal", location=0, player=0)

    assert state.cards[rogue].copied_def_id == "Aero"


def test_firelord_uses_declared_cost_for_three_cost_revival() -> None:
    state = _state()
    firelord = _place(state, "Firelord", location=0)
    lady_sif = state.new_card("LadySif", 0, "discard")
    captain_marvel = state.new_card("CaptainMarvel", 0, "discard")
    state.cards[captain_marvel].cost_delta = -1
    state.players[0].discard.extend((lady_sif, captain_marvel))

    run_effects(state, firelord, "on_reveal", location=0, player=0)

    assert state.cards[lady_sif].zone == "board"
    assert state.cards[captain_marvel].zone == "discard"


def test_hela_groups_discard_by_declared_cost() -> None:
    state = _state()
    hela = _place(state, "Hela", location=0)
    aero = state.new_card("Aero", 0, "discard")
    dragon_lord = state.new_card("DragonLord", 0, "discard")
    state.cards[aero].cost_delta = -4
    state.players[0].discard.extend((aero, dragon_lord))

    run_effects(state, hela, "on_reveal", location=0, player=0)

    resurrected = [
        eid for eid in (aero, dragon_lord) if state.cards[eid].zone == "board"
    ]
    assert len(resurrected) == 1


def test_vampire_enchantress_counts_distinct_declared_costs() -> None:
    state = _state()
    vampire = _place(state, "VampireEnchantress", location=0)
    aero = _place(state, "Aero", location=1)
    _place(state, "DragonLord", location=2)
    state.cards[aero].cost_delta = -4
    _place(state, "Hulk", owner=1, location=0)

    run_effects(state, vampire, "on_reveal", location=0, player=0)

    assert state.cards[vampire].power_delta == 2


def test_chronosphere_sphinx_copies_highest_declared_cost_deck_card() -> None:
    state = _state()
    state.locations[0] = LocationInPlay("ChronosphereSphinx")
    aero = state.new_card("Aero", 0, "deck")
    iron_lad = state.new_card("IronLad", 0, "deck")
    state.cards[aero].cost_delta = -4
    state.cards[iron_lad].cost_delta = -1
    state.players[0].deck.extend((iron_lad, aero))

    apply_location_reveal(state, 0)

    copied = [
        state.cards[eid].def_id
        for eid in state.players[0].hand
        if state.cards[eid].created_turn is not None
    ]
    assert copied == ["Aero"]


def test_genosha_keeps_highest_declared_cost_card() -> None:
    state = _state()
    state.turn = 5
    state.locations[0] = LocationInPlay("Genosha", revealed=True)
    aero = _place(state, "Aero", location=0)
    captain_marvel = _place(state, "CaptainMarvel", location=0)
    state.cards[aero].cost_delta = -4
    state.cards[captain_marvel].cost_delta = -1

    _resolve_scheduled_location_effects(state)

    assert state.cards[aero].zone == "board"
    assert state.cards[captain_marvel].zone == "destroyed"


def test_madripoor_buffs_highest_declared_cost_cards() -> None:
    state = _state()
    state.turn = 5
    state.locations[0] = LocationInPlay("Madripoor", revealed=True)
    aero = _place(state, "Aero", location=0)
    captain_marvel = _place(state, "CaptainMarvel", location=0)
    state.cards[aero].cost_delta = -4
    state.cards[captain_marvel].cost_delta = -1

    resolve_turn(state)

    assert state.cards[aero].power_delta == 2
    assert state.cards[captain_marvel].power_delta == 0


def test_blink_compares_previous_declared_cost_to_replacement_current_cost() -> None:
    state = _state()
    blink = _place(state, "Blink", location=0)
    previous = _place(state, "Aero", location=1)
    replacement = state.new_card("LadySif", 0, "deck")
    state.cards[previous].cost_delta = -3
    state.players[0].plays_in_order.extend((previous, blink))
    state.players[0].deck.append(replacement)

    run_effects(state, blink, "on_reveal", location=0, player=0)

    assert state.cards[previous].zone == "board"
    assert state.cards[replacement].zone == "deck"


def test_colleen_wing_keeps_current_cost_discard_semantics() -> None:
    state = _state()
    colleen = _place(state, "ColleenWing", location=0)
    aero = _hand(state, "Aero")
    lady_sif = _hand(state, "LadySif")
    state.cards[aero].cost_delta = -5

    run_effects(state, colleen, "on_reveal", location=0, player=0)

    assert state.cards[aero].zone == "discard"
    assert state.cards[lady_sif].zone == "hand"


def test_spider_man_noir_sums_declared_cost_for_move_condition() -> None:
    state = _state()
    noir = _place(state, "SpiderManNoir", location=0)
    first = _place(state, "CaptainMarvel", location=0)
    _place(state, "CaptainMarvel", location=0)
    state.cards[first].cost_delta = -4
    top = state.new_card("Hulk", 0, "deck")
    state.players[0].deck.append(top)

    run_effects(state, noir, "on_reveal", location=0, player=0)

    assert top in state.players[0].lanes[0]


def test_gambit_horseman_spends_declared_cost_on_enemy_destruction() -> None:
    state = _state()
    gambit = _place(state, "GambitHorseman", location=0)
    state.cards[gambit].created_turn = state.turn
    state.log.append({"event": "play", "player": 0, "eid": gambit})
    created = state.new_card("Shocker", 0, "hand")
    state.cards[created].created_turn = state.turn
    state.log.append({"event": "play", "player": 0, "eid": created})
    hulk = _place(state, "Hulk", owner=1, location=1)
    state.cards[hulk].cost_delta = -3

    state.resolve_objectives()

    assert state.cards[hulk].zone == "board"


def test_captain_britain_triggers_for_discounted_four_cost_card() -> None:
    state = _state()
    _place(state, "CaptainBritain", location=0)
    four_cost = _hand(state, "TheThing")
    _hand(state, "MistyKnight")
    _hand(state, "Shocker")
    state.cards[four_cost].cost_delta = -2
    state.players[0].energy = 10
    state.rng.choice = lambda values: values[0]

    assert state.play_card(0, four_cost, 0)
    resolve_turn(state)

    assert state.cards[four_cost].power_delta == 1


def test_jane_foster_uses_current_zero_cost() -> None:
    state = _state()
    jane = _place(state, "JaneFoster", location=0)
    hulk = state.new_card("Hulk", 0, "deck")
    state.cards[hulk].cost_delta = -6
    state.players[0].deck.append(hulk)

    run_effects(state, jane, "on_reveal", location=0, player=0)

    assert state.cards[hulk].zone == "hand"


def test_karen_page_buffs_one_all_character_per_declared_cost() -> None:
    state = _state()
    karen = _place(state, "KarenPage", location=0)
    cost_one = _place(state, "MistyKnight", location=1)
    cost_two = _place(state, "Angel", location=1)
    cost_three = _place(state, "LadySif", location=1)
    state.cards[cost_three].cost_delta = -2
    state.rng.choice = lambda values: values[0]

    run_effects(state, karen, "on_reveal", location=0, player=0)

    assert {
        state.cards[cost_one].power_delta,
        state.cards[cost_two].power_delta,
        state.cards[cost_three].power_delta,
    } == {2}


def test_red_shift_replaces_with_same_declared_cost() -> None:
    state = _state()
    red_shift = _place(state, "RedShift", location=0)
    aero = _hand(state, "Aero")
    state.cards[aero].cost_delta = -4
    state.rng.choice = lambda values: values[0]

    run_effects(state, red_shift, "on_reveal", location=0, player=0)

    created = next(eid for eid in state.players[0].hand if eid != aero)
    assert state.declared_cost(created) == 5


def test_reality_shot_copies_lowest_declared_cost_ally() -> None:
    state = _state()
    reality = _place(state, "RealityShot", location=0)
    aero = _place(state, "Aero", location=0)
    _place(state, "CaptainMarvel", location=0)
    state.cards[aero].cost_delta = -4

    run_effects(state, reality, "on_reveal", location=0, player=0)

    copies = [
        state.cards[eid].def_id
        for eid in state.players[0].lanes[0]
        if state.cards[eid].created_turn is not None
    ]
    assert copies == ["CaptainMarvel"]


def test_ms_marvel_uses_declared_costs_for_distinct_cost_aura() -> None:
    state = _state()
    _place(state, "MsMarvel", location=0)
    aero = _place(state, "Aero", location=1)
    dragon_lord = _place(state, "DragonLord", location=1)
    state.cards[aero].cost_delta = -4

    aura_power = state.lane_power(0, 1) - sum(
        state.card_power(eid) for eid in state.players[0].lanes[1]
    )

    assert aura_power == 0


def test_chamber_counts_high_cost_cards_by_declared_cost() -> None:
    state = _state()
    chamber = _place(state, "Chamber", location=0)
    aero = _hand(state, "Aero")
    state.cards[aero].cost_delta = -5

    run_effects(state, chamber, "activate", location=0, player=0)

    assert state.cards[chamber].power_delta == 2


def test_deafening_chord_limits_enemy_by_declared_cost() -> None:
    state = _state()
    chord = _place(state, "DeafeningChord", location=0)
    aero = _place(state, "Aero", owner=1, location=0)
    state.cards[aero].cost_delta = -4

    run_effects(state, chord, "on_reveal", location=0, player=0)

    assert not state.cards[aero].no_ability


def test_nightmare_replaces_text_using_declared_same_cost() -> None:
    state = _state()
    nightmare = _place(state, "Nightmare", location=0)
    aero = _hand(state, "Aero")
    state.cards[aero].cost_delta = -4
    state.rng.choice = lambda values: values[0]

    run_effects(state, nightmare, "on_reveal", location=0, player=0)

    assert state.declared_cost(aero) == 5
    assert state.cards[aero].copied_def_id is not None
    assert state.registry.card(state.cards[aero].copied_def_id).cost == 5


def test_zabu_discounts_four_cost_cards_by_declared_cost() -> None:
    state = _state()
    zabu = _place(state, "Zabu", location=0)
    the_thing = state.new_card("TheThing", 0, "deck")
    state.cards[the_thing].cost_delta = -1
    state.players[0].deck.append(the_thing)

    run_effects(state, zabu, "on_reveal", location=0, player=0)

    assert state.cost_of(the_thing) == 2


def test_polymorph_transforms_to_declared_cost_plus_one() -> None:
    state = _state()
    polymorph = _place(state, "Polymorph", location=0)
    aero = _place(state, "Aero", location=0)
    state.cards[polymorph].revealed = False
    state.cards[aero].cost_delta = -4
    state.rng.choice = lambda values: values[0]

    run_effects(state, polymorph, "on_reveal", location=0, player=0)

    assert state.declared_cost(aero) == 6


def test_magus_requires_declared_cost_equal_to_unspent_energy() -> None:
    state = _state()
    magus = _place(state, "Magus", location=0)
    state.players[0].energy = 2
    aero = state.new_card("Aero", 0, "deck")
    state.cards[aero].cost_delta = -3
    state.players[0].deck.append(aero)

    run_effects(state, magus, "activate", location=0, player=0)

    assert state.cards[magus].copied_def_id is None


def test_majestic_wingbeat_checks_declared_cost_for_discount() -> None:
    state = _state()
    wingbeat = _place(state, "MajesticWingbeat", location=0)
    aero = _hand(state, "Aero")
    state.cards[aero].cost_delta = -4

    run_effects(state, wingbeat, "on_reveal", location=0, player=0)

    assert state.cards[aero].power_delta == 2
    assert state.cost_of(aero) == 0
