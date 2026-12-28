from snapbot.engine.rules import apply_location_reveal, resolve_turn, start_turn
from snapbot.engine.env import MatchConfig, SnapEnv
from snapbot.engine.state import LocationInPlay, MatchState
from snapbot.types import ActionType


def _state(*locations: str) -> MatchState:
    state = MatchState(seed=11)
    state.locations = [
        LocationInPlay(def_id, revealed=True)
        for def_id in (*locations, *(("Ruins",) * (3 - len(locations))))
    ]
    state.turn = 3
    return state


def _place(state: MatchState, def_id: str, owner: int, location: int) -> int:
    eid = state.new_card(def_id, owner, "board", location=location)
    state.cards[eid].revealed = True
    state.players[owner].lanes[location].append(eid)
    state.invalidate_power()
    return eid


def test_conditional_and_filtered_location_power_auras() -> None:
    atlantis = _state("Atlantis")
    alone = _place(atlantis, "Hulk", 0, 0)
    assert atlantis.card_power(alone) == 17
    _place(atlantis, "Cyclops", 0, 0)
    assert atlantis.card_power(alone) == 12

    lake = _state("LakeHellas")
    cheap = _place(lake, "MistyKnight", 0, 0)
    expensive = _place(lake, "Hulk", 0, 0)
    assert lake.card_power(cheap) == 4
    assert lake.card_power(expensive) == 12

    dc = _state("WashingtonDC")
    vanilla = _place(dc, "Cyclops", 0, 0)
    ability = _place(dc, "Nova", 0, 0)
    assert dc.card_power(vanilla) == 7
    assert dc.card_power(ability) == 1


def test_highest_cost_and_power_location_auras() -> None:
    doom = _state("ThroneOfDoom")
    expensive = _place(doom, "Hulk", 0, 0)
    cheap = _place(doom, "MistyKnight", 0, 0)
    assert doom.card_power(expensive) == 18
    assert doom.card_power(cheap) == 2

    metropolis = _state("MonsterMetropolis")
    strongest = _place(metropolis, "Hulk", 0, 0)
    weaker = _place(metropolis, "Cyclops", 0, 0)
    assert metropolis.card_power(strongest) == 15
    assert metropolis.card_power(weaker) == 4

    throne = _state("WakandanThroneRoom")
    strongest = _place(throne, "Hulk", 0, 0)
    weaker = _place(throne, "Cyclops", 0, 0)
    assert throne.card_power(strongest) == 24
    assert throne.card_power(weaker) == 4


def test_filtered_location_cost_reductions_apply_from_hand() -> None:
    titan = _state("Titan")
    hulk = titan.new_card("Hulk", 0, "hand")
    cyclops = titan.new_card("Cyclops", 0, "hand")
    assert titan.cost_of(hulk) == 5
    assert titan.cost_of(cyclops) == 3

    utopia = _state("Utopia")
    hulk = utopia.new_card("Hulk", 0, "hand")
    cyclops = utopia.new_card("Cyclops", 0, "hand")
    assert utopia.cost_of(hulk) == 6
    assert utopia.cost_of(cyclops) == 2

    round_table = _state("RoundTable")
    hulk = round_table.new_card("Hulk", 0, "hand")
    cyclops = round_table.new_card("Cyclops", 0, "hand")
    assert round_table.cost_of(hulk) == 5
    assert round_table.cost_of(cyclops) == 3

    elysium = _state("Elysium")
    hulk = elysium.new_card("Hulk", 0, "hand")
    assert elysium.cost_of(hulk) == 5


def test_location_move_power_and_play_pull_rules() -> None:
    prison = _state("IslandPrison")
    trapped = _place(prison, "Hulk", 0, 0)
    assert not prison.move_card(trapped, 1)

    fisk = _state("Ruins", "FiskTower")
    mover = _place(fisk, "Hulk", 0, 0)
    assert fisk.move_card(mover, 1)
    assert fisk.card_power(mover) == 8

    kun_lun = _state("Ruins", "KunLun")
    mover = _place(kun_lun, "Hulk", 0, 0)
    assert kun_lun.move_card(mover, 1)
    assert kun_lun.card_power(mover) == 14

    asteroid = _state("Ruins", "AsteroidM")
    cyclops = asteroid.new_card("Cyclops", 0, "hand")
    asteroid.players[0].hand.append(cyclops)
    asteroid.players[0].energy = 10
    assert asteroid.play_card(0, cyclops, 0)
    assert asteroid.cards[cyclops].location == 1


def test_location_played_and_end_of_turn_effects() -> None:
    mold = _state("MotherMold")
    mold.players[0].energy = 10
    cyclops = mold.new_card("Cyclops", 0, "hand")
    mold.players[0].hand.append(cyclops)
    assert mold.play_card(0, cyclops, 0)
    assert any(
        mold.cards[eid].def_id == "Sentinel"
        for eid in mold.players[0].hand
    )


def test_weapon_x_facility_discards_and_draws_for_each_player() -> None:
    state = _state("WeaponXFacility")
    for owner in (0, 1):
        for _ in range(2):
            card = state.new_card("Hulk", owner, "hand")
            state.players[owner].hand.append(card)
        for _ in range(2):
            card = state.new_card("Cyclops", owner, "deck")
            state.players[owner].deck.append(card)

    apply_location_reveal(state, 0)

    assert [len(player.hand) for player in state.players] == [2, 2]
    assert [len(player.deck) for player in state.players] == [1, 1]
    assert [len(player.discard) for player in state.players] == [1, 1]


def test_seventh_cosmos_replaces_all_three_locations() -> None:
    state = _state("SeventhCosmos", "Ruins", "Wakanda")
    original = [location.def_id for location in state.locations]

    apply_location_reveal(state, 0)

    assert all(location.revealed for location in state.locations)
    assert all(
        location.def_id != previous
        for location, previous in zip(state.locations, original)
    )
    assert all(location.def_id != "SeventhCosmos" for location in state.locations)


def test_mount_locations_remove_illegal_snap_and_retreat_actions() -> None:
    deck = ("Hulk",) * 12
    env = SnapEnv(MatchConfig(deck0=deck, deck1=deck))
    env.reset(seed=12)
    state = env._require_state()

    state.turn = 4
    state.locations[0] = LocationInPlay("MountVeSPEWvious", revealed=True)
    assert not env._snap_available(0)
    assert env._retreat_available(0)

    state.turn = 6
    state.locations[0] = LocationInPlay("MountVespewvius", revealed=True)
    assert not env._snap_available(0)

    state.locations[0] = LocationInPlay("MountVesuvius", revealed=True)
    assert not env._retreat_available(0)


def test_sanctum_snaptorem_requires_a_snap_on_the_previous_turn() -> None:
    state = _state("SanctumSnaptorem")
    state.turn = 5
    card = state.new_card("Hulk", 0, "hand")
    state.players[0].hand.append(card)
    state.players[0].energy = 6

    assert not state.can_play(0, card, 0)

    state.players[0].snapped_turns.append(4)
    assert state.can_play(0, card, 0)


def test_the_sandbar_only_increases_created_card_costs_to_six() -> None:
    state = _state("TheSandbar")
    created_cheap = state.new_card("Cyclops", 0, "hand", created=True)
    created_expensive = state.new_card("Hulk", 0, "hand", created=True)

    assert state.cost_of(created_cheap) == 4
    assert state.cost_of(created_expensive) == 6


def test_fractured_frontier_reduces_only_the_rightmost_card_this_turn() -> None:
    state = _state("FracturedFrontier")
    state.locations[0].revealed_turn = state.turn
    left = state.new_card("Aero", 0, "hand")
    right = state.new_card("Aero", 0, "hand")
    state.players[0].hand.extend((left, right))

    assert state.cost_of(left) == 5
    assert state.cost_of(right) == 3

    state.turn += 1
    assert state.cost_of(right) == 5


def test_cave_of_the_dragon_adds_high_cost_cards_to_both_sides() -> None:
    state = _state("CaveOfTheDragon")
    state.turn = 4

    resolve_turn(state)

    for owner in (0, 1):
        assert len(state.players[owner].lanes[0]) == 1
        added = state.cards[state.players[owner].lanes[0][0]]
        assert state._spec_of(added.eid).cost >= 5


def test_celestial_circuit_reduces_hand_cost_at_twelve_power() -> None:
    state = _state("CelestialCircuit")
    state.turn = 4
    _place(state, "Hulk", 0, 0)
    card = state.new_card("Hulk", 0, "hand")
    state.players[0].hand.append(card)

    resolve_turn(state)

    assert state.cost_of(card) == 5


def test_genosha_destroys_non_highest_cost_cards_per_side() -> None:
    state = _state("Genosha")
    state.turn = 5
    for owner in (0, 1):
        _place(state, "Hulk", owner, 0)
        _place(state, "Cyclops", owner, 0)

    resolve_turn(state)

    for owner in (0, 1):
        remaining = [state.cards[eid].def_id for eid in state.players[owner].lanes[0]]
        assert remaining == ["Hulk"]


def test_rocket_pad_buffs_only_the_winning_side() -> None:
    state = _state("RocketPad")
    state.turn = 4
    winner = _place(state, "Hulk", 0, 0)
    loser = _place(state, "Cyclops", 1, 0)

    resolve_turn(state)

    assert state.card_power(winner) == 13
    assert state.card_power(loser) == 4


def test_starlight_citadel_shuffles_location_positions_only() -> None:
    state = _state("StarlightCitadel", "Xandar", "Wakanda")
    state.turn = 4
    original = [location.def_id for location in state.locations]
    board_card = _place(state, "Hulk", 0, 1)

    resolve_turn(state)

    assert sorted(location.def_id for location in state.locations) == sorted(original)
    assert [location.def_id for location in state.locations] != original
    assert state.cards[board_card].location == 1


def test_isle_of_shhhhh_moves_a_card_after_snap_at_end_of_turn() -> None:
    state = _state("IsleOfShhhhh")
    state.players[0].snapped_turns.append(state.turn)
    card = _place(state, "Hulk", 0, 0)

    resolve_turn(state)

    assert state.cards[card].location in {1, 2}


def test_pools_school_moves_highest_power_cards_after_snap() -> None:
    state = _state("PoolsSchool")
    state.players[0].snapped_turns.append(state.turn)
    highest = _place(state, "Hulk", 0, 1)
    _place(state, "Cyclops", 0, 1)
    _place(state, "MistyKnight", 0, 2)

    resolve_turn(state)

    assert state.cards[highest].location == 0


def test_the_peek_copies_opponent_top_deck_after_snap() -> None:
    state = _state("ThePeek")
    state.players[0].snapped_turns.append(state.turn)
    top = state.new_card("Hulk", 1, "deck")
    state.players[1].deck.append(top)

    resolve_turn(state)

    assert any(
        state.cards[eid].def_id == "Hulk"
        and state.cards[eid].owner == 0
        for eid in state.players[0].hand
    )


def test_weapon_xi_facility_destroys_and_replaces_at_plus_one_cost() -> None:
    state = _state("WeaponXIFacility")
    state.players[0].snapped_turns.append(state.turn)
    destroyed = _place(state, "Cyclops", 0, 0)

    resolve_turn(state)

    assert state.cards[destroyed].zone == "destroyed"
    assert len(state.players[0].lanes[0]) == 1
    replacement = state.cards[state.players[0].lanes[0][0]]
    assert state._spec_of(replacement.eid).cost == 4


def test_flooding_morphs_after_its_reveal_turn() -> None:
    state = _state("Flooding")
    state.locations[0].revealed_turn = state.turn - 1

    resolve_turn(state)

    assert state.locations[0].def_id == "Flooded"


def test_josies_bar_buffs_exactly_two_cards_played_here() -> None:
    state = _state("JosiesBar")
    first = _place(state, "Hulk", 0, 0)
    second = _place(state, "Cyclops", 0, 0)
    state.players[0].plays_by_location[0].extend((first, second))

    resolve_turn(state)

    assert state.cards[first].power_delta == 2
    assert state.cards[second].power_delta == 2


def test_kamartaj_repeats_on_reveal_effects_at_its_location() -> None:
    state = _state("KamarTaj")
    ironheart = state.new_card("Ironheart", 0, "board", location=0)
    state.players[0].lanes[0].append(ironheart)
    first = _place(state, "Hulk", 0, 0)
    second = _place(state, "Cyclops", 0, 0)
    state.players[0].plays_in_order.extend((ironheart, first, second))
    state.players[0].cards_played_this_turn = 3

    resolve_turn(state)

    assert state.cards[ironheart].revealed
    assert state.cards[first].power_delta == 6
    assert state.cards[second].power_delta == 6


def test_mindscape_swaps_hand_ownership_at_start_of_turn_six() -> None:
    state = _state("Mindscape")
    state.turn = 5
    first = state.new_card("Hulk", 0, "hand")
    second = state.new_card("Cyclops", 1, "hand")
    state.players[0].hand.append(first)
    state.players[1].hand.append(second)

    start_turn(state)

    assert state.cards[first].owner == 1
    assert first in state.players[1].hand
    assert state.cards[second].owner == 0
    assert second in state.players[0].hand


def test_parker_industries_adds_energy_but_limits_each_player_to_one_play() -> None:
    state = _state("ParkerIndustries")
    state.players[0].energy = 2
    state.players[1].energy = 2
    first = state.new_card("Cyclops", 0, "hand")
    second = state.new_card("Shocker", 0, "hand")
    state.players[0].hand.extend((first, second))

    apply_location_reveal(state, 0)

    assert state.players[0].energy == 4
    assert state.players[1].energy == 4
    assert state.play_card(0, first, 1)
    assert not state.can_play(0, second, 2)


def test_pet_avengers_mansion_forces_this_turns_plays_here() -> None:
    state = _state("PetAvengersMansion")
    card = state.new_card("Hulk", 0, "hand")
    state.players[0].hand.append(card)
    state.players[0].energy = 6

    apply_location_reveal(state, 0)

    assert not state.can_play(0, card, 1)
    assert state.can_play(0, card, 0)


def test_astral_plane_adds_zero_power_copies_from_each_hand() -> None:
    state = _state("AstralPlane")
    source = state.new_card("Hulk", 0, "hand")
    state.players[0].hand.append(source)
    apply_location_reveal(state, 0)

    resolve_turn(state)

    copies = [
        eid for eid in state.players[0].lanes[0] if state.cards[eid].def_id == "Hulk"
    ]
    assert len(copies) == 1
    assert state.card_power(copies[0]) == 0
    assert state.cards[source].zone == "hand"


def test_great_web_moves_one_revealed_card_to_itself() -> None:
    state = _state("GreatWeb")
    card = _place(state, "Hulk", 0, 1)

    resolve_turn(state)

    assert state.cards[card].location == 0


def test_raft_first_fill_adds_zero_cost_six_cost_card() -> None:
    state = _state("Raft")
    for _ in range(3):
        _place(state, "MistyKnight", 0, 0)
    card = state.new_card("Cyclops", 0, "hand")
    state.players[0].hand.append(card)
    state.players[0].energy = 8

    assert state.play_card(0, card, 0)

    breakout = [
        eid
        for eid in state.players[0].hand
        if state._spec_of(eid).cost == 6 and state.cost_of(eid) == 0
    ]
    assert len(breakout) == 1


def test_raft_first_fill_rewards_both_players_when_filled_same_turn() -> None:
    state = _state("Raft")
    for owner in (0, 1):
        for _ in range(3):
            _place(state, "MistyKnight", owner, 0)
    cards = []
    for owner in (0, 1):
        card = state.new_card("Cyclops", owner, "hand")
        state.players[owner].hand.append(card)
        state.players[owner].energy = 8
        cards.append(card)

    assert state.play_card(0, cards[0], 0)
    assert state.play_card(1, cards[1], 0)

    for owner in (0, 1):
        breakout = [
            eid
            for eid in state.players[owner].hand
            if eid != cards[owner] and state.cost_of(eid) == 0
        ]
        assert len(breakout) == 1


def test_white_hot_room_first_fill_rewards_both_players_same_turn() -> None:
    state = _state("WhiteHotRoom")
    for owner in (0, 1):
        for _ in range(3):
            _place(state, "MistyKnight", owner, 0)
    cards = []
    for owner in (0, 1):
        card = state.new_card("Cyclops", owner, "hand")
        state.players[owner].hand.append(card)
        state.players[owner].energy = 8
        cards.append(card)

    assert state.play_card(0, cards[0], 0)
    assert state.play_card(1, cards[1], 0)

    assert state.players[0].max_energy == 3
    assert state.players[1].max_energy == 3


def test_first_fill_reward_cannot_be_claimed_in_a_later_turn() -> None:
    state = _state("Raft")
    for owner in (0, 1):
        for _ in range(3):
            _place(state, "MistyKnight", owner, 0)
    cards = []
    for owner in (0, 1):
        card = state.new_card("Cyclops", owner, "hand")
        state.players[owner].hand.append(card)
        state.players[owner].energy = 8
        cards.append(card)

    assert state.play_card(0, cards[0], 0)
    state.turn += 1
    assert state.play_card(1, cards[1], 0)

    assert not any(
        eid != cards[1] and state.cost_of(eid) == 0
        for eid in state.players[1].hand
    )


def test_stark_industries_randomly_splits_eight_power_among_cards_here() -> None:
    state = _state("StarkIndustries")
    state.turn = 4
    _place(state, "Hulk", 0, 0)
    _place(state, "Cyclops", 1, 0)

    resolve_turn(state)

    total = sum(
        state.cards[eid].power_delta
        for owner in (0, 1)
        for eid in state.players[owner].lanes[0]
    )
    assert total == 8

    boardwalk = _state("Boardwalk")
    strongest = _place(boardwalk, "Hulk", 0, 0)
    weakest = _place(boardwalk, "Cyclops", 0, 0)
    resolve_turn(boardwalk)
    assert boardwalk.card_power(strongest) == 12
    assert boardwalk.card_power(weakest) == 5

    pyramid = _state("PyramidOfRamaTut")
    resolve_turn(pyramid)
    for owner in (0, 1):
        rocks = [
            eid
            for eid in pyramid.players[owner].hand
            if pyramid.cards[eid].def_id == "Rock"
        ]
        assert len(rocks) == 1
        assert pyramid.cards[rocks[0]].power_delta == 3


def test_location_play_restrictions() -> None:
    cell = _state("CellBlockX")
    first = cell.new_card("Cyclops", 0, "hand")
    second = cell.new_card("MistyKnight", 0, "hand")
    cell.players[0].hand.extend((first, second))
    cell.players[0].energy = 10
    cell.players[0].plays_by_location[0].append(first)
    assert not cell.can_play(0, second, 0)

    compound = _state("AvengersCompound")
    compound.turn = 5
    card = compound.new_card("Cyclops", 0, "hand")
    compound.players[0].hand.append(card)
    compound.players[0].energy = 10
    assert compound.can_play(0, card, 0)
    assert not compound.can_play(0, card, 1)

    darkmoor = _state("Darkmoor")
    hulk = darkmoor.new_card("Hulk", 0, "hand")
    darkmoor.players[0].hand.append(hulk)
    darkmoor.players[0].energy = 10
    assert not darkmoor.can_play(0, hulk, 0)

    pit = _state("PitOfExile")
    hulk = pit.new_card("Hulk", 0, "hand")
    cyclops = pit.new_card("Cyclops", 0, "hand")
    pit.players[0].hand.extend((hulk, cyclops))
    pit.players[0].energy = 10
    assert not pit.can_play(0, hulk, 0)
    assert pit.can_play(0, cyclops, 0)


def test_location_recurring_energy_rules_run_at_turn_start() -> None:
    superflow = _state("Superflow")
    superflow.turn = 0
    start_turn(superflow)
    assert superflow.players[0].energy == 2

    reeds_lab = _state("ReedsLab")
    reeds_lab.turn = 0
    for _ in range(4):
        _place(reeds_lab, "Rock", 0, 0)
    start_turn(reeds_lab)
    assert reeds_lab.players[0].energy == 2

    castle = _state("CastleBlackstone")
    castle.turn = 0
    _place(castle, "Hulk", 0, 0)
    _place(castle, "Cyclops", 1, 0)
    start_turn(castle)
    assert castle.players[0].energy == 2
    assert castle.players[1].energy == 1

    crater = _state("StarBrandCrater")
    crater.turn = 0
    _place(crater, "Hulk", 0, 0)
    start_turn(crater)
    assert crater.players[0].energy == 2


def test_location_deck_and_hand_copy_rules() -> None:
    ebonshire = _state("Ebonshire")
    top = ebonshire.new_card("Cyclops", 0, "deck")
    bottom = ebonshire.new_card("Hulk", 0, "deck")
    ebonshire.players[0].deck.extend((top, bottom))
    apply_location_reveal(ebonshire, 0)
    assert bottom in ebonshire.players[0].hand
    assert top in ebonshire.players[0].deck

    frontier = _state("FrontierOutpost")
    target = frontier.new_card("Cyclops", 0, "deck")
    other = frontier.new_card("Hulk", 0, "deck")
    frontier.players[0].deck.extend((other, target))
    apply_location_reveal(frontier, 0)
    assert target in frontier.players[0].hand

    chronosphere = _state("ChronosphereSphinx")
    target = chronosphere.new_card("Hulk", 0, "deck")
    other = chronosphere.new_card("Cyclops", 0, "deck")
    chronosphere.players[0].deck.extend((other, target))
    apply_location_reveal(chronosphere, 0)
    assert any(
        chronosphere.cards[eid].def_id == "Hulk"
        for eid in chronosphere.players[0].hand
    )

    palace = _state("WhitePalace")
    enemy = palace.new_card("Hulk", 1, "hand")
    palace.players[1].hand.append(enemy)
    apply_location_reveal(palace, 0)
    assert any(
        palace.cards[eid].def_id == "Hulk"
        for eid in palace.players[0].hand
    )


def test_location_hand_modification_and_shuffle_rules() -> None:
    crystal = _state("CrystalTowers")
    for owner in (0, 1):
        hand = crystal.new_card("Cyclops", owner, "hand")
        crystal.players[owner].hand.append(hand)
        for _ in range(4):
            deck = crystal.new_card("Rock", owner, "deck")
            crystal.players[owner].deck.append(deck)
    apply_location_reveal(crystal, 0)
    assert all(len(player.hand) == 3 for player in crystal.players)
    assert all(len(player.deck) == 2 for player in crystal.players)

    icebox = _state("TheIceBox")
    hulk = icebox.new_card("Hulk", 0, "hand")
    icebox.players[0].hand.append(hulk)
    apply_location_reveal(icebox, 0)
    assert icebox.cards[hulk].cost_delta == 1

    embassy = _state("WakandanEmbassy")
    hulk = embassy.new_card("Hulk", 0, "hand")
    embassy.players[0].hand.append(hulk)
    apply_location_reveal(embassy, 0)
    assert embassy.cards[hulk].power_delta == 2


def test_scheduled_location_transform_switch_and_destroy() -> None:
    gamma = _state("GammaLab")
    gamma.turn = 3
    cyclops = _place(gamma, "Cyclops", 0, 0)
    resolve_turn(gamma)
    assert gamma.cards[cyclops].def_id == "Hulk"

    bridge = _state("RicketyBridge")
    bridge.turn = 3
    first = _place(bridge, "Cyclops", 0, 0)
    second = _place(bridge, "Hulk", 1, 0)
    resolve_turn(bridge)
    assert bridge.cards[first].zone == "destroyed"
    assert bridge.cards[second].zone == "destroyed"

    oscorp = _state("OscorpTower")
    oscorp.turn = 3
    card = _place(oscorp, "Cyclops", 0, 0)
    resolve_turn(oscorp)
    assert oscorp.cards[card].owner == 1


def test_location_deck_recruitment_and_return_double() -> None:
    zenn_la = _state("ZennLa")
    three_cost = zenn_la.new_card("Cyclops", 0, "deck")
    zenn_la.players[0].deck.append(three_cost)
    apply_location_reveal(zenn_la, 0)
    assert three_cost in zenn_la.players[0].lanes[0]

    new_avengers = _state("NewAvengersTower")
    low = new_avengers.new_card("MistyKnight", 0, "deck")
    high = new_avengers.new_card("Hulk", 0, "deck")
    new_avengers.players[0].deck.extend((high, low))
    apply_location_reveal(new_avengers, 0)
    assert low in new_avengers.players[0].lanes[0]
    assert high in new_avengers.players[0].deck

    mercworld = _state("Mercworld")
    mercworld.turn = 3
    card = _place(mercworld, "Hulk", 0, 0)
    resolve_turn(mercworld)
    assert card in mercworld.players[0].hand
    assert mercworld.cards[card].power_delta == 12


def test_location_conditional_power_auras_and_no_count_rule() -> None:
    cancun = _state("Cancun")
    _place(cancun, "Hulk", 0, 0)
    _place(cancun, "Cyclops", 1, 0)
    assert cancun.lane_winner(0) is None

    proscenium = _state("Proscenium")
    cyclops = _place(proscenium, "Cyclops", 0, 0)
    assert proscenium.card_power(cyclops) == 6

    positivity = _state("PositivityZone")
    positivity.stake_snaps = 2
    cyclops = _place(positivity, "Cyclops", 0, 0)
    assert positivity.card_power(cyclops) == 6

    smithsonian = _state("SmithsonianMuseum")
    first = _place(smithsonian, "KaZar", 0, 0)
    second = _place(smithsonian, "Vision", 0, 0)
    vanilla = _place(smithsonian, "Cyclops", 0, 0)
    assert smithsonian.card_power(vanilla) == 5
    assert smithsonian.card_power(first) == 7
    assert smithsonian.card_power(second) == 10

    smithsonian_static_only = _state("SmithsonianMuseum")
    percy = _place(
        smithsonian_static_only,
        "SirPercyBlackKnight",
        0,
        0,
    )
    assert smithsonian_static_only.card_power(percy) == 9

    mojo = _state("Mojoworld")
    own = [_place(mojo, "Rock", 0, 0) for _ in range(2)]
    _place(mojo, "Rock", 1, 0)
    assert all(mojo.card_power(eid) == 100 for eid in own)


def test_location_draw_modifiers() -> None:
    midtown = _state("MidtownHighSchool")
    drawn = midtown.new_card("Cyclops", 0, "deck")
    midtown.players[0].deck.append(drawn)
    midtown.draw(0, 1)
    assert midtown.cards[drawn].power_delta == 1

    warp = _state("WarpWorld")
    drawn = warp.new_card("Hulk", 0, "deck")
    warp.players[0].deck.append(drawn)
    warp.draw(0, 1)
    assert warp.cost_of(drawn) == 4
    warp.turn += 1
    assert warp.cost_of(drawn) == 6


def test_location_sequence_and_turn_restrictions() -> None:
    bridge = _state("BrooklynBridge")
    bridge.players[0].flags["previous_play_locations"] = [0]
    card = bridge.new_card("Cyclops", 0, "hand")
    bridge.players[0].hand.append(card)
    bridge.players[0].energy = 10
    assert not bridge.can_play(0, card, 0)
    assert bridge.can_play(0, card, 1)

    morag = _state("Morag")
    card = morag.new_card("Cyclops", 0, "hand")
    morag.players[0].hand.append(card)
    morag.players[0].energy = 10
    assert not morag.can_play(0, card, 0)
    morag.players[0].cards_played_this_turn = 1
    assert morag.can_play(0, card, 0)

    dream = _state("DreamDimension")
    dream.turn = 5
    hulk = dream.new_card("Hulk", 0, "hand")
    dream.players[0].hand.append(hulk)
    assert dream.cost_of(hulk) == 7

    university = _state("EmpireStateUniversity")
    university.turn = 6
    university.players[0].energy = 0
    resolve_turn(university)
    assert university.players[0].energy == 2


def test_location_after_play_actions() -> None:
    altar = _state("AltarOfDeath")
    card = altar.new_card("Cyclops", 0, "hand")
    altar.players[0].hand.append(card)
    altar.players[0].energy = 10
    assert altar.play_card(0, card, 0)
    assert altar.cards[card].zone == "destroyed"
    assert altar.players[0].flags["energy_next_turn"] == 2

    rocks = _state("Lechuguilla")
    card = rocks.new_card("Cyclops", 0, "hand")
    rocks.players[0].hand.append(card)
    rocks.players[0].energy = 10
    assert rocks.play_card(0, card, 0)
    assert sum(rocks.cards[eid].def_id == "Rock" for eid in rocks.players[0].deck) == 3

    aunt = _state("AuntMays")
    card = aunt.new_card("Cyclops", 0, "hand")
    aunt.players[0].hand.append(card)
    aunt.players[0].energy = 10
    assert aunt.play_card(0, card, 0)
    assert aunt.cards[card].location == 1
    assert aunt.cards[card].power_delta == 3

    zemo = _state("CastleZemo")
    card = zemo.new_card("Cyclops", 0, "hand")
    zemo.players[0].hand.append(card)
    zemo.players[0].energy = 10
    assert zemo.play_card(0, card, 0)
    assert zemo.cards[card].owner == 1

    vormir = _state("Vormir")
    card = vormir.new_card("Cyclops", 0, "hand")
    vormir.players[0].hand.append(card)
    vormir.players[0].energy = 10
    assert vormir.play_card(0, card, 0)
    assert vormir.cards[card].zone == "destroyed"


def test_location_global_hand_and_deck_effects() -> None:
    subterranea = _state("Subterranea")
    deck_card = subterranea.new_card("Hulk", 0, "deck")
    subterranea.players[0].deck.append(deck_card)
    apply_location_reveal(subterranea, 0)
    for owner in (0, 1):
        assert sum(
            subterranea.cards[eid].def_id == "Rock"
            for eid in subterranea.players[owner].deck
        ) == 4

    hub = _state("TheHub")
    apply_location_reveal(hub, 0)
    assert len(hub.players[0].hand) == 1
    assert len(hub.players[1].hand) == 1

    triskelion = _state("Triskelion")
    apply_location_reveal(triskelion, 0)
    assert len(triskelion.players[0].hand) == 7
    assert len(triskelion.players[1].hand) == 7

    peak = _state("ThePeak")
    first_zero = peak.new_card("Hulk", 0, "hand")
    first_one = peak.new_card("Cyclops", 1, "hand")
    peak.players[0].hand.append(first_zero)
    peak.players[1].hand.append(first_one)
    apply_location_reveal(peak, 0)
    assert first_one in peak.players[0].hand
    assert first_zero in peak.players[1].hand
    assert peak.cards[first_one].owner == 0
    assert peak.cards[first_zero].owner == 1

    weirdworld = _state("Weirdworld")
    for owner in (0, 1):
        for _ in range(3):
            eid = weirdworld.new_card("Hulk", owner, "deck")
            weirdworld.players[owner].deck.append(eid)
    apply_location_reveal(weirdworld, 0)
    assert len(weirdworld.players[0].hand) == 2
    assert len(weirdworld.players[1].hand) == 2
    assert len(weirdworld.players[0].deck) == 1
    assert len(weirdworld.players[1].deck) == 1
    assert all(
        weirdworld.cards[eid].owner == 0
        for eid in weirdworld.players[0].hand
    )
    assert all(
        weirdworld.cards[eid].owner == 1
        for eid in weirdworld.players[1].hand
    )
    assert weirdworld.discard(
        weirdworld.players[0].hand[0],
        cause="weirdworld_owner_regression",
    )

    full_hand = _state("Weirdworld")
    for owner in (0, 1):
        for _ in range(7):
            eid = full_hand.new_card("Hulk", owner, "hand")
            full_hand.players[owner].hand.append(eid)
        eid = full_hand.new_card("Hulk", owner, "deck")
        full_hand.players[owner].deck.append(eid)
    apply_location_reveal(full_hand, 0)
    assert len(full_hand.players[0].hand) == 7
    assert len(full_hand.players[1].hand) == 7


def test_worldship_and_both_tva_variants() -> None:
    worldship = _state("Worldship")
    other_zero = _place(worldship, "Cyclops", 0, 1)
    other_one = _place(worldship, "Hulk", 1, 2)
    apply_location_reveal(worldship, 0)
    assert worldship.cards[other_zero].zone == "destroyed"
    assert worldship.cards[other_one].zone == "destroyed"
    assert worldship.locations[1].replaced_turn == worldship.turn
    assert worldship.locations[2].replaced_turn == worldship.turn

    tva = _state("TVA")
    tva.turn = 4
    havok = _place(tva, "Havok", 0, 1)
    tva.players[0].max_energy = 3
    resolve_turn(tva)
    assert tva.finished
    assert tva.turn == 4
    assert tva.cards[havok].power_delta == 3
    assert tva.players[0].max_energy == 2

    tva_alias = _state("Tva")
    apply_location_reveal(tva_alias, 0)
    tva_alias.turn = 4
    resolve_turn(tva_alias)
    assert tva_alias.finished


def test_location_hand_copy_high_power_and_deck_replacement() -> None:
    bugle = _state("DailyBugle")
    zero = bugle.new_card("Hulk", 0, "hand")
    one = bugle.new_card("Cyclops", 1, "hand")
    bugle.players[0].hand.append(zero)
    bugle.players[1].hand.append(one)
    apply_location_reveal(bugle, 0)
    assert len(bugle.players[0].hand) == 2
    assert len(bugle.players[1].hand) == 2
    assert any(bugle.cards[eid].def_id == "Cyclops" for eid in bugle.players[0].hand)
    assert any(bugle.cards[eid].def_id == "Hulk" for eid in bugle.players[1].hand)

    portal = _state("GreatPortal")
    apply_location_reveal(portal, 0)
    for owner in (0, 1):
        assert len(portal.players[owner].hand) == 1
        card = portal.cards[portal.players[owner].hand[0]]
        assert portal.registry.card(card.def_id).power >= 10

    district = _state("DistrictX")
    old_decks = []
    for owner in (0, 1):
        for _ in range(3):
            eid = district.new_card("Hulk", owner, "deck")
            district.players[owner].deck.append(eid)
            old_decks.append(eid)
    apply_location_reveal(district, 0)
    assert all(district.cards[eid].zone == "banished" for eid in old_decks)
    assert len(district.players[0].deck) == 10
    assert len(district.players[1].deck) == 10


def test_transia_reorders_entire_board_and_world_forge_morphs_each_turn() -> None:
    transia = _state("Transia", "Xandar", "Nidavellir")
    card = _place(transia, "Cyclops", 0, 0)
    transia.rng.shuffle = lambda values: values.reverse()
    apply_location_reveal(transia, 0)
    assert [location.def_id for location in transia.locations] == [
        "Nidavellir",
        "Xandar",
        "Transia",
    ]
    assert transia.cards[card].location == 2
    assert card in transia.players[0].lanes[2]

    forge = _state("WorldForge", "Xandar", "Nidavellir")
    apply_location_reveal(forge, 0)
    forge.turn = 0
    start_turn(forge)
    assert sorted(
        forge.locations[index].replaced_turn
        for index in (1, 2)
        if forge.locations[index].replaced_turn is not None
    ) == [1]


def test_xmansion_sakaar_mirror_and_los_diablos_timing() -> None:
    mansion = _state("XMansion")
    apply_location_reveal(mansion, 0)
    resolve_turn(mansion)
    assert len(mansion.players[0].lanes[0]) == 1
    assert len(mansion.players[1].lanes[0]) == 1

    sakaar = _state("Sakaar")
    zero = sakaar.new_card("Hulk", 0, "hand")
    one = sakaar.new_card("Cyclops", 1, "hand")
    sakaar.players[0].hand.append(zero)
    sakaar.players[1].hand.append(one)
    apply_location_reveal(sakaar, 0)
    resolve_turn(sakaar)
    assert zero in sakaar.players[0].lanes[0]
    assert one in sakaar.players[1].lanes[0]

    mirror = _state("MirrorDimension", "Xandar", "Nidavellir")
    apply_location_reveal(mirror, 0)
    mirror.turn = 4
    resolve_turn(mirror)
    assert mirror.locations[0].def_id in {"Xandar", "Nidavellir"}
    assert mirror.locations[0].replaced_turn == 4

    diablos = _state("LosDiablos", "Xandar", "Nidavellir")
    apply_location_reveal(diablos, 0)
    scheduled_turn = diablos.turn
    resolve_turn(diablos)
    ruined = [
        location
        for location in diablos.locations[1:]
        if location.replaced_turn == scheduled_turn
    ]
    assert len(ruined) == 1
    assert ruined[0].def_id == "Ruins"


def test_noob_dimension_adds_zero_cost_series_one_to_each_hand() -> None:
    noob = _state("NoobDimension")
    apply_location_reveal(noob, 0)
    for owner in (0, 1):
        assert len(noob.players[owner].hand) == 1
        eid = noob.players[owner].hand[0]
        assert noob.registry.card(noob.cards[eid].def_id).series == "1"
        assert noob.cost_of(eid) == 0


def test_madripoor_and_stark_island_end_of_turn_effects() -> None:
    madripoor = _state("Madripoor")
    highest = _place(madripoor, "Hulk", 0, 0)
    lower = _place(madripoor, "Abomination", 1, 0)
    resolve_turn(madripoor)
    assert madripoor.card_power(highest) == 14
    assert madripoor.card_power(lower) == 9

    island = _state("StarkIsland")
    zero = island.new_card("Hulk", 0, "hand")
    one = island.new_card("Hulk", 1, "hand")
    island.players[0].hand.append(zero)
    island.players[1].hand.append(one)
    resolve_turn(island)
    assert island.cost_of(zero) == 5
    assert island.cost_of(one) == 5


def test_location_winner_loser_cross_power_auras() -> None:
    baxter = _state("Ruins", "BaxterBuilding", "Ruins")
    _place(baxter, "Hulk", 0, 1)
    _place(baxter, "Rock", 1, 1)
    _place(baxter, "Cyclops", 0, 0)
    assert baxter.lane_power(0, 0) == 8
    assert baxter.lane_power(0, 2) == 4

    crown = _state("Ruins", "CrownCity", "Ruins")
    _place(crown, "Hulk", 0, 1)
    _place(crown, "Rock", 1, 1)
    assert crown.lane_power(0, 0) == 4
    assert crown.lane_power(0, 2) == 4

    clown = _state("Ruins", "ClownCity", "Ruins")
    _place(clown, "Hulk", 0, 1)
    _place(clown, "Rock", 1, 1)
    assert clown.lane_power(1, 0) == 4
    assert clown.lane_power(1, 2) == 4
    assert clown.lane_power(0, 0) == 0

    nexus = _state("Ruins", "TheNexus", "Ruins")
    _place(nexus, "Hulk", 0, 1)
    assert nexus.lane_power(0, 0) == 12
    assert nexus.lane_power(0, 2) == 12
    assert nexus.lane_power(1, 0) == 0


def test_multiple_nexus_locations_transfer_power_left_to_right() -> None:
    nexus = _state("TheNexus", "TheNexus", "TheNexus")
    left = _place(nexus, "Hulk", 0, 0)
    middle = _place(nexus, "Hulk", 0, 1)
    right = _place(nexus, "Hulk", 0, 2)
    nexus.cards[left].power_delta = 0       # a = 12
    nexus.cards[middle].power_delta = -4    # b = 8
    nexus.cards[right].power_delta = -8     # c = 4

    # a+(a+b)+(2a+b+c), a+b+(2a+b+c), 2a+b+c
    assert [nexus.lane_power(0, index) for index in range(3)] == [
        68,
        56,
        36,
    ]

    reordered = _state("TheNexus", "TheNexus", "TheNexus")
    weakest = _place(reordered, "Hulk", 0, 0)
    middle_card = _place(reordered, "Hulk", 0, 1)
    strongest = _place(reordered, "Hulk", 0, 2)
    reordered.cards[weakest].power_delta = -8
    reordered.cards[middle_card].power_delta = -4
    reordered.cards[strongest].power_delta = 0

    assert reordered.total_power(0) == 112
    assert nexus.total_power(0) == 160
    assert nexus.total_power(0) > reordered.total_power(0)


def test_ongoing_doubling_runs_after_all_location_power_transfers() -> None:
    nexus = _state("TheNexus", "TheNexus", "TheNexus")
    left = _place(nexus, "Hulk", 0, 0)
    middle = _place(nexus, "Hulk", 0, 1)
    _place(nexus, "IronMan", 0, 2)
    nexus.cards[left].power_delta = 0
    nexus.cards[middle].power_delta = -4

    # Nexus transfers use raw a=12, b=8, c=0 before any Ongoing doubling.
    assert [nexus.lane_power(0, index) for index in range(3)] == [
        64,
        52,
        64,
    ]


def test_end_of_turn_locations_resolve_before_card_triggers() -> None:
    state = _state("WarriorFalls")
    state.turn = 6
    state.total_turns = 6
    havok = _place(state, "Havok", 0, 0)
    state.players[0].max_energy = 3
    state.players[0].energy = 3

    resolve_turn(state)

    assert state.cards[havok].zone == "destroyed"
    assert state.cards[havok].power_delta == 0
    assert state.players[0].max_energy == 3


def test_scheduled_and_relative_locations_share_left_to_right_order(
    monkeypatch,
) -> None:
    import snapbot.engine.rules as rules

    calls: list[tuple[str, tuple[int, ...]]] = []
    scheduled = rules._resolve_scheduled_location_effects
    relative = rules._resolve_relative_location_effects

    def record_scheduled(state, *, locations=None):
        calls.append(("scheduled", tuple(locations or ())))
        return scheduled(state, locations=locations)

    def record_relative(state, *, locations=None):
        calls.append(("relative", tuple(locations or ())))
        return relative(state, locations=locations)

    monkeypatch.setattr(
        rules,
        "_resolve_scheduled_location_effects",
        record_scheduled,
    )
    monkeypatch.setattr(
        rules,
        "_resolve_relative_location_effects",
        record_relative,
    )

    resolve_turn(_state("Ruins", "Ruins", "Ruins"))

    assert calls == [
        ("scheduled", (0,)),
        ("relative", (0,)),
        ("scheduled", (1,)),
        ("relative", (1,)),
        ("scheduled", (2,)),
        ("relative", (2,)),
    ]


def test_card_end_of_turn_triggers_follow_reveal_order(monkeypatch) -> None:
    import snapbot.engine.effects as effects

    state = _state("Ruins", "Ruins", "Ruins")
    state.turn = 6
    state.total_turns = 6
    right = _place(state, "Havok", 0, 2)
    left = _place(state, "Havok", 0, 0)
    state.players[0].priority = True
    state.players[1].priority = False
    state.players[0].plays_in_order = [right, left]
    calls: list[int] = []
    original = effects.run_effects

    def record(source_state, eid, event, **kwargs):
        if event == "end_of_turn":
            calls.append(int(eid))
        return original(source_state, eid, event, **kwargs)

    monkeypatch.setattr(effects, "run_effects", record)

    resolve_turn(state)

    assert calls == [right, left]


def test_end_of_turn_order_keeps_cross_turn_priority_reveal_history(
    monkeypatch,
) -> None:
    import snapbot.engine.effects as effects

    state = _state("Ruins", "Ruins", "Ruins")
    state.turn = 2
    state.total_turns = 6
    a = _place(state, "Havok", 0, 2)
    b = _place(state, "Havok", 0, 0)
    c = _place(state, "Havok", 1, 1)
    state.players[0].priority = True
    state.players[1].priority = False
    state.players[0].plays_in_order = [a, b]
    state.players[1].plays_in_order = [c]
    calls: list[tuple[int, int]] = []
    original = effects.run_effects

    def record(source_state, eid, event, **kwargs):
        if event == "end_of_turn":
            calls.append((source_state.turn, int(eid)))
        return original(source_state, eid, event, **kwargs)

    monkeypatch.setattr(effects, "run_effects", record)

    resolve_turn(state)
    assert calls == [(2, a), (2, b), (2, c)]

    # The next turn reverses priority and interleaves two versus one play.
    calls.clear()
    d = _place(state, "Havok", 1, 0)
    e = _place(state, "Havok", 1, 2)
    f = _place(state, "Havok", 0, 1)
    state.players[1].priority = True
    state.players[0].priority = False
    state.players[1].plays_in_order = [d, e]
    state.players[0].plays_in_order = [f]

    resolve_turn(state)

    assert calls == [
        (3, a),
        (3, b),
        (3, c),
        (3, d),
        (3, e),
        (3, f),
    ]


def test_end_of_turn_source_zones_follow_explicit_card_text() -> None:
    from snapbot.engine.effects import triggered_sources

    state = _state("Ruins", "Ruins", "Ruins")
    eids = {}
    for def_id in ("BlackCat", "Makkari", "RedHulk", "GalactusFirstSteps", "Havok"):
        eid = state.new_card(def_id, 0, "hand")
        state.players[0].hand.append(eid)
        eids[def_id] = eid

    sources = set(triggered_sources(state, "end_of_turn"))

    assert eids["BlackCat"] in sources
    assert eids["Makkari"] in sources
    assert eids["RedHulk"] in sources
    assert eids["GalactusFirstSteps"] in sources
    # A normal board-only End of Turn card does not fire merely because it
    # was returned to hand.
    assert eids["Havok"] not in sources

    black_cat = state.cards[eids["BlackCat"]]
    state.players[0].hand.remove(eids["BlackCat"])
    black_cat.zone = "board"
    black_cat.location = 0
    black_cat.revealed = True
    state.players[0].lanes[0].append(eids["BlackCat"])
    state.invalidate_power()

    assert eids["BlackCat"] not in set(
        triggered_sources(state, "end_of_turn")
    )


def test_board_reentry_sets_reveal_order_but_movement_preserves_it() -> None:
    state = _state("Ruins", "Ruins", "Ruins")
    state.turn = 6
    state.total_turns = 6
    card = state.new_card("Hulk", 0, "board", location=0)
    state.cards[card].revealed = True
    state.players[0].lanes[0].append(card)
    first_order = state.cards[card].latest_resolution_order
    assert first_order > 0

    state.move_card(card, 2)
    assert state.cards[card].latest_resolution_order == first_order

    assert state.destroy(card, cause="test")
    assert state.resurrect(card, 1)
    assert state.cards[card].latest_resolution_order > first_order


def test_souper_duck_world_new_york_and_jean_grey_timing() -> None:
    souper = _state("SouperFlow")
    souper.turn = 0
    souper.players[0].snaps = 1
    start_turn(souper)
    assert souper.players[0].energy == 2
    assert souper.players[1].energy == 1

    duck = _state("DuckWorld")
    duck.turn = 0
    _place(duck, "Hulk", 0, 0)
    _place(duck, "Rock", 1, 0)
    start_turn(duck)
    assert duck.players[0].energy == 2
    assert duck.players[1].energy == 1

    new_york = _state("NewYork", "Ruins", "Ruins")
    new_york.turn = 5
    mover = _place(new_york, "Hulk", 0, 1)
    apply_location_reveal(new_york, 0)
    start_turn(new_york)
    assert new_york.movable_limit(mover) == 1
    assert new_york.move_destinations(mover) == [0]

    school = _state("JeanGreySchool", "Ruins", "Ruins")
    school.turn = 4
    student = _place(school, "Hulk", 0, 0)
    apply_location_reveal(school, 0)
    start_turn(school)
    assert school.movable_limit(student) == 1
    assert school.move_destinations(student) == [1, 2]


def test_ta_lo_buffs_one_card_in_each_hand() -> None:
    ta_lo = _state("TaLo")
    zero_cards = [
        ta_lo.new_card("Hulk", 0, "hand"),
        ta_lo.new_card("Cyclops", 0, "hand"),
    ]
    one_cards = [
        ta_lo.new_card("Hulk", 1, "hand"),
        ta_lo.new_card("Cyclops", 1, "hand"),
    ]
    ta_lo.players[0].hand.extend(zero_cards)
    ta_lo.players[1].hand.extend(one_cards)
    resolve_turn(ta_lo)
    assert sum(ta_lo.cards[eid].power_delta == 1 for eid in zero_cards) == 1
    assert sum(ta_lo.cards[eid].power_delta == 1 for eid in one_cards) == 1


def test_abbey_white_hot_room_and_clubhouse_fill_conditions() -> None:
    abbey = _state("TheAbbey")
    _place(abbey, "Cyclops", 0, 0)
    draw_card = abbey.new_card("Hulk", 0, "deck")
    abbey.players[0].deck.append(draw_card)
    played = abbey.new_card("MistyKnight", 0, "hand")
    abbey.players[0].hand.append(played)
    abbey.players[0].energy = 10
    assert abbey.play_card(0, played, 0)
    assert draw_card in abbey.players[0].hand

    hot_room = _state("WhiteHotRoom")
    for _ in range(3):
        _place(hot_room, "MistyKnight", 0, 0)
    filling = hot_room.new_card("Cyclops", 0, "hand")
    hot_room.players[0].hand.append(filling)
    hot_room.players[0].energy = 10
    hot_room.players[0].max_energy = 6
    assert hot_room.play_card(0, filling, 0)
    assert hot_room.players[0].max_energy == 9

    clubhouse = _state("Clubhouse")
    for _ in range(3):
        _place(clubhouse, "MistyKnight", 0, 0)
    other = _place(clubhouse, "Hulk", 0, 1)
    filling = clubhouse.new_card("Cyclops", 0, "hand")
    clubhouse.players[0].hand.append(filling)
    clubhouse.players[0].energy = 10
    assert clubhouse.play_card(0, filling, 0)
    assert clubhouse.card_power(other) == 13


def test_danger_room_uses_independent_chance_roll() -> None:
    danger = _state("DangerRoom")
    doomed = danger.new_card("Cyclops", 0, "hand")
    danger.players[0].hand.append(doomed)
    danger.players[0].energy = 10
    danger.rng.random = lambda: 0.1
    assert danger.play_card(0, doomed, 0)
    assert danger.cards[doomed].zone == "destroyed"

    safe = _state("DangerRoom")
    survivor = safe.new_card("Cyclops", 0, "hand")
    safe.players[0].hand.append(survivor)
    safe.players[0].energy = 10
    safe.rng.random = lambda: 0.9
    assert safe.play_card(0, survivor, 0)
    assert safe.cards[survivor].zone == "board"


def test_black_vortex_transforms_only_each_players_first_play() -> None:
    state = _state("BlackVortex")
    state.players[0].energy = 10
    first = state.new_card("Cyclops", 0, "hand")
    second = state.new_card("MistyKnight", 0, "hand")
    state.players[0].hand.extend((first, second))
    state.rng.choice = lambda options: next(
        (
            spec
            for spec in options
            if getattr(spec, "card_def_id", None) == "Hulk"
        ),
        options[0],
    )

    assert state.play_card(0, first, 0)
    assert state.play_card(0, second, 0)
    resolve_turn(state)

    assert state._spec_of(first).cost == 6
    assert state.cards[first].power_delta == 0
    assert state.cards[first].cost_delta == 0
    assert state.cards[second].def_id == "MistyKnight"


def test_crimson_citadel_steals_from_a_revealed_enemy_anywhere() -> None:
    state = _state("CrimsonCitadel")
    state.players[0].energy = 10
    source = state.new_card("Cyclops", 0, "hand")
    state.players[0].hand.append(source)
    target = _place(state, "Hulk", 1, 1)

    assert state.play_card(0, source, 0)
    resolve_turn(state)

    assert state.card_power(source) == 6
    assert state.card_power(target) == 10


def test_krakoa_adds_trigger_card_power_to_owner_deck_top() -> None:
    state = _state("Krakoa")
    state.players[0].energy = 10
    source = state.new_card("Cyclops", 0, "hand")
    state.players[0].hand.append(source)
    top = state.new_card("Hulk", 0, "deck")
    other = state.new_card("MistyKnight", 0, "deck")
    state.players[0].deck.extend((top, other))

    assert state.play_card(0, source, 0)
    resolve_turn(state)

    assert state.cards[top].power_delta == 4
    assert state.cards[other].power_delta == 0


def test_tarnax_transforms_each_resolved_character_to_same_cost() -> None:
    state = _state("Tarnax")
    state.players[0].energy = 10
    first = state.new_card("Cyclops", 0, "hand")
    second = state.new_card("MistyKnight", 0, "hand")
    state.players[0].hand.extend((first, second))

    assert state.play_card(0, first, 0)
    assert state.play_card(0, second, 0)
    resolve_turn(state)

    assert state.cards[first].def_id != "Cyclops"
    assert state._spec_of(first).kind == "character"
    assert state._spec_of(first).cost == 3
    assert state.cards[second].def_id != "MistyKnight"
    assert state._spec_of(second).kind == "character"
    assert state._spec_of(second).cost == 1


def test_quantum_tunnel_swaps_after_resolution_and_resolves_incoming_card() -> None:
    state = _state("QuantumTunnel")
    state.total_turns = state.turn
    state.players[0].energy = 10
    played = state.new_card("Cyclops", 0, "hand")
    incoming = state.new_card("WhiteTiger", 0, "deck")
    state.players[0].hand.append(played)
    state.players[0].deck.append(incoming)

    assert state.play_card(0, played, 0)
    resolve_turn(state)

    assert state.cards[played].zone == "deck"
    assert state.cards[incoming].zone == "board"
    assert state.cards[incoming].location == 0
    assert state.cards[incoming].revealed
    assert any(
        state.cards[eid].def_id == "Tiger"
        for eid in state.all_board_cards()
    )


def test_x_mansion_ruins_uses_strictly_higher_cost_then_same_cost() -> None:
    state = _state("XMansionRuins")
    state.turn = 4
    source = _place(state, "Cyclops", 0, 0)

    def choose(options):
        if isinstance(options[0], int):
            return source
        return next(
            spec for spec in options if spec.card_def_id == "Hulk"
        )

    state.rng.choice = choose
    resolve_turn(state)

    assert state.cards[source].zone == "destroyed"
    replacements = [
        eid for eid in state.players[0].lanes[0] if eid != source
    ]
    assert len(replacements) == 1
    assert state.cards[replacements[0]].def_id == "Hulk"
    assert state._spec_of(replacements[0]).cost > 3


def test_yashida_base_destroys_highest_latest_resolution_order() -> None:
    state = _state("YashidaBase")
    first = _place(state, "Cyclops", 0, 0)
    last = _place(state, "MistyKnight", 1, 0)
    state.cards[first].latest_resolution_order = 1
    state.cards[last].latest_resolution_order = 2

    state.finish()

    assert state.cards[first].zone == "board"
    assert state.cards[last].zone == "destroyed"


def test_valley_of_the_hand_revives_into_available_slots() -> None:
    state = _state("ValleyOfTheHand")
    state.turn = 5
    for _ in range(5):
        doomed = _place(state, "Hulk", 0, 0)
        assert state.destroy(doomed)

    resolve_turn(state)

    assert len(state.players[0].lanes[0]) == 4
    assert len(state.players[0].destroyed) == 1


def test_destroyed_mansion_adds_vibranium_and_rock_for_each_player() -> None:
    state = _state("DestroyedMansion")
    apply_location_reveal(state, 0)

    for owner in range(2):
        assert any(
            state.cards[eid].def_id == "Vibranium"
            for eid in state.players[owner].hand
        )
        assert any(
            state.cards[eid].def_id == "Rock"
            for eid in state.players[owner].lanes[0]
        )


def test_vibranium_mines_shuffles_three_vibranium_into_owner_deck() -> None:
    state = _state("VibraniumMines")
    state.players[0].energy = 10
    card = state.new_card("Cyclops", 0, "hand")
    state.players[0].hand.append(card)

    assert state.play_card(0, card, 0)

    assert sum(
        state.cards[eid].def_id == "Vibranium"
        for eid in state.players[0].deck
    ) == 3


def test_lemuria_delays_every_card_play_until_game_end() -> None:
    state = _state("Lemuria")
    apply_location_reveal(state, 0)
    state.players[0].energy = 10
    card = state.new_card("Cyclops", 0, "hand")
    state.players[0].hand.append(card)

    assert state.play_card(0, card, 0)
    resolve_turn(state)

    assert state.cards[card].zone == "board"
    assert not state.cards[card].revealed
    assert state.cards[card].flags["reveal_at_game_end"]

    state.finish()
    assert state.cards[card].revealed


def test_valhalla_repeats_all_resolved_on_reveal_cards_after_turn_four() -> None:
    state = _state("Valhalla")
    state.turn = 4
    _place(state, "WhiteTiger", 0, 0)

    resolve_turn(state)

    assert any(
        state.cards[eid].def_id == "Tiger"
        for eid in state.all_board_cards()
    )


def test_time_theater_copies_last_draw_instead_of_consuming_deck() -> None:
    state = _state("TimeTheater")
    first = state.new_card("Hulk", 0, "deck")
    second = state.new_card("MistyKnight", 0, "deck")
    state.players[0].deck.extend((first, second))
    assert state.draw(0) == [first]

    apply_location_reveal(state, 0)
    copied = state.draw(0)

    assert len(copied) == 1
    assert state.cards[copied[0]].def_id == "Hulk"
    assert state.players[0].deck == [second]


def test_essexs_lab_distributes_destroyed_card_power_to_same_side() -> None:
    state = _state("EssexsLab")
    state.turn = 4
    victim = _place(state, "Cyclops", 0, 0)
    survivor = _place(state, "Hulk", 0, 0)
    state.rng.choice = lambda options: (
        victim if victim in options else options[0]
    )

    resolve_turn(state)

    assert state.cards[victim].zone == "destroyed"
    assert state.card_power(survivor) == 16


def test_skrullos_transforms_each_revealed_card_here_after_turn_four() -> None:
    state = _state("Skrullos")
    state.turn = 4
    first = _place(state, "Cyclops", 0, 0)
    second = _place(state, "MistyKnight", 1, 0)
    hidden = state.new_card("Hulk", 0, "board", location=0)
    state.players[0].lanes[0].append(hidden)

    resolve_turn(state)

    assert state.cards[first].def_id != "Cyclops"
    assert state.cards[second].def_id != "MistyKnight"
    assert state.cards[hidden].def_id == "Hulk"


def test_kvch_adds_distinct_random_activate_cards_to_each_player() -> None:
    state = _state("Kvch")
    apply_location_reveal(state, 0)

    added = [state.players[owner].lanes[0][0] for owner in range(2)]
    assert state.cards[added[0]].def_id != state.cards[added[1]].def_id
    for eid in added:
        assert any(
            trigger.get("event") == "activate"
            for trigger in state._spec_of(eid).triggers
        )


def test_hospice_doubles_positive_and_negative_power_changes_here() -> None:
    state = _state("Hospice")
    buffed = _place(state, "Hulk", 0, 0)
    afflicted = _place(state, "Hulk", 1, 0)
    state.cards[buffed].power_delta = 2
    state.cards[afflicted].power_delta = -2
    state.invalidate_power()

    assert state.card_power(buffed) == 16
    assert state.card_power(afflicted) == 8


def test_red_room_requires_first_card_here_when_it_is_possible() -> None:
    state = _state("RedRoom")
    first = state.new_card("Cyclops", 0, "hand")
    second = state.new_card("MistyKnight", 0, "hand")
    state.players[0].hand.extend((first, second))
    state.players[0].energy = 10

    assert state.can_play(0, first, 0)
    assert not state.can_play(0, first, 1)
    assert state.play_card(0, first, 0)
    assert state.can_play(0, second, 1)


def test_roxxon_plaza_allows_paid_move_for_any_card() -> None:
    env = SnapEnv(
        MatchConfig(
            deck0=("Hulk", "MistyKnight", "Cyclops", "Rock", "Squirrel"),
            deck1=("Hulk", "MistyKnight", "Cyclops", "Rock", "Squirrel"),
            seed=7,
            location_def_ids=("RoxxonPlaza", "Ruins", "Ruins"),
        )
    )
    env.reset()
    state = env.state
    assert state is not None
    card = state.new_card("Cyclops", 0, "board", location=0)
    state.cards[card].revealed = True
    state.players[0].lanes[0].append(card)
    state.players[0].energy = 2

    moves = [
        action
        for action in env.legal_actions()
        if action.type is ActionType.MOVE and action.card_eid == card
    ]
    assert moves
    env.step(moves[0])

    assert state.cards[card].location != 0
    assert state.players[0].energy == 1


def test_sanctum_infinitum_returns_discard_after_filling_side() -> None:
    state = _state("SanctumInfinitum")
    state.players[0].energy = 10
    discarded = state.new_card("Hulk", 0, "hand")
    played = state.new_card("MistyKnight", 0, "hand")
    state.players[0].hand.extend((discarded, played))
    for _ in range(3):
        _place(state, "Rock", 0, 0)
    state.rng.choice = lambda options: options[0]

    apply_location_reveal(state, 0)
    assert state.cards[discarded].zone == "discard"
    assert state.play_card(0, played, 0)

    assert state.cards[discarded].zone == "hand"
    assert state.cards[discarded].power_delta == 5
