from snapbot.cards import default_registry
from snapbot.engine.effects import run_effects
from snapbot.engine.state import LocationInPlay, MatchState


def state_with(*cards: tuple[str, int, int]) -> tuple[MatchState, list[int]]:
    state = MatchState(seed=1)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    state.turn = 3
    eids = []
    for def_id, owner, location in cards:
        eid = state.new_card(def_id, owner, "board", location=location)
        state.cards[eid].revealed = True
        state.cards[eid].turn_resolved = state.turn
        state.players[owner].lanes[location].append(eid)
        eids.append(eid)
    return state, eids


def test_fixed_deck_cards_are_registered():
    registry = default_registry()
    for def_id in (
        "Batroc",
        "FriendlyNeighborhoodCarnage",
        "Hellion",
        "HydraStomper",
        "Juggernaut",
        "MobiusMMobius",
        "SamWilson",
        "Silk",
        "SpiderManBrandNewDay",
        "Vulture",
        "CapsShield",
    ):
        assert registry.try_card(def_id) is not None


def test_batroc_follows_a_moved_card_once_per_turn():
    state, (batroc, mover) = state_with(("Batroc", 0, 0), ("Vulture", 0, 0))

    assert state.move_card(mover, 1)

    assert state.cards[batroc].location == 1
    assert state.card_power(batroc) == 4


def test_friendly_neighborhood_carnage_moves_cards_right_and_scales():
    state, (carnage, first, second) = state_with(
        ("FriendlyNeighborhoodCarnage", 0, 0),
        ("MistyKnight", 0, 0),
        ("Squirrel", 0, 0),
    )

    run_effects(state, carnage, "on_reveal", location=0, player=0)

    assert state.cards[first].location == 1
    assert state.cards[second].location == 1
    assert state.card_power(carnage) == 8


def test_hydra_stomper_counts_moves_this_game():
    state, (stomper, mover) = state_with(("HydraStomper", 0, 0), ("Vulture", 0, 0))

    state.move_card(mover, 1)

    assert state.card_power(stomper) == 4


def test_silk_moves_after_another_card_is_played_here():
    state, (silk,) = state_with(("Silk", 0, 1))
    played = state.new_card("Hulk", 1, "board", location=1)
    state.cards[played].revealed = False
    state.players[1].plays_by_location[1].append(played)
    state.players[1].lanes[1].append(played)

    state.fire_trigger("when_card_played_here", card=played, location=1, player=1)

    assert state.cards[silk].location != 1


def test_vulture_and_spider_man_scale_when_moving():
    state, (vulture,) = state_with(("Vulture", 0, 0))

    assert state.move_card(vulture, 1)
    assert state.card_power(vulture) == 7

    spider_state, (spider, neighbor) = state_with(
        ("SpiderManBrandNewDay", 0, 0),
        ("Hulk", 0, 1),
    )
    assert spider_state.move_card(spider, 1)
    assert spider_state.card_power(spider) == 2
    assert spider_state.card_power(neighbor) == 13


def test_sam_wilson_adds_caps_shield_to_another_location():
    state, (sam,) = state_with(("SamWilson", 0, 0))

    run_effects(state, sam, "on_reveal", location=0, player=0)

    shields = [
        eid
        for eid in state.all_board_cards()
        if state.cards[eid].def_id == "CapsShield" and state.cards[eid].owner == 0
    ]
    assert len(shields) == 1
    assert state.cards[shields[0]].location != 0


def test_juggernaut_moves_enemy_cards_played_here():
    state, (juggernaut,) = state_with(("Juggernaut", 0, 0))
    enemy = state.new_card("Hulk", 1, "board", location=0)
    state.cards[enemy].revealed = False
    state.players[1].lanes[0].append(enemy)
    state.players[1].plays_by_location[0].append(enemy)
    state.cards[enemy].played_this_turn = True

    run_effects(state, juggernaut, "on_reveal", location=0, player=0)

    assert state.cards[enemy].location != 0


def test_mobius_prevents_cost_increases_and_opponent_reductions():
    state, (own_mobius,) = state_with(("MobiusMMobius", 0, 0))
    own_card = state.new_card("Hulk", 0, "hand")
    own_card2 = state.new_card("Hulk", 1, "hand")
    state.cards[own_card].cost_delta = 2
    state.cards[own_card2].cost_delta = -2

    assert state.cost_of(own_card) == 6
    assert state.cost_of(own_card2) == 6

    state2, _ = state_with()
    player_card = state2.new_card("Hulk", 0, "hand")
    state2.cards[player_card].cost_delta = -2

    assert state2.cost_of(player_card) == 4


def test_hellion_grants_next_turn_movement_to_its_location():
    state, (hellion, mover) = state_with(
        ("Hellion", 0, 2),
        ("Hulk", 0, 0),
    )

    run_effects(state, hellion, "on_reveal", location=2, player=0)
    state.turn += 1

    assert 2 in state.move_destinations(mover)
    assert state.movable_limit(mover) >= 1
