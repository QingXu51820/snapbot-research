from snapbot.engine.effects import run_effects
from snapbot.engine.rules import resolve_turn
from snapbot.engine.state import LocationInPlay, MatchState


def _state() -> MatchState:
    state = MatchState(seed=17)
    state.locations = [
        LocationInPlay("Ruins", revealed=True) for _ in range(3)
    ]
    state.turn = 3
    return state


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


def _hand(state: MatchState, def_id: str) -> int:
    eid = state.new_card(def_id, 0, "hand")
    state.players[0].hand.append(eid)
    return eid


def test_arthur_pendragon_adds_excalibur_to_the_same_location() -> None:
    state = _state()
    arthur = _place(state, "ArthurPendragon", location=1)

    run_effects(state, arthur, "on_reveal", location=1, player=0)

    excalibur = [
        eid
        for eid in state.players[0].lanes[1]
        if state.cards[eid].def_id == "Excalibur"
    ]
    assert len(excalibur) == 1
    assert state.cards[excalibur[0]].revealed is True
    assert state.cards[excalibur[0]].created_turn == state.turn


def test_captain_britain_buffs_four_cost_and_discounts_one_hand_card() -> None:
    state = _state()
    _place(state, "CaptainBritain", location=0)
    four_cost = _hand(state, "TheThing")
    zero_cost = _hand(state, "Yellowjacket")
    positive_target = _hand(state, "Shocker")
    state.players[0].energy = 10
    state.rng.choice = lambda values: values[0]

    assert state.play_card(0, four_cost, 0)
    assert state.cards[four_cost].power_delta == 0
    assert state.cost_of(positive_target) == 2
    resolve_turn(state)

    assert state.cards[four_cost].power_delta == 1
    assert state.cost_of(zero_cost) == 0
    assert state.cost_of(positive_target) == 1


def test_excalibur_only_buffs_cards_costing_four_or_more() -> None:
    state = _state()
    _place(state, "Excalibur", location=0)
    hulk = _place(state, "Hulk", location=1)
    thing = _place(state, "TheThing", location=2)
    misty = _place(state, "MistyKnight", location=1)
    enemy_hulk = _place(state, "Hulk", owner=1, location=0)

    assert state.card_power(hulk) == 14
    assert state.card_power(thing) == 9
    assert state.card_power(misty) == 2
    assert state.card_power(enemy_hulk) == 12


def test_monstro_uses_the_current_cost_of_the_deck_top_card() -> None:
    state = _state()
    top = state.new_card("Hulk", 0, "deck")
    state.cards[top].cost_delta = -2
    state.players[0].deck.append(top)
    monstro = _hand(state, "MonstroOctopus")

    assert state.cost_of(top) == 4
    assert state.cost_of(monstro) == 4


def test_grand_design_discount_and_other_location_buffs() -> None:
    state = _state()
    design = _hand(state, "TheGrandDesign")
    created = state.new_card("TheThing", 0, "hand", created=True)
    state.players[0].hand.append(created)
    state.players[0].energy = 10
    assert state.cost_of(design) == 6

    assert state.play_card(0, created, 0)
    assert state.cost_of(design) == 5

    left = _place(state, "Hulk", location=1)
    right = _place(state, "Hulk", location=2)
    design_board = _place(state, "TheGrandDesign", location=0)
    run_effects(state, design_board, "on_reveal", location=0, player=0)

    assert state.card_power(left) == 17
    assert state.card_power(right) == 17


def test_merlin_of_avalon_adds_the_grand_design_to_hand() -> None:
    state = _state()
    merlin = _place(state, "MerlinOfAvalon", location=0)

    run_effects(state, merlin, "on_reveal", location=0, player=0)

    assert any(
        state.cards[eid].def_id == "TheGrandDesign"
        for eid in state.players[0].hand
    )
