from snapbot.cards import default_registry
from snapbot.engine.effects import run_effects
from snapbot.engine.state import LocationInPlay, MatchState


def state_with(*cards: tuple[str, int, int]) -> tuple[MatchState, list[int]]:
    state = MatchState(seed=1)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    state.turn = 4
    eids = []
    for def_id, owner, location in cards:
        eid = state.new_card(def_id, owner, "board", location=location)
        state.cards[eid].revealed = True
        state.players[owner].lanes[location].append(eid)
        eids.append(eid)
    return state, eids


def test_destroy_family_cards_are_registered():
    for def_id in ("Deadpool", "Sabretooth", "Nimrod", "Destroyer", "Venom"):
        assert default_registry().try_card(def_id) is not None


def test_deadpool_returns_to_hand_with_double_power():
    state, (deadpool,) = state_with(("Deadpool", 0, 0))
    state.cards[deadpool].power_delta = 1

    state.destroy(deadpool)

    assert state.cards[deadpool].zone == "hand"
    assert deadpool in state.players[0].hand
    assert state.registry.card("Deadpool").power + state.cards[deadpool].power_delta == 4


def test_sabretooth_returns_to_hand_with_zero_cost():
    state, (sabretooth,) = state_with(("Sabretooth", 0, 0))

    state.destroy(sabretooth)

    assert state.cards[sabretooth].zone == "hand"
    assert state.cost_of(sabretooth) == 0


def test_nimrod_adds_copies_to_other_locations():
    state, (nimrod,) = state_with(("Nimrod", 0, 0))

    state.destroy(nimrod)

    copies = [
        eid
        for eid in state.all_board_cards()
        if state.cards[eid].def_id == "Nimrod"
    ]
    assert len(copies) == 2
    assert {state.cards[eid].location for eid in copies} == {1, 2}


def test_destroyer_destroys_own_cards_at_other_locations():
    state, (destroyer, here, left, right) = state_with(
        ("Destroyer", 0, 0),
        ("Hulk", 0, 0),
        ("Hulk", 0, 1),
        ("Hulk", 0, 2),
    )

    run_effects(state, destroyer, "on_reveal", location=0, player=0)

    assert state.cards[here].zone == "board"
    assert state.cards[left].zone == "destroyed"
    assert state.cards[right].zone == "destroyed"


def test_venom_consumes_power_from_destroyed_cards_here():
    state, (venom, first, second) = state_with(
        ("Venom", 0, 0),
        ("Hulk", 0, 0),
        ("MistyKnight", 0, 0),
    )

    run_effects(state, venom, "on_reveal", location=0, player=0)

    assert state.cards[first].zone == "destroyed"
    assert state.cards[second].zone == "destroyed"
    assert state.card_power(venom) == 17
