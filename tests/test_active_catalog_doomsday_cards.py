from pathlib import Path

from snapbot.catalog import CatalogStore
from snapbot.cards.registry import Registry
from snapbot.engine.effects import run_effects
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


def _hand(state: MatchState, def_id: str, *, owner: int = 0) -> int:
    eid = state.new_card(def_id, owner, "hand")
    state.players[owner].hand.append(eid)
    return eid


def test_blue_marvel_new_ally_wording_keeps_global_aura() -> None:
    state = _state()
    _place(state, "BlueMarvel")
    hulk = _place(state, "Hulk", location=1)

    assert state.card_power(hulk) == 15


def test_lockheed_end_of_turn_afflicts_enemy_after_one_cost_play() -> None:
    state = _state()
    lockheed = _place(state, "Lockheed")
    one_cost = _place(state, "MistyKnight", location=1)
    enemy = _place(state, "Hulk", owner=1, location=0)
    state.players[0].plays_in_order.append(one_cost)

    run_effects(
        state,
        lockheed,
        "end_of_turn",
        location=0,
        player=0,
    )

    assert state.card_power(enemy) == 12


def test_yelena_belova_buffs_exactly_two_cards_played_this_turn() -> None:
    state = _state()
    yelena = _place(state, "YelenaBelovaDoomsday")
    first = _place(state, "MistyKnight", location=1)
    second = _place(state, "Hulk", location=2)
    enemy = _place(state, "Hulk", owner=1, location=0)
    state.players[0].cards_played_this_turn = 2
    state.players[1].cards_played_this_turn = 1
    state.cards[first].played_this_turn = True
    state.cards[second].played_this_turn = True
    state.cards[enemy].played_this_turn = True

    run_effects(state, yelena, "end_of_turn", location=0, player=0)

    assert state.cards[first].power_delta == 1
    assert state.cards[second].power_delta == 1
    assert state.cards[enemy].power_delta == 0
    assert state.cards[yelena].power_delta == 0


def test_yelena_belova_does_not_buff_when_played_count_is_not_two() -> None:
    state = _state()
    yelena = _place(state, "YelenaBelovaDoomsday")
    first = _place(state, "MistyKnight", location=1)
    state.players[0].cards_played_this_turn = 1
    state.cards[first].played_this_turn = True

    run_effects(state, yelena, "end_of_turn", location=0, player=0)

    assert state.cards[first].power_delta == 0
    assert state.cards[yelena].power_delta == 0


def test_doctor_doom_doomsday_copies_reveal_then_ongoing_text() -> None:
    state = _state()
    _place(state, "SquirrelGirl", location=1)
    _place(state, "BlueMarvel", location=2)
    doom = _place(state, "DrDoomDoomsday")

    run_effects(
        state,
        doom,
        "on_reveal",
        location=0,
        player=0,
    )

    squirrels = [
        eid
        for location in (0, 1, 2)
        for eid in state.players[0].lanes[location]
        if state.cards[eid].def_id == "Squirrel"
    ]
    assert squirrels
    assert state.cards[doom].copied_def_id == "BlueMarvel"


def test_cyclops_doomsday_generates_optic_blast_and_optic_blast_afflicts() -> None:
    state = _state()
    cyclops = _place(state, "CyclopsDoomsday", location=0)
    player = state.players[0]

    player.energy = 5
    run_effects(state, cyclops, "start_of_turn", location=0, player=0)
    assert not any(
        state.cards[eid].def_id == "OpticBlast" for eid in player.hand
    )

    player.energy = 6
    run_effects(state, cyclops, "start_of_turn", location=0, player=0)
    blast = next(
        eid for eid in player.hand if state.cards[eid].def_id == "OpticBlast"
    )
    player.hand.remove(blast)
    state.cards[blast].zone = "board"
    state.cards[blast].location = 0
    state.cards[blast].revealed = True
    player.lanes[0].append(blast)

    enemy = _place(state, "Hulk", owner=1, location=0)
    enemy_power_before = state.card_power(enemy)
    run_effects(state, blast, "on_reveal", location=0, player=0)

    assert state.card_power(enemy) == enemy_power_before - 7


def test_doomsday_copies_current_power_ongoing_gorr_over_sir_percy() -> None:
    state = _state()
    for def_id in (
        "ArthurPendragon",
        "DragonLord",
        "AntiPolarMagneto",
    ):
        _place(state, def_id, location=0)
    gorr = _place(state, "Gorr", location=1)
    for def_id in ("CaptainMarvel", "IronMan", "Jubilee"):
        _place(state, def_id, location=2)
    percy = _place(state, "SirPercyBlackKnight", location=0)
    doom = _place(state, "DrDoomDoomsday", location=0)
    state.invalidate_power()

    assert state.card_power(gorr) > state.card_power(percy)

    run_effects(
        state,
        doom,
        "on_reveal",
        location=0,
        player=0,
    )
    state.invalidate_power()

    assert state.cards[doom].copied_def_id == "Gorr"
    assert state.card_power(doom) > state.card_power(percy)


def test_gambit_and_shang_chi_frontline_splits_six_cost_on_deck() -> None:
    state = _state()
    deck = [_hand(state, "Hulk"), _hand(state, "Hulk"), _hand(state, "Hulk")]
    state.players[0].deck.extend(deck)
    for eid in deck:
        state.players[0].hand.remove(eid)
    card = _place(state, "GambitAndShangChi")

    run_effects(state, card, "on_reveal", location=0, player=0)

    assert sum(state.cost_of(eid) for eid in deck) == 12


def test_gambit_and_shang_chi_backline_matches_front_ally_power() -> None:
    state = _state()
    front = _place(state, "Hulk")
    _place(state, "MistyKnight")
    card = _place(state, "GambitAndShangChi")

    run_effects(state, card, "on_reveal", location=0, player=0)

    assert state.card_power(card) == state.card_power(front)


def test_invisible_woman_and_namor_frontline_limits_opponent_to_two_plays() -> None:
    state = _state()
    _place(state, "InvisibleWomanAndNamor")
    hand = _hand(state, "Hulk", owner=1)
    state.players[1].energy = 10
    state.players[1].cards_played_this_turn = 2

    assert not state.can_play(1, hand, 1)


def test_invisible_woman_and_namor_backline_counts_highest_cost_locations() -> None:
    state = _state()
    _place(state, "Hulk", location=0)
    _place(state, "Hulk", location=1)
    _place(state, "MistyKnight")
    _place(state, "MistyKnight")
    card = _place(state, "InvisibleWomanAndNamor")
    _place(state, "Hulk", owner=1, location=2)

    assert state.card_power(card) == 8


def test_majestic_wingbeat_buffs_leftmost_five_cost_hand_card() -> None:
    state = _state()
    target = _hand(state, "Hulk")
    _hand(state, "MistyKnight")
    card = _place(state, "MajesticWingbeat")

    run_effects(state, card, "on_reveal", location=0, player=0)

    assert state.cards[target].power_delta == 2
    assert state.cost_of(target) == 5
