import pytest

from pathlib import Path

from snapbot.catalog import CatalogStore
from snapbot.cards import Registry
from snapbot.engine.effects import run_effects
from snapbot.engine.rules import resolve_turn
from snapbot.engine.state import LocationInPlay, MatchState


ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = CatalogStore(ROOT / "data" / "catalog").load_current()
if SNAPSHOT is None:
    pytest.skip("requires a user-supplied data/catalog snapshot", allow_module_level=True)
REGISTRY = Registry.from_snapshot(SNAPSHOT)


def make_state(*locations: str, turn: int = 4) -> MatchState:
    state = MatchState(seed=31, registry=REGISTRY)
    state.locations = [
        LocationInPlay(def_id, revealed=True)
        for def_id in (*locations, *(("Ruins",) * (3 - len(locations))))
    ]
    state.turn = turn
    state.players[0].energy = 20
    state.players[1].energy = 20
    return state


def place(
    state: MatchState,
    def_id: str,
    owner: int,
    location: int,
    *,
    revealed: bool = True,
    power_delta: int = 0,
) -> int:
    eid = state.new_card(def_id, owner, "board", location=location)
    card = state.cards[eid]
    card.revealed = revealed
    card.turn_resolved = state.turn if revealed else None
    card.power_delta = power_delta
    state.players[owner].lanes[location].append(eid)
    state.invalidate_power()
    return eid


def add_hand(state: MatchState, def_id: str, owner: int) -> int:
    eid = state.new_card(def_id, owner, "hand")
    state.players[owner].hand.append(eid)
    state.invalidate_power()
    return eid


def add_deck(state: MatchState, def_id: str, owner: int) -> int:
    eid = state.new_card(def_id, owner, "deck")
    state.players[owner].deck.append(eid)
    return eid


def test_agent_13_beta_ray_bill_thor_tokens() -> None:
    agent = make_state()
    source = place(agent, "Agent13", 0, 0)
    run_effects(agent, source, "on_reveal", location=0, player=0)
    assert len(agent.players[0].hand) == 1

    bill = make_state()
    source = place(bill, "BetaRayBill", 0, 0)
    run_effects(bill, source, "on_reveal", location=0, player=0)
    assert any(
        bill.cards[eid].def_id == "Stormbreaker"
        for eid in bill.players[0].deck
    )

    thor = make_state()
    target = place(thor, "Thor", 0, 1)
    hammer = place(thor, "Mjolnir", 0, 0)
    run_effects(thor, hammer, "on_reveal", location=0, player=0)
    assert thor.cards[target].power_delta == 7

    stormbreaker = make_state()
    target = place(stormbreaker, "BetaRayBill", 0, 1)
    weapon = place(stormbreaker, "Stormbreaker", 0, 0)
    run_effects(stormbreaker, weapon, "on_reveal", location=0, player=0)
    assert stormbreaker.card_power(target) == (
        stormbreaker._spec_of(target).power * 2
    )


def test_counting_and_restriction_statics() -> None:
    ajax = make_state()
    source = place(ajax, "Ajax", 0, 0)
    place(ajax, "GreenGoblin", 0, 1)
    place(ajax, "Hobgoblin", 1, 2)
    assert ajax.card_power(source) == ajax._spec_of(source).power + 2

    antman = make_state()
    source = place(antman, "AntMan", 0, 0)
    before = antman.card_power(source)
    for _ in range(3):
        place(antman, "MistyKnight", 0, 0)
    assert antman.card_power(source) == before + 4

    darkhawk = make_state()
    source = place(darkhawk, "Darkhawk", 0, 0)
    for _ in range(2):
        add_deck(darkhawk, "Hulk", 1)
    assert darkhawk.card_power(source) == darkhawk._spec_of(source).power + 4

    dazzler = make_state()
    source = place(dazzler, "Dazzler", 0, 0)
    for location in range(3):
        while len(dazzler.players[0].lanes[location]) < 4:
            place(dazzler, "MistyKnight", 0, location)
    assert dazzler.card_power(source) == dazzler._spec_of(source).power + 6

    stomper = make_state()
    source = place(stomper, "HydraStomper", 0, 0)
    stomper.players[0].move_count = 3
    assert stomper.card_power(source) == stomper._spec_of(source).power + 3

    mobius = make_state()
    place(mobius, "MobiusMMobius", 0, 0)
    own = add_hand(mobius, "Hulk", 0)
    enemy = add_hand(mobius, "Hulk", 1)
    mobius.cards[own].cost_delta = 1
    mobius.cards[enemy].cost_delta = -1
    assert mobius.cost_of(own) == mobius._spec_of(own).cost
    assert mobius.cost_of(enemy) == mobius._spec_of(enemy).cost

    sasquatch = make_state()
    sasquatch.players[0].played_last_turn = 2
    target = add_hand(sasquatch, "Sasquatch", 0)
    assert sasquatch.cost_of(target) == sasquatch._spec_of(target).cost - 2

    stature = make_state()
    stature.players[1].discard_count = 1
    target = add_hand(stature, "Stature", 0)
    assert stature.cost_of(target) == 1

    war_machine = make_state("SanctumSanctorum")
    place(war_machine, "WarMachine", 0, 1)
    target = add_hand(war_machine, "Hulk", 0)
    assert war_machine.can_play(0, target, 0)


def test_classic_death_return_and_destroy_effects() -> None:
    deadpool = make_state()
    source = place(deadpool, "Deadpool", 0, 0)
    assert deadpool.destroy(source)
    returned = next(
        eid for eid in deadpool.players[0].hand
        if deadpool.cards[eid].def_id == "Deadpool"
    )
    assert deadpool._spec_of(returned).power + deadpool.cards[returned].power_delta == (
        deadpool._spec_of(source).power * 2
    )

    nimrod = make_state()
    source = place(nimrod, "Nimrod", 0, 0)
    assert nimrod.destroy(source)
    assert all(
        any(nimrod.cards[eid].def_id == "Nimrod" for eid in nimrod.players[0].lanes[location])
        for location in (1, 2)
    )

    sabretooth = make_state()
    source = place(sabretooth, "Sabretooth", 0, 0)
    assert sabretooth.destroy(source)
    returned = next(
        eid for eid in sabretooth.players[0].hand
        if sabretooth.cards[eid].def_id == "Sabretooth"
    )
    assert sabretooth.cost_of(returned) == 0

    venom = make_state()
    source = place(venom, "Venom", 0, 0)
    ally = place(venom, "Hulk", 0, 0)
    run_effects(venom, source, "on_reveal", location=0, player=0)
    assert venom.cards[ally].zone == "destroyed"
    assert venom.card_power(source) == venom._spec_of(source).power + venom._spec_of(ally).power

    attuma = make_state()
    source = place(attuma, "Attuma", 0, 0)
    weaker = place(attuma, "MistyKnight", 0, 0)
    run_effects(attuma, source, "end_of_turn", location=0, player=0)
    assert attuma.cards[weaker].zone == "destroyed"


def test_movement_dependencies() -> None:
    batroc = make_state()
    source = place(batroc, "Batroc", 0, 0)
    mover = place(batroc, "Hulk", 1, 1)
    run_effects(
        batroc,
        source,
        "when_any_card_moved",
        location=1,
        player=1,
        moved=mover,
    )
    assert batroc.cards[source].location == 1
    assert batroc.cards[source].power_delta == 2

    carnage = make_state()
    source = place(carnage, "FriendlyNeighborhoodCarnage", 0, 0)
    first = place(carnage, "MistyKnight", 0, 0)
    second = place(carnage, "MistyKnight", 0, 0)
    run_effects(carnage, source, "on_reveal", location=0, player=0)
    assert carnage.cards[first].location == 1
    assert carnage.cards[second].location == 1
    assert carnage.cards[source].power_delta == 4

    hellion = make_state()
    source = place(hellion, "Hellion", 0, 0)
    run_effects(hellion, source, "on_reveal", location=0, player=0)
    assert hellion.players[0].flags["moveable_grants"]

    juggernaut = make_state()
    source = place(juggernaut, "Juggernaut", 0, 0)
    enemy = place(juggernaut, "Hulk", 1, 0)
    juggernaut.players[1].plays_by_location[0].append(enemy)
    run_effects(juggernaut, source, "on_reveal", location=0, player=0)
    assert juggernaut.cards[enemy].location in {1, 2}

    spider = make_state()
    source = place(spider, "SpiderManBrandNewDay", 0, 1)
    ally = place(spider, "MistyKnight", 0, 1)
    run_effects(spider, source, "on_self_moved", location=1, player=0)
    assert spider.cards[ally].power_delta == 1
    assert spider.movable_limit(source) == 2

    vulture = make_state()
    source = place(vulture, "Vulture", 0, 0)
    run_effects(vulture, source, "on_self_moved", location=0, player=0)
    assert vulture.cards[source].power_delta == 4


def test_play_here_location_hooks() -> None:
    cases = (
        ("BarSinister", "Hulk"),
        ("CloningVats", "Hulk"),
        ("CounterEarth", "Hulk"),
        ("LukesBar", "Hulk"),
        ("Machineworld", "Hulk"),
        ("OrchisForge", "Hulk"),
        ("PleasantHill", "Hulk"),
        ("QuantumRealm", "Hulk"),
        ("ShurisLab", "Hulk"),
        ("SinisterLondon", "Hulk"),
        ("SpiderIsland", "Hulk"),
    )
    for location, def_id in cases:
        state = make_state(location)
        card = add_hand(state, def_id, 0)
        add_deck(state, "MistyKnight", 0)
        assert state.play_card(0, card, 0)
        if location == "CloningVats":
            assert any(
                state.cards[eid].def_id == def_id
                for eid in state.players[0].hand
            )
        elif location == "CounterEarth":
            assert sum(
                state.cards[eid].def_id == def_id
                for eid in state.players[0].lanes[0]
            ) >= 2
        elif location == "LukesBar":
            assert state.cards[card].zone == "hand"
        elif location == "Machineworld":
            assert any(
                state.cards[eid].def_id == def_id
                for eid in state.players[1].hand
            )
        elif location == "OrchisForge":
            assert any(
                state.cards[eid].def_id == "Sentinel"
                for eid in state.players[0].hand
            )
        elif location == "PleasantHill":
            assert any(
                state.cards[eid].def_id == "MistyKnight"
                for eid in state.players[0].hand
            )
        elif location == "QuantumRealm":
            assert state._spec_of(card).power + state.cards[card].power_delta == 2
        elif location == "ShurisLab":
            state.cards[card].revealed = True
            state.invalidate_power()
            assert state.card_power(card) == state._spec_of(card).power * 2
        elif location in {"BarSinister", "SinisterLondon"}:
            assert (
                len(state.players[0].lanes[0])
                + len(state.players[0].lanes[1])
                + len(state.players[0].lanes[2])
            ) >= 2
        elif location == "SpiderIsland":
            assert state.cards[card].location in {1, 2}

    feast = make_state("Feast")
    card = add_hand(feast, "Hulk", 0)
    assert feast.play_card(0, card, 0)
    assert all(player.flags["energy_next_turn"] == 1 for player in feast.players)


def test_scheduled_location_effects() -> None:
    asgard = make_state("Asgard", turn=4)
    place(asgard, "Hulk", 0, 0)
    for _ in range(3):
        add_deck(asgard, "MistyKnight", 0)
    before = len(asgard.players[0].hand)
    resolve_turn(asgard)
    assert len(asgard.players[0].hand) == before + 3

    bifrost = make_state("Bifrost", turn=4)
    card = place(bifrost, "Hulk", 0, 0)
    resolve_turn(bifrost)
    assert bifrost.cards[card].location == 1

    camelot = make_state("Camelot", turn=5)
    card = place(camelot, "Hulk", 0, 0)
    resolve_turn(camelot)
    assert camelot.card_power(card) == 5

    hala = make_state("Hala", turn=4)
    winner = place(hala, "Hulk", 0, 0)
    loser = place(hala, "MistyKnight", 1, 0)
    resolve_turn(hala)
    assert hala.cards[winner].zone == "board"
    assert hala.cards[loser].zone == "destroyed"

    murder = make_state("Murderworld", turn=3)
    card = place(murder, "Hulk", 0, 0)
    resolve_turn(murder)
    assert murder.cards[card].zone == "destroyed"
