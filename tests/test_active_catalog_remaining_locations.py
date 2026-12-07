import pytest

from pathlib import Path

from snapbot.catalog import CatalogStore
from snapbot.cards import Registry
from snapbot.engine.effects import run_effects
from snapbot.engine.rules import apply_location_reveal, resolve_turn
from snapbot.engine.state import LocationInPlay, MatchState


ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = CatalogStore(ROOT / "data" / "catalog").load_current()
if SNAPSHOT is None:
    pytest.skip("requires a user-supplied data/catalog snapshot", allow_module_level=True)
REGISTRY = Registry.from_snapshot(SNAPSHOT)


def make_state(def_id: str, *, turn: int = 3) -> MatchState:
    state = MatchState(seed=29, registry=REGISTRY)
    state.locations = [
        LocationInPlay(def_id, revealed=True),
        LocationInPlay("Ruins", revealed=True),
        LocationInPlay("Ruins", revealed=True),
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
) -> int:
    eid = state.new_card(def_id, owner, "board", location=location)
    card = state.cards[eid]
    card.revealed = True
    card.turn_resolved = state.turn
    state.players[owner].lanes[location].append(eid)
    state.invalidate_power()
    return eid


def add_hand(state: MatchState, def_id: str, owner: int) -> int:
    eid = state.new_card(def_id, owner, "hand")
    state.players[owner].hand.append(eid)
    return eid


def add_deck(state: MatchState, def_id: str, owner: int) -> int:
    eid = state.new_card(def_id, owner, "deck")
    state.players[owner].deck.append(eid)
    return eid


def test_fixed_power_location_auras() -> None:
    for location, amount in (
        ("Necrosha", -2),
        ("NegativeZone", -3),
        ("SewerSystem", -1),
    ):
        state = make_state(location)
        card = place(state, "Hulk", 0, 0)
        assert state.card_power(card) == state._spec_of(card).power + amount

    tutorial = make_state("LakeHellasTutorial")
    cheap = place(tutorial, "MistyKnight", 0, 0)
    expensive = place(tutorial, "Hulk", 0, 0)
    assert tutorial.card_power(cheap) == tutorial._spec_of(cheap).power + 2
    assert tutorial.card_power(expensive) == tutorial._spec_of(expensive).power


def test_crimson_cosmos_blocks_cheap_cards_only() -> None:
    state = make_state("CrimsonCosmos")
    cheap = add_hand(state, "MistyKnight", 0)
    expensive = add_hand(state, "Hulk", 0)
    assert not state.can_play(0, cheap, 0)
    assert state.can_play(0, expensive, 0)


def test_knowhere_blocks_on_reveal_effects() -> None:
    state = make_state("Knowhere")
    source = place(state, "Starlord", 0, 0)
    state.players[1].plays_by_location[0].append(-1)

    run_effects(state, source, "on_reveal", location=0, player=0)

    assert state.cards[source].power_delta == 0


def test_space_throne_limits_each_side_to_one_card() -> None:
    state = make_state("SpaceThrone")
    place(state, "Hulk", 0, 0)
    card = add_hand(state, "MistyKnight", 0)
    assert not state.can_play(0, card, 0)


def test_otherworld_discounts_cards_drawn_this_turn() -> None:
    state = make_state("Otherworld")
    target = add_deck(state, "Hulk", 0)
    state.draw(0, 1)
    assert target in state.players[0].hand
    assert state.cost_of(target) == state._spec_of(target).cost - 3

    state.turn += 1
    assert state.cost_of(target) == state._spec_of(target).cost


def test_jotunheim_and_muir_island_modify_cards_at_end_of_turn() -> None:
    jotunheim = make_state("Jotunheim")
    card = place(jotunheim, "Hulk", 0, 0)
    resolve_turn(jotunheim)
    assert jotunheim.cards[card].power_delta == -1

    muir = make_state("MuirIsland")
    card = place(muir, "Hulk", 0, 0)
    resolve_turn(muir)
    assert muir.cards[card].power_delta == 1


def test_asgard_besieged_and_eternity_range_add_cards_to_winning_and_losing_sides() -> None:
    asgard = make_state("AsgardBesieged")
    place(asgard, "Hulk", 0, 0)
    place(asgard, "MistyKnight", 1, 0)
    resolve_turn(asgard)
    assert any(
        asgard.cards[eid].def_id == "Destroyer"
        for eid in asgard.players[0].lanes[0]
    )

    eternity = make_state("EternityRange")
    place(eternity, "Hulk", 0, 0)
    place(eternity, "MistyKnight", 1, 0)
    resolve_turn(eternity)
    assert any(
        eternity.cards[eid].def_id == "Rock"
        for eid in eternity.players[1].lanes[0]
    )


def test_attilan_and_grand_central_hand_movement() -> None:
    attilan = make_state("Attilan")
    for owner in range(2):
        add_hand(attilan, "MistyKnight", owner)
        for _ in range(4):
            add_deck(attilan, "Hulk", owner)
    resolve_turn(attilan)
    assert [len(player.hand) for player in attilan.players] == [4, 4]

    grand = make_state("GrandCentral", turn=5)
    for owner in range(2):
        add_hand(grand, "Hulk", owner)
    resolve_turn(grand)
    assert [len(player.lanes[0]) for player in grand.players] == [1, 1]


def test_los_diablo_sauce_replaces_another_location() -> None:
    state = make_state("LosDiabloSauce")
    resolve_turn(state)
    assert "TacoTruck" in {
        state.locations[1].def_id,
        state.locations[2].def_id,
    }


def test_sakaar_grand_prix_rewards_the_location_winner() -> None:
    state = make_state("SakaarGrandPrix", turn=4)
    place(state, "Hulk", 0, 0)
    place(state, "MistyKnight", 1, 0)
    resolve_turn(state)

    control = make_state("Ruins", turn=4)
    place(control, "Hulk", 0, 0)
    place(control, "MistyKnight", 1, 0)
    resolve_turn(control)

    assert state.players[0].max_energy == control.players[0].max_energy + 1


def test_sandcastle_ends_the_game_after_turn_five() -> None:
    state = make_state("Sandcastle", turn=5)
    place(state, "Hulk", 0, 0)
    resolve_turn(state)
    assert state.finished


def test_stark_tower_and_thunderbolts_tower_modify_cards_here() -> None:
    stark = make_state("StarkTower", turn=5)
    card = place(stark, "Hulk", 0, 0)
    resolve_turn(stark)
    assert stark.cards[card].power_delta == 2

    thunder = make_state("ThunderboltsTower", turn=5)
    card = place(thunder, "Hulk", 0, 0)
    resolve_turn(thunder)
    assert thunder.cards[card].power_delta == -2


def test_strange_academy_moves_and_utnapish_ark_floods_other_locations() -> None:
    academy = make_state("StrangeAcademy", turn=5)
    card = place(academy, "Hulk", 0, 0)
    resolve_turn(academy)
    assert academy.cards[card].location in {1, 2}

    ark = make_state("UtnapishtimsArk", turn=5)
    resolve_turn(ark)
    assert [location.def_id for location in ark.locations[1:]] == [
        "Flooded",
        "Flooded",
    ]


def test_passive_and_flavor_entities_have_no_executable_effect() -> None:
    for def_id, kind in (
        ("FourFreedomsPlaza", "location"),
        ("Pig", "card_token"),
        ("TigerSpirit", "card_token"),
    ):
        entity = next(
            entity
            for entity in SNAPSHOT.compiled_manifest["entities"]
            if entity["def_id"] == def_id
        )
        assert entity["effects"] == [{"passive": True}]
        if kind == "location":
            assert REGISTRY.location(def_id).effects == ()
        else:
            assert REGISTRY.card(def_id).triggers == ()
            assert REGISTRY.card(def_id).statics == ()
