import pytest

from pathlib import Path

from snapbot.catalog import CatalogStore
from snapbot.cards import Registry
from snapbot.engine.effects import run_effects
from snapbot.engine.rules import start_turn
from snapbot.engine.state import LocationInPlay, MatchState


ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = CatalogStore(ROOT / "data" / "catalog").load_current()
if SNAPSHOT is None:
    pytest.skip("requires a user-supplied data/catalog snapshot", allow_module_level=True)
REGISTRY = Registry.from_snapshot(SNAPSHOT)


def make_state() -> MatchState:
    state = MatchState(seed=23, registry=REGISTRY)
    state.locations = [
        LocationInPlay("Ruins", revealed=True) for _ in range(3)
    ]
    state.turn = 4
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
    state.invalidate_power()
    return eid


def test_agent_coulson_cable_ancient_one_and_white_queen_generate_cards() -> None:
    coulson = make_state()
    source = place(coulson, "AgentCoulson", 0, 0)
    run_effects(coulson, source, "on_reveal", location=0, player=0)
    assert sorted(coulson._spec_of(eid).cost for eid in coulson.players[0].hand) == [
        4,
        5,
    ]

    cable = make_state()
    source = place(cable, "Cable", 0, 0)
    opponent_card = cable.new_card("Hulk", 1, "deck")
    cable.players[1].deck.append(opponent_card)
    run_effects(cable, source, "on_reveal", location=0, player=0)
    assert cable.cards[cable.players[0].hand[0]].def_id == "Hulk"

    ancient = make_state()
    source = place(ancient, "TheAncientOne", 0, 0)
    run_effects(ancient, source, "on_reveal", location=0, player=0)
    assert ancient.cards[ancient.players[0].hand[0]].def_id == "TaoMandala"

    queen = make_state()
    source = place(queen, "WhiteQueen", 0, 0)
    add_hand(queen, "MistyKnight", 1)
    expected = add_hand(queen, "Hulk", 1)
    run_effects(queen, source, "on_reveal", location=0, player=0)
    assert queen.cards[queen.players[0].hand[0]].def_id == queen.cards[expected].def_id


def test_power_scaling_and_hand_buffs() -> None:
    bishop = make_state()
    source = place(bishop, "Bishop", 0, 0)
    run_effects(bishop, source, "after_you_play", location=0, player=0)
    assert bishop.cards[source].power_delta == 1

    panther = make_state()
    source = place(panther, "BlackPanther", 0, 0)
    base = panther.card_power(source)
    run_effects(panther, source, "on_reveal", location=0, player=0)
    assert panther.card_power(source) == base * 2

    nakia = make_state()
    source = place(nakia, "Nakia", 0, 0)
    first = add_hand(nakia, "Hulk", 0)
    second = add_hand(nakia, "MistyKnight", 0)
    run_effects(nakia, source, "on_reveal", location=0, player=0)
    assert nakia.cards[first].power_delta == 1
    assert nakia.cards[second].power_delta == 1

    hammer = make_state()
    thor = place(hammer, "Thor", 0, 1)
    source = place(hammer, "Mjolnir", 0, 0)
    run_effects(hammer, source, "on_reveal", location=0, player=0)
    assert hammer.cards[thor].power_delta == 7

    selene = make_state()
    source = place(selene, "Selene", 0, 0)
    own_low = add_hand(selene, "MistyKnight", 0)
    add_hand(selene, "Hulk", 0)
    enemy_low = add_hand(selene, "MistyKnight", 1)
    add_hand(selene, "Hulk", 1)
    run_effects(selene, source, "on_reveal", location=0, player=0)
    assert selene.cards[own_low].power_delta == -3
    assert selene.cards[enemy_low].power_delta == -3

    woman = make_state()
    source = place(woman, "SpiderWoman", 0, 0)
    enemy = place(woman, "Hulk", 1, 0)
    run_effects(woman, source, "on_reveal", location=0, player=0)
    assert woman.cards[enemy].power_delta == -1

    starlord = make_state()
    source = place(starlord, "Starlord", 0, 0)
    starlord.players[1].plays_by_location[0].append(-1)
    run_effects(starlord, source, "on_reveal", location=0, player=0)
    assert starlord.cards[source].power_delta == 4


def test_classic_discard_and_destroy_effects() -> None:
    colleen = make_state()
    source = place(colleen, "ColleenWing", 0, 0)
    low = add_hand(colleen, "MistyKnight", 0)
    add_hand(colleen, "Hulk", 0)
    run_effects(colleen, source, "on_reveal", location=0, player=0)
    assert colleen.cards[low].zone == "discard"

    deathlok = make_state()
    source = place(deathlok, "Deathlok", 0, 0)
    ally = place(deathlok, "Hulk", 0, 0)
    run_effects(deathlok, source, "on_reveal", location=0, player=0)
    assert deathlok.cards[ally].zone == "destroyed"

    sif = make_state()
    source = place(sif, "LadySif", 0, 0)
    add_hand(sif, "MistyKnight", 0)
    high = add_hand(sif, "Hulk", 0)
    run_effects(sif, source, "on_reveal", location=0, player=0)
    assert sif.cards[high].zone == "discard"

    moon = make_state()
    source = place(moon, "MoonKnight", 0, 0)
    own_even = add_hand(moon, "Hulk", 0)
    enemy_even = add_hand(moon, "Hulk", 1)
    run_effects(moon, source, "on_reveal", location=0, player=0)
    assert moon.cards[own_even].zone == "discard"
    assert moon.cards[enemy_even].zone == "discard"

    samurai = make_state()
    source = place(samurai, "SilverSamurai", 0, 0)
    own_low = add_hand(samurai, "MistyKnight", 0)
    enemy_low = add_hand(samurai, "MistyKnight", 1)
    run_effects(samurai, source, "on_reveal", location=0, player=0)
    assert samurai.cards[own_low].zone == "discard"
    assert samurai.cards[enemy_low].zone == "discard"

    killmonger = make_state()
    source = place(killmonger, "Killmonger", 0, 0)
    cheap = place(killmonger, "MistyKnight", 1, 1)
    expensive = place(killmonger, "Hulk", 1, 2)
    discounted_base_two = place(killmonger, "BuckyBarnes", 1, 0)
    killmonger.cards[discounted_base_two].cost_delta = -1
    run_effects(killmonger, source, "on_reveal", location=0, player=0)
    assert killmonger.cards[cheap].zone == "destroyed"
    assert killmonger.cards[expensive].zone == "board"
    assert killmonger.cards[discounted_base_two].zone == "board"

    deathstrike = make_state()
    source = place(deathstrike, "LadyDeathstrike", 0, 0)
    weak = place(deathstrike, "MistyKnight", 1, 0)
    strong = place(deathstrike, "Hulk", 1, 0)
    run_effects(deathstrike, source, "on_reveal", location=0, player=0)
    assert deathstrike.cards[weak].zone == "destroyed"
    assert deathstrike.cards[strong].zone == "board"


def test_classic_movement_cards() -> None:
    strange = make_state()
    source = place(strange, "DoctorStrange", 0, 0)
    strongest = place(strange, "Hulk", 0, 2)
    run_effects(strange, source, "on_reveal", location=0, player=0)
    assert strange.cards[strongest].location == 0

    heimdall = make_state()
    source = place(heimdall, "Heimdall", 0, 2)
    ally = place(heimdall, "Hulk", 0, 2)
    run_effects(heimdall, source, "on_reveal", location=2, player=0)
    assert heimdall.cards[ally].location == 1

    for def_id in ("GreenGoblin", "Hobgoblin"):
        goblin = make_state()
        source = place(goblin, def_id, 0, 0)
        run_effects(goblin, source, "on_reveal", location=0, player=0)
        assert goblin.cards[source].owner == 1

    kraven = make_state()
    source = place(kraven, "Kraven", 0, 1)
    mover = place(kraven, "Hulk", 1, 1)
    run_effects(
        kraven,
        source,
        "when_card_moved_here",
        location=1,
        player=1,
        moved=mover,
    )
    assert kraven.cards[source].power_delta == 2

    iron_fist = make_state()
    source = place(iron_fist, "IronFist", 0, 0)
    run_effects(iron_fist, source, "on_reveal", location=0, player=0)
    assert iron_fist.players[0].flags["next_card_move_left"] is True

    nocturne = make_state()
    source = place(nocturne, "Nocturne", 0, 0)
    nocturne.location_deck = ["Wakanda"]
    before = nocturne.locations[0].def_id
    run_effects(nocturne, source, "on_self_moved", location=0, player=0)
    assert nocturne.locations[0].def_id != before


def test_ongoing_static_cards_apply_to_real_engine_queries() -> None:
    colossus = make_state()
    source = place(colossus, "Colossus", 0, 0)
    assert not colossus.destroy(source)
    assert not colossus.move_card(source, 1)
    assert not colossus.change_power(source, -2)

    enchantress = make_state()
    source = place(enchantress, "Enchantress", 0, 0)
    ongoing = place(enchantress, "BlueMarvel", 1, 0)
    run_effects(enchantress, source, "on_reveal", location=0, player=0)
    assert enchantress.cards[ongoing].no_ability

    manthing = make_state()
    source = place(manthing, "ManThing", 0, 0)
    cheap = place(manthing, "MistyKnight", 0, 0)
    expensive = place(manthing, "Hulk", 0, 0)
    assert manthing.card_power(cheap) == max(0, manthing._spec_of(cheap).power - 2)
    assert manthing.card_power(expensive) == manthing._spec_of(expensive).power

    agent = make_state()
    source = place(agent, "USAgent", 0, 0)
    expensive = place(agent, "Hulk", 0, 0)
    assert agent.card_power(expensive) == agent._spec_of(expensive).power - 3

    snowguard = make_state()
    source = place(snowguard, "Snowguard", 0, 0)
    run_effects(snowguard, source, "on_reveal", location=0, player=0)
    assert {
        snowguard.cards[eid].def_id
        for eid in snowguard.players[0].hand
    } >= {"SnowguardHawk", "SnowguardBear"}

    onslaught = make_state()
    place(onslaught, "BlueMarvel", 0, 0)
    place(onslaught, "Onslaught", 0, 0)
    hulk = place(onslaught, "Hulk", 0, 1)
    assert onslaught.card_power(hulk) == onslaught._spec_of(hulk).power + 2

    ravonna = make_state()
    place(ravonna, "RavonnaRenslayer", 0, 0)
    target = add_hand(ravonna, "Ironheart", 0)
    assert ravonna.cost_of(target) == 2

    professor = make_state()
    place(professor, "ProfessorX", 0, 0)
    hulk = add_hand(professor, "Hulk", 1)
    assert not professor.can_play(1, hulk, 0)

    miles = make_state()
    miles.players[0].moved_last_turn = True
    target = add_hand(miles, "MilesMorales", 0)
    assert miles.cost_of(target) == 1


def test_moveable_and_reveal_buff_statics() -> None:
    for def_id in ("Nightcrawler", "JeffTheBabyDolphin"):
        state = make_state()
        source = place(state, def_id, 0, 0)
        assert state.movable_limit(source) == 1

    jeff = make_state()
    place(jeff, "JeffTheBabyDolphin", 0, 0)
    hulk = place(jeff, "Hulk", 0, 0)
    assert jeff.card_power(hulk) == jeff._spec_of(hulk).power + 1


def test_debrii_falcon_iceman_psylocke_and_rescue() -> None:
    debrii = make_state()
    source = place(debrii, "Debrii", 0, 0)
    run_effects(debrii, source, "on_reveal", location=0, player=0)
    for location in (1, 2):
        assert any(
            debrii.cards[eid].def_id == "Rock"
            for eid in debrii.players[0].lanes[location]
        )

    falcon = make_state()
    source = place(falcon, "Falcon", 0, 0)
    cheap = place(falcon, "MistyKnight", 0, 1)
    expensive = place(falcon, "Hulk", 0, 2)
    run_effects(falcon, source, "on_reveal", location=0, player=0)
    assert falcon.cards[cheap].zone == "hand"
    assert falcon.cards[expensive].zone == "board"

    iceman = make_state()
    source = place(iceman, "Iceman", 0, 0)
    enemy = add_hand(iceman, "MistyKnight", 1)
    run_effects(iceman, source, "on_reveal", location=0, player=0)
    assert iceman.cards[enemy].cost_delta == 1

    psylocke = make_state()
    source = place(psylocke, "Psylocke", 0, 0)
    run_effects(psylocke, source, "on_reveal", location=0, player=0)
    assert psylocke.players[0].flags["energy_next_turn"] == 1

    rescue = make_state()
    source = place(rescue, "Rescue", 0, 0)
    run_effects(rescue, source, "on_reveal", location=0, player=0)
    assert rescue.cards[source].flags["watch"]["amount"] == 5


def test_domino_is_forced_draw_on_turn_two() -> None:
    state = make_state()
    state.turn = 1
    state.players[0].deck = [
        state.new_card("MistyKnight", 0, "deck"),
        state.new_card("Domino", 0, "deck"),
        state.new_card("Hulk", 0, "deck"),
    ]

    start_turn(state)

    assert state.turn == 2
    assert any(
        state.cards[eid].def_id == "Domino"
        for eid in state.players[0].hand
    )
