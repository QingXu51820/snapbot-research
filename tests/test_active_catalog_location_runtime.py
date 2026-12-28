from pathlib import Path

from snapbot.catalog import CatalogStore
from snapbot.cards import Registry
from snapbot.engine.effects import run_effects
from snapbot.engine.rules import apply_location_reveal, resolve_turn
from snapbot.engine.state import LocationInPlay, MatchState


ROOT = Path(__file__).resolve().parents[1]
# This suite exercises engine semantics for inactive/historical locations too.
SNAPSHOT = CatalogStore(ROOT / "data" / "catalog").load_version(
    "26f7c21cf40a283f"
)
assert SNAPSHOT is not None
REGISTRY = Registry.from_snapshot(SNAPSHOT)


def state_with_location(def_id: str, *, revealed: bool = True) -> MatchState:
    state = MatchState(seed=17, registry=REGISTRY)
    state.locations = [
        LocationInPlay(def_id, revealed=revealed),
        LocationInPlay("Ruins", revealed=True),
        LocationInPlay("Ruins", revealed=True),
    ]
    state.turn = 3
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


def test_cost_and_play_restriction_locations() -> None:
    alkali = state_with_location("AlkaliLake")
    hulk = add_hand(alkali, "Hulk", 0)
    assert alkali.cost_of(hulk) == 7

    symkaria = state_with_location("Symkaria")
    hulk = add_hand(symkaria, "Hulk", 0)
    assert symkaria.cost_of(hulk) == 5

    cases = (
        ("HellfireClub", "MistyKnight", False),
        ("HellfireClub", "Hulk", True),
        ("TheBigHouse", "Hulk", False),
        ("TheBigHouse", "Cyclops", True),
        ("PlunderCastle", "Hulk", True),
        ("PlunderCastle", "Aero", False),
        ("SanctumSanctorum", "Hulk", False),
    )
    for location, card, expected in cases:
        state = state_with_location(location)
        eid = add_hand(state, card, 0)
        assert state.can_play(0, eid, 0) is expected

    kyln = state_with_location("Kyln")
    hulk = add_hand(kyln, "Hulk", 0)
    kyln.turn = 4
    assert kyln.can_play(0, hulk, 0)
    kyln.turn = 5
    assert not kyln.can_play(0, hulk, 0)

    vault = state_with_location("Vault")
    hulk = add_hand(vault, "Hulk", 0)
    vault.turn = 5
    assert vault.can_play(0, hulk, 0)
    vault.turn = 6
    assert not vault.can_play(0, hulk, 0)


def test_doomstadt_blocks_play_only_while_winning() -> None:
    state = state_with_location("Doomstadt")
    place(state, "Hulk", 0, 0)
    cyclops = add_hand(state, "Cyclops", 0)
    assert not state.can_play(0, cyclops, 0)

    place(state, "Hulk", 1, 0)
    place(state, "Hulk", 1, 0)
    assert state.can_play(0, cyclops, 0)


def test_aunt_mayhem_applies_snap_scaled_power_to_next_play() -> None:
    state = state_with_location("AuntMayhem")
    state.stake_snaps = 2
    card = add_hand(state, "MistyKnight", 0)

    assert state.play_card(0, card, 0)

    assert state.cards[card].power_delta == 4


def test_bar_with_no_name_reverses_lane_power_comparison() -> None:
    state = state_with_location("BarWithNoName")
    place(state, "MistyKnight", 0, 0)
    place(state, "Hulk", 1, 0)

    assert state.lane_winner(0) == 0


def test_reveal_hand_and_board_generation_locations() -> None:
    camp = state_with_location("CampLehigh", revealed=False)
    camp.locations[0].revealed = True
    apply_location_reveal(camp, 0)
    for owner in range(2):
        assert len(camp.players[owner].hand) == 1
        assert camp._spec_of(camp.players[owner].hand[0]).cost == 3

    central = state_with_location("CentralPark", revealed=False)
    central.locations[0].revealed = True
    apply_location_reveal(central, 0)
    for owner in range(2):
        assert all(len(central.players[owner].lanes[index]) == 1 for index in range(3))
        assert all(
            central.cards[eid].def_id == "Squirrel"
            for lane in central.players[owner].lanes
            for eid in lane
        )

    grub = state_with_location("TheGrub", revealed=False)
    grub.locations[0].revealed = True
    apply_location_reveal(grub, 0)
    food_fight = {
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
    }
    for owner in range(2):
        assert len(grub.players[owner].hand) == 1
        assert grub.cards[grub.players[owner].hand[0]].def_id in food_fight


def test_reveal_draw_and_energy_locations() -> None:
    for location, cost in (("HellsKitchen", 1), ("NiamhsLake", 4)):
        state = state_with_location(location, revealed=False)
        state.locations[0].revealed = True
        target = add_deck(state, "MistyKnight" if cost == 1 else "ShangChi", 0)
        add_deck(state, "Hulk", 0)
        add_deck(state, "MistyKnight", 1)
        apply_location_reveal(state, 0)
        assert target in state.players[0].hand

    olympia = state_with_location("Olympia", revealed=False)
    olympia.locations[0].revealed = True
    for owner in range(2):
        for _ in range(2):
            add_deck(olympia, "Hulk", owner)
    apply_location_reveal(olympia, 0)
    assert [len(player.hand) for player in olympia.players] == [2, 2]

    for location, amount in (("ProjectPegasus", 5), ("TinkerersWorkshop", 1)):
        state = state_with_location(location, revealed=False)
        state.locations[0].revealed = True
        before = [player.energy for player in state.players]
        apply_location_reveal(state, 0)
        assert [
            player.energy - initial
            for player, initial in zip(state.players, before)
        ] == [amount, amount]


def test_deaths_domain_hotel_inferno_and_mount_wundagore_play_hooks() -> None:
    deaths = state_with_location("DeathsDomain")
    card = add_hand(deaths, "MistyKnight", 0)
    assert deaths.play_card(0, card, 0)
    assert deaths.cards[card].zone == "destroyed"

    hotel = state_with_location("HotelInferno")
    card = add_hand(hotel, "MistyKnight", 0)
    top = add_deck(hotel, "Hulk", 1)
    assert hotel.play_card(0, card, 0)
    assert hotel.cards[top].zone == "removed"

    wundagore = state_with_location("MountWundagore")
    card = add_hand(wundagore, "MistyKnight", 0)
    discarded = add_hand(wundagore, "Hulk", 0)
    assert wundagore.play_card(0, card, 0)
    assert wundagore.cards[discarded].zone == "discard"


def test_sokovia_and_tokyo_2099_discard_rules() -> None:
    sokovia = state_with_location("Sokovia", revealed=False)
    sokovia.locations[0].revealed = True
    for owner in range(2):
        add_hand(sokovia, "Hulk", owner)
    apply_location_reveal(sokovia, 0)
    assert [len(player.hand) for player in sokovia.players] == [0, 0]
    assert [len(player.discard) for player in sokovia.players] == [1, 1]

    tokyo = state_with_location("Tokyo2099")
    card = add_hand(tokyo, "Hulk", 0)
    assert not tokyo.discard(card, cause="test")
    assert tokyo.cards[card].zone == "hand"


def test_ongoing_disable_and_double_locations() -> None:
    deep = state_with_location("DeepSpace")
    blue = place(deep, "BlueMarvel", 0, 0)
    hulk = place(deep, "Hulk", 0, 1)
    assert deep.card_power(hulk) == 14
    assert not deep.is_ability_active(blue)

    silence = state_with_location("IsleOfSilence")
    blue = place(silence, "BlueMarvel", 0, 0)
    hulk = place(silence, "Hulk", 0, 1)
    assert silence.card_power(hulk) == 14
    assert not silence.is_ability_active(blue)

    citadel = state_with_location("OnslaughtsCitadel")
    place(citadel, "BlueMarvel", 0, 0)
    hulk = place(citadel, "Hulk", 0, 1)
    assert citadel.card_power(hulk) == 16


def test_created_card_aura_and_end_turn_other_location_buff() -> None:
    panoptichron = state_with_location("Panoptichron")
    card = panoptichron.new_card(
        "Hulk", 0, "board", location=0, created=True
    )
    panoptichron.cards[card].revealed = True
    panoptichron.players[0].lanes[0].append(card)
    assert panoptichron.card_power(card) == 16

    squirrel_state = state_with_location("Panoptichron")
    squirrel_girl = place(squirrel_state, "SquirrelGirl", 0, 1)
    run_effects(
        squirrel_state,
        squirrel_girl,
        "on_reveal",
        location=1,
        player=0,
    )
    panoptichron_squirrel = next(
        eid
        for eid in squirrel_state.players[0].lanes[0]
        if squirrel_state.cards[eid].def_id == "Squirrel"
    )
    other_squirrel = next(
        eid
        for eid in squirrel_state.players[0].lanes[2]
        if squirrel_state.cards[eid].def_id == "Squirrel"
    )
    assert squirrel_state.card_power(squirrel_girl) == 2
    assert squirrel_state.card_power(panoptichron_squirrel) == 3
    assert squirrel_state.card_power(other_squirrel) == 1

    yggdrasil = state_with_location("Yggdrasil")
    first = place(yggdrasil, "Hulk", 0, 1)
    second = place(yggdrasil, "Hulk", 0, 2)
    resolve_turn(yggdrasil)
    assert sorted(
        (yggdrasil.cards[first].power_delta, yggdrasil.cards[second].power_delta)
    ) == [0, 1]


def test_westview_transforms_on_turn_four() -> None:
    state = state_with_location("Westview", revealed=False)
    state.locations[0].revealed = True
    apply_location_reveal(state, 0)
    assert state.locations[0].def_id == "Westview"

    resolve_turn(state)

    assert state.turn == 4
    assert state.locations[0].def_id != "Westview"
    assert state.locations[0].revealed
