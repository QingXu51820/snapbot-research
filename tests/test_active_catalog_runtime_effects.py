from pathlib import Path

from snapbot.catalog import CatalogStore
from snapbot.catalog.compiler import compile_catalog
from snapbot.catalog.snapcomplete import CatalogEntity, SnapCompleteCatalog
from snapbot.cards import Registry
from snapbot.engine.effects import run_effects
from snapbot.engine.rules import new_match
from snapbot.engine.state import LocationInPlay, MatchState


ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = CatalogStore(ROOT / "data" / "catalog").load_current()
assert SNAPSHOT is not None
REGISTRY = Registry.from_snapshot(SNAPSHOT)


def _candidate_registry() -> Registry:
    store = CatalogStore(ROOT / "data" / "catalog")
    snapshot = store.load_candidate() or store.load_current()
    assert snapshot is not None
    catalog = SnapCompleteCatalog(
        version=snapshot.version,
        fetched_at=snapshot.fetched_at,
        entities=tuple(
            CatalogEntity(
                def_id=str(record["def_id"]),
                kind=str(record["kind"]),
                released=bool(record["released"]),
                ranked_legal=bool(record["ranked_legal"]),
                parent_def_ids=tuple(record.get("parent_def_ids", ())),
                name=str(record.get("name") or record["def_id"]),
                cost=int(record.get("cost") or 0),
                power=int(record.get("power") or 0),
                text=str(record.get("text") or ""),
                source_hash=str(record["source_hash"]),
                description_language=str(
                    record.get("description_language") or "en"
                ),
                release_timestamps=tuple(
                    float(value)
                    for value in record.get("release_timestamps", ())
                ),
            )
            for record in snapshot.resources["ranked_entities"]
        ),
        asset_urls=tuple(
            (snapshot.compiled_manifest or {}).get("asset_urls", ())
        ),
    )
    manifest = compile_catalog(catalog)
    return Registry.from_snapshot(catalog.to_snapshot(manifest))


def make_state() -> MatchState:
    state = MatchState(seed=11, registry=REGISTRY)
    state.locations = [
        LocationInPlay("Ruins", revealed=True) for _ in range(3)
    ]
    state.turn = 4
    return state


def place(
    state: MatchState,
    def_id: str,
    owner: int,
    location: int,
    *,
    power_delta: int = 0,
) -> int:
    eid = state.new_card(def_id, owner, "board", location=location)
    card = state.cards[eid]
    card.revealed = True
    card.turn_resolved = state.turn
    card.power_delta = power_delta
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


def test_yondu_banishes_lowest_cost_opponent_deck_card() -> None:
    state = make_state()
    yondu = place(state, "Yondu", 0, 0)
    cheap = add_deck(state, "MistyKnight", 1)
    expensive = add_deck(state, "Hulk", 1)

    run_effects(state, yondu, "on_reveal", location=0, player=0)

    assert cheap not in state.players[1].deck
    assert expensive in state.players[1].deck
    assert state.cards[cheap].zone == "removed"


def test_doom_witch_debuffs_opponent_power_at_other_locations() -> None:
    registry = _candidate_registry()
    state = MatchState(seed=11, registry=registry)
    state.locations = [
        LocationInPlay("Ruins", revealed=True) for _ in range(3)
    ]
    state.turn = 4
    place(state, "DoomWitch", 0, 0)
    own_location = place(state, "Hulk", 1, 0)
    other_location = place(state, "Hulk", 1, 1)
    hulk_power = state._spec_of(own_location).power

    assert state.lane_power(1, 0) == hulk_power
    assert state.lane_power(1, 1) == hulk_power - 4
    assert state.lane_power(1, 2) == -4
    assert state.card_power(other_location) == hulk_power


def test_ten_rings_upgrade_buffs_other_cards_here_at_end_of_turn() -> None:
    state = make_state()
    upgrade = place(state, "TenRingsUpgrade", 0, 0)
    ally = place(state, "Hulk", 0, 0)
    elsewhere = place(state, "Hulk", 0, 1)

    run_effects(state, upgrade, "end_of_turn", location=0, player=0)

    assert state.cards[ally].power_delta == 1
    assert state.cards[elsewhere].power_delta == 0


def test_flight_harness_buffs_highest_ally_and_moves_it_right() -> None:
    state = make_state()
    harness = place(state, "FlightHarness", 0, 0)
    target = place(state, "Hulk", 0, 0)
    place(state, "MistyKnight", 0, 0)

    run_effects(state, harness, "on_reveal", location=0, player=0)

    assert state.cards[target].power_delta == 1
    assert state.cards[target].location == 1


def test_majestic_wingbeat_buffs_and_discounts_leftmost_hand_card() -> None:
    state = make_state()
    wingbeat = place(state, "MajesticWingbeat", 0, 0)
    target = add_hand(state, "Hulk", 0)
    add_hand(state, "MistyKnight", 0)

    run_effects(state, wingbeat, "on_reveal", location=0, player=0)

    assert state.cards[target].power_delta == 2
    assert state.cards[target].cost_delta == -1


def test_caps_shield_buffs_sam_wilson_at_its_location() -> None:
    state = make_state()
    sam = place(state, "SamWilson", 0, 1)
    shield = place(state, "CapsShield", 0, 1)

    run_effects(state, shield, "on_self_moved", location=1, player=0)

    assert state.cards[sam].power_delta == 2


def test_gambit_discards_and_destroys_an_enemy() -> None:
    state = make_state()
    gambit = place(state, "Gambit", 0, 0)
    discarded = add_hand(state, "MistyKnight", 0)
    enemy = place(state, "Hulk", 1, 0)

    run_effects(state, gambit, "on_reveal", location=0, player=0)

    assert state.cards[discarded].zone == "discard"
    assert state.cards[enemy].zone == "destroyed"


def test_adam_warlock_draws_when_winning_and_buffs_when_losing() -> None:
    winning = make_state()
    adam = place(winning, "AdamWarlock", 0, 0)
    place(winning, "Hulk", 0, 0)
    add_deck(winning, "MistyKnight", 0)

    run_effects(winning, adam, "end_of_turn", location=0, player=0)

    assert any(
        winning.cards[eid].def_id == "MistyKnight"
        for eid in winning.players[0].hand
    )
    assert winning.cards[adam].power_delta == 0

    losing = make_state()
    adam = place(losing, "AdamWarlock", 0, 0)
    place(losing, "Hulk", 1, 0)

    run_effects(losing, adam, "end_of_turn", location=0, player=0)

    assert losing.cards[adam].power_delta == 1


def test_time_shot_reduces_all_hand_costs() -> None:
    state = make_state()
    shot = place(state, "TimeShot", 0, 0)
    first = add_hand(state, "Hulk", 0)
    second = add_hand(state, "MistyKnight", 0)

    run_effects(state, shot, "on_reveal", location=0, player=0)

    assert state.cards[first].cost_delta == -1
    assert state.cards[second].cost_delta == -1


def test_cannonball_moves_highest_enemy_or_destroys_it_when_lanes_are_full() -> None:
    moving = make_state()
    cannonball = place(moving, "Cannonball", 0, 0)
    strongest = place(moving, "Hulk", 1, 0)
    place(moving, "MistyKnight", 1, 0)

    run_effects(moving, cannonball, "on_reveal", location=0, player=0)

    assert moving.cards[strongest].location in {1, 2}

    blocked = make_state()
    cannonball = place(blocked, "Cannonball", 0, 0)
    strongest = place(blocked, "Hulk", 1, 0)
    for location in range(3):
        remaining = 4 - len(blocked.players[1].lanes[location])
        for _ in range(remaining):
            place(blocked, "MistyKnight", 1, location)

    run_effects(blocked, cannonball, "on_reveal", location=0, player=0)

    assert blocked.cards[strongest].zone == "destroyed"
    assert any(
        blocked.cards[eid].def_id == "Rock"
        for eid in blocked.players[1].lanes[0]
    )


def test_quicksilver_is_forced_into_opening_hand() -> None:
    state = new_match(
        ("Quicksilver", *("Hulk" for _ in range(11))),
        tuple("Hulk" for _ in range(12)),
        registry=REGISTRY,
    )

    assert any(
        state.cards[eid].def_id == "Quicksilver"
        for eid in state.players[0].hand
    )


def test_gilgamesh_scales_with_increased_ally_power() -> None:
    state = make_state()
    place(state, "Hulk", 0, 0, power_delta=1)
    place(state, "Hulk", 0, 1, power_delta=2)
    gilgamesh = place(state, "Gilgamesh", 0, 2)

    run_effects(state, gilgamesh, "on_reveal", location=2, player=0)

    assert state.cards[gilgamesh].power_delta == 2


def test_hit_monkey_scales_with_other_cards_played_this_turn() -> None:
    state = make_state()
    state.players[0].cards_played_this_turn = 3
    monkey = place(state, "HitMonkey", 0, 0)

    run_effects(state, monkey, "on_reveal", location=0, player=0)

    assert state.cards[monkey].power_delta == 4


def test_infinity_shots_copy_destroy_and_buff() -> None:
    reality = make_state()
    shot = place(reality, "RealityShot", 0, 0)
    target = place(reality, "MistyKnight", 0, 0)

    run_effects(reality, shot, "on_reveal", location=0, player=0)

    assert sum(
        reality.cards[eid].def_id == "MistyKnight"
        for eid in reality.players[0].lanes[0]
    ) == 2

    soul = make_state()
    shot = place(soul, "SoulShot", 0, 0)
    weakest = place(soul, "MistyKnight", 1, 0)
    place(soul, "Hulk", 1, 0)

    run_effects(soul, shot, "on_reveal", location=0, player=0)

    assert soul.cards[weakest].zone == "destroyed"

    space = make_state()
    shot = place(space, "SpaceShot", 0, 0)

    run_effects(space, shot, "on_reveal", location=0, player=0)

    assert space.cards[shot].power_delta == 1
    assert space.cards[shot].flags["moveable_turn"] == space.turn + 1


def test_silver_sable_steals_from_opponent_deck_top() -> None:
    state = make_state()
    sable = place(state, "SilverSable", 0, 0)
    top = add_deck(state, "Hulk", 1)

    run_effects(state, sable, "on_reveal", location=0, player=0)

    assert state.cards[top].power_delta == -2
    assert state.cards[sable].power_delta == 2


def test_spider_punk_steals_power_after_moving() -> None:
    state = make_state()
    punk = place(state, "SpiderPunk", 0, 0)
    enemy = place(state, "Hulk", 1, 1)
    assert state.move_card(punk, 1)

    assert state.cards[enemy].power_delta == -2
    assert state.cards[punk].power_delta == 2


def test_remaining_catalog_conditions_change_card_power() -> None:
    warpath_state = make_state()
    warpath = place(warpath_state, "Warpath", 0, 0)
    with_empty_lane = warpath_state.card_power(warpath)
    place(warpath_state, "MistyKnight", 0, 1)
    place(warpath_state, "MistyKnight", 0, 2)
    assert with_empty_lane - warpath_state.card_power(warpath) == 5

    mojo_state = make_state()
    mojo = place(mojo_state, "Mojo", 0, 0)
    unfull = mojo_state.card_power(mojo)
    for _ in range(3):
        place(mojo_state, "MistyKnight", 0, 0)
    for _ in range(4):
        place(mojo_state, "MistyKnight", 1, 0)
    assert mojo_state.card_power(mojo) - unfull == 6

    lizard_state = make_state()
    lizard = place(lizard_state, "Lizard", 0, 0)
    without_four = lizard_state.card_power(lizard)
    for _ in range(4):
        place(lizard_state, "MistyKnight", 1, 0)
    assert without_four - lizard_state.card_power(lizard) == 4

    strong_state = make_state()
    strong = place(strong_state, "StrongGuy", 0, 0)
    empty_hand = strong_state.card_power(strong)
    add_hand(strong_state, "Hulk", 0)
    add_hand(strong_state, "MistyKnight", 0)
    strong_state.invalidate_power()
    assert empty_hand - strong_state.card_power(strong) == 6

    wild_state = make_state()
    wild = place(wild_state, "WildChild", 0, 0)
    base = wild_state.card_power(wild)
    discarded = add_hand(wild_state, "MistyKnight", 0)
    wild_state.discard(discarded, cause="test")
    destroyed = place(wild_state, "Hulk", 0, 1)
    wild_state.destroy(destroyed, cause="test")
    assert wild_state.card_power(wild) - base == 8

    medusa_middle = make_state()
    medusa = place(medusa_middle, "Medusa", 0, 1)
    run_effects(medusa_middle, medusa, "on_reveal", location=1, player=0)
    assert medusa_middle.cards[medusa].power_delta == 3

    medusa_side = make_state()
    medusa = place(medusa_side, "Medusa", 0, 0)
    run_effects(medusa_side, medusa, "on_reveal", location=0, player=0)
    assert medusa_side.cards[medusa].power_delta == 0
