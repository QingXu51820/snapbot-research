from copy import deepcopy

from snapbot.cards import CardSpec, LocationSpec, default_registry
from snapbot.catalog.compiler import _infer_effects
from snapbot.catalog.snapcomplete import CatalogEntity
from snapbot.engine.effects import run_effects
from snapbot.engine.rules import apply_location_reveal, resolve_turn
from snapbot.engine.state import LocationInPlay, MatchState


def _add_card(
    registry,
    def_id: str,
    text: str,
    *,
    cost: int = 1,
    power: int = 1,
    kind: str = "character",
    token: bool = False,
) -> None:
    entity = CatalogEntity(
        def_id=def_id,
        kind=kind,
        name=def_id,
        text=text,
        released=True,
        ranked_legal=True,
        parent_def_ids=(),
        cost=cost,
        power=power,
        source_hash=f"test-{def_id}",
        description_language="en",
    )
    effects = _infer_effects(entity) or {}
    spec = CardSpec(
        card_def_id=def_id,
        name=def_id,
        kind=kind,
        cost=cost,
        power=power,
        series="test",
        text=text,
        triggers=tuple(effects.get("triggers", ())),
        statics=tuple(effects.get("statics", ())),
        token=token,
    )
    registry.cards[spec.key] = spec
    registry._card_aliases[spec.key] = spec.key


def _add_location(registry, def_id: str, text: str) -> None:
    entity = CatalogEntity(
        def_id=def_id,
        kind="location",
        name=def_id,
        text=text,
        released=True,
        ranked_legal=True,
        parent_def_ids=(),
        cost=0,
        power=0,
        source_hash=f"test-location-{def_id}",
        description_language="en",
    )
    effects = _infer_effects(entity) or {}
    spec = LocationSpec(
        def_id=def_id,
        name=def_id,
        text=text,
        effects=tuple(effects.get("effects", ())),
    )
    registry.locations[spec.key] = spec
    registry._location_aliases[spec.key] = spec.key


def _state(*card_specs: tuple[str, str, dict]) -> MatchState:
    registry = deepcopy(default_registry())
    for def_id, text, kwargs in card_specs:
        _add_card(registry, def_id, text, **kwargs)
    state = MatchState(seed=7, registry=registry)
    state.locations = [
        LocationInPlay(def_id="Ruins", revealed=True) for _ in range(3)
    ]
    state.turn = 4
    return state


def _place(
    state: MatchState,
    def_id: str,
    owner: int,
    location: int,
    *,
    revealed: bool = True,
) -> int:
    eid = state.new_card(def_id, owner, "board", location=location)
    state.cards[eid].revealed = revealed
    state.players[owner].lanes[location].append(eid)
    state.invalidate_power()
    return eid


def _hand(state: MatchState, def_id: str, owner: int) -> int:
    eid = state.new_card(def_id, owner, "hand")
    state.players[owner].hand.append(eid)
    return eid


def test_beast_returns_only_revealed_other_cards_with_next_turn_cost() -> None:
    state = _state(
        (
            "Beast",
            "On Reveal: Return your other cards here to your hand. They cost "
            "1 less next turn.",
            {"cost": 3, "power": 2},
        )
    )
    beast = _place(state, "Beast", 0, 0)
    returned = _place(state, "Hulk", 0, 0)
    unrevealed = _place(state, "Cyclops", 0, 0, revealed=False)

    run_effects(state, beast, "on_reveal", location=0, player=0)

    assert returned in state.players[0].hand
    assert state.cards[returned].zone == "hand"
    assert unrevealed in state.players[0].lanes[0]
    assert state.cost_of(returned) == 6
    state.turn = 5
    assert state.cost_of(returned) == 5
    state.turn = 6
    assert state.cost_of(returned) == 6


def test_black_knight_adds_one_ebony_blade_with_discarded_power() -> None:
    state = _state(
        (
            "BlackKnight",
            "After you discard a card, add the Ebony Blade to your hand with "
            "that card's Power. (once per game)",
            {"cost": 5, "power": 5},
        ),
        (
            "EbonyBlade",
            "Ongoing: Can't be destroyed.",
            {"cost": 4, "power": 0, "kind": "card_token", "token": True},
        ),
    )
    _place(state, "BlackKnight", 0, 0)
    discarded = _hand(state, "Hulk", 0)
    state.cards[discarded].power_delta = 2

    assert state.discard(discarded)
    blades = [
        eid
        for eid in state.players[0].hand
        if state.cards[eid].def_id == "EbonyBlade"
    ]
    assert len(blades) == 1
    assert (
        state._spec_of(blades[0]).power
        + state.cards[blades[0]].power_delta
    ) == 14

    second = _hand(state, "Cyclops", 0)
    assert state.discard(second)
    assert sum(
        state.cards[eid].def_id == "EbonyBlade"
        for eid in state.players[0].hand
    ) == 1


def test_blink_swaps_previous_play_with_eligible_random_deck_card() -> None:
    state = _state(
        (
            "Blink",
            "On Reveal: Swap the last card you played with a card that costs "
            "the same or more from your deck.",
            {"cost": 5, "power": 7},
        )
    )
    previous = _place(state, "Cyclops", 0, 1)
    blink = _place(state, "Blink", 0, 0)
    state.players[0].plays_in_order.extend((previous, blink))
    cheap = state.new_card("MistyKnight", 0, "deck")
    replacement = state.new_card("Hulk", 0, "deck")
    state.players[0].deck.extend((cheap, replacement))

    run_effects(state, blink, "on_reveal", location=0, player=0)

    assert replacement in state.players[0].lanes[1]
    assert state.cards[replacement].location == 1
    assert previous in state.players[0].deck
    assert state.cards[previous].zone == "deck"


def test_blink_does_not_move_a_previous_play_that_changed_controller() -> None:
    state = _state(
        (
            "Blink",
            "On Reveal: Swap the last card you played with a card that costs "
            "the same or more from your deck.",
            {"cost": 5, "power": 7},
        )
    )
    previous = _place(state, "Cyclops", 0, 1)
    blink = _place(state, "Blink", 0, 0)
    state.players[0].plays_in_order.extend((previous, blink))
    state.players[0].lanes[1].remove(previous)
    state.cards[previous].owner = 1
    state.players[1].lanes[1].append(previous)
    replacement = state.new_card("Hulk", 0, "deck")
    state.players[0].deck.append(replacement)

    run_effects(state, blink, "on_reveal", location=0, player=0)

    assert previous in state.players[1].lanes[1]
    assert replacement in state.players[0].deck
    assert state.cards[replacement].zone == "deck"


def test_boomerang_activation_returns_and_steals_from_opponent_hand() -> None:
    state = _state(
        (
            "Boomerang",
            "When this returns to your hand, randomly steal 4 Power from "
            "characters in your opponent's hand. Activate: Return this to "
            "your hand.",
            {"cost": 3, "power": 3},
        )
    )
    boomerang = _place(state, "Boomerang", 0, 0)
    enemy = _hand(state, "Hulk", 1)

    assert state.activate_card(0, boomerang)

    assert boomerang in state.players[0].hand
    assert state.cards[boomerang].zone == "hand"
    assert state.cards[boomerang].power_delta == 4
    assert state.cards[enemy].power_delta == -4


def test_project_unicorn_adds_gwenpool_to_each_side() -> None:
    state = _state(
        (
            "Gwenpool",
            "On Reveal: Pick a random character in your hand 3 times. Give "
            "it +2 Power.",
            {"cost": 4, "power": 5},
        )
    )
    _add_location(state.registry, "ProjectUnicorn", "Add Gwenpool to both sides.")
    state.locations[0] = LocationInPlay(
        def_id="ProjectUnicorn", revealed=True
    )

    apply_location_reveal(state, 0)

    for owner in (0, 1):
        assert [
            eid
            for eid in state.players[owner].lanes[0]
            if state.cards[eid].def_id == "Gwenpool"
        ]


def test_sanctuary_ii_gives_each_side_a_distinct_thanos_stone() -> None:
    state = _state()
    stones = [
        "PowerStone",
        "TimeStone",
        "SpaceStone",
        "SoulStone",
        "RealityStone",
        "MindStone",
    ]
    for stone in stones:
        _add_card(
            state.registry,
            stone,
            "Token.",
            kind="card_token",
            token=True,
        )
    _add_location(
        state.registry,
        "SanctuaryII",
        "Add a random Infinity Stone to your hand.",
    )
    state.locations[0] = LocationInPlay(def_id="SanctuaryII", revealed=True)

    apply_location_reveal(state, 0)

    received = []
    for owner in (0, 1):
        cards = [
            state.cards[eid].def_id
            for eid in state.players[owner].lanes[0]
        ]
        assert len(cards) == 1
        received.extend(cards)
    assert received[0] != received[1]
    assert set(received) <= set(stones)


def test_valentina_adds_adjusted_six_cost_card() -> None:
    state = _state(
        (
            "Valentina",
            "On Reveal: Add a random 6-Cost card to your hand. Give it -2 "
            "Cost and -2 Power.",
            {"cost": 2, "power": 3},
        )
    )
    valentina = _place(state, "Valentina", 0, 0)

    run_effects(state, valentina, "on_reveal", location=0, player=0)

    added = [
        eid
        for eid in state.players[0].hand
        if state._spec_of(eid).cost == 6
    ]
    assert len(added) == 1
    assert state.cost_of(added[0]) == 4
    assert state._spec_of(added[0]).power + state.cards[added[0]].power_delta == (
        state._spec_of(added[0]).power - 2
    )


def test_weapon_x_wolverine_improves_after_every_third_destroy() -> None:
    state = _state(
        (
            "WeaponXWolverine",
            "After one of your other cards is destroyed, +1 Power. After "
            "every 3rd time, improve this effect by 1. (0/3)",
            {"cost": 2, "power": 3},
        )
    )
    wolverine = _place(state, "WeaponXWolverine", 0, 0)

    for _ in range(4):
        victim = _place(state, "Cyclops", 0, 1)
        state.destroy(victim)

    assert state.card_power(wolverine) == 8
    assert wolverine in state.players[0].lanes[0]


def test_ultron_deploys_four_drones_to_each_other_location() -> None:
    state = _state(
        (
            "Ultron",
            "On Reveal: Deploy four 2-Power Drones to each other location.",
            {"cost": 6, "power": 8},
        ),
        (
            "Drone",
            '"zzzzzzZZZTT!"',
            {"cost": 1, "power": 2, "kind": "card_token", "token": True},
        ),
    )
    ultron = _place(state, "Ultron", 0, 0)

    run_effects(state, ultron, "on_reveal", location=0, player=0)

    for location in (1, 2):
        assert [
            state.cards[eid].def_id
            for eid in state.players[0].lanes[location]
        ] == ["Drone"] * 4


def test_power_shot_adds_three_power_to_itself() -> None:
    state = _state(
        (
            "PowerShot",
            "+3 Power.",
            {"cost": 0, "power": 0, "kind": "card_token", "token": True},
        )
    )
    shot = _place(state, "PowerShot", 0, 0)

    run_effects(state, shot, "on_reveal", location=0, player=0)

    assert state.card_power(shot) == 3


def test_snowguard_adds_hawk_and_bear_to_hand() -> None:
    state = _state(
        (
            "Snowguard",
            "On Reveal: Add the Hawk and Bear auroras to your hand.",
            {"cost": 2, "power": 3},
        ),
        (
            "SnowguardHawk",
            "On Reveal: Ignore all location abilities until the end of next "
            "turn. (They resume if the game ends.)",
            {"cost": 3, "power": 3, "kind": "card_token", "token": True},
        ),
        (
            "SnowguardBear",
            "On Reveal: Trigger the effect of this location.",
            {"cost": 3, "power": 4, "kind": "card_token", "token": True},
        ),
    )
    snowguard = _place(state, "Snowguard", 0, 0)

    run_effects(state, snowguard, "on_reveal", location=0, player=0)

    assert [
        state.cards[eid].def_id for eid in state.players[0].hand
    ] == ["SnowguardHawk", "SnowguardBear"]


def test_snowguard_bear_activates_this_locations_reveal_effect() -> None:
    state = _state(
        (
            "SnowguardBear",
            "On Reveal: Trigger the effect of this location.",
            {"cost": 3, "power": 4, "kind": "card_token", "token": True},
        )
    )
    _add_location(state.registry, "EnergyField", "Gain 1 Energy.")
    state.registry.locations["energyfield"] = LocationSpec(
        def_id="EnergyField",
        name="Energy Field",
        text="Gain 1 Energy.",
        effects=({"op": "location_reveal_energy", "amount": 1},),
    )
    state.locations[0] = LocationInPlay(def_id="EnergyField", revealed=True)
    bear = _place(state, "SnowguardBear", 0, 0)

    run_effects(state, bear, "on_reveal", location=0, player=0)

    assert state.players[0].energy == 1
    assert state.players[1].energy == 1


def test_snowguard_hawk_silences_locations_through_next_turn() -> None:
    state = _state(
        (
            "SnowguardHawk",
            "On Reveal: Ignore all location abilities until the end of next "
            "turn. (They resume if the game ends.)",
            {"cost": 3, "power": 3, "kind": "card_token", "token": True},
        )
    )
    state.locations[0] = LocationInPlay(
        def_id="SouperFlow", revealed=True
    )
    hawk = _place(state, "SnowguardHawk", 0, 0)
    assert state.location_effect(0, "location_energy_if_snapped")

    run_effects(state, hawk, "on_reveal", location=0, player=0)

    assert state.location_effect(0, "location_energy_if_snapped") is None
    state.turn = 5
    assert state.location_effect(0, "location_energy_if_snapped") is None
    state.turn = 6
    assert state.location_effect(0, "location_energy_if_snapped")
    state.turn = 5
    run_effects(state, hawk, "on_reveal", location=0, player=0)
    state.finish()
    assert state.flags.get("locations_silenced_until_turn") is None


def test_kate_bishop_adds_two_distinct_arrows() -> None:
    state = _state(
        (
            "KateBishop",
            "On Reveal: Add 2 Arrows to your hand.",
            {"cost": 2, "power": 2},
        )
    )
    arrows = [
        "AcidArrow",
        "BasicArrow",
        "GrappleArrow",
        "PymParticleArrow",
    ]
    for arrow in arrows:
        _add_card(
            state.registry,
            arrow,
            "Arrow.",
            kind="card_token",
            token=True,
        )
    kate = _place(state, "KateBishop", 0, 0)

    run_effects(state, kate, "on_reveal", location=0, player=0)

    added = [state.cards[eid].def_id for eid in state.players[0].hand]
    assert len(added) == 2
    assert len(set(added)) == 2
    assert set(added) <= set(arrows)


def test_cassandras_nova_roma_drawn_cards_drain_enemy_decks() -> None:
    state = _state()
    _add_location(
        state.registry,
        "CassandrasNovaRoma",
        "Draw a card. It steals 1 Power from cards in the enemy deck.",
    )
    state.locations[0] = LocationInPlay(
        def_id="CassandrasNovaRoma", revealed=True
    )
    drawn_by_player = [
        state.new_card("Hulk", 0, "deck"),
        state.new_card("Hulk", 1, "deck"),
    ]
    for owner in (0, 1):
        state.players[owner].deck.append(drawn_by_player[owner])
        state.players[owner].deck.extend(
            (
                state.new_card("Cyclops", owner, "deck"),
                state.new_card("MistyKnight", owner, "deck"),
            )
        )

    apply_location_reveal(state, 0)

    for owner, drawn in enumerate(drawn_by_player):
        assert drawn in state.players[owner].hand
        assert state.cards[drawn].power_delta == 2
    for owner in (0, 1):
        assert all(
            state.cards[eid].power_delta == -1
            for eid in state.players[owner].deck
        )


def test_grapple_arrow_moves_the_next_card_after_it_resolves() -> None:
    state = _state(
        (
            "GrappleArrow",
            "On Reveal: After you play your next card, move it to this "
            "location.",
            {"cost": 1, "power": 3, "kind": "card_token", "token": True},
        )
    )
    arrow = _place(state, "GrappleArrow", 0, 0)
    run_effects(state, arrow, "on_reveal", location=0, player=0)
    state.players[0].energy = 10
    next_card = _hand(state, "Cyclops", 0)
    assert state.play_card(0, next_card, 1)
    resolve_turn(state)

    assert state.cards[next_card].location == 0


def test_mind_stone_draws_up_to_two_stones_from_deck() -> None:
    state = _state(
        (
            "MindStone",
            "On Reveal: Draw 2 Stones from your deck.",
            {"cost": 1, "power": 1, "kind": "card_token", "token": True},
        )
    )
    stones = [
        "PowerStone",
        "TimeStone",
        "SpaceStone",
        "SoulStone",
        "RealityStone",
    ]
    for stone in stones:
        _add_card(
            state.registry,
            stone,
            "Stone.",
            kind="card_token",
            token=True,
        )
    mind_stone = _place(state, "MindStone", 0, 0)
    for stone in stones:
        state.players[0].deck.append(
            state.new_card(stone, 0, "deck")
        )
    state.players[0].deck.append(state.new_card("Hulk", 0, "deck"))

    run_effects(
        state, mind_stone, "on_reveal", location=0, player=0
    )

    drawn = [state.cards[eid].def_id for eid in state.players[0].hand]
    assert len(drawn) == 2
    assert set(drawn) <= set(stones)


def test_rocket_and_groot_steals_from_opponent_play_here() -> None:
    state = _state(
        (
            "RocketAndGroot",
            "Moveable once. After your opponent plays a card here, steal 1 "
            "Power from it.",
            {"cost": 3, "power": 4},
        )
    )
    rocket = _place(state, "RocketAndGroot", 0, 0)
    state.players[1].energy = 10
    enemy = _hand(state, "Hulk", 1)
    assert state.play_card(1, enemy, 0)
    resolve_turn(state)

    assert state.card_power(enemy) == 11
    assert state.card_power(rocket) == 5
    assert state.movable_limit(rocket) == 1


def test_dark_dimension_delays_a_card_until_game_end() -> None:
    state = _state()
    _add_location(
        state.registry,
        "DarkDimension",
        "Cards here are not revealed until the game ends.",
    )
    state.locations[0] = LocationInPlay(
        def_id="DarkDimension", revealed=True
    )
    state.players[0].energy = 10
    card = _hand(state, "Hulk", 0)
    assert state.play_card(0, card, 0)

    resolve_turn(state)

    assert not state.cards[card].revealed
    assert state.card_power(card) == 0
    state.finish()
    assert state.cards[card].revealed
    assert state.card_power(card) == 12


def test_invisible_woman_delays_own_plays_here_until_game_end() -> None:
    state = _state(
        (
            "InvisibleWoman",
            "Ongoing: Cards you play here are not revealed until the game "
            "ends.",
            {"cost": 2, "power": 3},
        )
    )
    invisible = _place(state, "InvisibleWoman", 0, 0)
    state.players[0].energy = 10
    hidden = _hand(state, "Hulk", 0)
    assert state.play_card(0, hidden, 0)

    resolve_turn(state)

    assert not state.cards[hidden].revealed
    state.finish()
    assert state.cards[hidden].revealed
    assert state.card_power(invisible) == 3


def test_supergiant_delays_all_cards_played_next_turn() -> None:
    state = _state(
        (
            "Supergiant",
            "On Reveal: All cards played next turn don't reveal until the "
            "game ends.",
            {"cost": 4, "power": 6},
        )
    )
    supergiant = _place(state, "Supergiant", 0, 0)
    run_effects(
        state, supergiant, "on_reveal", location=0, player=0
    )
    state.turn = 5
    state.players[0].energy = 10
    hidden = _hand(state, "Hulk", 0)
    assert state.play_card(0, hidden, 1)

    resolve_turn(state)

    assert not state.cards[hidden].revealed
    state.finish()
    assert state.cards[hidden].revealed


def test_malekith_adds_cheap_deck_card_hidden_until_game_end() -> None:
    state = _state(
        (
            "Malekith",
            "On Reveal: Add a 3-Cost or less card from your deck here, but "
            "don't reveal it until the game ends.",
            {"cost": 4, "power": 4},
        )
    )
    malekith = _place(state, "Malekith", 0, 0)
    cheap = state.new_card("Cyclops", 0, "deck")
    expensive = state.new_card("Hulk", 0, "deck")
    state.players[0].deck.extend((cheap, expensive))

    run_effects(
        state, malekith, "on_reveal", location=0, player=0
    )

    assert state.cards[cheap].zone == "board"
    assert state.cards[cheap].location == 0
    assert not state.cards[cheap].revealed
    assert expensive in state.players[0].deck
    state.finish()
    assert state.cards[cheap].revealed


def _horde_state() -> MatchState:
    state = _state(
        (
            "ZombieHorde",
            "GrARRgh!",
            {"cost": 0, "power": 0, "kind": "card_token", "token": True},
        )
    )
    return state


def test_grow_zombie_horde_creates_once_then_buffs_all_hordes() -> None:
    state = _horde_state()
    _add_card(
        state.registry,
        "TheHunger",
        "On Reveal: Horde +3 .",
        cost=3,
        power=3,
    )
    hunger = _place(state, "TheHunger", 0, 0)

    run_effects(state, hunger, "on_reveal", location=0, player=0)

    hordes = [
        eid
        for eid in state.all_board_cards()
        if state.cards[eid].owner == 0
        and state.cards[eid].def_id == "ZombieHorde"
    ]
    assert len(hordes) == 1
    assert state.card_power(hordes[0]) == 3

    run_effects(state, hunger, "on_reveal", location=0, player=0)

    assert len(
        [
            eid
            for eid in state.all_board_cards()
            if state.cards[eid].owner == 0
            and state.cards[eid].def_id == "ZombieHorde"
        ]
    ) == 1
    assert state.card_power(hordes[0]) == 6


def test_zombie_giant_man_grows_horde_then_copies_its_power() -> None:
    state = _horde_state()
    _add_card(
        state.registry,
        "ZombieGiantMan",
        "On Reveal: Horde +2 , then this gains Power equal to your Zombie "
        "Horde.",
        cost=5,
        power=4,
    )
    giant = _place(state, "ZombieGiantMan", 0, 0)

    run_effects(state, giant, "on_reveal", location=0, player=0)

    horde = next(
        eid
        for eid in state.all_board_cards()
        if state.cards[eid].def_id == "ZombieHorde"
    )
    assert state.card_power(horde) == 2
    assert state.card_power(giant) == 6


def test_zombie_nova_and_venom_listen_to_their_native_events() -> None:
    nova_state = _horde_state()
    _add_card(
        nova_state.registry,
        "ZombieNova",
        "On Reveal and When Destroyed: Horde +3 .",
        cost=2,
        power=0,
    )
    nova = _place(nova_state, "ZombieNova", 0, 0)
    nova_state.destroy(nova)
    assert any(
        nova_state.cards[eid].def_id == "ZombieHorde"
        and nova_state.card_power(eid) == 3
        for eid in nova_state.all_board_cards()
    )

    venom_state = _horde_state()
    _add_card(
        venom_state.registry,
        "ZombieVenom",
        "On Reveal: Destroy your first other card here. After one of your "
        "other cards is destroyed, Horde +3 .",
        cost=3,
        power=3,
    )
    victim = _place(venom_state, "Cyclops", 0, 0)
    venom = _place(venom_state, "ZombieVenom", 0, 0)
    run_effects(
        venom_state, venom, "on_reveal", location=0, player=0
    )
    assert venom_state.cards[victim].zone == "destroyed"
    assert any(
        venom_state.cards[eid].def_id == "ZombieHorde"
        and venom_state.card_power(eid) == 3
        for eid in venom_state.all_board_cards()
    )


def test_zombie_sentry_scarlet_and_blade_use_horde_state() -> None:
    sentry_state = _horde_state()
    _add_card(
        sentry_state.registry,
        "ZombieSentry",
        "On Reveal: Horde +1 for each of your cards at the right location.",
        cost=2,
        power=1,
    )
    sentry = _place(sentry_state, "ZombieSentry", 0, 0)
    _place(sentry_state, "Cyclops", 0, 2)
    _place(sentry_state, "MistyKnight", 0, 2)
    run_effects(
        sentry_state, sentry, "on_reveal", location=0, player=0
    )
    assert any(
        sentry_state.card_power(eid) == 2
        for eid in sentry_state.all_board_cards()
        if sentry_state.cards[eid].def_id == "ZombieHorde"
    )

    scarlet_state = _horde_state()
    _add_card(
        scarlet_state.registry,
        "ZombieScarletWitch",
        "After you play a card here, Horde +2 .",
        cost=3,
        power=4,
    )
    scarlet = _place(scarlet_state, "ZombieScarletWitch", 0, 0)
    played = _place(scarlet_state, "Cyclops", 0, 0)
    scarlet_state.fire_trigger(
        "after_card_resolved",
        card=played,
        location=0,
        player=0,
    )
    assert any(
        scarlet_state.card_power(eid) == 2
        for eid in scarlet_state.all_board_cards()
        if scarlet_state.cards[eid].def_id == "ZombieHorde"
    )

    blade_state = _horde_state()
    _add_card(
        blade_state.registry,
        "RevealProbe",
        "On Reveal: +1 Power.",
        cost=1,
        power=1,
    )
    _add_card(
        blade_state.registry,
        "ZombieBlade",
        "End of Turn: If you played an On Reveal , your Zombie Horde steals "
        "1 Power from a character in your opponent's hand. ( Horde first if "
        "necessary)",
        cost=2,
        power=3,
    )
    blade = _place(blade_state, "ZombieBlade", 0, 0)
    on_reveal = _place(blade_state, "RevealProbe", 0, 1)
    blade_state.players[0].plays_in_order.append(on_reveal)
    enemy = _hand(blade_state, "Hulk", 1)
    run_effects(
        blade_state, blade, "end_of_turn", location=0, player=0
    )
    assert blade_state.cards[enemy].power_delta == -1
    assert any(
        blade_state.card_power(eid) == 1
        for eid in blade_state.all_board_cards()
        if blade_state.cards[eid].def_id == "ZombieHorde"
    )


def test_zombie_horde_locations_trigger_and_schedule_growth() -> None:
    state = _horde_state()
    _add_location(
        state.registry,
        "TheDeadlands",
        "End of Turn: Horde +1.",
    )
    state.locations[0] = LocationInPlay(def_id="TheDeadlands", revealed=True)
    resolve_turn(state)
    assert any(
        state.card_power(eid) == 1
        for eid in state.all_board_cards()
        if state.cards[eid].owner == 0
        and state.cards[eid].def_id == "ZombieHorde"
    )

    metropolis = _horde_state()
    _add_location(
        metropolis.registry,
        "UndeadMetropolis",
        "After you play a card here, Horde +1.",
    )
    metropolis.locations[0] = LocationInPlay(
        def_id="UndeadMetropolis", revealed=True
    )
    metropolis.players[0].energy = 10
    card = _hand(metropolis, "Cyclops", 0)
    assert metropolis.play_card(0, card, 0)
    assert any(
        metropolis.card_power(eid) == 1
        for eid in metropolis.all_board_cards()
        if metropolis.cards[eid].def_id == "ZombieHorde"
    )

    survivors = _horde_state()
    _add_location(
        survivors.registry,
        "SurvivorsCamp",
        "After turn 4, draw if you're winning here. If not, Horde +2.",
    )
    survivors.locations[0] = LocationInPlay(
        def_id="SurvivorsCamp", revealed=True
    )
    survivors.turn = 4
    _place(survivors, "Hulk", 0, 0)
    _place(survivors, "Cyclops", 1, 0)
    drawn = survivors.new_card("MistyKnight", 0, "deck")
    survivors.players[0].deck.append(drawn)
    resolve_turn(survivors)
    assert drawn in survivors.players[0].hand
    assert any(
        survivors.cards[eid].owner == 1
        and survivors.cards[eid].def_id == "ZombieHorde"
        and survivors.card_power(eid) == 2
        for eid in survivors.all_board_cards()
    )


def test_zombie_mister_fantastic_activate_buffs_four_created_cards() -> None:
    state = _horde_state()
    _add_card(
        state.registry,
        "ZombieMisterFantastic",
        "On Reveal: Horde +2 . Activate: Give 4 of your created cards +1 "
        "Power.",
        cost=2,
        power=2,
    )
    mister = _place(state, "ZombieMisterFantastic", 0, 0)
    run_effects(state, mister, "on_reveal", location=0, player=0)
    created = []
    for location in (0, 1, 2):
        for _ in range(2):
            eid = state.new_card(
                "Cyclops",
                0,
                "board",
                location=location,
                created=True,
            )
            state.cards[eid].revealed = True
            state.players[0].lanes[location].append(eid)
            created.append(eid)

    assert state.activate_card(0, mister)

    assert sum(
        state.cards[eid].created_turn is not None
        and state.cards[eid].power_delta >= 1
        for eid in state.all_board_cards()
        if state.cards[eid].owner == 0
    ) == 4
    assert any(
        state.card_power(eid) >= 2
        for eid in state.all_board_cards()
        if state.cards[eid].def_id == "ZombieHorde"
    )


def _stone_state() -> MatchState:
    state = _state()
    stones = {
        "PowerStone": (
            "Ongoing: If you've played all 6 stones, Thanos has +10 Power. "
            "(wherever he is)"
        ),
        "TimeStone": "On Reveal: Draw a card. Give Thanos -1 Cost.",
        "SpaceStone": (
            "On Reveal: Draw Thanos. Ongoing: Nothing can stop you from "
            "playing Thanos."
        ),
        "SoulStone": (
            "On Reveal: Draw a card. Ongoing: Thanos can't be discarded or "
            "destroyed."
        ),
        "RealityStone": "On Reveal: Replace this location with a new one.",
        "MindStone": "On Reveal: Draw 2 Stones from your deck.",
    }
    for stone, text in stones.items():
        _add_card(
            state.registry,
            stone,
            text,
            kind="card_token",
            token=True,
        )
    _add_card(
        state.registry,
        "Thanos",
        "Game Start: Shuffle the six Infinity Stones into your deck.",
        cost=6,
        power=12,
    )
    return state


def test_thanos_shuffles_six_stones_into_deck() -> None:
    state = _stone_state()
    thanos = state.new_card("Thanos", 0, "deck")
    state.players[0].deck.append(thanos)

    run_effects(state, thanos, "game_start", player=0)

    stone_ids = {
        state.cards[eid].def_id
        for eid in state.players[0].deck
        if state.cards[eid].def_id.endswith("Stone")
    }
    assert stone_ids == {
        "PowerStone",
        "TimeStone",
        "SpaceStone",
        "SoulStone",
        "RealityStone",
        "MindStone",
    }


def test_soul_stone_draws_and_protects_thanos() -> None:
    state = _stone_state()
    soul = _place(state, "SoulStone", 0, 0)
    thanos = _place(state, "Thanos", 0, 1)
    draw = state.new_card("Hulk", 0, "deck")
    state.players[0].deck.append(draw)

    run_effects(state, soul, "on_reveal", location=0, player=0)

    assert draw in state.players[0].hand
    assert not state.destroy(thanos)


def test_space_stone_draws_thanos_and_ignores_location_lock() -> None:
    state = _stone_state()
    space = _place(state, "SpaceStone", 0, 0)
    thanos = state.new_card("Thanos", 0, "deck")
    state.players[0].deck.append(thanos)

    run_effects(state, space, "on_reveal", location=0, player=0)

    assert thanos in state.players[0].hand
    state.locations[1] = LocationInPlay("Flooded", revealed=True)
    state.players[0].energy = 10
    assert state.can_play(0, thanos, 1)


def test_power_stone_buffs_thanos_after_all_six_stones_played() -> None:
    state = _stone_state()
    thanos = _place(state, "Thanos", 0, 0)
    _place(state, "PowerStone", 0, 1)
    for stone in (
        "PowerStone",
        "TimeStone",
        "SpaceStone",
        "SoulStone",
        "RealityStone",
        "MindStone",
    ):
        state.log.append(
            {"event": "play", "player": 0, "eid": 999, "def_id": stone}
        )

    assert state.card_power(thanos) == 22


def test_infinity_ultron_adds_two_distinct_ultron_stones() -> None:
    state = _state(
        (
            "InfinityUltron",
            "On Reveal: Add 2 of Ultron's Stones to your hand.",
            {"cost": 5, "power": 6},
        )
    )
    ultron_stones = [
        "UltronMindStone",
        "UltronPowerStone",
        "UltronRealityStone",
        "UltronSoulStone",
        "UltronSpaceStone",
        "UltronTimeStone",
    ]
    for stone in ultron_stones:
        _add_card(
            state.registry,
            stone,
            "Ultron Stone.",
            kind="card_token",
            token=True,
        )
    ultron = _place(state, "InfinityUltron", 0, 0)

    run_effects(state, ultron, "on_reveal", location=0, player=0)

    added = [state.cards[eid].def_id for eid in state.players[0].hand]
    assert len(added) == 2
    assert len(set(added)) == 2
    assert set(added) <= set(ultron_stones)


def test_ultron_stones_use_infinity_ultron_as_their_target() -> None:
    state = _state(
        (
            "InfinityUltron",
            "On Reveal: Add 2 of Ultron's Stones to your hand.",
            {"cost": 5, "power": 6},
        ),
        (
            "UltronPowerStone",
            "On Reveal: Double Infinity Ultron’s Power.",
            {"cost": 2, "power": 1, "kind": "card_token", "token": True},
        ),
        (
            "UltronRealityStone",
            "On Reveal: Add a Drone here. Set its Power to Infinity Ultron's.",
            {"cost": 2, "power": 1, "kind": "card_token", "token": True},
        ),
        (
            "UltronSpaceStone",
            "On Reveal: Move the lowest-Power enemy card here to the "
            "location of Infinity Ultron.",
            {"cost": 2, "power": 6, "kind": "card_token", "token": True},
        ),
        (
            "Drone",
            '"zzzzzzZZZTT!"',
            {"cost": 1, "power": 2, "kind": "card_token", "token": True},
        ),
    )
    ultron = _place(state, "InfinityUltron", 0, 1)
    power_stone = _place(state, "UltronPowerStone", 0, 0)
    run_effects(
        state, power_stone, "on_reveal", location=0, player=0
    )
    assert state.card_power(ultron) == 12

    reality_stone = _place(state, "UltronRealityStone", 0, 0)
    run_effects(
        state, reality_stone, "on_reveal", location=0, player=0
    )
    drone = next(
        eid
        for eid in state.players[0].lanes[0]
        if state.cards[eid].def_id == "Drone"
    )
    assert state.card_power(drone) == 12

    weakest = _place(state, "MistyKnight", 1, 0)
    strongest = _place(state, "Hulk", 1, 0)
    space_stone = _place(state, "UltronSpaceStone", 0, 0)
    run_effects(
        state, space_stone, "on_reveal", location=0, player=0
    )
    assert state.cards[weakest].location == 1
    assert state.cards[strongest].location == 0


def test_played_card_slots_assign_two_front_then_two_back() -> None:
    state = _state()
    state.players[0].energy = 20
    cards = []
    for def_id in ("MistyKnight", "Cyclops", "Shocker", "Hulk"):
        eid = _hand(state, def_id, 0)
        assert state.play_card(0, eid, 0)
        cards.append(eid)

    assert [state.row_of_card(eid) for eid in cards] == [
        "front",
        "front",
        "back",
        "back",
    ]


def test_cosmic_rider_crimson_behemoth_and_fin_fang_foom() -> None:
    state = _state(
        (
            "CosmicGhostRider",
            "On Reveal: Remove the text from front-row enemy cards here.",
            {"cost": 5, "power": 8},
        ),
        (
            "CrimsonBehemoth",
            "On Reveal: Steal all the Power of a front-row enemy card here.",
            {"cost": 5, "power": 7},
        ),
        (
            "FinFangFoom",
            "On Reveal: Gain the Power of a front-row enemy card here.",
            {"cost": 6, "power": 9},
        ),
    )
    cosmic = _place(state, "CosmicGhostRider", 0, 0)
    first = state.new_card("Hulk", 1, "board", location=0)
    second = state.new_card("Cyclops", 1, "board", location=0)
    third = state.new_card("Shocker", 1, "board", location=0)
    for index, eid in enumerate((first, second, third)):
        state.cards[eid].slot_index = index
        state.cards[eid].revealed = True
        state.players[1].lanes[0].append(eid)
    run_effects(state, cosmic, "on_reveal", location=0, player=0)
    assert state.cards[first].no_ability
    assert state.cards[second].no_ability
    assert not state.cards[third].no_ability

    crimson = _place(state, "CrimsonBehemoth", 0, 1)
    target = state.new_card("Hulk", 1, "board", location=1)
    state.cards[target].revealed = True
    state.players[1].lanes[1].append(target)
    run_effects(state, crimson, "on_reveal", location=1, player=0)
    assert state.card_power(crimson) == 19
    assert state.card_power(target) == 0

    foom = _place(state, "FinFangFoom", 0, 2)
    foom_target = state.new_card("Hulk", 1, "board", location=2)
    state.cards[foom_target].revealed = True
    state.players[1].lanes[2].append(foom_target)
    run_effects(state, foom, "on_reveal", location=2, player=0)
    assert state.card_power(foom) == 21
    assert state.card_power(foom_target) == 12


def test_captain_carter_buffs_back_row_and_mosh_pit_buffs_front_row() -> None:
    state = _state(
        (
            "CaptainCarter",
            "Ongoing: Add this card's Power to your back-row cards here. "
            "(can't add to itself)",
            {"cost": 3, "power": 4},
        )
    )
    captain = _place(state, "CaptainCarter", 0, 0)
    front = state.new_card("Cyclops", 0, "board", location=0)
    back = state.new_card("Hulk", 0, "board", location=0)
    state.cards[front].slot_index = 1
    state.cards[back].slot_index = 2
    state.cards[front].revealed = True
    state.cards[back].revealed = True
    state.players[0].lanes[0].extend((front, back))

    assert state.card_power(captain) == 4
    assert state.card_power(front) == 4
    assert state.card_power(back) == 16

    _add_location(
        state.registry,
        "MoshPit",
        "End of Turn: Give front-row cards here +1 Power.",
    )
    state.locations[0] = LocationInPlay("MoshPit", revealed=True)
    resolve_turn(state)
    assert state.card_power(captain) == 5
    assert state.card_power(front) == 5
    assert state.card_power(back) == 17


def test_multiple_captain_carters_do_not_recurse_through_each_other() -> None:
    state = _state(
        (
            "CaptainCarter",
            "Ongoing: Add this card's Power to your back-row cards here. "
            "(can't add to itself)",
            {"cost": 3, "power": 4},
        )
    )
    front = state.new_card("Cyclops", 0, "board", location=0)
    state.players[0].lanes[0].append(front)
    first = _place(state, "CaptainCarter", 0, 0)
    second = _place(state, "CaptainCarter", 0, 0)
    for card in (front, first, second):
        state.cards[card].revealed = True
    state.cards[first].slot_index = 2
    state.cards[second].slot_index = 3

    assert state.card_power(first) == 8
    assert state.card_power(second) == 8


def test_guardians_generation_noops_when_hand_is_over_capacity() -> None:
    state = _state(
        (
            "GuardiansRecruit",
            "On Reveal: Add 2 members of the Guardians crew to your hand.",
            {"cost": 1, "power": 1},
        )
    )
    source = _place(state, "GuardiansRecruit", 0, 0)
    for _ in range(8):
        state.draw_placeholder(0)

    run_effects(state, source, "on_reveal", location=0, player=0)

    assert len(state.players[0].hand) == 8


def test_thief_tools_generation_noops_when_hand_is_over_capacity() -> None:
    state = _state(
        (
            "Prowler",
            "On Reveal: Add 2 Thief's Tools to your hand. Set their Costs "
            "to 0 if a card moved last turn.",
            {"cost": 2, "power": 2},
        )
    )
    source = _place(state, "Prowler", 0, 0)
    for _ in range(8):
        state.draw_placeholder(0)

    run_effects(state, source, "on_reveal", location=0, player=0)

    assert len(state.players[0].hand) == 8


def test_prodigy_copies_and_activates_the_card_directly_in_front() -> None:
    state = _state(
        (
            "Prodigy",
            "On Reveal: If this is in the back row, copy the text of the card "
            "in front of it.",
            {"cost": 3, "power": 3},
        ),
        (
            "FrontProbe",
            "On Reveal: +2 Power.",
            {"cost": 2, "power": 2},
        ),
    )
    front = _place(state, "FrontProbe", 0, 0)
    prodigy = _place(state, "Prodigy", 0, 0)
    state.cards[front].slot_index = 1
    state.cards[prodigy].slot_index = 3

    run_effects(state, prodigy, "on_reveal", location=0, player=0)

    assert state.cards[prodigy].copied_def_id == "FrontProbe"
    assert state.card_power(prodigy) == 5


def test_sandstorm_rocks_scale_with_front_row_characters() -> None:
    state = _state(
        (
            "Sandstorm",
            "On Reveal: Add 2 Rocks to your hand. Give them +1 Power for each "
            "of your front-Row characters.",
            {"cost": 3, "power": 3},
        ),
        ("Rock", "Rock.", {"cost": 1, "power": 0, "kind": "card_token", "token": True}),
    )
    sandstorm = _place(state, "Sandstorm", 0, 0)
    _place(state, "Cyclops", 0, 0)
    _place(state, "MistyKnight", 0, 1)
    back = _place(state, "Hulk", 0, 2)
    state.cards[sandstorm].slot_index = 0
    state.players[0].lanes[0].index(sandstorm)
    state.cards[back].slot_index = 2

    run_effects(state, sandstorm, "on_reveal", location=0, player=0)

    rocks = [
        eid
        for eid in state.players[0].hand
        if state.cards[eid].def_id == "Rock"
    ]
    assert len(rocks) == 2
    assert all(state._spec_of(eid).power + state.cards[eid].power_delta == 3 for eid in rocks)


def test_en_sabah_nur_objective_and_apocalypse_swap() -> None:
    state = _state(
        (
            "EnSabahNur",
            "Objective: Have a full front row at each location ➤ Transform "
            "into Apocalypse, Celestials' Chosen.",
            {"cost": 5, "power": 7},
        ),
        (
            "ApocalypseCelestialsChosen",
            "On Reveal: Swap the lowest-Power character in your front row at "
            "any location with one from your deck.",
            {"cost": 6, "power": 12},
        ),
    )
    en_sabah = _place(state, "EnSabahNur", 0, 0)
    for location in range(3):
        for _ in range(2):
            eid = _place(state, "Cyclops", 0, location)
            if eid != en_sabah:
                state.cards[eid].slot_index = len(state.players[0].lanes[location]) - 1
    state.cards[en_sabah].slot_index = 0
    state.fire_trigger("objective")
    assert state.cards[en_sabah].def_id == "ApocalypseCelestialsChosen"

    lowest = next(
        eid
        for eid in state.all_board_cards()
        if eid != en_sabah
        and state.row_of_card(eid) == "front"
    )
    state.cards[lowest].power_delta = -100
    replacement = state.new_card("Hulk", 0, "deck")
    state.players[0].deck.append(replacement)
    run_effects(state, en_sabah, "on_reveal", location=0, player=0)
    assert state.cards[lowest].zone == "deck"
    assert replacement in state.players[0].lanes[state.cards[replacement].location]


def test_colonel_america_scales_with_distinct_discard_turns() -> None:
    state = _state(
        (
            "ColonelAmerica",
            "Ongoing: Your other cards here have +1 Power for each turn "
            "you've discarded a card.",
            {"cost": 4, "power": 6},
        )
    )
    colonel = _place(state, "ColonelAmerica", 0, 0)
    other = _place(state, "Hulk", 0, 0)
    for turn, def_id in ((2, "Cyclops"), (2, "MistyKnight"), (4, "Shocker")):
        state.turn = turn
        discard = _hand(state, def_id, 0)
        state.discard(discard)

    assert state.card_power(colonel) == 6
    assert state.card_power(other) == 14


def test_fantomex_afflicts_front_row_enemies_at_every_location() -> None:
    state = _state(
        (
            "Fantomex",
            "Activate: If you've had cards discarded and destroyed, afflict "
            "front-row enemy cards at each location with -2 Power.",
            {"cost": 4, "power": 5},
        )
    )
    fantomex = _place(state, "Fantomex", 0, 0)
    discarded = _hand(state, "Cyclops", 0)
    destroyed = _place(state, "MistyKnight", 0, 1)
    state.discard(discarded)
    state.turn = 4
    state.destroy(destroyed)
    front = []
    for location in range(3):
        eid = _place(state, "Hulk", 1, location)
        state.cards[eid].slot_index = 0
        front.append(eid)
    back = _place(state, "Hulk", 1, 0)
    state.cards[back].slot_index = 2

    assert state.activate_card(0, fantomex)

    assert all(state.card_power(eid) == 10 for eid in front)
    assert state.card_power(back) == 12


def test_moira_copies_recorded_opening_hand_when_destroyed() -> None:
    state = _state(
        (
            "MoiraX",
            "When Destroyed: Get a copy of your opening hand.",
            {"cost": 3, "power": 4},
        )
    )
    state.players[0].flags["opening_hand_def_ids"] = [
        "Cyclops",
        "MistyKnight",
        "Hulk",
    ]
    moira = _place(state, "MoiraX", 0, 0)
    state.destroy(moira)

    assert [
        state.cards[eid].def_id for eid in state.players[0].hand
    ] == ["Cyclops", "MistyKnight", "Hulk"]


def test_tahiti_and_celestial_burial_ground_use_zone_events() -> None:
    _add_location = globals()["_add_location"]
    state = _state()
    _add_location(
        state.registry,
        "Tahiti",
        "When a card is discarded or destroyed, add a copy here.",
    )
    state.locations[0] = LocationInPlay("Tahiti", revealed=True)
    discarded = _hand(state, "Cyclops", 0)
    state.discard(discarded)
    assert any(
        state.cards[eid].def_id == "Cyclops"
        for eid in state.players[0].lanes[0]
    )

    burial = _state()
    _add_location(
        burial.registry,
        "CelestialBurialGround",
        "Discard a card. Replace it with one of the same Cost.",
    )
    burial.locations[0] = LocationInPlay(
        "CelestialBurialGround", revealed=True
    )
    original = _hand(burial, "Cyclops", 0)
    apply_location_reveal(burial, 0)
    assert burial.cards[original].zone == "discard"
    assert len(burial.players[0].hand) == 1
    assert burial._spec_of(burial.players[0].hand[0]).cost == 3


def test_techno_organic_infection_counts_played_viruses() -> None:
    state = _state(
        (
            "TechnoOrganicVirus",
            "On Reveal: Infect your other cards here.",
            {"cost": 3, "power": 2},
        ),
        (
            "TechnoOrganicVirusInfection",
            "Ongoing: +1 Power for each Techno-Organic Virus you've played. "
            "(+0)",
            {"cost": 0, "power": 0, "kind": "card_token", "token": True},
        ),
    )
    infection = _place(state, "TechnoOrganicVirusInfection", 0, 0)
    for _ in range(3):
        state.log.append(
            {
                "event": "play",
                "player": 0,
                "def_id": "TechnoOrganicVirus",
            }
        )
    assert state.card_power(infection) == 3


def test_sacred_timeline_first_fill_copies_opening_hand() -> None:
    state = _state()
    _add_location(
        state.registry,
        "SacredTimeline",
        "First to fill this gets a copy of their opening hand.",
    )
    state.locations[0] = LocationInPlay("SacredTimeline", revealed=True)
    state.players[0].flags["opening_hand_def_ids"] = [
        "Cyclops",
        "MistyKnight",
        "Hulk",
    ]
    for _ in range(3):
        _place(state, "Rock", 0, 0)
    state.players[0].energy = 10
    filler = _hand(state, "Cyclops", 0)

    assert state.play_card(0, filler, 0)

    assert [
        state.cards[eid].def_id for eid in state.players[0].hand
    ] == ["Cyclops", "MistyKnight", "Hulk"]


def test_shou_lao_buffs_last_character_per_two_card_turn() -> None:
    state = _state(
        (
            "ShouLao",
            "On Reveal: Give the last character you played +2 Power for each "
            "turn you played 2 or more cards. (+0)",
            {"cost": 5, "power": 8},
        )
    )
    shou = _place(state, "ShouLao", 0, 0)
    target = _place(state, "Hulk", 0, 1)
    state.players[0].plays_in_order.extend((target, shou))
    for turn in (1, 2, 4):
        count = 2 if turn != 4 else 1
        for _ in range(count):
            state.log.append(
                {"event": "play", "player": 0, "turn": turn, "def_id": "Hulk"}
            )

    run_effects(state, shou, "on_reveal", location=0, player=0)

    assert state.card_power(target) == 16


def test_starlord_master_of_sun_adds_energy_for_unspent_turns() -> None:
    state = _state(
        (
            "StarlordMasterOfTheSun",
            "On Reveal: Next turn, you get +1 Energy for each turn you've "
            "ended with unspent Energy.",
            {"cost": 5, "power": 7},
        )
    )
    starlord = _place(state, "StarlordMasterOfTheSun", 0, 0)
    state.players[0].ended_unspent_energy.extend((1, 0, 2))

    run_effects(state, starlord, "on_reveal", location=0, player=0)

    assert state.players[0].flags["energy_next_turn"] == 2


def test_vampire_killmonger_creates_and_spear_steals_hand_power() -> None:
    state = _state(
        (
            "VampireKillmonger",
            "End of Turn: If you spent all your Energy, get a Vampiric Spear.",
            {"cost": 2, "power": 2},
        ),
        (
            "VampiricSpear",
            "On Reveal: Vampire Killmonger steals 2 Power from a character "
            "in your opponent's hand.",
            {"cost": 1, "power": 0, "kind": "card_token", "token": True},
        ),
    )
    killmonger = _place(state, "VampireKillmonger", 0, 0)
    state.players[0].max_energy = 3
    state.players[0].energy = 0
    run_effects(
        state, killmonger, "end_of_turn", location=0, player=0
    )
    spear = next(
        eid
        for eid in state.players[0].hand
        if state.cards[eid].def_id == "VampiricSpear"
    )
    enemy = _hand(state, "Hulk", 1)
    state.players[0].energy = 10
    assert state.play_card(0, spear, 0)
    run_effects(state, spear, "on_reveal", location=0, player=0)

    assert state.cards[enemy].power_delta == -2
    assert state.card_power(killmonger) == 4


def test_galacta_buffs_first_card_played_at_another_location() -> None:
    state = _state(
        (
            "Galacta",
            "Each turn, the first card you play at another location reveals "
            "with +2 Power.",
            {"cost": 4, "power": 6},
        )
    )
    _place(state, "Galacta", 0, 0)
    state.players[0].energy = 20
    first = _hand(state, "Cyclops", 0)
    second = _hand(state, "MistyKnight", 0)
    same_location = _hand(state, "Shocker", 0)

    assert state.play_card(0, first, 1)
    assert state.play_card(0, second, 2)
    assert state.play_card(0, same_location, 0)

    assert state.cards[first].power_delta == 2
    assert state.cards[second].power_delta == 0
    assert state.cards[same_location].power_delta == 0


def test_iron_patriot_delays_generated_card_discount_one_turn() -> None:
    state = _state(
        (
            "IronPatriot",
            "On Reveal: Add a random 4-Cost or more card to your hand. If "
            "you’re winning here after next turn, give it -3 Cost.",
            {"cost": 2, "power": 3},
        )
    )
    patriot = _place(state, "IronPatriot", 0, 0)
    run_effects(state, patriot, "on_reveal", location=0, player=0)
    added = state.players[0].hand[-1]
    original_cost = state.cost_of(added)
    assert state._spec_of(added).cost >= 4
    assert state.cost_of(added) == original_cost

    _place(state, "Hulk", 0, 0)
    _place(state, "Cyclops", 1, 0)
    state.turn = 5
    resolve_turn(state)

    assert state.cost_of(added) == original_cost - 3
