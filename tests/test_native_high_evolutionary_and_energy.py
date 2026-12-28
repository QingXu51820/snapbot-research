from snapbot.cards import Registry
from snapbot.catalog.compiler import _infer_effects
from snapbot.catalog.snapcomplete import CatalogEntity
from snapbot.engine.env import MatchConfig, SnapEnv
from snapbot.engine.effects import run_effects, run_effects_list
from snapbot.engine.rules import (
    apply_location_reveal,
    new_match,
    resolve_turn,
    start_turn,
)
from snapbot.engine.state import LocationInPlay, MatchState
from snapbot.types import Action, ActionType


def _place(
    state: MatchState,
    def_id: str,
    owner: int,
    location: int,
) -> int:
    eid = state.new_card(def_id, owner, "board", location=location)
    state.cards[eid].revealed = True
    state.players[owner].lanes[location].append(eid)
    state.invalidate_power()
    return eid


def _move_to_board(
    state: MatchState,
    eid: int,
    owner: int,
    location: int,
) -> int:
    if eid in state.players[owner].hand:
        state.players[owner].hand.remove(eid)
    card = state.cards[eid]
    card.zone = "board"
    card.location = location
    card.revealed = False
    state.players[owner].lanes[location].append(eid)
    state.players[owner].plays_in_order.append(eid)
    return eid


def test_high_evolutionary_unlocks_all_vanilla_archetype_cards() -> None:
    deck = [
        "HighEvolutionary",
        "Wasp",
        "Shocker",
        "MistyKnight",
        "Cyclops",
        "TheThing",
        "Hulk",
        "Abomination",
    ]
    state = new_match(
        deck,
        ["Hulk"],
        seed=3,
        location_def_ids=["Ruins", "Ruins", "Ruins"],
    )
    unlocked = {
        state.cards[eid].copied_def_id
        for eid in state.players[0].deck + state.players[0].hand
        if state.cards[eid].def_id != "HighEvolutionary"
    }

    assert unlocked == {
        "EvolvedWasp",
        "EvolvedShocker",
        "EvolvedMistyKnight",
        "EvolvedCyclops",
        "EvolvedTheThing",
        "EvolvedHulk",
        "EvolvedAbomination",
    }
    hulk = next(
        eid
        for eid in state.players[0].deck + state.players[0].hand
        if state.cards[eid].def_id == "Hulk"
    )
    assert any(
        trigger["event"] == "end_of_turn"
        for trigger in state._spec_of(hulk).triggers
    )


def test_quicksand_blocks_the_next_bonus_energy_start() -> None:
    state = MatchState(seed=4)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    state.turn = 3
    quicksand = _place(state, "Quicksand", 0, 1)
    state.players[1].flags["energy_next_turn"] = 3

    run_effects(state, quicksand, "on_reveal", location=1, player=0)
    start_turn(state)

    assert state.turn == 4
    assert state.players[1].energy == 4
    assert state.players[1].max_energy == 4
    assert "energy_next_turn" not in state.players[1].flags
    assert "block_next_bonus_energy" not in state.players[1].flags


def test_collapsed_mine_fills_both_sides_and_skip_clears_only_own_rocks() -> None:
    state = MatchState(seed=5)
    state.locations = [
        LocationInPlay("CollapsedMine", revealed=True),
        LocationInPlay("Ruins", revealed=True),
        LocationInPlay("Ruins", revealed=True),
    ]
    state.turn = 2

    apply_location_reveal(state, 0)

    assert all(
        len(player.lanes[0]) == 4
        and all(state.cards[eid].def_id == "Rock" for eid in player.lanes[0])
        for player in state.players
    )
    state.players[0].cards_played_this_turn = 1

    resolve_turn(state)

    assert all(state.cards[eid].def_id == "Rock" for eid in state.players[0].lanes[0])
    assert not state.players[1].lanes[0]
    assert state.players[0].destroyed == []
    assert len(state.players[1].destroyed) == 4


def test_latveria_skips_turn_two_without_drawing() -> None:
    state = MatchState(seed=6)
    state.locations = [
        LocationInPlay("Ruins", revealed=True),
        LocationInPlay("Latveria"),
        LocationInPlay("Ruins", revealed=True),
    ]
    state.turn = 1
    for owner in range(2):
        card = state.new_card("Hulk", owner, "deck")
        state.players[owner].deck.append(card)

    start_turn(state)

    assert state.turn == 2
    assert state.players[0].hand == []
    assert state.players[1].hand == []
    assert state.players[0].flags["skip_turn"]
    assert state.players[1].flags["skip_turn"]


def test_miniaturized_lab_blocks_adding_cards_on_turns_three_to_five() -> None:
    state = MatchState(seed=7)
    state.locations = [
        LocationInPlay("MiniaturizedLab", revealed=True),
        LocationInPlay("Ruins", revealed=True),
        LocationInPlay("Ruins", revealed=True),
    ]
    card = state.new_card("Hulk", 0, "hand")
    state.players[0].hand.append(card)
    state.players[0].energy = 20

    for turn in (3, 4, 5):
        state.turn = turn
        assert not state.can_play(0, card, 0)

    state.turn = 6
    assert state.can_play(0, card, 0)


def test_quickdraw_repeats_on_reveal_only_for_recent_draws() -> None:
    state = MatchState(seed=8)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    state.turn = 4
    jane = _place(state, "JaneFosterFracturedFrontier", 0, 0)
    allies = [_place(state, "Hulk", 0, index % 3) for index in range(7)]
    state.cards[jane].drawn_turn = 3
    state.rng.sample = lambda values, count: list(values[:count])

    run_effects(state, jane, "on_reveal", location=0, player=0)
    assert sum(state.cards[eid].power_delta for eid in allies) == 4

    state.cards[jane].drawn_post_staging = True
    state.cards[jane].drawn_turn = 3
    run_effects(state, jane, "on_reveal", location=0, player=0)
    assert sum(state.cards[eid].power_delta for eid in allies) == 12


def test_quickdraw_psylocke_red_hulk_and_red_wolf_variants() -> None:
    psylocke_state = MatchState(seed=9)
    psylocke_state.locations = [
        LocationInPlay("Ruins", revealed=True) for _ in range(3)
    ]
    psylocke_state.turn = 4
    psylocke = _place(
        psylocke_state, "PsylockeFracturedFrontier", 0, 0
    )
    expensive = psylocke_state.new_card("Hulk", 0, "hand")
    cheap = psylocke_state.new_card("Wasp", 0, "hand")
    psylocke_state.players[0].hand.extend((expensive, cheap))
    psylocke_state.cards[psylocke].drawn_turn = 2

    run_effects(
        psylocke_state,
        psylocke,
        "on_reveal",
        location=0,
        player=0,
    )
    assert psylocke_state.cards[expensive].cost_delta == -1
    assert psylocke_state.cards[cheap].cost_delta == 0

    psylocke_state.cards[psylocke].drawn_post_staging = True
    psylocke_state.cards[psylocke].drawn_turn = 3
    run_effects(
        psylocke_state,
        psylocke,
        "on_reveal",
        location=0,
        player=0,
    )
    assert psylocke_state.cards[expensive].cost_delta == -2
    assert psylocke_state.cards[cheap].cost_delta == -1

    red_hulk_state = MatchState(seed=10)
    red_hulk_state.locations = [
        LocationInPlay("Ruins", revealed=True) for _ in range(3)
    ]
    red_hulk_state.turn = 4
    red_hulk = _place(
        red_hulk_state, "RedHulkFracturedFrontier", 0, 0
    )
    for _ in range(3):
        _place(red_hulk_state, "Hulk", 1, 0)
    run_effects(
        red_hulk_state,
        red_hulk,
        "on_reveal",
        location=0,
        player=0,
    )
    assert red_hulk_state.cards[red_hulk].power_delta == -3
    red_hulk_state.cards[red_hulk].drawn_turn = 4
    run_effects(
        red_hulk_state,
        red_hulk,
        "on_reveal",
        location=0,
        player=0,
    )
    assert red_hulk_state.cards[red_hulk].power_delta == 0

    red_wolf_state = MatchState(seed=11)
    red_wolf_state.locations = [
        LocationInPlay("Ruins", revealed=True) for _ in range(3)
    ]
    red_wolf_state.turn = 4
    red_wolf = _place(
        red_wolf_state, "RedWolfFracturedFrontier", 0, 0
    )
    first = red_wolf_state.new_card("Hulk", 0, "hand")
    second = red_wolf_state.new_card("Wasp", 0, "hand")
    red_wolf_state.players[0].hand.extend((first, second))
    run_effects(
        red_wolf_state,
        red_wolf,
        "on_reveal",
        location=0,
        player=0,
    )
    assert red_wolf_state.cards[red_wolf].power_delta == 2
    assert red_wolf_state.cards[first].power_delta == 0

    red_wolf_state.cards[red_wolf].drawn_turn = 4
    run_effects(
        red_wolf_state,
        red_wolf,
        "on_reveal",
        location=0,
        player=0,
    )
    assert red_wolf_state.cards[red_wolf].power_delta == 4
    assert red_wolf_state.cards[first].power_delta == 1
    assert red_wolf_state.cards[second].power_delta == 1


def test_fractured_frontier_thanos_loads_and_fires_each_infinity_shot() -> None:
    state = MatchState(seed=12)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    state.turn = 3
    thanos = _place(state, "ThanosFracturedFrontier", 0, 0)
    run_effects(state, thanos, "game_start", player=0)
    drawn_card = state.new_card("Hulk", 0, "deck")
    state.players[0].deck.append(drawn_card)
    state.flags["post_staging"] = True

    drawn = state.draw(0)[0]

    assert len(state.players[0].flags["loaded_infinity_shots"]) == 1
    assert state.is_quickdraw_active(drawn)

    ally = _place(state, "MistyKnight", 0, 0)
    enemy = _place(state, "Hulk", 1, 0)
    hand_card = state.new_card("Hulk", 0, "hand")
    state.players[0].hand.append(hand_card)
    state.players[0].flags["loaded_infinity_shots"] = [
        "MindShot",
        "PowerShot",
        "RealityShot",
        "SoulShot",
        "SpaceShot",
        "TimeShot",
    ]

    run_effects(state, thanos, "on_reveal", location=0, player=0)

    assert state.cards[thanos].power_delta == 4
    assert state.cards[thanos].flags["moveable_turn"] == 4
    assert state.cards[hand_card].cost_delta == -1
    assert state.cards[enemy].zone == "destroyed"
    assert any(
        state.cards[eid].def_id == "MistyKnight"
        and eid not in (thanos, ally)
        for eid in state.players[0].lanes[0]
    )
    assert [
        event["shot"]
        for event in state.log
        if event.get("event") == "infinity_shot_fired"
    ] == [
        "SpaceShot",
        "RealityShot",
        "TimeShot",
        "MindShot",
        "PowerShot",
        "SoulShot",
    ]
    assert state.players[0].flags["loaded_infinity_shots"] == []


def test_generated_token_cards_use_client_cost_power_and_effects() -> None:
    state = MatchState(seed=13)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    state.turn = 4
    target = _place(state, "Hulk", 0, 0)
    pizza = _place(state, "PizzaSlice", 0, 0)
    run_effects(state, pizza, "on_reveal", location=0, player=0)
    assert state.cards[target].power_delta == 1

    doom_guard = _place(state, "DoomGuard", 0, 1)
    run_effects(state, doom_guard, "on_reveal", location=1, player=0)
    assert any(
        state.cards[eid].def_id == "DrDoom"
        for eid in state.players[0].hand
    )

    djinn = _place(state, "Djinn", 0, 2)
    run_effects(state, djinn, "on_reveal", location=2, player=0)
    assert state.players[0].flags["energy_next_turn"] == 2


def test_generated_token_locations_add_released_client_objects() -> None:
    for definition, card_def_id, count in (
        ("MonsterIsland", "Monster", 1),
        ("SavageLand", "Raptor", 2),
        ("Shadowland", "Ninja", 1),
    ):
        state = MatchState(seed=14)
        state.locations = [
            LocationInPlay(definition),
            LocationInPlay("Ruins", revealed=True),
            LocationInPlay("Ruins", revealed=True),
        ]
        state.turn = 1
        apply_location_reveal(state, 0)
        assert all(
            len(player.lanes[0]) == count
            and all(
                state.cards[eid].def_id == card_def_id
                for eid in player.lanes[0]
            )
            for player in state.players
        )


def test_generated_token_locations_trigger_from_play_and_reveal() -> None:
    noor = MatchState(seed=15)
    noor.locations = [
        LocationInPlay("NoorDimension", revealed=True),
        LocationInPlay("Ruins", revealed=True),
        LocationInPlay("Ruins", revealed=True),
    ]
    noor.turn = 2
    noor.players[0].energy = 10
    card = noor.new_card("MistyKnight", 0, "hand")
    noor.players[0].hand.append(card)
    assert noor.play_card(0, card, 0)
    assert any(noor.cards[eid].def_id == "Djinn" for eid in noor.players[0].hand)

    munchie = MatchState(seed=16)
    munchie.locations = [
        LocationInPlay("Munchineworld", revealed=True),
        LocationInPlay("Ruins", revealed=True),
        LocationInPlay("Ruins", revealed=True),
    ]
    munchie.turn = 2
    munchie.players[0].energy = 10
    card = munchie.new_card("MistyKnight", 0, "hand")
    munchie.players[0].hand.append(card)
    assert munchie.play_card(0, card, 0)
    assert any(
        munchie.cards[eid].def_id == "Chimichanga"
        for eid in munchie.players[1].hand
    )

    taco = MatchState(seed=17)
    taco.locations = [
        LocationInPlay("TacoTruck"),
        LocationInPlay("Ruins", revealed=True),
        LocationInPlay("Ruins", revealed=True),
    ]
    taco.turn = 1
    apply_location_reveal(taco, 0)
    assert all(
        any(taco.cards[eid].def_id == "Chimichanga" for eid in player.hand)
        for player in taco.players
    )


def test_castle_doomstadt_adds_doom_guards_after_turn_three() -> None:
    state = MatchState(seed=18)
    state.locations = [
        LocationInPlay("CastleDoomstadt", revealed=True),
        LocationInPlay("Ruins", revealed=True),
        LocationInPlay("Ruins", revealed=True),
    ]
    state.turn = 3

    resolve_turn(state)

    assert all(
        any(
            state.cards[eid].def_id == "DoomGuard"
            for eid in player.lanes[0]
        )
        for player in state.players
    )


def test_los_diablos_sauce_spawns_taco_truck() -> None:
    state = MatchState(seed=19)
    state.locations = [
        LocationInPlay("LosDiablosSauce", revealed=True),
        LocationInPlay("Ruins", revealed=True),
        LocationInPlay("Ruins", revealed=True),
    ]
    state.turn = 3

    resolve_turn(state)

    assert sum(loc.def_id == "TacoTruck" for loc in state.locations) == 1


def test_klyntar_and_our_lady_merge_revealed_sides_into_symbiotes() -> None:
    klyntar = MatchState(seed=20)
    klyntar.locations = [
        LocationInPlay("Klyntar", revealed=True),
        LocationInPlay("Ruins", revealed=True),
        LocationInPlay("Ruins", revealed=True),
    ]
    klyntar.turn = 4
    for owner in range(2):
        for def_id in ("Hulk", "MistyKnight"):
            _place(klyntar, def_id, owner, 0)

    resolve_turn(klyntar)

    assert all(
        any(
            klyntar.cards[eid].def_id == "Symbiote"
            for eid in player.lanes[0]
        )
        for player in klyntar.players
    )

    lady = MatchState(seed=21)
    lady.locations = [
        LocationInPlay("OurLadyOfSaints", revealed=True),
        LocationInPlay("Ruins", revealed=True),
        LocationInPlay("Ruins", revealed=True),
    ]
    lady.turn = 3
    for owner in range(2):
        for _ in range(4):
            eid = lady.new_card("Hulk", owner, "board", location=0)
            lady.cards[eid].played_turn = lady.turn
            lady.players[owner].lanes[0].append(eid)
            lady.players[owner].plays_in_order.append(eid)

    resolve_turn(lady)

    assert all(
        len(player.lanes[0]) == 1
        and lady.cards[player.lanes[0][0]].def_id == "Symbiote"
        for player in lady.players
    )


def test_red_onslaught_uses_three_persistent_random_ongoing_abilities() -> None:
    state = MatchState(seed=22)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    red = _place(state, "RedOnslaught", 0, 0)
    state.rng.sample = lambda values, count: [
        "BlueMarvel",
        "CaptainAmerica",
        "KaZar",
    ][:count]

    run_effects(state, red, "on_reveal", location=0, player=0)

    assert state.cards[red].flags["random_ongoing_card_def_ids"] == [
        "BlueMarvel",
        "CaptainAmerica",
        "KaZar",
    ]
    copied_ops = {
        static.get("op") for static in state._spec_of(red).statics
    }
    assert {
        "aura_other_cards",
        "aura_ongoing_cards_here",
        "aura_filtered_cards",
    } <= copied_ops


def test_red_onslaught_samples_only_keyword_ongoing_cards() -> None:
    state = MatchState(seed=22)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    red = _place(state, "RedOnslaught", 0, 0)
    sampled: list[str] = []

    def sample(values: list[str], count: int) -> list[str]:
        sampled.extend(values)
        return values[:count]

    state.rng.sample = sample

    run_effects(state, red, "on_reveal", location=0, player=0)

    assert sampled
    assert "SirPercyBlackKnight" not in sampled
    assert "Nightcrawler" not in sampled
    assert all(
        state.registry.card(def_id).has_keyword("ongoing")
        for def_id in state.cards[red].flags["random_ongoing_card_def_ids"]
    )


def test_omniversal_presence_replaces_location_and_buffs_merlin() -> None:
    entity = CatalogEntity(
        def_id="OmniversalPresence",
        kind="card_token",
        name="Omniversal Presence",
        text=(
            "On Reveal: Replace this location with a new one and give "
            "Merlin +1 Power."
        ),
        released=True,
        ranked_legal=True,
        parent_def_ids=("Merlin",),
        cost=1,
        power=0,
        source_hash="test",
        description_language="en",
    )
    effects = _infer_effects(entity)
    registry = Registry.from_json(
        [
            {
                "card_def_id": "Merlin",
                "name": "Merlin",
                "cost": 2,
                "power": 2,
                "series": "5",
            },
            {
                "card_def_id": "OmniversalPresence",
                "name": "Omniversal Presence",
                "kind": "card_token",
                "cost": 1,
                "power": 0,
                "series": "Token",
                "triggers": effects["triggers"],
            },
        ],
        [
            {"def_id": "Ruins", "name": "Ruins"},
            {"def_id": "Wakanda", "name": "Wakanda"},
        ],
    )
    state = MatchState(seed=23, registry=registry)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    state.location_deck = ["Wakanda"]
    state.turn = 3
    merlin = _place(state, "Merlin", 0, 1)
    presence = _place(state, "OmniversalPresence", 0, 0)

    run_effects(state, presence, "on_reveal", location=0, player=0)

    assert state.cards[merlin].power_delta == 1
    assert state.locations[0].replaced_turn == state.turn


def test_luke_cage_protects_only_front_row_power_reductions() -> None:
    state = MatchState(seed=24)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    front = _place(state, "Hulk", 0, 0)
    _place(state, "MistyKnight", 0, 1)
    _place(state, "Wasp", 0, 1)
    back = _place(state, "Cyclops", 0, 1)
    _place(state, "LukeCage", 0, 2)

    assert not state.change_power(front, -3)
    assert state.cards[front].power_delta == 0
    assert state.card_power(front) == 12

    assert state.change_power(back, -3)
    assert state.card_power(back) == 1


def test_guardian_crew_sources_add_actual_crew_cards() -> None:
    state = MatchState(seed=25)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    major = _place(state, "MajorVictory", 0, 0)
    state.rng.sample = lambda values, count: ["Mantis", "Groot"][:count]

    run_effects(state, major, "on_reveal", location=0, player=0)

    assert [state.cards[eid].def_id for eid in state.players[0].hand] == [
        "Mantis",
        "Groot",
    ]

    milano = MatchState(seed=26)
    milano.locations = [
        LocationInPlay("Milano"),
        LocationInPlay("Ruins", revealed=True),
        LocationInPlay("Ruins", revealed=True),
    ]
    milano.turn = 1
    milano.rng.choice = lambda values: "RocketRaccoon"

    apply_location_reveal(milano, 0)

    assert all(
        [milano.cards[eid].def_id for eid in player.hand]
        == ["RocketRaccoon"]
        for player in milano.players
    )


def test_food_locations_add_the_correct_number_of_food_tokens() -> None:
    pizza = MatchState(seed=27)
    pizza.locations = [
        LocationInPlay("PizzaPlace"),
        LocationInPlay("Ruins", revealed=True),
        LocationInPlay("Ruins", revealed=True),
    ]
    pizza.turn = 1
    apply_location_reveal(pizza, 0)
    assert all(
        [pizza.cards[eid].def_id for eid in player.hand]
        == ["PizzaSlice", "PizzaSlice"]
        for player in pizza.players
    )

    grub = MatchState(seed=28)
    grub.locations = [
        LocationInPlay("TheGrubHub"),
        LocationInPlay("Ruins", revealed=True),
        LocationInPlay("Ruins", revealed=True),
    ]
    grub.turn = 1
    grub.rng.choice = lambda values: "DevilDinosaur"
    apply_location_reveal(grub, 0)
    assert all(
        [grub.cards[eid].def_id for eid in player.hand]
        == ["DevilDinosaur"]
        for player in grub.players
    )


def test_merlin_adds_a_random_incantation_at_start_of_turn() -> None:
    state = MatchState(seed=29)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    state.turn = 3
    merlin = _place(state, "Merlin", 0, 0)
    state.rng.choice = lambda values: "Polymorph"

    run_effects(state, merlin, "start_of_turn", location=0, player=0)

    assert [state.cards[eid].def_id for eid in state.players[0].hand] == [
        "Polymorph"
    ]


def test_otto_lab_pulls_one_enemy_hand_card_on_the_next_play() -> None:
    state = MatchState(seed=30)
    state.locations = [
        LocationInPlay("OttosLab", revealed=True),
        LocationInPlay("Ruins", revealed=True),
        LocationInPlay("Ruins", revealed=True),
    ]
    state.turn = 3
    state.players[0].energy = 10
    pulled = state.new_card("Hulk", 1, "hand")
    state.players[1].hand.append(pulled)
    played = state.new_card("MistyKnight", 0, "hand")
    state.players[0].hand.append(played)
    state.rng.choice = lambda values: pulled

    assert state.play_card(0, played, 0)

    assert state.cards[pulled].owner == 1
    assert state.cards[pulled].zone == "board"
    assert pulled in state.players[1].lanes[0]


def test_valley_of_the_baby_hand_destroys_and_snaps_to_revive() -> None:
    state = MatchState(seed=31)
    state.locations = [
        LocationInPlay("ValleyOfTheBabyHand", revealed=True),
        LocationInPlay("Ruins", revealed=True),
        LocationInPlay("Ruins", revealed=True),
    ]
    state.turn = 3
    state.players[0].energy = 10
    state.players[0].snapped_turns.append(3)
    revived = _place(state, "Hulk", 0, 1)
    assert state.destroy(revived)
    played = state.new_card("MistyKnight", 0, "hand")
    state.players[0].hand.append(played)
    state.rng.choice = lambda values: revived

    assert state.play_card(0, played, 0)

    assert state.cards[played].zone == "destroyed"
    assert state.cards[revived].zone == "board"
    assert state.cards[revived].location == 0


def test_techno_organic_virus_infects_allies_and_copies_itself() -> None:
    state = MatchState(seed=32)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    virus = _place(state, "TechnoOrganicVirus", 0, 0)
    first = _place(state, "Hulk", 0, 0)
    second = _place(state, "Cyclops", 0, 0)

    run_effects(state, virus, "on_reveal", location=0, player=0)

    assert state.cards[first].copied_def_id == "TechnoOrganicVirusInfection"
    assert state.cards[second].copied_def_id == "TechnoOrganicVirusInfection"
    assert any(
        state.cards[eid].def_id == "TechnoOrganicVirus"
        for eid in state.players[0].hand
    )


def test_spider_man_noir_moves_a_buffed_top_character_when_costs_match() -> None:
    state = MatchState(seed=33)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    noir = _place(state, "SpiderManNoir", 0, 0)
    _place(state, "Abomination", 0, 0)
    _place(state, "Cyclops", 0, 0)
    top = state.new_card("Hulk", 0, "deck")
    state.players[0].deck.extend((top, state.new_card("Wasp", 0, "deck")))

    run_effects(state, noir, "on_reveal", location=0, player=0)

    assert state.cards[top].zone == "board"
    assert state.cards[top].location == 0
    assert state.card_power(top) == 8


def test_stardust_blocks_effect_additions_but_not_playing_or_moving() -> None:
    state = MatchState(seed=34)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    stardust = _place(state, "Stardust", 0, 0)
    run_effects_list(
        state,
        stardust,
        [{"op": "add_named_to_location", "card_def_id": "Rock", "location": 1}],
        location=0,
        player=0,
    )
    assert state.players[0].lanes[1] == []

    mover = _place(state, "Hulk", 0, 2)
    assert state.move_card(mover, 1)

    played = state.new_card("MistyKnight", 0, "hand")
    state.players[0].hand.append(played)
    state.players[0].energy = 10
    assert state.play_card(0, played, 1)


def test_prowler_adds_two_distinct_free_tools_after_a_move() -> None:
    state = MatchState(seed=35)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    prowler = _place(state, "Prowler", 0, 0)
    state.players[0].moved_last_turn = True
    state.rng.sample = lambda values, count: [
        "FlightHarness",
        "RemoteMines",
    ]

    run_effects(state, prowler, "on_reveal", location=0, player=0)

    assert [state.cards[eid].def_id for eid in state.players[0].hand] == [
        "FlightHarness",
        "RemoteMines",
    ]
    assert all(
        state.cost_of(eid) == 0 for eid in state.players[0].hand
    )


def test_vampire_deacon_frost_transforms_after_three_power_steals() -> None:
    state = MatchState(seed=36)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    vampire = _place(state, "VampireDeaconFrost", 0, 0)
    for _ in range(3):
        thief = _place(state, "MistyKnight", 0, 1)
        state.cards[thief].flags["stolen_power_total"] = 1

    state.resolve_objectives()

    assert state.cards[vampire].def_id == "CrimsonBehemoth"


def test_dormammu_summoning_ritual_chain() -> None:
    state = new_match(
        ["Dormammu", *(["MistyKnight"] * 11)],
        ["Hulk"],
        seed=37,
        location_def_ids=["Ruins", "Ruins", "Ruins"],
    )
    dormammu = state.players[0].flags["dormammu_eid"]
    assert state.cards[dormammu].zone == "removed"
    ritual1 = next(
        eid
        for eid in state.players[0].hand
        if state.cards[eid].def_id == "SummoningRitual01Dormammu"
    )
    sacrificed = state.new_card("Hulk", 0, "destroyed")
    state.players[0].destroyed.append(sacrificed)
    ritual1 = _move_to_board(state, ritual1, 0, 0)

    run_effects(state, ritual1, "on_reveal", location=0, player=0)
    assert state.cards[dormammu].power_delta == 12
    ritual2 = next(
        eid
        for eid in state.players[0].hand
        if state.cards[eid].def_id == "SummoningRitual02Dormammu"
    )

    victim = _place(state, "Abomination", 1, 0)
    ritual2 = _move_to_board(state, ritual2, 0, 0)
    run_effects(state, ritual2, "on_reveal", location=0, player=0)
    assert state.cards[victim].power_delta == -1
    assert state.cards[dormammu].power_delta == 13
    ritual3 = next(
        eid
        for eid in state.players[0].hand
        if state.cards[eid].def_id == "SummoningRitual03Dormammu"
    )

    _place(state, "Cyclops", 0, 0)
    _place(state, "Wasp", 0, 0)
    ritual3 = _move_to_board(state, ritual3, 0, 0)
    run_effects(state, ritual3, "on_reveal", location=0, player=0)
    assert state.cards[dormammu].zone == "board"
    assert state.cards[dormammu].location == 0


def test_agatha_and_ego_make_autoplay_the_only_legal_choice() -> None:
    agatha_env = SnapEnv(
        MatchConfig(
            deck0=("AgathaHarkness",) + ("MistyKnight",) * 11,
            deck1=("Hulk",) * 12,
            location_def_ids=("Ruins", "Ruins", "Ruins"),
        )
    )
    agatha_env.reset(seed=38)
    state = agatha_env._require_state()
    state.turn = 2
    actions = agatha_env.legal_actions()
    assert len(actions) == 1
    assert actions[0].type is ActionType.PLAY

    ego_env = SnapEnv(
        MatchConfig(
            deck0=("MistyKnight",) * 12,
            deck1=("MistyKnight",) * 12,
            location_def_ids=("Ego", "Ruins", "Ruins"),
        )
    )
    ego_env.reset(seed=39)
    ego_state = ego_env._require_state()
    assert len(ego_env.legal_actions()) == 1
    assert ego_env.legal_actions()[0].type is ActionType.PLAY


def test_citadel_requires_both_retreats_in_the_same_turn() -> None:
    env = SnapEnv(
        MatchConfig(
            deck0=("Hulk",) * 12,
            deck1=("Hulk",) * 12,
            location_def_ids=(
                "CitadelattheEndofTime",
                "Ruins",
                "Ruins",
            ),
        )
    )
    env.reset(seed=40)
    state = env._require_state()
    assert Action.retreat() in env.legal_actions()

    first = env.step(Action.retreat())
    assert not first.done
    assert state.retreat_player == 0

    second = env.step(Action.retreat())
    assert second.done
    assert state.flags["both_players_win"]
    assert state.winner is None


def test_herbie_exposes_one_dynamic_activate_program_until_used() -> None:
    state = MatchState(seed=41)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    herbie = _place(state, "Herbie", 0, 0)
    state.rng.randrange = lambda start, stop: 4

    run_effects(state, herbie, "on_reveal", location=0, player=0)
    assert state.can_activate(0, herbie)

    assert state.activate_card(0, herbie)
    assert state.card_power(herbie) == 6
    assert not state.can_activate(0, herbie)


def test_kang_game_start_replaces_himself_with_four_copied_kangs() -> None:
    state = new_match(
        ["Kang", *(["Hulk"] * 11)],
        ["Hulk"],
        seed=42,
        location_def_ids=["Ruins", "Ruins", "Ruins"],
    )
    kangs = [
        eid
        for eid in state.players[0].hand + state.players[0].deck
        if state.cards[eid].def_id == "Kang"
    ]

    assert len(kangs) == 4
    assert all(
        state.cards[eid].copied_def_id is not None for eid in kangs
    )


def test_zombie_galacti_transforms_six_chosen_deck_characters() -> None:
    state = new_match(
        ["ZombieGalacti", *(["Hulk"] * 11)],
        ["Hulk"],
        seed=43,
        location_def_ids=["Ruins", "Ruins", "Ruins"],
    )
    zombie = next(
        eid
        for eid in state.players[0].hand + state.players[0].deck
        if state.cards[eid].def_id == "ZombieGalacti"
    )
    selected = state.cards[zombie].flags["zombie_selected_eids"]
    assert len(selected) == 6
    _move_to_board(state, zombie, 0, 0)

    run_effects(state, zombie, "on_reveal", location=0, player=0)

    assert all(state.cards[eid].def_id == "ZombieGalacti" for eid in selected)


def test_sinister_six_merges_the_first_six_drawn_characters_after_play() -> None:
    state = new_match(
        ["SinisterSix", *(["Hulk"] * 11)],
        ["Hulk"],
        seed=46,
        location_def_ids=["Ruins", "Ruins", "Ruins"],
    )
    source = state.players[0].flags["sinister_six_source_eid"]
    state.draw(0, 2)
    evil = list(state.players[0].flags["sinister_evil_eids"])
    assert len(evil) == 6

    for index, eid in enumerate(evil):
        state.players[0].energy = 10
        assert state.play_card(0, eid, index % 3)

    assert state.cards[source].zone == "board"
    assert state.cards[source].location == 2
    assert all(state.cards[eid].zone == "merged" for eid in evil)


def test_rama_tut_uses_three_old_on_reveal_abilities() -> None:
    registry = Registry.from_json(
        [
            {
                "card_def_id": "RamaTut",
                "name": "Rama-Tut",
                "cost": 4,
                "power": 5,
                "series": "5",
                "text": "On Reveal: Use old abilities.",
                "triggers": [
                    {
                        "event": "on_reveal",
                        "effects": [
                            {
                                "op": "rama_tut_use_past_on_reveals",
                                "count": 3,
                                "released_before": 200,
                            }
                        ],
                    }
                ],
            },
            *[
                {
                    "card_def_id": f"OldCard{index}",
                    "name": f"Old Card {index}",
                    "cost": 1,
                    "power": 1,
                    "series": "1",
                    "text": "On Reveal: +1 Power.",
                    "release_timestamps": [100],
                    "triggers": [
                        {
                            "event": "on_reveal",
                            "effects": [
                                {
                                    "op": "modify_power",
                                    "target": "self",
                                    "amount": 1,
                                }
                            ],
                        }
                    ],
                }
                for index in range(3)
            ],
            {
                "card_def_id": "NewCard",
                "name": "New Card",
                "cost": 1,
                "power": 1,
                "series": "5",
                "text": "On Reveal: +10 Power.",
                "release_timestamps": [300],
                "triggers": [
                    {
                        "event": "on_reveal",
                        "effects": [
                            {
                                "op": "modify_power",
                                "target": "self",
                                "amount": 10,
                            }
                        ],
                    }
                ],
            },
        ],
        [{"def_id": "Ruins", "name": "Ruins"}],
    )
    state = MatchState(seed=47, registry=registry)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    rama = _place(state, "RamaTut", 0, 0)
    state.rng.sample = lambda values, count: values[:count]

    run_effects(state, rama, "on_reveal", location=0, player=0)

    assert state.cards[rama].power_delta == 3


def test_classic_named_and_filtered_on_reveal_cards_use_real_targets() -> None:
    def fresh() -> MatchState:
        state = MatchState(seed=48)
        state.locations = [
            LocationInPlay("Ruins", revealed=True) for _ in range(3)
        ]
        return state

    chavez_state = fresh()
    chavez = _place(chavez_state, "AmericaChavez", 0, 0)
    top = chavez_state.new_card("Hulk", 0, "deck")
    chavez_state.players[0].deck.append(top)
    run_effects(chavez_state, chavez, "on_reveal", location=0, player=0)
    assert chavez_state.cards[top].power_delta == 3

    okoye_state = fresh()
    okoye = _place(okoye_state, "Okoye", 0, 0)
    deck_cards = [
        okoye_state.new_card("Hulk", 0, "deck"),
        okoye_state.new_card("Cyclops", 0, "deck"),
    ]
    okoye_state.players[0].deck.extend(deck_cards)
    run_effects(okoye_state, okoye, "on_reveal", location=0, player=0)
    assert all(okoye_state.cards[eid].power_delta == 1 for eid in deck_cards)

    phastos_state = fresh()
    phastos = _place(phastos_state, "Phastos", 0, 0)
    first = phastos_state.new_card("Hulk", 0, "deck")
    second = phastos_state.new_card("Cyclops", 0, "deck")
    phastos_state.players[0].deck.extend((first, second))
    choices = iter((0, 1))
    phastos_state.rng.randrange = lambda stop: next(choices)
    run_effects(phastos_state, phastos, "on_reveal", location=0, player=0)
    assert phastos_state.cards[first].cost_delta == -1
    assert phastos_state.cards[second].power_delta == 2

    surfer_state = fresh()
    surfer = _place(surfer_state, "SilverSurfer", 0, 0)
    three_cost = _place(surfer_state, "Cyclops", 0, 0)
    expensive = _place(surfer_state, "Hulk", 0, 0)
    run_effects(surfer_state, surfer, "on_reveal", location=0, player=0)
    assert surfer_state.cards[three_cost].power_delta == 2
    assert surfer_state.cards[expensive].power_delta == 0

    spectrum_state = fresh()
    spectrum = _place(spectrum_state, "Spectrum", 0, 0)
    ongoing = _place(spectrum_state, "Armor", 0, 0)
    ordinary = _place(spectrum_state, "Hulk", 0, 0)
    run_effects(spectrum_state, spectrum, "on_reveal", location=0, player=0)
    assert spectrum_state.cards[ongoing].power_delta == 2
    assert spectrum_state.cards[ordinary].power_delta == 0

    triton_state = fresh()
    triton = _place(triton_state, "Triton", 0, 0)
    previous_zero = _place(triton_state, "Hulk", 0, 1)
    previous_one = _place(triton_state, "Cyclops", 1, 2)
    triton_state.players[0].flags[
        "previous_last_character_played"
    ] = previous_zero
    triton_state.players[1].flags[
        "previous_last_character_played"
    ] = previous_one
    run_effects(triton_state, triton, "on_reveal", location=0, player=0)
    assert triton_state.cards[previous_zero].power_delta == 3
    assert triton_state.cards[previous_one].power_delta == 3


def test_nico_arms_her_spell_for_the_next_card_played() -> None:
    state = MatchState(seed=44)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    state.turn = 3
    nico = _place(state, "NicoMinoru", 0, 0)
    state.rng.randrange = lambda start, stop: 4
    run_effects(state, nico, "on_reveal", location=0, player=0)
    next_card = state.new_card("MistyKnight", 0, "hand")
    state.players[0].hand.append(next_card)
    state.players[0].energy = 10

    assert state.play_card(0, next_card, 1)

    assert state.cards[next_card].power_delta == 2


def test_nico_spell_is_visible_in_hand_and_rotates_each_turn() -> None:
    state = MatchState(seed=44)
    nico = state.new_card("NicoMinoru", 0, "hand")
    state.players[0].hand.append(nico)
    rolls = iter((1, 2))
    state.rng.randrange = lambda start, stop: next(rolls)
    state.turn = 3

    state.refresh_nico_spells(0)
    first = state.players[0].flags["nico_hand_spells"][nico]

    state.turn = 4
    state.refresh_nico_spells(0)
    second = state.players[0].flags["nico_hand_spells"][nico]

    assert first == 1
    assert second == 2


def test_scarlet_witch_adds_a_random_zero_cost_skill_for_the_turn() -> None:
    state = MatchState(seed=45)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    state.turn = 3
    scarlet = _place(state, "ScarletWitchQueenOfChaos", 0, 0)
    state.rng.choice = lambda values: "TechnoOrganicVirus"

    run_effects(state, scarlet, "start_of_turn", location=0, player=0)

    skill = state.players[0].hand[0]
    assert state.cards[skill].def_id == "TechnoOrganicVirus"
    assert state.cost_of(skill) == 0
    state.turn += 1
    assert state.cost_of(skill) == 2
