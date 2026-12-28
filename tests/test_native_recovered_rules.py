from snapbot.catalog.compiler import _infer_effects
from snapbot.catalog import CatalogStore
from snapbot.catalog.snapcomplete import CatalogEntity
from snapbot.cards import Registry
from snapbot.engine.env import MatchConfig, SnapEnv
from snapbot.engine.effects import run_effects, run_effects_list, triggered_sources
from snapbot.engine.rules import new_match, resolve_turn, start_turn
from snapbot.engine.state import LocationInPlay, MatchState
from snapbot.paths import DATA_DIR
from snapbot.types import Action


def _entity(text: str) -> CatalogEntity:
    return CatalogEntity(
        def_id="Aero",
        kind="card",
        name="Aero",
        text=text,
        released=True,
        ranked_legal=True,
        parent_def_ids=(),
        cost=5,
        power=9,
        source_hash="test",
        description_language="en",
    )


def test_aero_compiler_uses_client_observed_last_played_target() -> None:
    effects = _infer_effects(
        _entity("On Reveal: The last card your opponent played moves to this location.")
    )

    assert effects == {
        "triggers": [
            {
                "event": "on_reveal",
                "effects": [{"op": "move_last_opponent_played_here"}],
            }
        ]
    }


def _state_with_aero() -> tuple[MatchState, int]:
    return _state_with_card("Aero", location=1)


def _state_with_card(
    def_id: str,
    *,
    location: int = 0,
    registry: Registry | None = None,
) -> tuple[MatchState, int]:
    state = (
        MatchState(seed=7)
        if registry is None
        else MatchState(seed=7, registry=registry)
    )
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    state.turn = 4
    eid = state.new_card(def_id, 0, "board", location=location)
    state.cards[eid].revealed = True
    state.players[0].lanes[location].append(eid)
    return state, eid


def test_peni_parker_adds_spdr_and_merges_for_energy_and_moveable() -> None:
    effects = _infer_effects(
        _entity(
            "On Reveal: Add SP//dr to your hand. When this merges, you get "
            "+1 Energy next turn."
        )
    )
    assert effects["triggers"] == [
        {
            "event": "on_reveal",
            "effects": [{"op": "add_to_hand", "card_def_id": "SPdr"}],
        },
        {
            "event": "on_card_merged",
            "effects": [{"op": "gain_energy_next_turn", "amount": 1}],
        },
    ]

    state = MatchState(seed=7)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    state.turn = 3
    peni = state.new_card("PeniParker", 0, "hand")
    state.players[0].hand.append(peni)
    state.players[0].energy = 10
    assert state.play_card(0, peni, 0)
    resolve_turn(state)
    assert any(
        state.cards[eid].def_id == "SPdr"
        for eid in state.players[0].hand
    )

    merge_state, target = _state_with_card("PeniParker")
    spdr = merge_state.new_card("SPdr", 0, "board", location=0)
    merge_state.cards[spdr].revealed = True
    merge_state.players[0].lanes[0].append(spdr)
    run_effects(merge_state, spdr, "on_reveal", location=0, player=0)

    assert merge_state.cards[spdr].zone == "merged"
    assert merge_state.card_power(target) == 8
    assert merge_state.players[0].flags["energy_next_turn"] == 1
    assert (
        merge_state.cards[target].flags["moveable_turn"]
        == merge_state.turn + 1
    )


def test_phoenix_force_revives_destroyed_card_and_grants_permanent_moveable() -> None:
    effects = _infer_effects(
        _entity(
            "On Reveal: Revive one of your destroyed cards and merge this "
            "into it. It gains Moveable ."
        )
    )
    assert effects == {
        "triggers": [
            {
                "event": "on_reveal",
                "effects": [
                    {"op": "phoenix_revive_random_destroyed_and_merge"}
                ],
            }
        ]
    }

    state, phoenix = _state_with_card("ThePhoenixForce")
    doomed = state.new_card("Hulk", 0, "board", location=1)
    state.cards[doomed].revealed = True
    state.players[0].lanes[1].append(doomed)
    assert state.destroy(doomed)

    run_effects(state, phoenix, "on_reveal", location=0, player=0)

    assert state.cards[phoenix].zone == "merged"
    assert state.cards[doomed].zone == "board"
    assert state.cards[doomed].location == 0
    assert state.card_power(doomed) == 17
    assert state.cards[doomed].flags["permanent_moveable"]
    assert state.movable_limit(doomed) >= 1


def test_strange_supreme_merges_created_card_and_gains_from_merge() -> None:
    effects = _infer_effects(
        _entity(
            "Gains +2 Power from merging. End of Turn: Merge one of your "
            "created cards into this."
        )
    )
    assert effects["triggers"] == [
        {
            "event": "on_card_merged",
            "effects": [
                {"op": "strange_supreme_buff_from_merge", "amount": 2}
            ],
        },
        {
            "event": "end_of_turn",
            "effects": [{"op": "merge_random_created_card_into_self"}],
        },
    ]

    state, strange = _state_with_card("StrangeSupreme")
    created = state.new_card("Squirrel", 0, "board", location=0, created=True)
    state.cards[created].revealed = True
    state.players[0].lanes[0].append(created)

    run_effects(state, strange, "end_of_turn", location=0, player=0)

    assert state.cards[created].zone == "merged"
    assert "Squirrel" in state.cards[strange].flags["merged_cards"]
    assert state.card_power(strange) == 5


def test_surge_repeats_after_the_buffed_top_deck_card_is_played() -> None:
    effects = _infer_effects(
        _entity(
            "On Reveal: Give the top card of your deck -1 Cost and +1 "
            "Power. After you play it, repeat this ability."
        )
    )
    assert effects["triggers"] == [
        {
            "event": "on_reveal",
            "effects": [{"op": "surge_buff_top_deck_card"}],
        },
        {
            "event": "after_card_resolved",
            "effects": [{"op": "surge_retrigger_if_target_resolved"}],
        },
    ]

    state, surge = _state_with_card("Surge")
    first = state.new_card("Hulk", 0, "deck")
    second = state.new_card("MistyKnight", 0, "deck")
    state.players[0].deck.extend((first, second))
    run_effects(state, surge, "on_reveal", location=0, player=0)

    assert state.cost_of(first) == 5
    assert state._spec_of(first).power + state.cards[first].power_delta == 13

    state.players[0].deck.remove(first)
    first_card = state.cards[first]
    first_card.zone = "board"
    first_card.location = 1
    first_card.played_turn = state.turn
    first_card.revealed = True
    state.players[0].lanes[1].append(first)
    state.fire_trigger(
        "after_card_resolved",
        card=first,
        location=1,
        player=0,
    )

    assert state.cost_of(second) == 0
    assert state._spec_of(second).power + state.cards[second].power_delta == 3


def test_pixie_shuffles_only_base_costs_of_cards_started_in_deck() -> None:
    effects = _infer_effects(
        _entity(
            "On Reveal: Shuffle the base Costs of all cards in your deck "
            "that started there."
        )
    )
    assert effects == {
        "triggers": [
            {
                "event": "on_reveal",
                "effects": [
                    {"op": "shuffle_started_in_deck_base_costs"}
                ],
            }
        ]
    }

    state, pixie = _state_with_card("Pixie")
    hulk = state.new_card("Hulk", 0, "deck")
    misty = state.new_card("MistyKnight", 0, "deck")
    generated = state.new_card("Cyclops", 0, "deck", created=True)
    for eid in (hulk, misty):
        state.cards[eid].started_in_deck = True
    state.players[0].deck.extend((hulk, misty, generated))
    state.rng.shuffle = lambda values: values.reverse()

    run_effects(state, pixie, "on_reveal", location=0, player=0)

    assert state.cost_of(hulk) == 1
    assert state.cost_of(misty) == 6
    assert state.cost_of(generated) == 3
    assert "base_cost_override" not in state.cards[generated].flags


def test_mole_man_banishes_top_card_and_sets_rocks_to_its_cost() -> None:
    effects = _infer_effects(
        _entity(
            "On Reveal: Banish the top card of your deck. Add 2 Rocks to "
            "your hand. Set their Power to the banished card’s Cost."
        )
    )
    assert effects == {
        "triggers": [
            {
                "event": "on_reveal",
                "effects": [{"op": "mole_man_banish_top_and_create_rocks"}],
            }
        ]
    }

    state, mole_man = _state_with_card("MoleMan")
    top = state.new_card("Hulk", 0, "deck")
    state.players[0].deck.append(top)

    run_effects(state, mole_man, "on_reveal", location=0, player=0)

    assert state.cards[top].zone == "banished"
    rocks = [
        eid
        for eid in state.players[0].hand
        if state.cards[eid].def_id == "Rock"
    ]
    assert len(rocks) == 2
    assert all(
        state.cards[eid].flags["base_power_override"] == 6 for eid in rocks
    )


def test_doctor_octopus_moves_leftmost_hand_to_deck_and_buffs_both() -> None:
    effects = _infer_effects(
        _entity(
            "On Reveal: Put your leftmost card in hand on top of your deck "
            "to get a random character. Give both +3 Power."
        )
    )
    assert effects["triggers"][0]["effects"] == [
        {
            "op": (
                "doctor_octopus_leftmost_hand_to_deck_random_character_"
                "buff_both"
            ),
            "amount": 3,
        }
    ]

    state, doctor = _state_with_card("DoctorOctopusFracturedFrontier")
    moved = state.new_card("Hulk", 0, "hand")
    state.players[0].hand.append(moved)
    state.rng.choice = lambda values: next(
        spec for spec in values if spec.card_def_id == "MistyKnight"
    )

    run_effects(state, doctor, "on_reveal", location=0, player=0)

    assert state.cards[moved].zone == "deck"
    assert state.players[0].deck[0] == moved
    assert state.cards[moved].power_delta == 3
    created = state.players[0].hand[0]
    assert state.cards[created].def_id == "MistyKnight"
    assert state.cards[created].power_delta == 3


def test_zombie_black_cat_discards_matching_card_and_jumps_to_fewest() -> None:
    effects = _infer_effects(
        _entity(
            "When Discarded: Discard another When Discarded card. Jump to "
            "your location with the fewest cards."
        )
    )
    assert effects["triggers"][0]["effects"] == [
        {
            "op": (
                "zombie_black_cat_discard_another_and_jump_to_fewest"
            )
        }
    ]

    state = MatchState(seed=7)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    state.turn = 3
    source = state.new_card("ZombieBlackCat", 0, "hand")
    other = state.new_card("Helicarrier", 0, "hand")
    state.players[0].hand.extend((source, other))
    for location, count in enumerate((1, 0, 2)):
        for _ in range(count):
            filler = state.new_card("Rock", 0, "board", location=location)
            state.cards[filler].revealed = True
            state.players[0].lanes[location].append(filler)

    assert state.discard(source)

    assert state.cards[other].zone == "discard"
    assert state.cards[source].zone == "board"
    assert state.cards[source].location == 1


def test_drax_buffs_against_greater_played_power_and_moves_when_winning() -> None:
    effects = _infer_effects(
        _entity(
            "End of Turn: +3 Power if your opponent played a card with "
            "greater Power this turn. Move to that card if you'd be winning "
            "its location."
        )
    )
    assert effects["triggers"][0]["event"] == "end_of_turn"
    assert effects["triggers"][0]["effects"] == [
        {"op": "drax_buff_and_move_to_greater_power", "amount": 3}
    ]

    state, drax = _state_with_card("DraxAvatarOfLife", location=0)
    ally = state.new_card("Hulk", 0, "board", location=1)
    enemy = state.new_card("Hulk", 1, "board", location=1)
    for eid in (ally, enemy):
        state.cards[eid].revealed = True
        state.players[state.cards[eid].owner].lanes[1].append(eid)
    state.cards[enemy].played_turn = state.turn
    state.players[1].plays_in_order.append(enemy)

    run_effects(state, drax, "end_of_turn", location=0, player=0)

    assert state.cards[drax].location == 1
    assert state.card_power(drax) == 6


def test_loki_replaces_deck_with_opponent_starting_deck_at_minus_one_cost() -> None:
    effects = _infer_effects(
        _entity(
            "On Reveal: Replace your deck with your opponent's starting "
            "deck. Give those cards -1 Cost."
        )
    )
    assert effects["triggers"][0]["effects"] == [
        {"op": "replace_deck_with_opponent_starting_deck_minus_one"}
    ]

    state, loki = _state_with_card("Loki")
    old = state.new_card("Rock", 0, "deck")
    state.players[0].deck.append(old)
    state.players[1].flags["starting_deck_def_ids"] = [
        "Hulk",
        "MistyKnight",
    ]

    run_effects(state, loki, "on_reveal", location=0, player=0)

    assert state.cards[old].zone == "banished"
    assert sorted(
        state.cards[eid].def_id for eid in state.players[0].deck
    ) == ["Hulk", "MistyKnight"]
    assert all(state.cost_of(eid) == state._spec_of(eid).cost - 1 for eid in state.players[0].deck)


def test_superior_iron_man_doubles_cost_reductions_and_power_increases() -> None:
    effects = _infer_effects(
        _entity(
            "Double Cost reductions to this. Ongoing: Double Power "
            "increases to this."
        )
    )
    assert effects == {
        "statics": [
            {"op": "double_self_cost_reductions"},
            {"op": "double_self_power_increases"},
        ]
    }

    state = MatchState(seed=7)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    hand_card = state.new_card("SuperiorIronMan", 0, "hand")
    state.players[0].hand.append(hand_card)
    state.cards[hand_card].cost_delta = -2
    assert state.cost_of(hand_card) == 1

    board_card = state.new_card("SuperiorIronMan", 0, "board", location=0)
    state.cards[board_card].revealed = True
    state.cards[board_card].power_delta = 2
    state.players[0].lanes[0].append(board_card)
    state.invalidate_power()
    assert state.card_power(board_card) == 12


def test_aurora_buffs_each_owner_card_ability_type_once_per_location() -> None:
    effects = _infer_effects(
        _entity(
            "On Reveal: Give one of your other On Reveal cards at each "
            "location +2 Power. Repeat for Ongoing , Activate , and End of "
            "Turn ."
        )
    )
    assert effects["triggers"][0]["effects"] == [
        {"op": "aurora_buff_each_ability_type_here", "amount": 2}
    ]

    state, aurora = _state_with_card("Aurora")
    targets = []
    for def_id in ("WhiteTiger", "IronMan", "Hellcow", "BlackCat"):
        eid = state.new_card(def_id, 0, "board", location=0)
        state.cards[eid].revealed = True
        state.players[0].lanes[0].append(eid)
        targets.append(eid)

    run_effects(state, aurora, "on_reveal", location=0, player=0)

    assert all(state.cards[eid].power_delta == 2 for eid in targets)


def test_collector_buffs_for_hand_entries_but_not_draws_from_deck() -> None:
    effects = _infer_effects(
        _entity(
            "When a card enters your hand from anywhere (except your deck) "
            ", +1 Power."
        )
    )
    assert effects["triggers"] == [
        {
            "event": "card_entered_hand",
            "effects": [
                {"op": "modify_power", "target": "self", "amount": 1}
            ],
        }
    ]

    state, collector = _state_with_card("TheCollector")
    run_effects_list(
        state,
        collector,
        [{"op": "add_to_hand", "card_def_id": "SPdr"}],
        event="test_add",
        location=0,
        player=0,
    )
    assert state.cards[collector].power_delta == 1

    deck_card = state.new_card("Hulk", 0, "deck")
    state.players[0].deck.append(deck_card)
    state.draw(0)
    assert state.cards[collector].power_delta == 1

    moved = state.new_card("Cyclops", 0, "board", location=0)
    state.cards[moved].revealed = True
    state.players[0].lanes[0].append(moved)
    run_effects_list(
        state,
        moved,
        [{"op": "return_to_hand", "target": "self"}],
        event="test_return",
        location=0,
        player=0,
    )
    assert state.cards[collector].power_delta == 2


def test_galactus_first_steps_tracks_next_character_and_buffs_when_winning() -> None:
    effects = _infer_effects(
        _entity(
            "My Herald is the next character I see you play. End of Turn: "
            "+2 Power if you're winning my Herald's location. (if in hand "
            "or in play)"
        )
    )
    assert [trigger["event"] for trigger in effects["triggers"]] == [
        "pre_card_resolved",
        "end_of_turn",
    ]

    state, galactus = _state_with_card("GalactusFirstSteps")
    state.cards[galactus].flags.pop("herald_eid", None)
    herald = state.new_card("Cyclops", 0, "board", location=1)
    state.cards[herald].revealed = True
    state.players[0].lanes[1].append(herald)

    state.fire_trigger(
        "pre_card_resolved",
        card=herald,
        location=1,
        player=0,
    )
    assert state.cards[galactus].flags["herald_eid"] == herald

    run_effects(state, galactus, "end_of_turn", location=0, player=0)
    assert state.cards[galactus].power_delta == 2


def test_punisher_war_machine_marks_empty_location_then_gains_max_energy() -> None:
    effects = _infer_effects(
        _entity(
            "When drawn, mark one of your empty locations. Objective: Win "
            "that location ➤ +1 Max Energy."
        )
    )
    assert [trigger["event"] for trigger in effects["triggers"]] == [
        "on_self_drawn",
        "objective",
    ]

    state = MatchState(seed=7)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    punisher = state.new_card("PunisherWarMachine", 0, "deck")
    state.players[0].deck.append(punisher)
    assert state.draw(0) == [punisher]
    marked = state.cards[punisher].flags["marked_location"]

    ally = state.new_card("Hulk", 0, "board", location=marked)
    state.cards[ally].revealed = True
    state.players[0].lanes[marked].append(ally)
    state.resolve_objectives()

    assert state.players[0].max_energy == 1
    assert state.cards[punisher].flags["objective_done"]


def test_shang_chi_starts_with_ten_rings_and_upgrades_all_copies() -> None:
    effects = _infer_effects(
        _entity(
            "Game Start: The Ten Rings starts in your hand. On Reveal: "
            "Unlock their potential."
        )
    )
    assert [trigger["event"] for trigger in effects["triggers"]] == [
        "game_start",
        "on_reveal",
    ]

    state = MatchState(seed=7)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    shang = state.new_card("ShangChiMasterOfTheRings", 0, "deck")
    state.players[0].deck.append(shang)
    run_effects(state, shang, "game_start", player=0)
    rings = [
        eid
        for eid in state.players[0].hand
        if state.cards[eid].def_id == "TenRings"
    ]
    assert len(rings) == 1

    deck_rings = state.new_card("TenRings", 0, "deck", created=True)
    state.players[0].deck.append(deck_rings)
    run_effects(state, shang, "on_reveal", location=0, player=0)
    assert state.cards[rings[0]].def_id == "TenRingsUpgrade"
    assert state.cards[deck_rings].def_id == "TenRingsUpgrade"


def test_empowered_family_reacts_once_to_permanent_power_increases() -> None:
    clea = MatchState(seed=7)
    clea.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    clea_card = clea.new_card("Clea", 0, "hand")
    clea.players[0].hand.append(clea_card)
    run_effects_list(
        clea,
        clea_card,
        [{"op": "modify_power", "target": "self", "amount": 1}],
        event="test_empower",
        player=0,
    )
    assert any(
        clea.cards[eid].def_id == "FlamesOfTheFaltine"
        for eid in clea.players[0].hand
    )

    shaw = MatchState(seed=7)
    shaw.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    shaw_card = shaw.new_card("SebastianShaw", 0, "deck")
    shaw.players[0].deck.append(shaw_card)
    run_effects_list(
        shaw,
        shaw_card,
        [{"op": "modify_power", "target": "self", "amount": 1}],
        event="test_empower",
        player=0,
    )
    assert shaw.cards[shaw_card].power_delta == 3

    sub = MatchState(seed=7)
    sub.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    sub_card = sub.new_card("SubMariner", 0, "hand")
    sub.players[0].hand.append(sub_card)
    run_effects_list(
        sub,
        sub_card,
        [{"op": "modify_power", "target": "self", "amount": 2}],
        event="test_empower",
        player=0,
    )
    created = next(eid for eid in sub.players[0].hand if eid != sub_card)
    assert sub._spec_of(created).cost == 1
    assert sub.cards[created].power_delta == 2

    venus = MatchState(seed=7)
    venus.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    venus_card = venus.new_card("Venus", 0, "board", location=0)
    venus.cards[venus_card].revealed = True
    venus.players[0].lanes[0].append(venus_card)
    ally = venus.new_card("Hulk", 0, "board", location=0)
    venus.cards[ally].revealed = True
    venus.players[0].lanes[0].append(ally)
    run_effects_list(
        venus,
        ally,
        [{"op": "modify_power", "target": "self", "amount": 2}],
        event="test_empower",
        player=0,
    )
    assert venus.cards[ally].power_delta == 3


def test_daredevil_and_howard_expose_only_their_native_information() -> None:
    daredevil_effects = _infer_effects(
        _entity(
            "On turn 5, you get to see your opponent's plays before you "
            "make your own."
        )
    )
    howard_effects = _infer_effects(
        _entity("Ongoing: Tap this to see the top card of your deck.")
    )
    assert daredevil_effects == {
        "statics": [{"op": "see_opponent_plays_on_turn", "turn": 5}]
    }
    assert howard_effects == {"statics": [{"op": "see_own_deck_top"}]}

    env = SnapEnv(
        MatchConfig(
            deck0=("Hulk", "MistyKnight", "Cyclops", "Rock", "Squirrel"),
            deck1=("Cyclops", "Rock", "Hulk", "MistyKnight", "Squirrel"),
            seed=7,
        )
    )
    env.reset()
    state = env._require_state()
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    howard = state.new_card("HowardTheDuck", 0, "board", location=0)
    state.cards[howard].revealed = True
    state.players[0].lanes[0].append(howard)
    state.turn = 5
    daredevil = state.new_card("Daredevil", 0, "board", location=1)
    state.cards[daredevil].revealed = True
    state.players[0].lanes[1].append(daredevil)
    staged = state.new_card("Cyclops", 1, "board", location=2)
    state.cards[staged].location = 2
    state.players[1].lanes[2].append(staged)
    state.players[1].plays_in_order.append(staged)

    observation = env.observation()

    assert observation["own_deck_top"] == state.cards[state.players[0].deck[0]].def_id
    assert observation["visibility"]["own_deck_top_visible"]
    assert observation["visibility"]["opponent_staged_visible"]
    assert observation["opponent_staged"] == [
        {"eid": staged, "def_id": "Cyclops", "location": 2}
    ]


def test_super_skrull_and_moonstone_execute_copied_ongoing_auras() -> None:
    skrull_effects = _infer_effects(
        _entity("Ongoing: Has the Ongoing effects of all enemy cards.")
    )
    moonstone_effects = _infer_effects(
        _entity(
            "Ongoing: Has the Ongoing effects of your 3-Cost or less cards "
            "here."
        )
    )
    assert skrull_effects == {
        "statics": [{"op": "copy_all_enemy_ongoing"}]
    }
    assert moonstone_effects == {
        "statics": [
            {"op": "copy_own_low_cost_ongoing_here", "max_cost": 3}
        ]
    }

    skrull_state = MatchState(seed=7)
    skrull_state.locations = [
        LocationInPlay("Ruins", revealed=True) for _ in range(3)
    ]
    skrull = skrull_state.new_card("SuperSkrull", 0, "board", location=0)
    skrull_state.cards[skrull].revealed = True
    skrull_state.players[0].lanes[0].append(skrull)
    ally = skrull_state.new_card("BlueMarvel", 0, "board", location=0)
    skrull_state.cards[ally].revealed = True
    skrull_state.players[0].lanes[0].append(ally)
    enemy = skrull_state.new_card("CaptainAmerica", 1, "board", location=0)
    skrull_state.cards[enemy].revealed = True
    skrull_state.players[1].lanes[0].append(enemy)
    assert skrull_state.card_power(ally) == 5

    moon_state = MatchState(seed=7)
    moon_state.locations = [
        LocationInPlay("Ruins", revealed=True) for _ in range(3)
    ]
    moon = moon_state.new_card("Moonstone", 0, "board", location=0)
    moon_state.cards[moon].revealed = True
    moon_state.players[0].lanes[0].append(moon)
    captain = moon_state.new_card("CaptainAmerica", 0, "board", location=0)
    moon_state.cards[captain].revealed = True
    moon_state.players[0].lanes[0].append(captain)
    blue = moon_state.new_card("BlueMarvel", 0, "board", location=0)
    moon_state.cards[blue].revealed = True
    moon_state.players[0].lanes[0].append(blue)
    assert moon_state.card_power(blue) == 7


def test_ongoing_copiers_ignore_static_cards_without_ongoing_keyword() -> None:
    skrull_state = MatchState(seed=7)
    skrull_state.locations = [
        LocationInPlay("Ruins", revealed=True) for _ in range(3)
    ]
    skrull = skrull_state.new_card("SuperSkrull", 0, "board", location=0)
    nightcrawler = skrull_state.new_card(
        "Nightcrawler", 1, "board", location=0
    )
    for owner, eid in ((0, skrull), (1, nightcrawler)):
        skrull_state.cards[eid].revealed = True
        skrull_state.players[owner].lanes[0].append(eid)

    assert skrull_state.movable_limit(skrull) == 0

    moon_state = MatchState(seed=7)
    moon_state.locations = [
        LocationInPlay("Ruins", revealed=True) for _ in range(3)
    ]
    moon = moon_state.new_card("Moonstone", 0, "board", location=0)
    ally = moon_state.new_card("Nightcrawler", 0, "board", location=0)
    for eid in (moon, ally):
        moon_state.cards[eid].revealed = True
        moon_state.players[0].lanes[0].append(eid)

    assert moon_state.movable_limit(moon) == 0


def test_onslaught_does_not_double_static_effects_without_ongoing_keyword() -> None:
    state = MatchState(seed=7)
    state.locations = [
        LocationInPlay("Ruins", revealed=True) for _ in range(3)
    ]
    onslaught = state.new_card("Onslaught", 0, "board", location=0)
    jeff = state.new_card("JeffTheBabyDolphin", 0, "board", location=0)
    hulk = state.new_card("Hulk", 0, "board", location=0)
    for eid in (onslaught, jeff, hulk):
        state.cards[eid].revealed = True
        state.players[0].lanes[0].append(eid)

    assert state.card_power(hulk) == state._raw_spec_of(hulk).power + 1

    location_state = MatchState(seed=7)
    location_state.locations = [
        LocationInPlay("OnslaughtsCitadel", revealed=True),
        LocationInPlay("Ruins", revealed=True),
        LocationInPlay("Ruins", revealed=True),
    ]
    jeff = location_state.new_card(
        "JeffTheBabyDolphin", 0, "board", location=0
    )
    hulk = location_state.new_card("Hulk", 0, "board", location=0)
    for eid in (jeff, hulk):
        location_state.cards[eid].revealed = True
        location_state.players[0].lanes[0].append(eid)

    assert (
        location_state.card_power(hulk)
        == location_state._raw_spec_of(hulk).power + 1
    )


def test_madame_web_and_web_sling_auto_choose_moveable_card() -> None:
    madame_effects = _infer_effects(
        _entity(
            "Ongoing: Each turn, one of your other cards here is Moveable "
            ". (your choice)"
        )
    )
    web_effects = _infer_effects(
        _entity(
            "On Reveal: Next turn, one of your cards here is Moveable and "
            "gets +1 Power when it moves. (your choice)"
        )
    )
    assert madame_effects["triggers"][0]["effects"] == [
        {"op": "madame_web_grant_moveable"}
    ]
    assert web_effects["triggers"][0]["effects"] == [
        {"op": "web_sling_grant_moveable"}
    ]

    state = MatchState(seed=7)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    madame = state.new_card("MadameWeb", 0, "board", location=0)
    state.cards[madame].revealed = True
    state.players[0].lanes[0].append(madame)
    ally = state.new_card("Hulk", 0, "board", location=0)
    state.cards[ally].revealed = True
    state.players[0].lanes[0].append(ally)
    other_ally = state.new_card("Cyclops", 0, "board", location=0)
    state.cards[other_ally].revealed = True
    state.players[0].lanes[0].append(other_ally)
    run_effects(state, madame, "start_of_turn", location=0, player=0)
    assert not state.pending_choices
    moveable = [ally, other_ally]
    assert sum(state.movable_limit(eid) >= 1 for eid in moveable) == 1

    web_state = MatchState(seed=7)
    web_state.locations = [
        LocationInPlay("Ruins", revealed=True) for _ in range(3)
    ]
    web = web_state.new_card("WebSling", 0, "board", location=0)
    web_state.cards[web].revealed = True
    web_state.players[0].lanes[0].append(web)
    target = web_state.new_card("Hulk", 0, "board", location=0)
    web_state.cards[target].revealed = True
    web_state.players[0].lanes[0].append(target)
    run_effects(web_state, web, "on_reveal", location=0, player=0)
    assert not web_state.pending_choices
    assert web_state.cards[target].flags["moveable_turn"] == 1
    web_state.turn = 1
    assert web_state.move_card(target, 1)
    assert web_state.cards[target].power_delta == 1


def test_khonshu_phases_return_on_discard_and_resurrect_with_fixed_power() -> None:
    base_effects = _infer_effects(
        _entity(
            "When Discarded: Return in its next phase. On Reveal: Resurrect "
            "a character you discarded to another location with its Power "
            "set to 5."
        )
    )
    assert [trigger["event"] for trigger in base_effects["triggers"]] == [
        "on_discarded",
        "on_reveal",
    ]

    state = MatchState(seed=7)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    khonshu = state.new_card("Khonshu", 0, "hand")
    state.players[0].hand.append(khonshu)
    assert state.discard(khonshu)
    assert state.cards[khonshu].def_id == "KhonshuWaxing"
    assert state.cards[khonshu].zone == "hand"
    assert state.discard(khonshu)
    assert state.cards[khonshu].def_id == "KhonshuFull"
    assert state.cards[khonshu].zone == "hand"

    revive_state = MatchState(seed=7)
    revive_state.locations = [
        LocationInPlay("Ruins", revealed=True) for _ in range(3)
    ]
    full = revive_state.new_card("KhonshuFull", 0, "board", location=0)
    revive_state.cards[full].revealed = True
    revive_state.players[0].lanes[0].append(full)
    discarded = revive_state.new_card("Cyclops", 0, "hand")
    revive_state.players[0].hand.append(discarded)
    assert revive_state.discard(discarded)
    run_effects(revive_state, full, "on_reveal", location=0, player=0)

    assert revive_state.cards[discarded].zone == "board"
    assert revive_state.cards[discarded].location != 0
    assert revive_state.card_power(discarded) == 12


def test_jean_grey_requires_the_first_card_at_her_location() -> None:
    effects = _infer_effects(
        _entity(
            "Ongoing: Players must play their first card here each turn. "
            "(if possible)"
        )
    )
    assert effects == {"statics": [{"op": "require_first_play_here"}]}

    state, jean = _state_with_card("JeanGrey", location=1)
    first = state.new_card("Cyclops", 0, "hand")
    second = state.new_card("MistyKnight", 0, "hand")
    state.players[0].hand.extend((first, second))
    state.players[0].energy = 10

    assert state.can_play(0, first, 1)
    assert not state.can_play(0, first, 0)
    assert state.play_card(0, first, 1)
    assert state.can_play(0, second, 0)


def test_aero_moves_opponents_last_played_card_to_reveal_location() -> None:
    state, aero = _state_with_aero()
    enemy = state.new_card("Hulk", 1, "board", location=0)
    state.cards[enemy].revealed = False
    state.players[1].lanes[0].append(enemy)
    state.players[1].plays_in_order.append(enemy)

    run_effects(state, aero, "on_reveal", location=1, player=0)

    assert state.cards[enemy].location == 1


def test_aero_does_not_move_when_client_capacity_check_fails() -> None:
    state, aero = _state_with_aero()
    for _ in range(4):
        blocker = state.new_card("Rock", 1, "board", location=1)
        state.cards[blocker].revealed = True
        state.players[1].lanes[1].append(blocker)
    enemy = state.new_card("Hulk", 1, "board", location=0)
    state.cards[enemy].revealed = True
    state.players[1].lanes[0].append(enemy)
    state.players[1].plays_in_order.append(enemy)

    run_effects(state, aero, "on_reveal", location=1, player=0)

    assert state.cards[enemy].location == 0


def test_crystal_draws_for_both_players() -> None:
    state = MatchState(seed=3)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    crystal = state.new_card("Crystal", 0, "board", location=1)
    state.cards[crystal].revealed = True
    state.players[0].lanes[1].append(crystal)
    for owner in (0, 1):
        for _ in range(2):
            card = state.new_card("Hulk", owner, "deck")
            state.players[owner].deck.append(card)
    before = (len(state.players[0].hand), len(state.players[1].hand))

    run_effects(state, crystal, "on_reveal", location=1, player=0)

    assert (len(state.players[0].hand), len(state.players[1].hand)) == (
        before[0] + 1,
        before[1] + 1,
    )


def test_drax_bonus_uses_same_turn_opponent_play_at_location() -> None:
    state, drax = _state_with_card("Drax")
    enemy = state.new_card("Hulk", 1, "board", location=0)
    state.players[1].lanes[0].append(enemy)
    state.players[1].plays_by_location[0].append(enemy)

    run_effects(state, drax, "on_reveal", location=0, player=0)

    assert state.card_power(drax) == 10


def test_typhoid_mary_aura_and_warpath_empty_location_rule() -> None:
    state, typhoid = _state_with_card("TyphoidMary")
    ally = state.new_card("Hulk", 0, "board", location=0)
    state.cards[ally].revealed = True
    state.players[0].lanes[0].append(ally)
    assert state.card_power(ally) == 10
    assert state.card_power(typhoid) == 10

    warpath_state, warpath = _state_with_card("Warpath")
    warpath_state.players[0].lanes[1].clear()
    warpath_state.players[0].lanes[2].clear()
    assert warpath_state.card_power(warpath) == 10


def test_vision_is_permanently_moveable() -> None:
    state, vision = _state_with_card("Vision")

    assert state.movable_limit(vision) == 1
    assert state.move_destinations(vision) == [1, 2]


def test_black_bolt_discards_opponents_lowest_cost_card() -> None:
    state, black_bolt = _state_with_card("BlackBolt")
    cheap = state.new_card("MistyKnight", 1, "hand")
    expensive = state.new_card("Hulk", 1, "hand")
    state.players[1].hand.extend((expensive, cheap))

    run_effects(state, black_bolt, "on_reveal", location=0, player=0)

    assert state.cards[cheap].zone == "discard"
    assert state.cards[expensive].zone == "hand"


def test_sunspot_and_dagger_use_client_native_scaling() -> None:
    sunspot_state, sunspot = _state_with_card("Sunspot")
    sunspot_state.players[0].energy = 3
    run_effects(
        sunspot_state,
        sunspot,
        "end_of_turn",
        location=sunspot_state.cards[sunspot].location,
    )
    assert sunspot_state.card_power(sunspot) == 3

    dagger_state, dagger = _state_with_card("Dagger")
    for _ in range(2):
        enemy = dagger_state.new_card("Hulk", 1, "board", location=1)
        dagger_state.players[1].lanes[1].append(enemy)
    assert dagger_state.move_card(dagger, 1)
    assert dagger_state.card_power(dagger) == 6


def test_daken_shard_and_white_tiger_tokens() -> None:
    state, daken = _state_with_card("Daken")
    run_effects(state, daken, "on_reveal", location=0, player=0)
    shard = next(
        card
        for card in state.players[0].hand
        if state.cards[card].def_id == "MuramasaShard"
    )
    assert state.discard(shard)
    assert state.card_power(daken) == 8

    tiger_state, tiger = _state_with_card("WhiteTiger")
    run_effects(tiger_state, tiger, "on_reveal", location=0, player=0)
    tokens = [
        card
        for card in tiger_state.all_board_cards()
        if tiger_state.cards[card].def_id == "Tiger"
    ]
    assert len(tokens) == 1
    assert tiger_state.card_power(tokens[0]) == 10


def test_brood_and_mr_sinister_copy_source_power_into_tokens() -> None:
    brood_state, brood = _state_with_card("Brood")
    brood_state.cards[brood].power_delta += 3

    run_effects(
        brood_state,
        brood,
        "on_reveal",
        location=brood_state.cards[brood].location,
        player=0,
    )

    broodlings = [
        eid
        for eid in brood_state.players[0].lanes[0]
        if brood_state.cards[eid].def_id == "Broodling"
    ]
    assert len(broodlings) == 2
    assert all(brood_state.card_power(eid) == 5 for eid in broodlings)
    assert all(brood_state.cards[eid].revealed for eid in broodlings)

    sinister_state, sinister = _state_with_card("MrSinister")
    sinister_state.cards[sinister].power_delta += 4
    run_effects(
        sinister_state,
        sinister,
        "on_reveal",
        location=sinister_state.cards[sinister].location,
        player=0,
    )

    clones = [
        eid
        for eid in sinister_state.players[0].lanes[0]
        if sinister_state.cards[eid].def_id == "SinisterClone"
    ]
    assert len(clones) == 1
    assert sinister_state.card_power(clones[0]) == 6


def test_white_widow_places_widows_kiss_and_it_destroys_only_when_full() -> None:
    state, white_widow = _state_with_card("WhiteWidow")
    run_effects(
        state,
        white_widow,
        "on_reveal",
        location=state.cards[white_widow].location,
        player=0,
    )

    kisses = [
        eid
        for eid in state.players[1].lanes[0]
        if state.cards[eid].def_id == "WidowsKiss"
    ]
    assert len(kisses) == 1
    kiss = kisses[0]
    assert state.card_power(kiss) == -4

    for _ in range(2):
        filler = state.new_card("Rock", 1, "board", location=0)
        state.cards[filler].revealed = True
        state.players[1].lanes[0].append(filler)
    for _ in range(4):
        other_lane_filler = state.new_card("Rock", 1, "board", location=1)
        state.cards[other_lane_filler].revealed = True
        state.players[1].lanes[1].append(other_lane_filler)
    state.fire_trigger(
        "after_you_play",
        card=other_lane_filler,
        location=1,
        player=1,
    )
    assert state.cards[kiss].zone == "board"

    final_filler = state.new_card("Rock", 1, "board", location=0)
    state.cards[final_filler].revealed = True
    state.players[1].lanes[0].append(final_filler)
    state.fire_trigger(
        "after_you_play",
        card=final_filler,
        location=0,
        player=1,
    )

    assert state.cards[kiss].zone == "destroyed"
    assert state.pending_choices == []


def test_hood_frigga_and_ghost_spider_use_client_last_played_rules() -> None:
    hood_state, hood = _state_with_card("Hood")
    run_effects(
        hood_state,
        hood,
        "on_reveal",
        location=hood_state.cards[hood].location,
        player=0,
    )
    demon = next(
        eid
        for eid in hood_state.players[0].hand
        if hood_state.cards[eid].def_id == "Demon"
    )
    assert hood_state.cost_of(demon) == 1
    assert hood_state.registry.card("Demon").power == 6

    frigga_state, frigga = _state_with_card("Frigga", location=1)
    previous = frigga_state.new_card("Hulk", 0, "board", location=0)
    frigga_state.cards[previous].revealed = True
    frigga_state.cards[previous].power_delta = 2
    frigga_state.cards[previous].cost_delta = -1
    frigga_state.players[0].lanes[0].append(previous)
    frigga_state.players[0].plays_in_order.extend((previous, frigga))
    run_effects(frigga_state, frigga, "on_reveal", location=1, player=0)
    copied = next(
        eid
        for eid in frigga_state.players[0].hand
        if frigga_state.cards[eid].def_id == "Hulk"
    )
    assert frigga_state.cost_of(copied) == 5
    assert frigga_state.cards[copied].power_delta == 2

    ghost_state, ghost_spider = _state_with_card("GhostSpider", location=2)
    last_played = ghost_state.new_card("Hulk", 0, "board", location=0)
    ghost_state.cards[last_played].revealed = True
    ghost_state.players[0].lanes[0].append(last_played)
    ghost_state.players[0].plays_in_order.extend((last_played, ghost_spider))
    run_effects(ghost_state, ghost_spider, "on_reveal", location=2, player=0)
    assert ghost_state.cards[last_played].location == 2
    assert ghost_state.cards[ghost_spider].location == 2


def test_hydro_man_cloak_mojo_and_orka_native_rules() -> None:
    hydro_state, hydro_man = _state_with_card("HydroMan")
    for owner in (0, 1):
        for cost in (6, 5):
            eid = hydro_state.new_card(
                "Hulk" if cost == 6 else "Abomination",
                owner,
                "deck",
            )
            hydro_state.cards[eid].cost_delta = cost - hydro_state.registry.card(
                hydro_state.cards[eid].def_id
            ).cost
            hydro_state.players[owner].deck.append(eid)
    run_effects(hydro_state, hydro_man, "on_reveal", location=0, player=0)
    assert hydro_state.cost_of(hydro_state.players[0].deck[0]) == 1
    assert hydro_state.cost_of(hydro_state.players[1].deck[0]) == 1
    assert hydro_state.cost_of(hydro_state.players[0].deck[1]) == 5

    cloak_state, cloak = _state_with_card("Cloak", location=1)
    enemy = cloak_state.new_card("Hulk", 1, "board", location=0)
    cloak_state.cards[enemy].revealed = True
    cloak_state.players[1].lanes[0].append(enemy)
    run_effects(cloak_state, cloak, "on_reveal", location=1, player=0)
    cloak_state.turn = 5
    assert cloak_state.movable_limit(enemy) == 1
    assert cloak_state.move_destinations(enemy) == [1]

    mojo_state, mojo = _state_with_card("Mojo")
    mojo_state.invalidate_power()
    assert mojo_state.card_power(mojo) == 2
    for owner in (0, 1):
        needed = 4 - len(mojo_state.players[owner].lanes[0])
        for _ in range(needed):
            filler = mojo_state.new_card("Rock", owner, "board", location=0)
            mojo_state.cards[filler].revealed = True
            mojo_state.players[owner].lanes[0].append(filler)
    mojo_state.invalidate_power()
    assert mojo_state.card_power(mojo) == 8

    orka_state, orka = _state_with_card("Orka")
    assert orka_state.card_power(orka) == 18
    ally = orka_state.new_card("Hulk", 0, "board", location=0)
    orka_state.cards[ally].revealed = True
    orka_state.players[0].lanes[0].append(ally)
    orka_state.invalidate_power()
    assert orka_state.card_power(orka) == 11


def test_omega_red_and_ms_marvel_apply_client_location_auras() -> None:
    omega_state, omega = _state_with_card("OmegaRed", location=0)
    omega_state.players[0].energy = 0
    ally = omega_state.new_card("Hulk", 0, "board", location=0)
    omega_state.cards[ally].revealed = True
    omega_state.players[0].lanes[0].append(ally)
    enemy = omega_state.new_card("Rock", 1, "board", location=0)
    omega_state.cards[enemy].revealed = True
    omega_state.players[1].lanes[0].append(enemy)
    assert omega_state.lane_power(0, 1) == 3
    assert omega_state.lane_power(0, 2) == 3

    tied = omega_state.new_card("Hulk", 1, "board", location=0)
    tied_state = omega_state.new_card("Hulk", 1, "board", location=0)
    for eid in (tied, tied_state):
        omega_state.cards[eid].revealed = True
        omega_state.players[1].lanes[0].append(eid)
    assert omega_state.lane_power(0, 1) == 0

    marvel_state, marvel = _state_with_card("MsMarvel", location=1)
    cheap = marvel_state.new_card("MistyKnight", 0, "board", location=0)
    medium = marvel_state.new_card("Shocker", 0, "board", location=0)
    duplicate_a = marvel_state.new_card("MistyKnight", 0, "board", location=2)
    duplicate_b = marvel_state.new_card("MistyKnight", 0, "board", location=2)
    for eid in (cheap, medium, duplicate_a, duplicate_b):
        marvel_state.cards[eid].revealed = True
        marvel_state.players[0].lanes[marvel_state.cards[eid].location].append(eid)
    assert marvel_state.lane_power(0, 0) == 11
    assert marvel_state.lane_power(0, 2) == 4
    assert marvel_state.card_power(marvel) == 5


def test_black_cat_moondragon_and_starbrand_native_end_turn_rules() -> None:
    black_cat_state = MatchState(seed=11)
    black_cat_state.locations = [
        LocationInPlay("Ruins", revealed=True) for _ in range(3)
    ]
    black_cat = black_cat_state.new_card("BlackCat", 0, "hand")
    black_cat_state.players[0].hand.append(black_cat)
    for eid in triggered_sources(black_cat_state, "end_of_turn"):
        run_effects(
            black_cat_state,
            eid,
            "end_of_turn",
            location=black_cat_state.cards[eid].location,
        )
    assert black_cat_state.cards[black_cat].zone == "discard"

    moon_state, moondragon = _state_with_card("Moondragon")
    moon_state.players[0].cards_played_this_turn = 1
    moon_state.players[0].energy = 0
    run_effects(moon_state, moondragon, "end_of_turn", location=0)
    assert moon_state.card_power(moondragon) == 3
    moon_state.players[0].energy = 1
    run_effects(moon_state, moondragon, "end_of_turn", location=0)
    assert moon_state.card_power(moondragon) == 3

    star_state, starbrand = _state_with_card("Starbrand", location=0)
    own_other = star_state.new_card("Hulk", 0, "board", location=1)
    star_state.cards[own_other].revealed = True
    star_state.players[0].lanes[1].append(own_other)
    assert star_state.lane_power(0, 1) == 12
    assert star_state.lane_power(1, 1) == 3
    assert star_state.lane_power(1, 0) == 0


def test_named_owner_auras_target_cards_not_the_aura_source() -> None:
    ozy_state, _ = _state_with_card("Ozymandias", location=0)
    rock = ozy_state.new_card("Rock", 0, "board", location=1)
    ozy_state.cards[rock].revealed = True
    ozy_state.players[0].lanes[1].append(rock)
    assert ozy_state.card_power(rock) == 3

    doom_state = MatchState(seed=17)
    doom_state.locations = [
        LocationInPlay("Ruins", revealed=True) for _ in range(3)
    ]
    bots = []
    for location in (0, 1):
        bot = doom_state.new_card("DoomBot2099", 0, "board", location=location)
        doom_state.cards[bot].revealed = True
        doom_state.players[0].lanes[location].append(bot)
        bots.append(bot)
    doom = doom_state.new_card("DrDoom", 0, "board", location=2)
    doom_state.cards[doom].revealed = True
    doom_state.players[0].lanes[2].append(doom)
    doom_state.invalidate_power()
    assert [doom_state.card_power(eid) for eid in bots] == [1, 1]
    assert doom_state.card_power(doom) == 7


def test_living_tribunal_rounds_raw_total_across_all_locations() -> None:
    state, tribunal = _state_with_card("LivingTribunal", location=0)
    hulk = state.new_card("Hulk", 0, "board", location=1)
    state.cards[hulk].revealed = True
    state.players[0].lanes[1].append(hulk)
    assert [state.lane_power(0, index) for index in range(3)] == [7, 7, 7]
    assert state.card_power(tribunal) == 9
    assert state.card_power(hulk) == 12


def test_cassandra_and_dragon_steal_one_power_from_client_filtered_zones() -> None:
    cassandra_state, cassandra = _state_with_card("CassandraNova")
    enemy_deck = []
    for def_id in ("Hulk", "Abomination", "TheThing"):
        eid = cassandra_state.new_card(def_id, 1, "deck")
        cassandra_state.players[1].deck.append(eid)
        enemy_deck.append(eid)
    run_effects(
        cassandra_state,
        cassandra,
        "on_reveal",
        location=cassandra_state.cards[cassandra].location,
        player=0,
    )
    assert cassandra_state.card_power(cassandra) == 3
    assert all(cassandra_state.cards[eid].power_delta == -1 for eid in enemy_deck)

    dragon_state, dragon = _state_with_card("DragonOfTheMoon")
    even_cards = [
        dragon_state.new_card("Shocker", 0, "hand"),
        dragon_state.new_card("Hulk", 1, "hand"),
    ]
    odd_card = dragon_state.new_card("MistyKnight", 0, "hand")
    dragon_state.players[0].hand.extend((even_cards[0], odd_card))
    dragon_state.players[1].hand.append(even_cards[1])
    run_effects(
        dragon_state,
        dragon,
        "on_reveal",
        location=dragon_state.cards[dragon].location,
        player=0,
    )
    assert dragon_state.card_power(dragon) == 6
    assert all(dragon_state.cards[eid].power_delta == -1 for eid in even_cards)
    assert dragon_state.cards[odd_card].power_delta == 0


def test_ghost_rider_firelord_elixir_and_hela_resurrection_filters() -> None:
    ghost_state, ghost = _state_with_card("GhostRider", location=1)
    discarded = ghost_state.new_card("Hulk", 0, "hand")
    ghost_state.players[0].hand.append(discarded)
    assert ghost_state.discard(discarded)
    run_effects(ghost_state, ghost, "on_reveal", location=1, player=0)
    assert ghost_state.cards[discarded].zone == "board"
    assert ghost_state.cards[discarded].location == 1

    fire_state, firelord = _state_with_card("Firelord", location=1)
    cost_three = fire_state.new_card("Cyclops", 0, "board", location=0)
    fire_state.cards[cost_three].revealed = True
    fire_state.players[0].lanes[0].append(cost_three)
    assert fire_state.destroy(cost_three)
    cost_two = fire_state.new_card("Shocker", 0, "hand")
    fire_state.players[0].hand.append(cost_two)
    assert fire_state.discard(cost_two)
    run_effects(fire_state, firelord, "on_reveal", location=1, player=0)
    assert fire_state.cards[cost_three].zone == "board"
    assert fire_state.cards[cost_three].location == 1
    assert fire_state.cards[cost_two].zone == "discard"

    elixir_state, elixir = _state_with_card("Elixir", location=1)
    elixir_state.turn = 3
    victim = elixir_state.new_card("Hulk", 0, "board", location=0)
    elixir_state.cards[victim].revealed = True
    elixir_state.players[0].lanes[0].append(victim)
    assert elixir_state.destroy(victim)
    elixir_state.turn = 4
    run_effects(elixir_state, elixir, "on_reveal", location=1, player=0)
    assert elixir_state.cards[victim].zone == "board"
    assert elixir_state.cards[victim].location == 1

    hela_state, hela = _state_with_card("Hela", location=1)
    discarded_cards = []
    for def_id in ("MistyKnight", "Squirrel", "SwordMaster"):
        eid = hela_state.new_card(def_id, 0, "hand")
        hela_state.players[0].hand.append(eid)
        assert hela_state.discard(eid)
        discarded_cards.append(eid)
    run_effects(hela_state, hela, "on_reveal", location=1, player=0)
    resurrected = [
        eid for eid in discarded_cards if hela_state.cards[eid].zone == "board"
    ]
    assert len(resurrected) == 2
    assert len({hela_state.registry.card(hela_state.cards[eid].def_id).cost for eid in resurrected}) == 2


def test_adamantium_infusion_resurrects_highest_destroyed_here_at_double_power() -> None:
    state, infusion = _state_with_card("AdamantiumInfusion", location=0)
    highest = state.new_card("Hulk", 0, "board", location=0)
    lower = state.new_card("Rock", 0, "board", location=0)
    for eid in (highest, lower):
        state.cards[eid].revealed = True
        state.players[0].lanes[0].append(eid)
    assert state.destroy(highest)
    assert state.destroy(lower)

    run_effects(state, infusion, "on_reveal", location=0, player=0)

    assert state.cards[infusion].zone == "banished"
    assert state.cards[highest].zone == "board"
    assert state.cards[highest].location == 0
    assert state.card_power(highest) == 24
    assert state.cards[lower].zone == "destroyed"


def test_adamantium_infusion_ignores_effect_after_source_left_play() -> None:
    state, infusion = _state_with_card("AdamantiumInfusion", location=0)
    highest = state.new_card("Hulk", 0, "board", location=0)
    state.cards[highest].revealed = True
    state.players[0].lanes[0].append(highest)
    assert state.destroy(highest)
    assert state.destroy(infusion)

    run_effects(state, infusion, "on_reveal", location=0, player=0)

    assert state.cards[infusion].zone == "destroyed"
    assert state.cards[highest].zone == "destroyed"


def test_death_fractured_frontier_revives_characters_not_skills() -> None:
    state, death = _state_with_card("DeathFracturedFrontier", location=0)
    characters = []
    for location, def_id in enumerate(("Hulk", "Cyclops")):
        eid = state.new_card(def_id, 0, "board", location=location)
        state.cards[eid].revealed = True
        state.players[0].lanes[location].append(eid)
        characters.append(eid)
    skill = state.new_card("AdamantiumInfusion", 0, "board", location=2)
    state.cards[skill].revealed = True
    state.players[0].lanes[2].append(skill)
    for eid in (*characters, skill):
        assert state.destroy(eid)

    run_effects(state, death, "on_reveal", location=0, player=0)

    assert all(state.cards[eid].zone == "board" for eid in characters)
    assert all(state.cards[eid].revealed for eid in characters)
    assert state.cards[skill].zone == "destroyed"


def test_blob_hulkbuster_and_agony_merge_semantics() -> None:
    blob_state, blob = _state_with_card("Blob")
    first = blob_state.new_card("Hulk", 0, "deck")
    second = blob_state.new_card("MistyKnight", 0, "deck")
    remaining = blob_state.new_card("Hulk", 0, "deck")
    blob_state.players[0].deck.extend((first, second, remaining))
    run_effects(blob_state, blob, "on_reveal", location=0, player=0)
    assert blob_state.card_power(blob) == 14
    assert blob_state.cards[first].zone == "merged"
    assert blob_state.cards[second].zone == "merged"
    assert blob_state.cards[remaining].zone == "deck"

    hulkbuster_state, hulkbuster = _state_with_card("Hulkbuster")
    target = hulkbuster_state.new_card("Hulk", 0, "board", location=0)
    hulkbuster_state.cards[target].revealed = True
    hulkbuster_state.players[0].lanes[0].append(target)
    run_effects(hulkbuster_state, hulkbuster, "on_reveal", location=0, player=0)
    assert hulkbuster_state.cards[hulkbuster].zone == "merged"
    assert hulkbuster_state.card_power(target) == 15

    agony_state, agony = _state_with_card("Agony")
    followup = agony_state.new_card("Hulk", 0, "board", location=0)
    agony_state.cards[followup].revealed = True
    agony_state.players[0].lanes[0].append(followup)
    agony_state.fire_trigger("after_you_play", card=agony, location=0, player=0)
    assert agony_state.cards[agony].zone == "board"
    agony_state.fire_trigger(
        "after_you_play",
        card=followup,
        location=0,
        player=0,
    )
    assert agony_state.cards[agony].zone == "merged"
    assert agony_state.card_power(followup) == 14


def test_galactus_requires_winning_and_only_card_before_destroying_locations() -> None:
    state, galactus = _state_with_card("Galactus", location=1)
    enemy = state.new_card("Rock", 1, "board", location=1)
    state.cards[enemy].revealed = True
    state.players[1].lanes[1].append(enemy)
    other = state.new_card("Hulk", 1, "board", location=0)
    state.cards[other].revealed = True
    state.players[1].lanes[0].append(other)

    run_effects(state, galactus, "on_reveal", location=1, player=0)
    assert state.locations[0].def_id == "Ruins"
    assert state.cards[other].zone == "destroyed"

    blocked_state, blocked_galactus = _state_with_card("Galactus", location=1)
    ally = blocked_state.new_card("Rock", 0, "board", location=1)
    blocked_state.cards[ally].revealed = True
    blocked_state.players[0].lanes[1].append(ally)
    blocked_enemy = blocked_state.new_card("Rock", 1, "board", location=1)
    blocked_state.cards[blocked_enemy].revealed = True
    blocked_state.players[1].lanes[1].append(blocked_enemy)
    blocked_other = blocked_state.new_card("Hulk", 1, "board", location=0)
    blocked_state.cards[blocked_other].revealed = True
    blocked_state.players[1].lanes[0].append(blocked_other)
    run_effects(blocked_state, blocked_galactus, "on_reveal", location=1, player=0)
    assert blocked_state.locations[0].replaced_turn is None
    assert blocked_state.cards[blocked_other].zone == "board"


def test_corvus_gwenpool_bastion_and_zemo_native_hand_deck_rules() -> None:
    corvus_state, corvus = _state_with_card("CorvusGlaive")
    corvus_hand = []
    for def_id in ("Hulk", "MistyKnight"):
        eid = corvus_state.new_card(def_id, 0, "hand")
        corvus_state.players[0].hand.append(eid)
        corvus_hand.append(eid)
    run_effects(corvus_state, corvus, "on_reveal", location=0, player=0)
    assert all(corvus_state.cards[eid].zone == "discard" for eid in corvus_hand)
    assert corvus_state.players[0].energy == 1
    assert corvus_state.players[0].max_energy == 1

    short_state, short_corvus = _state_with_card("CorvusGlaive")
    short_hand = short_state.new_card("Hulk", 0, "hand")
    short_state.players[0].hand.append(short_hand)
    run_effects(short_state, short_corvus, "on_reveal", location=0, player=0)
    assert short_state.cards[short_hand].zone == "hand"
    assert short_state.players[0].max_energy == 0

    gwen_state, gwenpool = _state_with_card("Gwenpool")
    target = gwen_state.new_card("Hulk", 0, "hand")
    gwen_state.players[0].hand.append(target)
    run_effects(gwen_state, gwenpool, "on_reveal", location=0, player=0)
    assert gwen_state.cards[target].power_delta == 6

    bastion_state, bastion = _state_with_card("Bastion")
    template = bastion_state.new_card("Hulk", 0, "board", location=0)
    bastion_state.cards[template].revealed = True
    bastion_state.players[0].lanes[0].append(template)
    run_effects(bastion_state, bastion, "on_reveal", location=0, player=0)
    copied = bastion_state.players[0].hand[-1]
    assert bastion_state.cards[copied].def_id == "Hulk"
    assert bastion_state.cost_of(copied) == 2
    assert bastion_state._spec_of(copied).power + bastion_state.cards[copied].power_delta == 3

    zemo_state, zemo = _state_with_card("BaronZemo", location=1)
    cheap = zemo_state.new_card("Shocker", 1, "deck")
    expensive = zemo_state.new_card("Hulk", 1, "deck")
    zemo_state.players[1].deck.extend((expensive, cheap))
    run_effects(zemo_state, zemo, "on_reveal", location=1, player=0)
    assert zemo_state.cards[cheap].owner == 0
    assert zemo_state.cards[cheap].zone == "board"
    assert zemo_state.cards[cheap].location == 1
    assert zemo_state.cards[cheap].revealed
    assert cheap not in zemo_state.players[1].deck


def test_annihilus_mordo_and_iron_lad_native_runtime_rules() -> None:
    annihilus_state, annihilus = _state_with_card("Annihilus", location=0)
    movable = annihilus_state.new_card("Rock", 0, "board", location=0)
    annihilus_state.cards[movable].revealed = True
    annihilus_state.cards[movable].power_delta = -1
    annihilus_state.players[0].lanes[0].append(movable)
    blocked = annihilus_state.new_card("Rock", 0, "board", location=1)
    annihilus_state.cards[blocked].revealed = True
    annihilus_state.cards[blocked].power_delta = -1
    annihilus_state.players[0].lanes[1].append(blocked)
    for _ in range(4):
        enemy = annihilus_state.new_card("Rock", 1, "board", location=1)
        annihilus_state.cards[enemy].revealed = True
        annihilus_state.players[1].lanes[1].append(enemy)
    run_effects(annihilus_state, annihilus, "on_reveal", location=0, player=0)
    assert annihilus_state.cards[movable].owner == 1
    assert annihilus_state.cards[blocked].zone == "destroyed"

    mordo_state, mordo = _state_with_card("BaronMordo")
    top = mordo_state.new_card("MistyKnight", 1, "deck")
    mordo_state.players[1].deck.append(top)
    run_effects(mordo_state, mordo, "on_reveal", location=0, player=0)
    assert mordo_state.cost_of(top) == 6
    mordo_state.turn = 7
    assert mordo_state.cost_of(top) == 1

    iron_state, iron_lad = _state_with_card("IronLad")
    deck_top = iron_state.new_card("BlueMarvel", 0, "deck")
    iron_state.players[0].deck.append(deck_top)
    run_effects(iron_state, iron_lad, "on_reveal", location=0, player=0)
    assert iron_state.cards[iron_lad].copied_def_id == "BlueMarvel"
    assert iron_state._spec_of(iron_lad).statics == (
        {"op": "aura_other_cards", "amount": 1},
    )


def test_chameleon_absorbing_man_and_astral_copy_runtime_text() -> None:
    chameleon_state, chameleon = _state_with_card("Chameleon")
    same_turn = chameleon_state.new_card("BlueMarvel", 0, "board", location=0)
    chameleon_state.cards[same_turn].revealed = True
    chameleon_state.cards[same_turn].turn_resolved = chameleon_state.turn
    chameleon_state.players[0].lanes[0].append(same_turn)
    run_effects(chameleon_state, chameleon, "on_reveal", location=0, player=0)
    assert chameleon_state.cards[chameleon].copied_def_id == "BlueMarvel"
    assert chameleon_state._spec_of(chameleon).statics == (
        {"op": "aura_other_cards", "amount": 1},
    )

    absorbing_state, absorbing = _state_with_card("AbsorbingMan", location=1)
    previous = absorbing_state.new_card("Forge", 0, "board", location=0)
    absorbing_state.cards[previous].revealed = True
    absorbing_state.players[0].lanes[0].append(previous)
    absorbing_state.players[0].plays_in_order.extend((previous, absorbing))
    run_effects(absorbing_state, absorbing, "on_reveal", location=1, player=0)
    assert absorbing_state.cards[absorbing].copied_def_id == "Forge"
    assert absorbing_state._spec_of(absorbing).triggers[0]["event"] == "on_reveal"

    astral_state, astral = _state_with_card("AstralProjection")
    hand_card = astral_state.new_card("Forge", 0, "hand")
    astral_state.players[0].hand.append(hand_card)
    run_effects(astral_state, astral, "on_reveal", location=0, player=0)
    assert astral_state.cards[astral].copied_def_id == "Forge"


def test_absorbing_man_copies_effective_text_not_raw_card_identity() -> None:
    state, absorbing = _state_with_card("AbsorbingMan", location=1)
    previous = state.new_card("Forge", 0, "board", location=0)
    state.cards[previous].revealed = True
    state.cards[previous].copied_def_id = "Ironheart"
    state.players[0].lanes[0].append(previous)
    state.players[0].plays_in_order.extend((previous, absorbing))

    run_effects(state, absorbing, "on_reveal", location=1, player=0)

    assert state.cards[absorbing].copied_def_id == "Ironheart"


def test_on_reveal_typing_uses_card_keyword_not_internal_setup_trigger() -> None:
    snapshot = CatalogStore(DATA_DIR / "catalog").load_current()
    assert snapshot is not None
    registry = Registry.from_snapshot(snapshot)
    assert registry.card("RedOnslaught").has_keyword("ongoing")
    assert not registry.card("RedOnslaught").has_keyword("on_reveal")
    assert registry.card("ZombieNova").has_keyword("on_reveal")

    state, absorbing = _state_with_card(
        "AbsorbingMan", location=1, registry=registry
    )
    red_onslaught = state.new_card(
        "RedOnslaught", 0, "board", location=0
    )
    state.cards[red_onslaught].revealed = True
    state.players[0].lanes[0].append(red_onslaught)
    state.players[0].plays_in_order.extend((red_onslaught, absorbing))

    run_effects(state, absorbing, "on_reveal", location=1, player=0)

    assert state.cards[absorbing].copied_def_id is None

    merged_state, merged_absorbing = _state_with_card(
        "AbsorbingMan", location=1, registry=registry
    )
    zombie_nova = merged_state.new_card(
        "ZombieNova", 0, "board", location=0
    )
    merged_state.cards[zombie_nova].revealed = True
    merged_state.players[0].lanes[0].append(zombie_nova)
    merged_state.players[0].plays_in_order.extend(
        (zombie_nova, merged_absorbing)
    )

    run_effects(
        merged_state,
        merged_absorbing,
        "on_reveal",
        location=1,
        player=0,
    )

    assert merged_state.cards[merged_absorbing].copied_def_id == "ZombieNova"


def test_generation_mystique_magneto_and_namora_native_rules() -> None:
    maria_state, maria = _state_with_card("MariaHill")
    run_effects(maria_state, maria, "on_reveal", location=0, player=0)
    assert len(maria_state.players[0].hand) == 1
    assert maria_state.cost_of(maria_state.players[0].hand[0]) == 2

    fury_state, fury = _state_with_card("NickFury")
    run_effects(fury_state, fury, "on_reveal", location=0, player=0)
    assert len(fury_state.players[0].hand) == 3
    assert all(fury_state.cost_of(eid) == 6 for eid in fury_state.players[0].hand)

    mold_state, mold = _state_with_card("MasterMold")
    run_effects(mold_state, mold, "on_reveal", location=0, player=0)
    assert len(mold_state.players[1].hand) == 2
    assert all(
        mold_state.cards[eid].def_id == "Sentinel"
        for eid in mold_state.players[1].hand
    )

    mystique_state, mystique = _state_with_card("Mystique", location=1)
    previous = mystique_state.new_card("BlueMarvel", 0, "board", location=0)
    mystique_state.cards[previous].revealed = True
    mystique_state.players[0].lanes[0].append(previous)
    mystique_state.players[0].plays_in_order.extend((previous, mystique))
    run_effects(mystique_state, mystique, "on_reveal", location=1, player=0)
    assert mystique_state.cards[mystique].copied_def_id == "BlueMarvel"
    assert mystique_state._spec_of(mystique).statics == (
        {"op": "aura_other_cards", "amount": 1},
    )

    magneto_state, magneto = _state_with_card("Magneto", location=1)
    three = magneto_state.new_card("Cyclops", 1, "board", location=0)
    four = magneto_state.new_card("TheThing", 1, "board", location=2)
    cheap = magneto_state.new_card("Shocker", 1, "board", location=0)
    for eid in (three, four, cheap):
        magneto_state.cards[eid].revealed = True
        magneto_state.players[1].lanes[magneto_state.cards[eid].location].append(eid)
    run_effects(magneto_state, magneto, "on_reveal", location=1, player=0)
    assert magneto_state.cards[three].location == 1
    assert magneto_state.cards[four].location == 1
    assert magneto_state.cards[cheap].location == 0

    namora_state, namora = _state_with_card("Namora", location=2)
    alone = namora_state.new_card("Hulk", 0, "board", location=0)
    crowded_a = namora_state.new_card("Cyclops", 0, "board", location=1)
    crowded_b = namora_state.new_card("Shocker", 0, "board", location=1)
    for eid in (alone, crowded_a, crowded_b):
        namora_state.cards[eid].revealed = True
        namora_state.players[0].lanes[namora_state.cards[eid].location].append(eid)
    run_effects(namora_state, namora, "on_reveal", location=2, player=0)
    assert namora_state.card_power(alone) == 17
    assert namora_state.card_power(crowded_a) == 4
    assert namora_state.card_power(crowded_b) == 3


def test_mother_askani_man_spider_and_jessica_jones_delayed_rules() -> None:
    askani_state, askani = _state_with_card("MotherAskani")
    original = askani_state.new_card("Hulk", 0, "hand")
    askani_state.players[0].hand.append(original)
    run_effects(askani_state, askani, "on_reveal", location=0, player=0)
    copied = askani_state.players[0].hand[-1]
    assert copied != original
    assert askani_state.cards[copied].def_id == "Hulk"
    assert askani_state.cost_of(copied) == 5
    assert askani_state._spec_of(copied).power + askani_state.cards[copied].power_delta == 14

    spider_state, spider = _state_with_card("ManSpider", location=1)
    previous = spider_state.new_card("Hulk", 0, "board", location=0)
    spider_state.cards[previous].revealed = True
    spider_state.players[0].lanes[0].append(previous)
    spider_state.players[0].plays_in_order.extend((previous, spider))
    run_effects(spider_state, spider, "on_reveal", location=1, player=0)
    assert spider_state.cards[previous].zone == "merged"
    assert spider_state.card_power(spider) == 26

    jessica_state, jessica = _state_with_card("JessicaJones", location=0)
    run_effects(jessica_state, jessica, "on_reveal", location=0, player=0)
    jessica_state.turn = 5
    run_effects(jessica_state, jessica, "end_of_turn", location=0)
    assert jessica_state.card_power(jessica) == 10
    assert "skip_watch" not in jessica_state.cards[jessica].flags

    played_state, played_jessica = _state_with_card("JessicaJones", location=0)
    run_effects(played_state, played_jessica, "on_reveal", location=0, player=0)
    played_state.turn = 5
    follower = played_state.new_card("Hulk", 0, "board", location=0)
    played_state.players[0].plays_by_location[0].append(follower)
    run_effects(played_state, played_jessica, "end_of_turn", location=0)
    assert played_state.card_power(played_jessica) == 5


def test_dragon_anti_magneto_esme_and_kraglin_hand_deck_rules() -> None:
    dragon_state, dragon = _state_with_card("DragonLord", location=1)
    dragon_card = dragon_state.new_card("Hulk", 0, "hand")
    dragon_state.players[0].hand.append(dragon_card)
    run_effects(dragon_state, dragon, "on_reveal", location=1, player=0)
    assert dragon_state.cards[dragon_card].zone == "board"
    assert dragon_state.cards[dragon_card].location == 1

    anti_state, anti = _state_with_card("AntiPolarMagneto", location=0)
    hand_cards = []
    for def_id in ("Cyclops", "TheThing", "Shocker"):
        eid = anti_state.new_card(def_id, 0, "hand")
        anti_state.players[0].hand.append(eid)
        hand_cards.append(eid)
    run_effects(anti_state, anti, "on_reveal", location=0, player=0)
    assert all(anti_state.cards[eid].zone == "board" for eid in hand_cards[:2])
    assert {anti_state.cards[eid].location for eid in hand_cards[:2]} == {1, 2}
    assert anti_state.cards[hand_cards[2]].zone == "hand"

    esme_state, esme = _state_with_card("EsmeCuckoo")
    deck_card = esme_state.new_card("Hulk", 0, "deck")
    esme_state.players[0].deck.append(deck_card)
    run_effects(esme_state, esme, "on_reveal", location=0, player=0)
    copied = esme_state.players[0].hand[0]
    assert esme_state.cards[copied].def_id == "Hulk"
    assert esme_state.cost_of(copied) == 3
    assert esme_state._spec_of(copied).power + esme_state.cards[copied].power_delta == 4
    assert deck_card in esme_state.players[0].deck

    kraglin_state, kraglin = _state_with_card("Kraglin")
    cheap = kraglin_state.new_card("MistyKnight", 0, "deck")
    kraglin_state.players[0].deck.append(cheap)
    run_effects(kraglin_state, kraglin, "on_reveal", location=0, player=0)
    assert kraglin_state.cards[cheap].zone == "removed"
    assert kraglin_state.card_power(kraglin) == 9

    energy_state, energy_kraglin = _state_with_card("Kraglin")
    expensive = energy_state.new_card("Hulk", 0, "deck")
    energy_state.players[0].deck.append(expensive)
    run_effects(energy_state, energy_kraglin, "on_reveal", location=0, player=0)
    assert energy_state.players[0].flags["energy_next_turn"] == 2


def test_mind_shot_draws_and_lamentis_draws_then_banishes() -> None:
    shot_state, shot = _state_with_card("MindShot")
    draw_card = shot_state.new_card("Hulk", 0, "deck")
    shot_state.players[0].deck.append(draw_card)
    run_effects(shot_state, shot, "on_reveal", location=0, player=0)
    assert shot_state.cards[draw_card].zone == "hand"

    lamentis = MatchState(seed=31)
    lamentis.locations = [LocationInPlay("Lamentis1", revealed=True)] + [
        LocationInPlay("Ruins", revealed=True) for _ in range(2)
    ]
    old_decks = []
    for owner in (0, 1):
        for _ in range(5):
            eid = lamentis.new_card("Hulk", owner, "deck")
            lamentis.players[owner].deck.append(eid)
            old_decks.append(eid)
    from snapbot.engine.rules import apply_location_reveal

    apply_location_reveal(lamentis, 0)
    assert len(lamentis.players[0].hand) == 3
    assert len(lamentis.players[1].hand) == 3
    assert not lamentis.players[0].deck
    assert not lamentis.players[1].deck
    assert sum(lamentis.cards[eid].zone == "removed" for eid in old_decks) == 4


def test_luna_snow_and_ice_cube_energy_and_full_side_destruction() -> None:
    luna_state, luna = _state_with_card("LunaSnow", location=1)
    run_effects(luna_state, luna, "on_reveal", location=1, player=0)
    zero_cube = next(
        eid
        for eid in luna_state.players[0].lanes[1]
        if luna_state.cards[eid].def_id == "IceCube"
    )
    one_cube = next(
        eid
        for eid in luna_state.players[1].lanes[1]
        if luna_state.cards[eid].def_id == "IceCube"
    )
    assert luna_state.cards[zero_cube].revealed
    assert luna_state.cards[one_cube].revealed

    luna_state.players[0].energy = 0
    run_effects(luna_state, zero_cube, "start_of_turn", location=1)
    assert luna_state.players[0].energy == 1
    assert luna_state.cards[zero_cube].zone == "board"

    full_state, full_luna = _state_with_card("LunaSnow", location=0)
    run_effects(full_state, full_luna, "on_reveal", location=0, player=0)
    cube = next(
        eid
        for eid in full_state.players[0].lanes[0]
        if full_state.cards[eid].def_id == "IceCube"
    )
    for _ in range(2):
        filler = full_state.new_card("Rock", 0, "board", location=0)
        full_state.cards[filler].revealed = True
        full_state.players[0].lanes[0].append(filler)
    assert len(full_state.players[0].lanes[0]) == 4
    run_effects(full_state, cube, "start_of_turn", location=0)
    assert full_state.cards[cube].zone == "destroyed"


def test_makkari_morgan_negasonic_once_and_future_and_odin() -> None:
    makkari_state = MatchState(seed=41)
    makkari_state.locations = [
        LocationInPlay("Ruins", revealed=True) for _ in range(3)
    ]
    makkari = makkari_state.new_card("Makkari", 0, "hand")
    makkari_state.players[0].hand.append(makkari)
    run_effects(makkari_state, makkari, "end_of_turn")
    assert makkari_state.cards[makkari].zone == "board"
    assert makkari_state.cards[makkari].location in range(3)

    morgan_state, morgan = _state_with_card("MorganLeFay")
    discarded = morgan_state.new_card("Hulk", 0, "hand")
    morgan_state.players[0].hand.append(discarded)
    assert morgan_state.discard(discarded)
    destroyed = morgan_state.new_card("Cyclops", 0, "board", location=1)
    morgan_state.cards[destroyed].revealed = True
    morgan_state.players[0].lanes[1].append(destroyed)
    assert morgan_state.destroy(destroyed)
    run_effects(morgan_state, morgan, "on_reveal", location=0, player=0)
    for eid in (discarded, destroyed):
        assert morgan_state.cards[eid].zone == "hand"
        assert morgan_state._spec_of(eid).power + morgan_state.cards[eid].power_delta == (
            morgan_state.registry.card(morgan_state.cards[eid].def_id).power + 3
        )

    negasonic_state, negasonic = _state_with_card(
        "NegasonicTeenageWarhead", location=0
    )
    enemy = negasonic_state.new_card("Hulk", 1, "board", location=0)
    negasonic_state.cards[enemy].revealed = True
    negasonic_state.players[1].lanes[0].append(enemy)
    negasonic_state.fire_trigger(
        "when_card_played_here",
        card=enemy,
        location=0,
        player=1,
    )
    assert negasonic_state.cards[enemy].zone == "destroyed"
    second_enemy = negasonic_state.new_card("Hulk", 1, "board", location=0)
    negasonic_state.cards[second_enemy].revealed = True
    negasonic_state.players[1].lanes[0].append(second_enemy)
    negasonic_state.fire_trigger(
        "when_card_played_here",
        card=second_enemy,
        location=0,
        player=1,
    )
    assert negasonic_state.cards[second_enemy].zone == "board"
    assert negasonic_state.cards[negasonic].flags["used_once_per_game"]

    future_state, future = _state_with_card("OnceAndFuture", location=0)
    lower = future_state.new_card("Rock", 0, "board", location=0)
    higher = future_state.new_card("Hulk", 0, "board", location=0)
    for eid in (lower, higher):
        future_state.cards[eid].revealed = True
        future_state.players[0].lanes[0].append(eid)
    run_effects(future_state, future, "on_reveal", location=0, player=0)
    assert future_state.cards[lower].zone == "deck"
    assert higher in future_state.players[0].lanes[0]
    assert future_state.players[0].flags["energy_next_turn"] == 2

    odin_state, odin = _state_with_card("Odin", location=0)
    forge = odin_state.new_card("Forge", 0, "board", location=0)
    odin_state.cards[forge].revealed = True
    odin_state.players[0].lanes[0].append(forge)
    run_effects(odin_state, odin, "on_reveal", location=0, player=0)
    assert odin_state.players[0].flags["next_card_power"] == 2


def test_diamondback_jack_flag_victoria_and_fuxi_filtered_auras() -> None:
    diamond_state, diamondback = _state_with_card("Diamondback", location=0)
    debuffed = diamond_state.new_card("Rock", 1, "board", location=0)
    positive = diamond_state.new_card("Hulk", 1, "board", location=0)
    for eid in (debuffed, positive):
        diamond_state.cards[eid].revealed = True
        diamond_state.players[1].lanes[0].append(eid)
    diamond_state.cards[debuffed].power_delta = -1
    diamond_state.invalidate_power()
    assert diamond_state.card_power(debuffed) == -3
    assert diamond_state.card_power(positive) == 12
    assert diamond_state.card_power(diamondback) == 3

    jack_state, jack = _state_with_card("JackFlag", location=0)
    increased = jack_state.new_card("Hulk", 0, "board", location=0)
    other_location = jack_state.new_card("Hulk", 0, "board", location=1)
    for eid in (increased, other_location):
        jack_state.cards[eid].revealed = True
        jack_state.players[0].lanes[jack_state.cards[eid].location].append(eid)
    jack_state.cards[increased].power_delta = 2
    jack_state.cards[other_location].power_delta = 2
    jack_state.invalidate_power()
    assert jack_state.card_power(increased) == 16
    assert jack_state.card_power(other_location) == 14

    victoria_state, victoria = _state_with_card("VictoriaHand", location=0)
    created_in_hand = victoria_state.new_card("Hulk", 0, "hand", created=True)
    created_in_hand_state = victoria_state.cards[created_in_hand]
    created_in_hand_state.zone = "board"
    created_in_hand_state.location = 0
    created_in_hand_state.revealed = True
    victoria_state.players[0].lanes[0].append(created_in_hand)
    created_on_board = victoria_state.new_card(
        "Hulk", 0, "board", location=0, created=True
    )
    victoria_state.cards[created_on_board].revealed = True
    victoria_state.players[0].lanes[0].append(created_on_board)
    victoria_state.invalidate_power()
    assert victoria_state.card_power(created_in_hand) == 14
    assert victoria_state.card_power(created_on_board) == 12

    fuxi_state, fuxi = _state_with_card("SwordOfFuXi", location=0)
    lin_here = fuxi_state.new_card("LinLie", 0, "board", location=0)
    lin_elsewhere = fuxi_state.new_card("LinLie", 0, "board", location=1)
    for eid in (lin_here, lin_elsewhere):
        fuxi_state.cards[eid].revealed = True
        fuxi_state.players[0].lanes[fuxi_state.cards[eid].location].append(eid)
    fuxi_state.invalidate_power()
    base_power = fuxi_state.registry.card("LinLie").power
    assert fuxi_state.card_power(lin_here) == base_power + 8
    assert fuxi_state.card_power(lin_elsewhere) == base_power


def test_red_hulk_isca_mary_jane_and_zombie_power_man_end_turn() -> None:
    red_hulk_state = MatchState(seed=23)
    red_hulk_state.locations = [
        LocationInPlay("Ruins", revealed=True) for _ in range(3)
    ]
    red_hulk = red_hulk_state.new_card("RedHulk", 0, "hand")
    red_hulk_state.players[0].hand.append(red_hulk)
    red_hulk_state.players[1].energy = 2
    run_effects(red_hulk_state, red_hulk, "end_of_turn")
    assert red_hulk_state.cards[red_hulk].power_delta == 3
    red_hulk_state.players[1].energy = 0
    run_effects(red_hulk_state, red_hulk, "end_of_turn")
    assert red_hulk_state.cards[red_hulk].power_delta == 3

    isca_state, isca = _state_with_card("Isca", location=1)
    enemy = isca_state.new_card("Hulk", 1, "board", location=1)
    isca_state.cards[enemy].revealed = True
    isca_state.players[1].lanes[1].append(enemy)
    run_effects(isca_state, isca, "end_of_turn", location=1)
    assert isca_state.card_power(isca) == 4
    run_effects(isca_state, isca, "end_of_turn", location=1)
    assert isca_state.card_power(isca) == 8

    mary_state, mary = _state_with_card("MaryJane", location=0)
    mover = mary_state.new_card("Hulk", 0, "board", location=1)
    stationary = mary_state.new_card("Hulk", 0, "board", location=2)
    for eid in (mover, stationary):
        mary_state.cards[eid].revealed = True
        mary_state.players[0].lanes[mary_state.cards[eid].location].append(eid)
    assert mary_state.move_card(mover, 0)
    run_effects(mary_state, mary, "end_of_turn", location=0)
    assert mary_state.card_power(mover) == 13
    assert mary_state.card_power(stationary) == 12

    zombie_state, zombie = _state_with_card("ZombiePowerMan", location=0)
    ally = zombie_state.new_card("Hulk", 0, "board", location=0)
    zombie_state.cards[ally].revealed = True
    zombie_state.players[0].lanes[0].append(ally)
    leftmost = zombie_state.new_card("MistyKnight", 0, "hand")
    rightmost = zombie_state.new_card("Hulk", 0, "hand")
    zombie_state.players[0].hand.extend((leftmost, rightmost))
    run_effects(zombie_state, zombie, "end_of_turn", location=0)
    assert zombie_state.cards[leftmost].zone == "discard"
    assert zombie_state.cards[rightmost].zone == "hand"


def test_titania_elsa_echo_and_silk_play_here_filters() -> None:
    titania_state, titania = _state_with_card("Titania", location=0)
    far_card = titania_state.new_card("Hulk", 0, "board", location=1)
    titania_state.cards[far_card].revealed = True
    titania_state.players[0].lanes[1].append(far_card)
    titania_state.fire_trigger(
        "when_card_played_here",
        card=far_card,
        location=1,
        player=0,
    )
    assert titania_state.cards[titania].owner == 0
    titania_state.fire_trigger(
        "when_card_played_here",
        card=titania,
        location=0,
        player=0,
    )
    assert titania_state.cards[titania].owner == 0
    local_card = titania_state.new_card("Hulk", 1, "board", location=0)
    titania_state.cards[local_card].revealed = True
    titania_state.players[1].lanes[0].append(local_card)
    titania_state.fire_trigger(
        "when_card_played_here",
        card=local_card,
        location=0,
        player=1,
    )
    assert titania_state.cards[titania].owner == 1

    elsa_state, elsa = _state_with_card("ElsaBloodstone", location=0)
    for def_id in ("Cyclops", "Shocker", "MistyKnight"):
        eid = elsa_state.new_card(def_id, 0, "board", location=0)
        elsa_state.cards[eid].revealed = True
        elsa_state.players[0].lanes[0].append(eid)
    filling = elsa_state.new_card("Hulk", 0, "board", location=0)
    elsa_state.cards[filling].revealed = True
    elsa_state.players[0].lanes[0].append(filling)
    elsa_state.fire_trigger(
        "when_card_played_here",
        card=filling,
        location=0,
        player=0,
    )
    assert elsa_state.cards[filling].power_delta == 2

    echo_state, echo = _state_with_card("Echo", location=0)
    ongoing = echo_state.new_card("Armor", 1, "board", location=0)
    echo_state.cards[ongoing].revealed = True
    echo_state.players[1].lanes[0].append(ongoing)
    echo_state.fire_trigger(
        "when_card_played_here",
        card=ongoing,
        location=0,
        player=1,
    )
    assert echo_state.cards[ongoing].no_ability

    silk_state, silk = _state_with_card("Silk", location=0)
    far = silk_state.new_card("Hulk", 1, "board", location=1)
    silk_state.cards[far].revealed = True
    silk_state.players[1].lanes[1].append(far)
    silk_state.fire_trigger(
        "when_card_played_here",
        card=far,
        location=1,
        player=1,
    )
    assert silk_state.cards[silk].location == 0

    lockheed_state, lockheed = _state_with_card("Lockheed", location=0)
    one_cost = lockheed_state.new_card("MistyKnight", 0, "board", location=0)
    lockheed_state.cards[one_cost].revealed = True
    lockheed_state.players[0].lanes[0].append(one_cost)
    lockheed_state.players[0].plays_in_order.append(one_cost)
    enemy = lockheed_state.new_card("Hulk", 1, "board", location=0)
    lockheed_state.cards[enemy].revealed = True
    lockheed_state.players[1].lanes[0].append(enemy)
    run_effects(lockheed_state, lockheed, "end_of_turn", location=0)
    assert lockheed_state.card_power(enemy) == 10


def test_thaddeus_marvel_boy_and_eson_end_of_turn_card_flow() -> None:
    ross_state, ross = _state_with_card("ThaddeusRoss")
    weak = ross_state.new_card("MistyKnight", 0, "deck")
    strong = ross_state.new_card("Hulk", 0, "deck")
    ross_state.players[0].deck.extend((weak, strong))
    ross_state.players[1].energy = 1
    run_effects(ross_state, ross, "end_of_turn", location=0)
    assert ross_state.cards[weak].zone == "deck"
    assert ross_state.cards[strong].zone == "hand"
    assert strong in ross_state.players[0].hand

    marvel_state, marvel = _state_with_card("MarvelBoy")
    one_costs = []
    for location in range(3):
        eid = marvel_state.new_card("MistyKnight", 0, "board", location=location)
        marvel_state.cards[eid].revealed = True
        marvel_state.players[0].lanes[location].append(eid)
        one_costs.append(eid)
    extra = marvel_state.new_card("MistyKnight", 0, "board", location=0)
    marvel_state.cards[extra].revealed = True
    marvel_state.players[0].lanes[0].append(extra)
    one_costs.append(extra)
    two_cost = marvel_state.new_card("Shocker", 0, "board", location=1)
    marvel_state.cards[two_cost].revealed = True
    marvel_state.players[0].lanes[1].append(two_cost)
    run_effects(marvel_state, marvel, "end_of_turn", location=0)
    assert sum(marvel_state.cards[eid].power_delta == 1 for eid in one_costs) == 3
    assert marvel_state.cards[two_cost].power_delta == 0

    eson_state, eson = _state_with_card("Eson", location=0)
    created = eson_state.new_card("Hulk", 0, "hand", created=True)
    ordinary = eson_state.new_card("Cyclops", 0, "hand")
    eson_state.players[0].hand.extend((created, ordinary))
    run_effects(eson_state, eson, "end_of_turn", location=0)
    assert eson_state.cards[created].zone == "board"
    assert eson_state.cards[created].location == 0
    assert eson_state.cards[created].revealed
    assert eson_state.cards[ordinary].zone == "hand"


def test_thaddeus_respects_full_hand_limit() -> None:
    ross_state, ross = _state_with_card("ThaddeusRoss")
    for _ in range(7):
        filler = ross_state.new_card("MistyKnight", 0, "hand")
        ross_state.players[0].hand.append(filler)
    strong = ross_state.new_card("Hulk", 0, "deck")
    ross_state.players[0].deck.append(strong)
    ross_state.players[1].energy = 1

    run_effects(ross_state, ross, "end_of_turn", location=0)

    assert len(ross_state.players[0].hand) == 7
    assert ross_state.cards[strong].zone == "deck"


def test_mr_fantastic_and_beast_frontline_and_backline_modes() -> None:
    snapshot = CatalogStore(DATA_DIR / "catalog").load_current()
    assert snapshot is not None
    registry = Registry.from_snapshot(snapshot)
    state, card = _state_with_card(
        "MrFantasticAndBeast",
        registry=registry,
    )
    state.players[0].hand.clear()
    state.cards[card].slot_index = 0

    run_effects(state, card, "on_reveal", location=0, player=0)

    assert len(state.players[0].hand) == 1
    created_eid = state.players[0].hand[0]
    created = state.cards[created_eid]
    assert state._spec_of(created_eid).kind == "character"
    assert created.created_turn is not None
    assert created.power_delta == 3

    state.cards[card].slot_index = 2
    ally = state.new_card("MistyKnight", 0, "board", location=0, created=True)
    state.cards[ally].revealed = True
    state.cards[ally].slot_index = 0
    state.players[0].lanes[0].append(ally)
    state.invalidate_power()
    assert state.card_power(card) == 4

    state.cards[card].slot_index = 0
    state.invalidate_power()
    assert state.card_power(card) == 3


def test_native_play_restrictions_and_ongoing_conditions() -> None:
    crossbones, _ = _state_with_card("Hulk")
    card = crossbones.new_card("Crossbones", 0, "hand")
    crossbones.players[0].hand.append(card)
    crossbones.players[0].energy = 10
    assert crossbones.can_play(0, card, 0)
    enemy = crossbones.new_card("Abomination", 1, "board", location=1)
    crossbones.players[1].lanes[1].append(enemy)
    assert not crossbones.can_play(0, card, 1)

    cull, _ = _state_with_card("MistyKnight")
    card = cull.new_card("CullObsidian", 0, "hand")
    cull.players[0].hand.append(card)
    cull.players[0].energy = 10
    assert cull.can_play(0, card, 0)
    assert not cull.can_play(0, card, 1)

    maw, _ = _state_with_card("MistyKnight")
    card = maw.new_card("EbonyMaw", 0, "hand")
    maw.players[0].hand.append(card)
    maw.players[0].energy = 10
    maw.turn = 4
    assert not maw.can_play(0, card, 0)

    wild, wild_eid = _state_with_card("WildChild")
    wild.players[0].discard_count = 1
    wild.players[0].destroyed.append(999)
    assert wild.card_power(wild_eid) == 9


def test_exact_play_conditions_surtur_thena_and_doom_2099() -> None:
    surtur_state, surtur = _state_with_card("Surtur")
    surtur_state.turn = 3
    hulk = surtur_state.new_card("Hulk", 0, "hand")
    surtur_state.players[0].hand.append(hulk)
    surtur_state.players[0].energy = 10
    assert surtur_state.play_card(0, hulk, 1)
    assert surtur_state.card_power(surtur) == 7

    thena_state, thena = _state_with_card("Thena")
    thena_state.players[0].cards_played_this_turn = 2
    run_effects(
        thena_state,
        thena,
        "end_of_turn",
        location=thena_state.cards[thena].location,
    )
    assert thena_state.card_power(thena) == 3

    doom_state, doom = _state_with_card("Doom2099")
    doom_state.players[0].cards_played_this_turn = 1
    run_effects(
        doom_state,
        doom,
        "end_of_turn",
        location=doom_state.cards[doom].location,
    )
    assert any(
        doom_state.cards[eid].def_id == "DoomBot2099"
        for eid in doom_state.all_board_cards()
    )


def test_widows_bite_blocks_owner_draws() -> None:
    state = MatchState(seed=5)
    bite = state.new_card("WidowsBite", 0, "hand")
    state.players[0].hand.append(bite)
    drawable = state.new_card("Hulk", 0, "deck")
    state.players[0].deck.append(drawable)

    assert state.draw(0, 1) == []
    assert drawable in state.players[0].deck


def test_deck_hand_cost_and_energy_native_effects() -> None:
    agent_venom_state, agent_venom = _state_with_card("AgentVenom")
    hulk = agent_venom_state.new_card("Hulk", 0, "deck")
    agent_venom_state.players[0].deck.append(hulk)
    run_effects(
        agent_venom_state,
        agent_venom,
        "on_reveal",
        location=agent_venom_state.cards[agent_venom].location,
        player=0,
    )
    assert (
        agent_venom_state.registry.card("Hulk").power
        + agent_venom_state.cards[hulk].power_delta
        == 3
    )

    bast_state, bast = _state_with_card("Bast")
    hand_card = bast_state.new_card("Hulk", 0, "hand")
    bast_state.players[0].hand.append(hand_card)
    run_effects(
        bast_state,
        bast,
        "on_reveal",
        location=bast_state.cards[bast].location,
        player=0,
    )
    assert (
        bast_state.registry.card("Hulk").power
        + bast_state.cards[hand_card].power_delta
        == 3
    )

    anti_venom_state, anti_venom = _state_with_card("AntiVenom")
    top = anti_venom_state.new_card("Hulk", 0, "deck")
    anti_venom_state.players[0].deck.append(top)
    run_effects(
        anti_venom_state,
        anti_venom,
        "on_reveal",
        location=anti_venom_state.cards[anti_venom].location,
        player=0,
    )
    assert anti_venom_state.cost_of(top) == 0
    assert (
        anti_venom_state.registry.card("Hulk").power
        + anti_venom_state.cards[top].power_delta
        == 0
    )

    zabu_state, zabu = _state_with_card("Zabu")
    four_cost = zabu_state.new_card("TheThing", 0, "deck")
    zabu_state.players[0].deck.append(four_cost)
    run_effects(
        zabu_state,
        zabu,
        "on_reveal",
        location=zabu_state.cards[zabu].location,
        player=0,
    )
    assert zabu_state.cost_of(four_cost) == 3

    havoc_state, havoc = _state_with_card("EntropicHavok")
    havoc_state.players[1].energy = 3
    run_effects(
        havoc_state,
        havoc,
        "start_of_turn",
        location=havoc_state.cards[havoc].location,
    )
    assert havoc_state.players[0].energy == 1
    assert havoc_state.players[1].energy == 2

    electro_state, electro = _state_with_card("Electro")
    electro_state.players[0].cards_played_this_turn = 1
    other = electro_state.new_card("Cyclops", 0, "hand")
    electro_state.players[0].hand.append(other)
    electro_state.players[0].energy = 10
    assert not electro_state.can_play(0, other, 1)


def test_doctor_doom_creates_revealed_doom_bots() -> None:
    state, doom = _state_with_card("DrDoom")
    run_effects(
        state,
        doom,
        "on_reveal",
        location=state.cards[doom].location,
        player=0,
    )
    bots = [
        eid
        for eid in state.all_board_cards()
        if state.cards[eid].def_id == "DoomBot"
    ]
    assert len(bots) == 2
    assert all(state.cards[eid].revealed for eid in bots)
    assert all(state.card_power(eid) == 5 for eid in bots)


def test_filtered_ongoing_auras_and_counting() -> None:
    kazar_state, _ = _state_with_card("KaZar")
    cheap = kazar_state.new_card("MistyKnight", 0, "board", location=0)
    kazar_state.cards[cheap].revealed = True
    kazar_state.players[0].lanes[0].append(cheap)
    kazar_state.invalidate_power()
    assert kazar_state.card_power(cheap) == 3

    patriot_state, _ = _state_with_card("Patriot")
    vanilla = patriot_state.new_card("Hulk", 0, "board", location=0)
    patriot_state.cards[vanilla].revealed = True
    patriot_state.players[0].lanes[0].append(vanilla)
    patriot_state.invalidate_power()
    assert patriot_state.card_power(vanilla) == 14

    red_skull_state, _ = _state_with_card("RedSkull")
    enemy = red_skull_state.new_card("Hulk", 1, "board", location=0)
    red_skull_state.cards[enemy].revealed = True
    red_skull_state.players[1].lanes[0].append(enemy)
    red_skull_state.invalidate_power()
    assert red_skull_state.card_power(enemy) == 14

    goliath_state, goliath = _state_with_card("Goliath")
    for def_id in ("KaZar", "Vision"):
        eid = goliath_state.new_card(def_id, 0, "board", location=0)
        goliath_state.cards[eid].revealed = True
        goliath_state.players[0].lanes[0].append(eid)
    goliath_state.invalidate_power()
    assert goliath_state.card_power(goliath) == 2

    gorr_state, gorr = _state_with_card("Gorr")
    for def_id in ("WhiteTiger", "DrDoom"):
        eid = gorr_state.new_card(def_id, 0, "board", location=0)
        gorr_state.cards[eid].revealed = True
        gorr_state.players[0].lanes[0].append(eid)
    gorr_state.invalidate_power()
    assert gorr_state.card_power(gorr) == 5


def test_area_set_power_affliction_and_hand_discard() -> None:
    valkyrie_state, valkyrie = _state_with_card("Valkyrie")
    ally = valkyrie_state.new_card("Hulk", 0, "board", location=0)
    enemy = valkyrie_state.new_card("Abomination", 1, "board", location=0)
    for owner, eid in ((0, ally), (1, enemy)):
        valkyrie_state.cards[eid].revealed = True
        valkyrie_state.players[owner].lanes[0].append(eid)
    valkyrie_state.invalidate_power()
    run_effects(
        valkyrie_state,
        valkyrie,
        "on_reveal",
        location=0,
        player=0,
    )
    assert valkyrie_state.card_power(ally) == 3
    assert valkyrie_state.card_power(enemy) == 3

    hazmat_state, hazmat = _state_with_card("Hazmat")
    enemy = hazmat_state.new_card("Hulk", 1, "board", location=1)
    hazmat_state.cards[enemy].revealed = True
    hazmat_state.players[1].lanes[1].append(enemy)
    hazmat_state.invalidate_power()
    run_effects(
        hazmat_state,
        hazmat,
        "on_reveal",
        location=hazmat_state.cards[hazmat].location,
        player=0,
    )
    assert hazmat_state.card_power(enemy) == 11

    modok_state, modok = _state_with_card("Modok")
    hand = modok_state.new_card("Hulk", 0, "hand")
    modok_state.players[0].hand.append(hand)
    run_effects(
        modok_state,
        modok,
        "on_reveal",
        location=modok_state.cards[modok].location,
        player=0,
    )
    assert modok_state.cards[hand].zone == "discard"


def test_rhino_rockslide_polaris_jane_and_maximus() -> None:
    rhino_state, rhino = _state_with_card("Rhino")
    run_effects(
        rhino_state,
        rhino,
        "on_reveal",
        location=0,
        player=0,
    )
    assert any(
        rhino_state.cards[eid].def_id == "Rock"
        for eid in rhino_state.players[0].lanes[0]
    )

    rockslide_state, rockslide = _state_with_card("Rockslide")
    run_effects(
        rockslide_state,
        rockslide,
        "on_reveal",
        location=0,
        player=0,
    )
    assert sum(
        rockslide_state.cards[eid].def_id == "Rock"
        for eid in rockslide_state.players[1].deck
    ) == 2

    polaris_state, polaris = _state_with_card("Polaris")
    enemy = polaris_state.new_card("MistyKnight", 1, "board", location=1)
    polaris_state.cards[enemy].revealed = True
    polaris_state.players[1].lanes[1].append(enemy)
    run_effects(
        polaris_state,
        polaris,
        "on_reveal",
        location=0,
        player=0,
    )
    assert polaris_state.cards[enemy].location == 0

    jane_state, jane = _state_with_card("JaneFoster")
    zero_cost = jane_state.new_card("Yellowjacket", 0, "deck")
    jane_state.players[0].deck.append(zero_cost)
    run_effects(
        jane_state,
        jane,
        "on_reveal",
        location=0,
        player=0,
    )
    assert zero_cost in jane_state.players[0].hand

    maximus_state, maximus = _state_with_card("Maximus")
    first = maximus_state.new_card("Hulk", 1, "deck")
    second = maximus_state.new_card("Cyclops", 1, "deck")
    maximus_state.players[1].deck.extend((first, second))
    run_effects(
        maximus_state,
        maximus,
        "on_reveal",
        location=0,
        player=0,
    )
    assert len(maximus_state.players[1].hand) == 2


def test_move_trigger_power_and_enemy_move_restriction() -> None:
    torch_state, torch = _state_with_card("HumanTorch")
    assert torch_state.move_card(torch, 1)
    assert torch_state.card_power(torch) == 4

    kingpin_state, kingpin = _state_with_card("Kingpin")
    enemy = kingpin_state.new_card("Hulk", 1, "board", location=1)
    kingpin_state.cards[enemy].revealed = True
    kingpin_state.players[1].lanes[1].append(enemy)
    assert kingpin_state.move_card(enemy, 0)
    assert kingpin_state.cards[enemy].power_delta == -2

    mercury_state, _ = _state_with_card("Mercury")
    trapped = mercury_state.new_card("Hulk", 1, "board", location=0)
    mercury_state.cards[trapped].revealed = True
    mercury_state.players[1].lanes[0].append(trapped)
    assert not mercury_state.move_card(trapped, 1)

    spider_state, spider = _state_with_card("SpiderMan2099")
    enemy = spider_state.new_card("Hulk", 1, "board", location=1)
    spider_state.cards[enemy].revealed = True
    spider_state.players[1].lanes[1].append(enemy)
    assert spider_state.move_card(spider, 1)
    assert spider_state.cards[enemy].power_delta == -3


def test_jeff_ignores_movement_restriction() -> None:
    state, jeff = _state_with_card("JeffTheBabyLandShark")
    state.locations[0] = type(state.locations[0])("IslandPrison", revealed=True)

    assert state.move_card(jeff, 1)


def test_destroyed_replacement_rules() -> None:
    bucky_state, bucky = _state_with_card("BuckyBarnes")
    assert bucky_state.destroy(bucky)
    replacements = [
        eid
        for eid in bucky_state.players[0].lanes[0]
        if bucky_state.cards[eid].def_id == "WinterSoldier"
    ]
    assert len(replacements) == 1
    assert bucky_state.card_power(replacements[0]) == 8

    air_state, air_walker = _state_with_card("AirWalker")
    four_cost = air_state.new_card("TheThing", 0, "hand")
    air_state.players[0].hand.append(four_cost)
    assert air_state.destroy(air_walker)
    assert air_state.cards[four_cost].location == 0
    assert four_cost in air_state.players[0].lanes[0]

    wade_state, wade = _state_with_card("WadeWilson")
    one_cost = wade_state.new_card("MistyKnight", 0, "deck")
    wade_state.players[0].deck.append(one_cost)
    assert wade_state.destroy(wade)
    assert wade_state.cards[one_cost].location == 0
    assert wade_state.cards[one_cost].power_delta == 2

    headpool_state, headpool = _state_with_card("Headpool")
    another = headpool_state.new_card("Hulk", 0, "hand")
    headpool_state.players[0].hand.append(another)
    assert headpool_state.destroy(headpool)
    assert headpool in headpool_state.players[0].hand
    assert headpool_state.cards[another].power_delta == 1


def test_dynamic_cost_auras_and_self_reductions() -> None:
    sera_state, _ = _state_with_card("Sera")
    hulk = sera_state.new_card("Hulk", 0, "hand")
    sera_state.players[0].hand.append(hulk)
    assert sera_state.cost_of(hulk) == 5

    quinjet_state, _ = _state_with_card("Quinjet")
    created = quinjet_state.new_card("Hulk", 0, "hand", created=True)
    quinjet_state.players[0].hand.append(created)
    assert quinjet_state.cost_of(created) == 5

    mockingbird_state, mockingbird = _state_with_card("Mockingbird")
    for _ in range(2):
        eid = mockingbird_state.new_card(
            "Rock", 0, "board", location=0, created=True
        )
        mockingbird_state.cards[eid].revealed = True
        mockingbird_state.players[0].lanes[0].append(eid)
    assert mockingbird_state.cost_of(mockingbird) == 4

    skaar_state, skaar = _state_with_card("Skaar")
    for _ in range(2):
        eid = skaar_state.new_card("Hulk", 0, "board", location=1)
        skaar_state.cards[eid].revealed = True
        skaar_state.players[0].lanes[1].append(eid)
    assert skaar_state.cost_of(skaar) == 3

    fisk_state, fisk = _state_with_card("WilsonFisk")
    assert fisk_state.cost_of(fisk) == 3

    monstro_state, monstro = _state_with_card("MonstroOctopus")
    top = monstro_state.new_card("Hulk", 0, "deck")
    monstro_state.players[0].deck.append(top)
    assert monstro_state.cost_of(monstro) == 2


def test_combat_and_hand_affliction_native_rules() -> None:
    ares_state, ares = _state_with_card("Ares")
    own_deck = [
        ares_state.new_card("Hulk", 0, "deck"),
        ares_state.new_card("Cyclops", 0, "deck"),
        ares_state.new_card("Hulk", 0, "deck"),
    ]
    enemy_deck = [
        ares_state.new_card("Rock", 1, "deck"),
        ares_state.new_card("Rock", 1, "deck"),
        ares_state.new_card("Rock", 1, "deck"),
    ]
    ares_state.players[0].deck.extend(own_deck)
    ares_state.players[1].deck.extend(enemy_deck)
    run_effects(
        ares_state,
        ares,
        "on_reveal",
        location=ares_state.cards[ares].location,
        player=0,
    )
    assert ares_state.card_power(ares) == 13

    laufey_state, laufey = _state_with_card("Laufey")
    ally = laufey_state.new_card("Cyclops", 0, "board", location=0)
    enemy = laufey_state.new_card("Hulk", 1, "board", location=0)
    for owner, eid in ((0, ally), (1, enemy)):
        laufey_state.cards[eid].revealed = True
        laufey_state.players[owner].lanes[0].append(eid)
    laufey_state.invalidate_power()
    run_effects(
        laufey_state,
        laufey,
        "on_reveal",
        location=0,
        player=0,
    )
    assert laufey_state.card_power(laufey) == 7
    assert laufey_state.card_power(ally) == 3
    assert laufey_state.card_power(enemy) == 11

    scorpion_state, scorpion = _state_with_card("Scorpion")
    enemy_hand = scorpion_state.new_card("Hulk", 1, "hand")
    scorpion_state.players[1].hand.append(enemy_hand)
    run_effects(
        scorpion_state,
        scorpion,
        "on_reveal",
        location=scorpion_state.cards[scorpion].location,
        player=0,
    )
    assert scorpion_state.cards[enemy_hand].power_delta == -1


def test_kahhori_distributes_one_random_buff_per_hand_card() -> None:
    state, kahhori = _state_with_card("Kahhori", location=1)
    first = state.new_card("Cyclops", 0, "board", location=0)
    second = state.new_card("Hulk", 0, "board", location=2)
    for eid in (first, second):
        state.cards[eid].revealed = True
        state.players[0].lanes[state.cards[eid].location].append(eid)
    for _ in range(2):
        hand_card = state.new_card("MistyKnight", 0, "hand")
        state.players[0].hand.append(hand_card)

    run_effects(state, kahhori, "on_reveal", location=1, player=0)

    assert state.card_power(first) + state.card_power(second) == 18
    assert state.card_power(kahhori) == 7


def test_karen_page_buffs_one_character_at_each_configured_cost() -> None:
    state, karen = _state_with_card("KarenPage")
    one_cost = state.new_card("MistyKnight", 0, "board", location=0)
    two_cost = state.new_card("Shocker", 0, "board", location=1)
    three_cost = state.new_card("Cyclops", 0, "board", location=2)
    for eid in (one_cost, two_cost, three_cost):
        state.cards[eid].revealed = True
        state.players[0].lanes[state.cards[eid].location].append(eid)

    run_effects(state, karen, "on_reveal", location=0, player=0)

    assert state.card_power(one_cost) == 4
    assert state.card_power(two_cost) == 5
    assert state.card_power(three_cost) == 6


def test_kluh_reduces_each_hand_by_its_own_distinct_play_costs() -> None:
    state, kluh = _state_with_card("Kluh")
    for def_id in ("MistyKnight", "Shocker", "Cyclops"):
        eid = state.new_card(def_id, 0, "board", location=1)
        state.cards[eid].revealed = True
        state.players[0].lanes[1].append(eid)
    for def_id in ("Shocker", "TheThing"):
        eid = state.new_card(def_id, 1, "board", location=2)
        state.cards[eid].revealed = True
        state.players[1].lanes[2].append(eid)
    own_hand = state.new_card("Hulk", 0, "hand")
    enemy_hand = state.new_card("Hulk", 1, "hand")
    state.players[0].hand.append(own_hand)
    state.players[1].hand.append(enemy_hand)

    run_effects(state, kluh, "on_reveal", location=0, player=0)

    # Kluh itself adds a fifth distinct cost for its owner; the opponent has two.
    assert state.cost_of(own_hand) == 2
    assert state.cost_of(enemy_hand) == 4


def test_lady_bullseye_afflicts_distinct_enemies_for_unspent_energy() -> None:
    state, bullseye = _state_with_card("LadyBullseye")
    state.players[0].energy = 2
    enemies = []
    for location in (0, 0, 1, 2):
        enemy = state.new_card("Hulk", 1, "board", location=location)
        state.cards[enemy].revealed = True
        state.players[1].lanes[location].append(enemy)
        enemies.append(enemy)

    run_effects(state, bullseye, "on_reveal", location=0, player=0)

    assert sorted(state.card_power(enemy) for enemy in enemies) == [10, 10, 10, 12]


def test_miek_buffs_and_becomes_moveable_after_own_discard() -> None:
    state, miek = _state_with_card("Miek")
    own_discard = state.new_card("MistyKnight", 0, "hand")
    enemy_discard = state.new_card("Rock", 1, "hand")
    state.players[0].hand.append(own_discard)
    state.players[1].hand.append(enemy_discard)

    assert state.discard(own_discard)
    assert state.card_power(miek) == 2
    assert state.cards[miek].flags["moveable_turn"] == 5
    assert state.movable_limit(miek) == 0

    state.turn = 5
    assert state.movable_limit(miek) == 1
    assert state.discard(enemy_discard)
    assert state.card_power(miek) == 2


def test_ghost_first_rider_discards_lowest_character_and_loses_its_power() -> None:
    state, ghost = _state_with_card("GhostTheFirstRider")
    high = state.new_card("Hulk", 0, "hand")
    low = state.new_card("MistyKnight", 0, "hand")
    state.players[0].hand.extend((high, low))

    run_effects(state, ghost, "on_reveal", location=0, player=0)

    assert state.cards[low].zone == "discard"
    assert state.cards[high].zone == "hand"
    assert state.card_power(ghost) == 6


def test_shanna_creates_a_one_cost_character_at_each_location() -> None:
    state, shanna = _state_with_card("Shanna")
    before = [len(state.players[0].lanes[index]) for index in range(3)]

    run_effects(state, shanna, "on_reveal", location=0, player=0)

    for index in range(3):
        added = state.players[0].lanes[index][before[index]:]
        assert len(added) == 1
        spec = state._spec_of(added[0])
        assert spec.kind == "character"
        assert spec.cost == 1


def test_the_inversion_negates_all_lowest_power_characters_here() -> None:
    state, inversion = _state_with_card("TheInversion", location=1)
    low = state.new_card("Cyclops", 0, "board", location=1)
    high = state.new_card("Hulk", 0, "board", location=1)
    for eid in (low, high):
        state.cards[eid].revealed = True
        state.players[0].lanes[1].append(eid)

    run_effects(state, inversion, "on_reveal", location=1, player=0)

    assert state.card_power(low) == -4
    assert state.card_power(high) == 12


def test_tombstone_destroys_lowest_power_at_each_other_location() -> None:
    state, tombstone = _state_with_card("Tombstone", location=0)
    left_low = state.new_card("Cyclops", 0, "board", location=1)
    left_high = state.new_card("Hulk", 0, "board", location=1)
    right_low = state.new_card("MistyKnight", 0, "board", location=2)
    right_high = state.new_card("TheThing", 0, "board", location=2)
    for eid in (left_low, left_high, right_low, right_high):
        state.cards[eid].revealed = True
        state.players[0].lanes[state.cards[eid].location].append(eid)

    run_effects(state, tombstone, "on_reveal", location=0, player=0)

    assert state.cards[left_low].zone == "destroyed"
    assert state.cards[right_low].zone == "destroyed"
    assert state.cards[left_high].zone == "board"
    assert state.cards[right_high].zone == "board"


def test_spider_man_moves_with_a_random_revealed_enemy() -> None:
    state, spider_man = _state_with_card("SpiderMan", location=0)
    enemy = state.new_card("Hulk", 1, "board", location=0)
    state.cards[enemy].revealed = True
    state.players[1].lanes[0].append(enemy)

    run_effects(state, spider_man, "on_reveal", location=0, player=0)

    assert state.cards[spider_man].location in (1, 2)
    assert state.cards[spider_man].location == state.cards[enemy].location


def test_uncle_ben_is_replaced_by_spider_man_when_destroyed() -> None:
    state, uncle_ben = _state_with_card("UncleBen", location=2)

    assert state.destroy(uncle_ben)

    replacements = [
        eid
        for eid in state.players[0].lanes[2]
        if state.cards[eid].def_id == "SpiderMan"
    ]
    assert len(replacements) == 1
    assert state.cards[uncle_ben].zone == "banished"


def test_illusion_and_flavor_tokens_have_no_executable_ability() -> None:
    state = MatchState(seed=1)
    for def_id in (
        "MysterioIllusion",
        "MysterioUnrevealed",
        "ScarletSpiderClone",
        "TheVoid",
        "JJonahJameson",
    ):
        spec = state.registry.card(def_id)
        assert spec.triggers == ()
        assert spec.statics == ()
    assert state.registry.location("FogwellsGym").effects == ()


def test_fallen_one_sets_max_energy_from_current_power() -> None:
    state, fallen_one = _state_with_card("FallenOne")
    state.players[0].max_energy = 3
    state.players[0].energy = 3

    run_effects(state, fallen_one, "on_reveal", location=0, player=0)

    assert state.players[0].max_energy == 5


def test_sage_counts_distinct_other_powers_here() -> None:
    state, sage = _state_with_card("Sage")
    for def_id, location in (
        ("Cyclops", 0),
        ("Hulk", 0),
        ("MistyKnight", 1),
    ):
        eid = state.new_card(def_id, 0, "board", location=location)
        state.cards[eid].revealed = True
        state.players[0].lanes[location].append(eid)
    duplicate = state.new_card("Cyclops", 0, "board", location=0)
    state.cards[duplicate].revealed = True
    state.players[0].lanes[0].append(duplicate)

    run_effects(state, sage, "on_reveal", location=0, player=0)

    assert state.card_power(sage) == 4


def test_starhawk_buffs_left_on_odd_turns_and_right_on_even_turns() -> None:
    odd, starhawk = _state_with_card("Starhawk", location=1)
    odd.turn = 5
    left = odd.new_card("Cyclops", 0, "board", location=0)
    right = odd.new_card("Hulk", 0, "board", location=2)
    for eid in (left, right):
        odd.cards[eid].revealed = True
        odd.players[0].lanes[odd.cards[eid].location].append(eid)
    run_effects(odd, starhawk, "on_reveal", location=1, player=0)
    assert odd.card_power(left) == 5
    assert odd.card_power(right) == 12

    even, starhawk = _state_with_card("Starhawk", location=1)
    even.turn = 6
    left = even.new_card("Cyclops", 0, "board", location=0)
    right = even.new_card("Hulk", 0, "board", location=2)
    for eid in (left, right):
        even.cards[eid].revealed = True
        even.players[0].lanes[even.cards[eid].location].append(eid)
    run_effects(even, starhawk, "on_reveal", location=1, player=0)
    assert even.card_power(left) == 4
    assert even.card_power(right) == 13


def test_vibro_shock_gauntlets_buff_highest_and_grant_next_turn_energy() -> None:
    state, gauntlets = _state_with_card("VibroShockGauntlets")
    high = state.new_card("Hulk", 0, "board", location=0)
    low = state.new_card("MistyKnight", 0, "board", location=0)
    for eid in (high, low):
        state.cards[eid].revealed = True
        state.players[0].lanes[0].append(eid)

    run_effects(state, gauntlets, "on_reveal", location=0, player=0)

    assert state.card_power(high) == 14
    assert state.card_power(low) == 2
    assert state.players[0].flags["energy_next_turn"] == 1


def test_viper_switches_lowest_power_other_card() -> None:
    state, viper = _state_with_card("Viper")
    low = state.new_card("MistyKnight", 0, "board", location=0)
    high = state.new_card("Hulk", 0, "board", location=0)
    for eid in (low, high):
        state.cards[eid].revealed = True
        state.players[0].lanes[0].append(eid)

    run_effects(state, viper, "on_reveal", location=0, player=0)

    assert state.cards[low].owner == 1
    assert low in state.players[1].lanes[0]
    assert state.cards[high].owner == 0


def test_first_spell_afflicts_and_moves_random_enemy_right() -> None:
    state, spell = _state_with_card("Spell01Agamotto", location=1)
    enemy = state.new_card("Hulk", 1, "board", location=1)
    state.cards[enemy].revealed = True
    state.players[1].lanes[1].append(enemy)

    run_effects(state, spell, "on_reveal", location=1, player=0)

    assert state.card_power(enemy) == 7
    assert state.cards[enemy].location == 2


def test_red_shift_discards_leftmost_and_adds_same_cost_card() -> None:
    state, red_shift = _state_with_card("RedShift")
    leftmost = state.new_card("MistyKnight", 0, "hand")
    other = state.new_card("Hulk", 0, "hand")
    state.players[0].hand.extend((leftmost, other))

    run_effects(state, red_shift, "on_reveal", location=0, player=0)

    assert state.cards[leftmost].zone == "discard"
    assert other in state.players[0].hand
    added = [eid for eid in state.players[0].hand if eid != other]
    assert len(added) == 1
    assert state.cost_of(added[0]) == 1


def test_zero_silences_the_next_card_played() -> None:
    state, zero = _state_with_card("Zero")
    run_effects(state, zero, "on_reveal", location=0, player=0)
    target = state.new_card("Hulk", 0, "hand")
    state.players[0].hand.append(target)
    state.players[0].energy = 6

    assert state.play_card(0, target, 1)
    assert state.cards[target].no_ability


def test_terrax_adds_rocks_to_each_players_losing_locations() -> None:
    state, terrax = _state_with_card("Terrax", location=0)
    for location, owner, def_id in (
        (1, 0, "Hulk"),
        (2, 1, "Hulk"),
    ):
        eid = state.new_card(def_id, owner, "board", location=location)
        state.cards[eid].revealed = True
        state.players[owner].lanes[location].append(eid)

    run_effects(state, terrax, "on_reveal", location=0, player=0)

    own_rocks = [
        eid
        for eid in state.players[0].deck
        if state.cards[eid].def_id == "Rock"
    ]
    enemy_rocks = [
        eid
        for eid in state.players[1].deck
        if state.cards[eid].def_id == "Rock"
    ]
    assert len(own_rocks) == 1
    assert len(enemy_rocks) == 2


def test_toxie_doxie_buffs_two_hand_characters_and_locks_next_turn() -> None:
    state, toxie = _state_with_card("ToxieDoxie")
    hand = [
        state.new_card(def_id, 0, "hand")
        for def_id in ("Cyclops", "Hulk", "MistyKnight")
    ]
    state.players[0].hand.extend(hand)

    run_effects(state, toxie, "on_reveal", location=0, player=0)

    buffed = [eid for eid in hand if state._spec_of(eid).power + state.cards[eid].power_delta == state._spec_of(eid).power + 2]
    assert len(buffed) == 2
    state.turn = 5
    state.players[0].energy = 10
    assert all(not state.can_play(0, eid, 1) for eid in buffed)


def test_wave_caps_costs_through_the_next_turn() -> None:
    state, wave = _state_with_card("Wave")
    target = state.new_card("Hulk", 0, "hand")
    state.players[0].hand.append(target)
    state.turn = 4

    run_effects(state, wave, "on_reveal", location=0, player=0)

    assert state.cost_of(target) == 4
    state.turn = 5
    assert state.cost_of(target) == 4
    state.turn = 6
    assert state.cost_of(target) == 6


def test_ultron_soul_stone_buffs_one_card_at_each_full_location() -> None:
    state, stone = _state_with_card("UltronSoulStone", location=0)
    for location in range(3):
        while len(state.players[0].lanes[location]) < 4:
            eid = state.new_card("Rock", 0, "board", location=location)
            state.cards[eid].revealed = True
            state.players[0].lanes[location].append(eid)
    before = sum(state.card_power(eid) for eid in state.players[0].lanes[0] + state.players[0].lanes[1] + state.players[0].lanes[2])

    run_effects(state, stone, "on_reveal", location=0, player=0)

    after = sum(state.card_power(eid) for eid in state.players[0].lanes[0] + state.players[0].lanes[1] + state.players[0].lanes[2])
    assert after - before == 9


def test_deafening_chord_silences_only_a_low_cost_enemy_character() -> None:
    state, chord = _state_with_card("DeafeningChord", location=0)
    low = state.new_card("Cyclops", 1, "board", location=0)
    high = state.new_card("Hulk", 1, "board", location=0)
    for eid in (low, high):
        state.cards[eid].revealed = True
        state.players[1].lanes[0].append(eid)

    run_effects(state, chord, "on_reveal", location=0, player=0)

    assert state.cards[low].no_ability
    assert not state.cards[high].no_ability


def test_fastball_special_destroys_highest_and_afflicts_with_its_power() -> None:
    state, spell = _state_with_card("FastballSpecial", location=0)
    highest = state.new_card("Hulk", 0, "board", location=0)
    enemy = state.new_card("Abomination", 1, "board", location=0)
    state.cards[highest].revealed = True
    state.cards[enemy].revealed = True
    state.players[0].lanes[0].append(highest)
    state.players[1].lanes[0].append(enemy)

    run_effects(state, spell, "on_reveal", location=0, player=0)

    assert state.cards[highest].zone == "destroyed"
    assert state.card_power(enemy) == -3


def test_misery_repeats_on_reveal_then_destroys_other_cards() -> None:
    state, misery = _state_with_card("Misery", location=0)
    drax = state.new_card("Drax", 0, "board", location=0)
    state.cards[drax].revealed = True
    state.players[0].lanes[0].append(drax)

    run_effects(state, misery, "on_reveal", location=0, player=0)

    assert state.cards[drax].zone == "destroyed"


def test_third_spell_transforms_other_cards_to_highest_power_copy() -> None:
    state, spell = _state_with_card("Spell03Agamotto", location=0)
    low = state.new_card("Cyclops", 0, "board", location=0)
    high = state.new_card("Hulk", 0, "board", location=0)
    for eid in (low, high):
        state.cards[eid].revealed = True
        state.players[0].lanes[0].append(eid)

    run_effects(state, spell, "on_reveal", location=0, player=0)

    assert state.cards[low].def_id == "Hulk"
    assert state.card_power(low) == 12
    assert state.cards[high].def_id == "Hulk"


def test_stick_gives_next_played_card_its_current_power_on_reveal() -> None:
    state, stick = _state_with_card("Stick", location=0)
    run_effects(state, stick, "on_reveal", location=0, player=0)
    target = state.new_card("Hulk", 0, "hand")
    state.players[0].hand.append(target)
    state.players[0].energy = 6

    assert state.play_card(0, target, 1)
    resolve_turn(state)

    assert state.card_power(target) == 15


def test_ultron_time_stone_puts_a_random_hand_card_into_play() -> None:
    state, stone = _state_with_card("UltronTimeStone", location=1)
    card = state.new_card("Hulk", 0, "hand")
    state.players[0].hand.append(card)

    run_effects(state, stone, "on_reveal", location=1, player=0)

    assert card not in state.players[0].hand
    assert card in state.players[0].lanes[1]
    assert state.cards[card].revealed


def test_vampire_america_chavez_steals_from_first_deck_character() -> None:
    state, chavez = _state_with_card("VampireAmericaChavez", location=0)
    own = state.new_card("Hulk", 0, "board", location=1)
    enemy = state.new_card("Hulk", 1, "board", location=2)
    for owner, eid in ((0, own), (1, enemy)):
        state.cards[eid].revealed = True
        state.players[owner].lanes[state.cards[eid].location].append(eid)
    target = state.new_card("Cyclops", 1, "deck")
    rock = state.new_card("Rock", 1, "deck")
    state.players[1].deck.extend((target, rock))

    run_effects(state, chavez, "on_reveal", location=0, player=0)

    assert state.card_power(chavez) == 6
    assert state._spec_of(target).power + state.cards[target].power_delta == 2


def test_vampire_enchantress_steals_once_per_distinct_own_cost() -> None:
    state, enchantress = _state_with_card("VampireEnchantress", location=0)
    for def_id, location in (("Cyclops", 1), ("Shocker", 2)):
        eid = state.new_card(def_id, 0, "board", location=location)
        state.cards[eid].revealed = True
        state.players[0].lanes[location].append(eid)
    enemy = state.new_card("Hulk", 1, "board", location=0)
    state.cards[enemy].revealed = True
    state.players[1].lanes[0].append(enemy)

    run_effects(state, enchantress, "on_reveal", location=0, player=0)

    assert state.card_power(enemy) == 9
    assert state.card_power(enchantress) == 10


def test_taskmaster_and_adjacent_location_aura() -> None:
    taskmaster_state, taskmaster = _state_with_card("Taskmaster")
    previous = taskmaster_state.new_card("Hulk", 0, "board", location=1)
    taskmaster_state.cards[previous].revealed = True
    taskmaster_state.players[0].lanes[1].append(previous)
    taskmaster_state.players[0].plays_in_order.extend((previous, taskmaster))
    taskmaster_state.invalidate_power()
    run_effects(
        taskmaster_state,
        taskmaster,
        "on_reveal",
        location=taskmaster_state.cards[taskmaster].location,
        player=0,
    )
    assert taskmaster_state.card_power(taskmaster) == 12

    fantastic_state, _ = _state_with_card("MrFantastic")
    left = fantastic_state.new_card("Hulk", 0, "board", location=1)
    fantastic_state.cards[left].revealed = True
    fantastic_state.players[0].lanes[1].append(left)
    right = fantastic_state.new_card("Cyclops", 0, "board", location=2)
    fantastic_state.cards[right].revealed = True
    fantastic_state.players[0].lanes[2].append(right)
    fantastic_state.invalidate_power()
    assert fantastic_state.card_power(left) == 15
    assert fantastic_state.card_power(right) == 4


def test_deck_hand_and_previous_played_card_actions() -> None:
    jubilee_state, jubilee = _state_with_card("Jubilee")
    top = jubilee_state.new_card("Hulk", 0, "deck")
    jubilee_state.players[0].deck.append(top)
    run_effects(
        jubilee_state,
        jubilee,
        "on_reveal",
        location=0,
        player=0,
    )
    assert jubilee_state.cards[top].location == 0

    mirage_state, mirage = _state_with_card("Mirage")
    cheap = mirage_state.new_card("MistyKnight", 1, "hand")
    expensive = mirage_state.new_card("Hulk", 1, "hand")
    mirage_state.players[1].hand.extend((expensive, cheap))
    run_effects(
        mirage_state,
        mirage,
        "on_reveal",
        location=0,
        player=0,
    )
    copied = [
        eid
        for eid in mirage_state.players[0].hand
        if mirage_state.cards[eid].def_id == "MistyKnight"
    ]
    assert len(copied) == 1
    assert mirage_state.cards[copied[0]].power_delta == 2

    ock_state, ock = _state_with_card("DoctorOctopus")
    low = ock_state.new_card("MistyKnight", 1, "hand")
    high = ock_state.new_card("Hulk", 1, "hand")
    ock_state.players[1].hand.extend((high, low))
    run_effects(
        ock_state,
        ock,
        "on_reveal",
        location=0,
        player=0,
    )
    assert ock_state.cards[low].location == 0

    topaz_state, _ = _state_with_card("Topaz")
    played = topaz_state.new_card("Cyclops", 0, "hand")
    topaz_state.players[0].hand.append(played)
    topaz_state.players[0].energy = 10
    assert topaz_state.play_card(0, played, 0)
    assert topaz_state.cards[played].location == 1

    hope_state, _ = _state_with_card("HopeSummers")
    played = hope_state.new_card("Cyclops", 0, "hand")
    hope_state.players[0].hand.append(played)
    hope_state.players[0].energy = 10
    assert hope_state.play_card(0, played, 0)
    assert hope_state.players[0].flags["energy_next_turn"] == 1


def test_arnim_zola_copies_destroyed_card_to_other_locations() -> None:
    state, zola = _state_with_card("ArnimZola")
    target = state.new_card("Hulk", 0, "board", location=0)
    state.cards[target].revealed = True
    state.players[0].lanes[0].append(target)
    state.invalidate_power()

    run_effects(state, zola, "on_reveal", location=0, player=0)

    assert state.cards[target].zone == "destroyed"
    assert sum(
        state.cards[eid].def_id == "Hulk"
        for eid in state.players[0].lanes[1] + state.players[0].lanes[2]
    ) == 2


def test_conditional_play_restrictions_and_hand_size_power() -> None:
    giganto_state, _ = _state_with_card("MistyKnight")
    giganto = giganto_state.new_card("Giganto", 0, "hand")
    giganto_state.players[0].hand.append(giganto)
    giganto_state.players[0].energy = 10
    assert giganto_state.can_play(0, giganto, 0)
    assert not giganto_state.can_play(0, giganto, 1)

    goose_state, _ = _state_with_card("Goose")
    hulk = goose_state.new_card("Hulk", 0, "hand")
    goose_state.players[0].hand.append(hulk)
    goose_state.players[0].energy = 10
    assert not goose_state.can_play(0, hulk, 0)

    ikari_state, _ = _state_with_card("MistyKnight")
    ikari = ikari_state.new_card("Ikari", 0, "hand")
    ikari_state.players[0].hand.append(ikari)
    ikari_state.players[0].energy = 10
    assert not ikari_state.can_play(0, ikari, 0)
    enemy = ikari_state.new_card("Hulk", 1, "board", location=0)
    ikari_state.cards[enemy].power_delta = -1
    ikari_state.players[1].lanes[0].append(enemy)
    assert ikari_state.can_play(0, ikari, 0)

    infinaut_state, _ = _state_with_card("MistyKnight")
    infinaut = infinaut_state.new_card("Infinaut", 0, "hand")
    infinaut_state.players[0].hand.append(infinaut)
    infinaut_state.players[0].energy = 10
    infinaut_state.players[0].played_last_turn = 1
    assert not infinaut_state.can_play(0, infinaut, 0)

    thinker_state, thinker = _state_with_card("MadThinker")
    thinker_state.players[0].hand = [
        thinker_state.new_card("Rock", 0, "hand") for _ in range(7)
    ]
    run_effects(
        thinker_state,
        thinker,
        "start_of_turn",
        location=thinker_state.cards[thinker].location,
    )
    assert thinker_state.card_power(thinker) == 5

    morbius_state, morbius = _state_with_card("Morbius")
    morbius_state.players[0].discard_count = 3
    assert morbius_state.card_power(morbius) == 6

    ronan_state, ronan = _state_with_card("Ronan")
    for _ in range(4):
        hand = ronan_state.new_card("Rock", 1, "hand")
        ronan_state.players[1].hand.append(hand)
    assert ronan_state.card_power(ronan) == 13

    havok_state, havok = _state_with_card("Havok")
    havok_state.players[0].max_energy = 6
    havok_state.players[0].energy = 6
    run_effects(
        havok_state,
        havok,
        "end_of_turn",
        location=havok_state.cards[havok].location,
    )
    assert havok_state.players[0].max_energy == 5
    assert havok_state.card_power(havok) == 4


def test_discard_return_jump_and_fill_hand_rules() -> None:
    weapon_state, weapon = _state_with_card("WeaponH")
    weapon_state.cards[weapon].zone = "hand"
    weapon_state.players[0].lanes[0].remove(weapon)
    weapon_state.players[0].hand.append(weapon)
    assert weapon_state.discard(weapon)
    assert weapon in weapon_state.players[0].hand
    assert weapon_state.cost_of(weapon) == 5

    proxima_state, proxima = _state_with_card("ProximaMidnight")
    proxima_state.cards[proxima].zone = "hand"
    proxima_state.players[0].lanes[0].remove(proxima)
    proxima_state.players[0].hand.append(proxima)
    hulk = proxima_state.new_card("Hulk", 0, "board", location=0)
    proxima_state.cards[hulk].revealed = True
    proxima_state.players[0].lanes[0].append(hulk)
    assert proxima_state.discard(proxima)
    assert proxima_state.cards[proxima].location == 1

    scorn_state, scorn = _state_with_card("Scorn")
    scorn_state.cards[scorn].zone = "hand"
    scorn_state.players[0].lanes[0].remove(scorn)
    scorn_state.players[0].hand.append(scorn)
    ally = scorn_state.new_card("Hulk", 0, "board", location=0)
    scorn_state.cards[ally].revealed = True
    scorn_state.players[0].lanes[0].append(ally)
    assert scorn_state.discard(scorn)
    assert scorn in scorn_state.players[0].hand
    assert scorn_state.cards[scorn].power_delta == 2
    assert scorn_state.cards[ally].power_delta == 2

    carrier_state, carrier = _state_with_card("Helicarrier")
    carrier_state.cards[carrier].zone = "hand"
    carrier_state.players[0].lanes[0].remove(carrier)
    carrier_state.players[0].hand.append(carrier)
    assert carrier_state.discard(carrier)
    assert len(carrier_state.players[0].hand) == 7


def test_deck_power_cost_swap_and_power_reset() -> None:
    negative_state, negative = _state_with_card("MrNegative")
    deck_card = negative_state.new_card("Hulk", 0, "deck")
    negative_state.players[0].deck.append(deck_card)
    run_effects(
        negative_state,
        negative,
        "on_reveal",
        location=negative_state.cards[negative].location,
        player=0,
    )
    assert negative_state.cost_of(deck_card) == 12
    assert (
        negative_state.registry.card("Hulk").power
        + negative_state.cards[deck_card].power_delta
        == 6
    )

    shadow_state, shadow = _state_with_card("ShadowKing")
    ally = shadow_state.new_card("Hulk", 0, "board", location=0)
    shadow_state.cards[ally].revealed = True
    shadow_state.cards[ally].power_delta = 10
    shadow_state.players[0].lanes[0].append(ally)
    run_effects(
        shadow_state,
        shadow,
        "on_reveal",
        location=0,
        player=0,
    )
    assert shadow_state.cards[ally].power_delta == 0


def test_location_replacement_swap_and_flood() -> None:
    magik_state, magik = _state_with_card("Magik")
    run_effects(
        magik_state,
        magik,
        "on_reveal",
        location=0,
        player=0,
    )
    assert magik_state.locations[0].def_id == "Limbo"
    assert magik_state.total_turns == 7

    legion_state, legion = _state_with_card("Legion")
    legion_state.locations[1].def_id = "Xandar"
    legion_state.locations[2].def_id = "NovaRoma"
    run_effects(
        legion_state,
        legion,
        "on_reveal",
        location=0,
        player=0,
    )
    assert all(location.def_id == "Ruins" for location in legion_state.locations)

    quake_state, quake = _state_with_card("Quake")
    quake_state.locations[1].def_id = "Xandar"
    quake_state.locations[2].def_id = "NovaRoma"
    run_effects(
        quake_state,
        quake,
        "on_reveal",
        location=0,
        player=0,
    )
    assert quake_state.locations[1].def_id == "NovaRoma"
    assert quake_state.locations[2].def_id == "Xandar"

    storm_state, storm = _state_with_card("Storm")
    run_effects(
        storm_state,
        storm,
        "on_reveal",
        location=0,
        player=0,
    )
    assert storm_state.locations[0].def_id == "Flooded"


def test_draw_and_return_to_hand_trigger_chains() -> None:
    kitty_state, kitty = _state_with_card("KittyPryde")
    run_effects(
        kitty_state,
        kitty,
        "start_of_turn",
        location=kitty_state.cards[kitty].location,
    )
    assert kitty in kitty_state.players[0].hand
    assert kitty_state.cards[kitty].power_delta == 1

    namorita_state, _ = _state_with_card("Namorita")
    drawn = namorita_state.new_card("Cyclops", 0, "deck")
    namorita_state.players[0].deck.append(drawn)
    namorita_state.draw(0, 1)
    assert namorita_state.cards[drawn].cost_delta == -1

    jubilee_state, _ = _state_with_card("JubileeSilverSurfer")
    drawn = jubilee_state.new_card("Hulk", 0, "deck")
    jubilee_state.players[0].deck.append(drawn)
    jubilee_state.draw(0, 1)
    assert jubilee_state.cards[drawn].power_delta == 3


def test_remove_ability_filters() -> None:
    alioth_state, alioth = _state_with_card("Alioth")
    hidden = alioth_state.new_card("Hulk", 1, "board", location=0)
    revealed = alioth_state.new_card("Cyclops", 1, "board", location=0)
    alioth_state.cards[revealed].revealed = True
    alioth_state.players[1].lanes[0].extend((hidden, revealed))
    run_effects(
        alioth_state,
        alioth,
        "on_reveal",
        location=0,
        player=0,
    )
    assert alioth_state.cards[hidden].no_ability
    assert not alioth_state.cards[revealed].no_ability

    ghost_state, ghost = _state_with_card("Ghost")
    end_turn = ghost_state.new_card("Sunspot", 0, "board", location=0)
    ghost_state.cards[end_turn].revealed = True
    ghost_state.players[0].lanes[0].append(end_turn)
    run_effects(ghost_state, ghost, "on_reveal", location=0, player=0)
    assert ghost_state.cards[end_turn].no_ability

    leech_state, leech = _state_with_card("Leech")
    expensive = leech_state.new_card("Hulk", 1, "hand")
    cheap = leech_state.new_card("MistyKnight", 1, "hand")
    leech_state.players[1].hand.extend((expensive, cheap))
    run_effects(
        leech_state,
        leech,
        "on_reveal",
        location=leech_state.cards[leech].location,
        player=0,
    )
    assert leech_state.cards[expensive].no_ability
    assert not leech_state.cards[cheap].no_ability

    sauron_state, sauron = _state_with_card("Sauron")
    ongoing = sauron_state.new_card("KaZar", 0, "deck")
    sauron_state.players[0].deck.append(ongoing)
    run_effects(
        sauron_state,
        sauron,
        "on_reveal",
        location=0,
        player=0,
    )
    assert sauron_state.cards[ongoing].no_ability


def test_sauron_leaves_non_ongoing_static_deck_cards_unchanged() -> None:
    state, sauron = _state_with_card("Sauron")
    percy = state.new_card("SirPercyBlackKnight", 0, "deck")
    nightcrawler = state.new_card("Nightcrawler", 0, "deck")
    ongoing = state.new_card("KaZar", 0, "deck")
    state.players[0].deck.extend((percy, nightcrawler, ongoing))

    run_effects(state, sauron, "on_reveal", location=0, player=0)

    assert state.cards[ongoing].no_ability
    assert not state.cards[percy].no_ability
    assert not state.cards[nightcrawler].no_ability


def test_sword_master_counts_generated_character_as_a_character() -> None:
    snapshot = CatalogStore(DATA_DIR / "catalog").load_current()
    assert snapshot is not None
    registry = Registry.from_snapshot(snapshot)
    state, sword_master = _state_with_card(
        "SwordMaster", registry=registry
    )
    winter_soldier = state.new_card("WinterSoldier", 0, "hand")
    cyclops = state.new_card("Cyclops", 0, "hand")
    state.players[0].hand.extend((winter_soldier, cyclops))

    run_effects(state, sword_master, "on_reveal", location=0, player=0)

    assert state.cards[winter_soldier].zone == "discard"
    assert cyclops in state.players[0].hand


def test_generated_skill_type_is_used_by_skill_triggers_and_random_skills() -> None:
    snapshot = CatalogStore(DATA_DIR / "catalog").load_current()
    assert snapshot is not None
    registry = Registry.from_snapshot(snapshot)
    state, nicholas = _state_with_card(
        "NicholasScratch", registry=registry
    )
    generated_skill = state.new_card(
        "Spell01Agamotto", 0, "board", location=1
    )
    state.cards[generated_skill].revealed = True
    state.players[0].lanes[1].append(generated_skill)

    state.fire_trigger(
        "after_card_resolved",
        card=generated_skill,
        location=1,
        player=0,
    )

    assert state.cards[nicholas].power_delta == 1

    scarlet_state, scarlet = _state_with_card(
        "ScarletWitchQueenOfChaos", registry=registry
    )
    sampled: list[str] = []

    def choose(values: list[str]) -> str:
        sampled.extend(values)
        return values[0]

    scarlet_state.rng.choice = choose
    run_effects(
        scarlet_state,
        scarlet,
        "start_of_turn",
        location=0,
        player=0,
    )

    assert "Spell01Agamotto" in sampled
    assert all(
        scarlet_state.registry.card(def_id).is_skill
        for def_id in sampled
    )


def test_end_of_turn_typing_excludes_internal_delayed_triggers() -> None:
    snapshot = CatalogStore(DATA_DIR / "catalog").load_current()
    assert snapshot is not None
    registry = Registry.from_snapshot(snapshot)
    assert registry.card("AdamWarlock").has_keyword("end_of_turn")
    assert not registry.card("Nebula").has_keyword("end_of_turn")
    assert registry.card("JessicaJones").has_keyword("on_reveal")
    assert not registry.card("JessicaJones").has_keyword("end_of_turn")

    state, fantasticar = _state_with_card(
        "Fantasticar", registry=registry
    )
    adam = state.new_card("AdamWarlock", 0, "board", location=0)
    nebula = state.new_card("Nebula", 0, "board", location=0)
    for eid in (adam, nebula):
        state.cards[eid].revealed = True
        state.players[0].lanes[0].append(eid)

    run_effects(state, fantasticar, "activate", location=0, player=0)

    assert state.cards[adam].power_delta == 2
    assert state.cards[nebula].power_delta == 0

    aurora_state, aurora = _state_with_card("Aurora", registry=registry)
    adam = aurora_state.new_card("AdamWarlock", 0, "board", location=0)
    nebula = aurora_state.new_card("Nebula", 0, "board", location=0)
    for eid in (adam, nebula):
        aurora_state.cards[eid].revealed = True
        aurora_state.players[0].lanes[0].append(eid)

    run_effects(
        aurora_state, aurora, "on_reveal", location=0, player=0
    )

    assert aurora_state.cards[adam].power_delta == 2
    assert aurora_state.cards[nebula].power_delta == 0


def test_island_of_silence_disables_only_ongoing_card_effects() -> None:
    snapshot = CatalogStore(DATA_DIR / "catalog").load_current()
    assert snapshot is not None
    registry = Registry.from_snapshot(snapshot)

    ongoing_state, blue_marvel = _state_with_card(
        "BlueMarvel", registry=registry
    )
    ongoing_state.locations[0] = LocationInPlay(
        "IsleOfSilence", revealed=True
    )
    hulk = ongoing_state.new_card("Hulk", 0, "board", location=0)
    ongoing_state.cards[hulk].revealed = True
    ongoing_state.players[0].lanes[0].append(hulk)
    assert not ongoing_state.is_ability_active(blue_marvel)
    assert (
        ongoing_state.card_power(hulk)
        == ongoing_state._raw_spec_of(hulk).power
    )

    reveal_state, squirrel_girl = _state_with_card(
        "SquirrelGirl", registry=registry
    )
    reveal_state.locations[0] = LocationInPlay(
        "IsleOfSilence", revealed=True
    )
    assert squirrel_girl in triggered_sources(
        reveal_state, "on_reveal", card=squirrel_girl
    )
    run_effects(
        reveal_state,
        squirrel_girl,
        "on_reveal",
        location=0,
        player=0,
    )
    assert any(
        reveal_state.cards[eid].def_id == "Squirrel"
        for eid in reveal_state.players[0].lanes[1]
    )

    cosmo_state, cosmo = _state_with_card(
        "Cosmo", registry=registry
    )
    cosmo_state.locations[0] = LocationInPlay(
        "IsleOfSilence", revealed=True
    )
    squirrel_girl = cosmo_state.new_card(
        "SquirrelGirl", 0, "board", location=0
    )
    cosmo_state.cards[squirrel_girl].revealed = True
    cosmo_state.players[0].lanes[0].append(squirrel_girl)
    assert not cosmo_state.is_ability_active(cosmo)
    assert squirrel_girl in triggered_sources(
        cosmo_state, "on_reveal", card=squirrel_girl
    )

    activate_state, arana = _state_with_card(
        "Arana", registry=registry
    )
    activate_state.locations[0] = LocationInPlay(
        "IsleOfSilence", revealed=True
    )
    assert activate_state.can_activate(0, arana)

    jeff_state, jeff = _state_with_card(
        "JeffTheBabyDolphin", registry=registry
    )
    jeff_state.locations[0] = LocationInPlay(
        "IsleOfSilence", revealed=True
    )
    ally = jeff_state.new_card("Hulk", 0, "board", location=0)
    jeff_state.cards[ally].revealed = True
    jeff_state.players[0].lanes[0].append(ally)
    assert jeff_state.is_ability_active(jeff)
    assert (
        jeff_state.card_power(ally)
        == jeff_state._raw_spec_of(ally).power + 1
    )

    deep_state, squirrel_girl = _state_with_card(
        "SquirrelGirl", registry=registry
    )
    deep_state.locations[0] = LocationInPlay(
        "DeepSpace", revealed=True
    )
    assert triggered_sources(
        deep_state, "on_reveal", card=squirrel_girl
    ) == []

    deep_activate_state, arana = _state_with_card(
        "Arana", registry=registry
    )
    deep_activate_state.locations[0] = LocationInPlay(
        "DeepSpace", revealed=True
    )
    assert not deep_activate_state.can_activate(0, arana)


def test_red_guardian_stegron_and_toxin() -> None:
    guardian_state, guardian = _state_with_card("RedGuardian")
    enemy = guardian_state.new_card("Hulk", 1, "board", location=0)
    guardian_state.cards[enemy].revealed = True
    guardian_state.players[1].lanes[0].append(enemy)
    run_effects(
        guardian_state,
        guardian,
        "on_reveal",
        location=0,
        player=0,
    )
    assert guardian_state.cards[enemy].power_delta == -2
    assert guardian_state.cards[enemy].no_ability

    stegron_state, stegron = _state_with_card("Stegron")
    enemy = stegron_state.new_card("Hulk", 1, "board", location=0)
    stegron_state.cards[enemy].revealed = True
    stegron_state.players[1].lanes[0].append(enemy)
    run_effects(
        stegron_state,
        stegron,
        "on_reveal",
        location=0,
        player=0,
    )
    assert stegron_state.cards[enemy].location == 1

    toxin_state, toxin = _state_with_card("Toxin")
    allies = []
    for _ in range(2):
        eid = toxin_state.new_card("Rock", 0, "board", location=0)
        toxin_state.cards[eid].revealed = True
        toxin_state.players[0].lanes[0].append(eid)
        allies.append(eid)
    run_effects(
        toxin_state,
        toxin,
        "on_reveal",
        location=0,
        player=0,
    )
    assert all(eid in toxin_state.players[0].hand for eid in allies)
    assert toxin_state.card_power(toxin) == 6


def test_activate_action_runs_once_and_grants_next_turn_energy() -> None:
    state, kale = _state_with_card("JenniferKale")
    env = SnapEnv(MatchConfig(deck0=("Hulk",) * 12, deck1=("Hulk",) * 12))
    env.state = state

    assert Action.activate(kale, "JenniferKale") in env.legal_actions()
    env.step(Action.activate(kale, "JenniferKale"))

    assert state.players[0].flags["energy_next_turn"] == 1
    assert not state.can_activate(0, kale)


def test_hellcow_activate_discards_one_random_card() -> None:
    state, hellcow = _state_with_card("Hellcow")
    cards = [
        state.new_card(def_id, 0, "hand")
        for def_id in ("Cyclops", "Hulk")
    ]
    state.players[0].hand.extend(cards)

    assert state.activate_card(0, hellcow)

    assert sum(state.cards[eid].zone == "discard" for eid in cards) == 1


def test_black_widow_activate_adds_widows_bite_to_opponent_hand() -> None:
    state, black_widow = _state_with_card("BlackWidow")

    assert state.activate_card(0, black_widow)

    bites = [
        eid
        for eid in state.players[1].hand
        if state.cards[eid].def_id == "WidowsBite"
    ]
    assert len(bites) == 1


def test_karima_activate_afflicts_highest_power_enemy() -> None:
    state, karima = _state_with_card("KarimaShapandar")
    highest = state.new_card("Hulk", 1, "board", location=1)
    lower = state.new_card("Abomination", 1, "board", location=2)
    for eid in (highest, lower):
        state.cards[eid].revealed = True
        state.players[1].lanes[state.cards[eid].location].append(eid)

    assert state.activate_card(0, karima)

    assert state.card_power(highest) == 5
    assert state.card_power(lower) == 9


def test_lasher_activate_afflicts_by_its_current_power() -> None:
    state, lasher = _state_with_card("Lasher")
    enemy = state.new_card("Hulk", 1, "board", location=0)
    state.cards[enemy].revealed = True
    state.players[1].lanes[0].append(enemy)

    assert state.activate_card(0, lasher)

    assert state.card_power(enemy) == 10


def test_warlock_activate_reduces_random_hand_cost_per_energy() -> None:
    state, warlock = _state_with_card("Warlock")
    state.players[0].energy = 3
    target = state.new_card("Hulk", 0, "hand")
    state.players[0].hand.append(target)

    assert state.activate_card(0, warlock)

    assert state.cost_of(target) == 3


def test_fantasticar_activate_buffs_all_end_of_turn_cards() -> None:
    state, fantasticar = _state_with_card("Fantasticar")
    sunspot = state.new_card("Sunspot", 0, "board", location=1)
    delayed = state.new_card("JessicaJones", 0, "board", location=1)
    vanilla = state.new_card("Hulk", 0, "board", location=2)
    for eid in (sunspot, delayed, vanilla):
        state.cards[eid].revealed = True
        state.players[0].lanes[state.cards[eid].location].append(eid)

    assert state.activate_card(0, fantasticar)

    assert state.card_power(sunspot) == state._raw_spec_of(sunspot).power + 2
    assert state.card_power(delayed) == state._raw_spec_of(delayed).power
    assert state.card_power(vanilla) == 12


def test_awesome_andy_activate_buffs_one_card_at_each_other_location() -> None:
    state, andy = _state_with_card("AwesomeAndy", location=1)
    left = state.new_card("Cyclops", 0, "board", location=0)
    right = state.new_card("Hulk", 0, "board", location=2)
    for eid in (left, right):
        state.cards[eid].revealed = True
        state.players[0].lanes[state.cards[eid].location].append(eid)

    assert state.activate_card(0, andy)

    assert state.card_power(left) == 6
    assert state.card_power(right) == 14


def test_black_swan_activate_zeroes_one_cost_through_next_turn() -> None:
    state, swan = _state_with_card("BlackSwan")
    target = state.new_card("MistyKnight", 0, "hand")
    state.players[0].hand.append(target)

    assert state.activate_card(0, swan)
    assert state.cost_of(target) == 0
    state.turn = 5
    assert state.cost_of(target) == 0
    state.turn = 6
    assert state.cost_of(target) == 1


def test_bullseye_activate_discards_low_cost_and_afflicts_distinct_enemies() -> None:
    state, bullseye = _state_with_card("Bullseye")
    low = state.new_card("MistyKnight", 0, "hand")
    high = state.new_card("Cyclops", 0, "hand")
    state.players[0].hand.extend((low, high))
    enemies = []
    for def_id, location in (("Hulk", 0), ("Abomination", 1)):
        eid = state.new_card(def_id, 1, "board", location=location)
        state.cards[eid].revealed = True
        state.players[1].lanes[location].append(eid)
        enemies.append(eid)

    assert state.activate_card(0, bullseye)

    assert state.cards[low].zone == "discard"
    assert state.cards[high].zone == "hand"
    assert sum(state.card_power(eid) for eid in enemies) == 19


def test_chamber_activate_counts_high_cost_cards_here_and_in_hand() -> None:
    state, chamber = _state_with_card("Chamber")
    on_board = state.new_card("Hulk", 0, "board", location=0)
    in_hand = state.new_card("Hulk", 0, "hand")
    state.cards[on_board].revealed = True
    state.players[0].lanes[0].append(on_board)
    state.players[0].hand.append(in_hand)

    assert state.activate_card(0, chamber)

    assert state.card_power(chamber) == 5


def test_cobra_activate_destroys_only_created_enemy_card() -> None:
    state, cobra = _state_with_card("Cobra")
    created = state.new_card("Hulk", 1, "board", location=0, created=True)
    original = state.new_card("Rock", 1, "board", location=0)
    for eid in (created, original):
        state.cards[eid].revealed = True
        state.players[1].lanes[0].append(eid)

    assert state.activate_card(0, cobra)

    assert state.cards[created].zone == "destroyed"
    assert state.cards[original].zone == "board"


def test_danger_activate_destroys_weaker_enemy_here() -> None:
    state, danger = _state_with_card("Danger")
    weak = state.new_card("MistyKnight", 1, "board", location=0)
    strong = state.new_card("Hulk", 1, "board", location=0)
    for eid in (weak, strong):
        state.cards[eid].revealed = True
        state.players[1].lanes[0].append(eid)

    assert state.activate_card(0, danger)

    assert state.cards[weak].zone == "destroyed"
    assert state.cards[strong].zone == "board"


def test_fan_fei_activate_buffs_and_moves_other_cards_right() -> None:
    state, fan_fei = _state_with_card("FanFei", location=0)
    ally = state.new_card("Cyclops", 0, "board", location=0)
    state.cards[ally].revealed = True
    state.players[0].lanes[0].append(ally)

    assert state.activate_card(0, fan_fei)

    assert state.card_power(ally) == 5
    assert state.cards[ally].location == 1


def test_king_eitri_activate_draws_random_created_card() -> None:
    state, eitri = _state_with_card("KingEitri")
    normal = state.new_card("Hulk", 0, "deck")
    created = state.new_card("Sentinel", 0, "deck", created=True)
    state.players[0].deck.extend((normal, created))

    assert state.activate_card(0, eitri)

    assert created in state.players[0].hand
    assert normal in state.players[0].deck


def test_maverick_activate_applies_current_power_to_next_card() -> None:
    state, maverick = _state_with_card("Maverick")
    assert state.activate_card(0, maverick)
    target = state.new_card("Hulk", 0, "hand")
    state.players[0].hand.append(target)
    state.players[0].energy = 6

    assert state.play_card(0, target, 1)
    resolve_turn(state)

    assert state.card_power(target) == 14


def test_scarlet_spider_activate_adds_exact_clone_elsewhere() -> None:
    state, spider = _state_with_card("ScarletSpider", location=0)

    assert state.activate_card(0, spider)

    clones = [
        eid
        for eid in state.all_board_cards()
        if eid != spider and state.cards[eid].def_id == "ScarletSpider"
    ]
    assert len(clones) == 1
    assert state.cards[clones[0]].location in (1, 2)
    assert state.card_power(clones[0]) == 5


def test_spider_ham_activate_silences_random_opponent_hand_character() -> None:
    state, spider_ham = _state_with_card("SpiderHam")
    target = state.new_card("Hulk", 1, "hand")
    state.players[1].hand.append(target)

    assert state.activate_card(0, spider_ham)

    assert state.cards[target].no_ability


def test_jocasta_activates_other_cards_without_consuming_them() -> None:
    state, jocasta = _state_with_card("Jocasta")
    hellcow = state.new_card("Hellcow", 0, "board", location=0)
    state.cards[hellcow].revealed = True
    state.players[0].lanes[0].append(hellcow)
    hand = state.new_card("Hulk", 0, "hand")
    state.players[0].hand.append(hand)

    assert state.activate_card(0, jocasta)

    assert state.cards[hand].zone == "discard"
    assert state.can_activate(0, hellcow)


def test_jocasta_does_not_recursively_activate_another_jocasta() -> None:
    state, first = _state_with_card("Jocasta", location=0)
    second = state.new_card("Jocasta", 0, "board", location=0)
    state.cards[second].revealed = True
    state.players[0].lanes[0].append(second)
    partner = state.new_card("Warlock", 0, "board", location=0)
    state.cards[partner].revealed = True
    state.players[0].lanes[0].append(partner)

    assert state.activate_card(0, first)
    assert state.can_activate(0, second)


def _candidate_registry() -> Registry:
    store = CatalogStore(DATA_DIR / "catalog")
    snapshot = store.load_current() or store.load_candidate()
    if snapshot is None:
        raise AssertionError("catalogue snapshot is unavailable")
    return Registry.from_snapshot(snapshot)


def test_lancelot_buffs_owner_cards_with_increased_power() -> None:
    effects = _infer_effects(
        _entity(
            "Ongoing: Your cards with increased Power have +1 Power."
        )
    )
    assert effects["statics"] == [
        {
            "op": "aura_filtered_cards",
            "owner": "your",
            "increased_power": True,
            "amount": 1,
        }
    ]

    state = MatchState(seed=7, registry=_candidate_registry())
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    lancelot = state.new_card("Lancelot", 0, "board", location=0)
    increased = state.new_card("Zabu", 0, "board", location=0)
    unchanged = state.new_card("Hulk", 0, "board", location=1)
    for eid, lane in ((lancelot, 0), (increased, 0), (unchanged, 1)):
        state.cards[eid].revealed = True
        state.players[0].lanes[lane].append(eid)
    state.cards[increased].power_delta += 2

    assert state.card_power(increased) == 4
    assert state.card_power(unchanged) == 14


def test_mordred_counts_each_higher_cost_card_at_its_location() -> None:
    effects = _infer_effects(
        _entity("Ongoing: +2 Power for each higher-Cost card here.")
    )
    assert effects["statics"] == [
        {"op": "per_higher_cost_card_here", "amount": 2}
    ]

    state = MatchState(seed=7, registry=_candidate_registry())
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    mordred = state.new_card("Mordred", 0, "board", location=0)
    own_large = state.new_card("DrDoom", 0, "board", location=0)
    enemy_large = state.new_card("CosmicGhostRider", 1, "board", location=0)
    lower_cost = state.new_card("Zabu", 0, "board", location=0)
    for owner, eid in ((0, mordred), (0, own_large), (1, enemy_large), (0, lower_cost)):
        state.cards[eid].revealed = True
        state.players[owner].lanes[0].append(eid)

    assert state.card_power(mordred) == 8


def test_invisible_woman_repeats_end_of_turn_this_turn() -> None:
    state, invisible_woman = _state_with_card("InvisibleWomanFirstSteps")
    sunspot = state.new_card("Sunspot", 0, "board", location=1)
    state.cards[sunspot].revealed = True
    state.players[0].lanes[1].append(sunspot)
    state.players[0].energy = 2

    assert state.activate_card(0, invisible_woman)
    resolve_turn(state)

    assert state.card_power(sunspot) == 4


def test_sparky_activate_buffs_last_moved_card_and_returns_it() -> None:
    state, sparky = _state_with_card("Sparky", location=0)
    ally = state.new_card("Cyclops", 0, "board", location=0)
    state.cards[ally].revealed = True
    state.players[0].lanes[0].append(ally)
    assert state.move_card(ally, 1)

    assert state.activate_card(0, sparky)

    assert state.card_power(ally) == 6
    assert state.cards[ally].location == 0


def test_zombie_captain_marvel_destroys_and_moves_to_losing_location() -> None:
    state, captain = _state_with_card("ZombieCaptainMarvel", location=0)
    ally = state.new_card("Cyclops", 0, "board", location=0)
    enemy = state.new_card("Hulk", 1, "board", location=2)
    state.cards[ally].revealed = True
    state.cards[enemy].revealed = True
    state.players[0].lanes[0].append(ally)
    state.players[1].lanes[2].append(enemy)

    assert state.activate_card(0, captain)

    assert state.cards[ally].zone == "destroyed"
    assert state.card_power(captain) == 9
    assert state.cards[captain].location == 2


def test_fenris_wolf_resurrects_highest_enemy_graveyard_card_here() -> None:
    state, fenris = _state_with_card("FenrisWolf", location=0)
    target = state.new_card("Hulk", 1, "discard")
    state.cards[target].zone = "discard"
    state.players[1].discard.append(target)

    assert state.activate_card(0, fenris)

    assert state.cards[target].owner == 0
    assert state.cards[target].zone == "board"
    assert state.cards[target].location == 0
    assert target in state.players[0].lanes[0]


def test_arana_bonuses_and_moves_the_next_card_after_resolution() -> None:
    state, arana = _state_with_card("Arana", location=0)
    assert state.activate_card(0, arana)
    target = state.new_card("Hulk", 0, "hand")
    state.players[0].hand.append(target)
    state.players[0].energy = 6

    assert state.play_card(0, target, 0)
    resolve_turn(state)

    assert state.card_power(target) == 13
    assert state.cards[target].location == 1


def test_kid_omega_destroys_next_resolved_card_and_gains_its_power() -> None:
    state, kid = _state_with_card("KidOmega", location=0)
    assert state.activate_card(0, kid)
    target = state.new_card("Hulk", 0, "hand")
    state.players[0].hand.append(target)
    state.players[0].energy = 6

    assert state.play_card(0, target, 1)
    resolve_turn(state)

    assert state.cards[target].zone == "destroyed"
    assert state.card_power(kid) == 13


def test_lockjaw_swaps_next_character_with_character_from_deck() -> None:
    state, lockjaw = _state_with_card("Lockjaw", location=0)
    assert state.activate_card(0, lockjaw)
    target = state.new_card("Hulk", 0, "hand")
    incoming = state.new_card("MistyKnight", 0, "deck")
    state.players[0].hand.append(target)
    state.players[0].deck.append(incoming)
    state.players[0].energy = 6
    state.total_turns = state.turn

    assert state.play_card(0, target, 1)
    resolve_turn(state)

    assert state.cards[target].zone == "deck"
    assert target in state.players[0].deck
    assert state.cards[incoming].zone == "board"
    assert state.cards[incoming].location == 1
    assert incoming in state.players[0].lanes[1]


def test_magus_copies_text_of_deck_character_matching_unspent_energy() -> None:
    state, magus = _state_with_card("Magus")
    state.players[0].energy = 2
    wrong = state.new_card("Cyclops", 0, "deck")
    target = state.new_card("Shocker", 0, "deck")
    state.players[0].deck.extend((wrong, target))

    assert state.activate_card(0, magus)

    assert state.cards[magus].copied_def_id == "Shocker"
    assert state._spec_of(magus).text == state.registry.card("Shocker").text


def test_symbiote_spider_man_merges_lowest_cost_and_copies_text() -> None:
    state, symbiote = _state_with_card("SymbioteSpiderMan", location=0)
    target = state.new_card("Cyclops", 0, "board", location=0)
    state.cards[target].revealed = True
    state.players[0].lanes[0].append(target)

    assert state.activate_card(0, symbiote)

    assert state.cards[target].zone == "merged"
    assert state.card_power(symbiote) == 11
    assert state.cards[symbiote].copied_def_id == "Cyclops"


def test_askanison_spawns_one_cost_card_and_scales_while_winning() -> None:
    state, askanison = _state_with_card("Askanison", location=0)

    assert state.activate_card(0, askanison)

    created = [
        eid
        for eid in state.all_board_cards()
        if eid != askanison and state.cards[eid].created_turn == state.turn
    ]
    assert len(created) == 1
    assert state.cost_of(created[0]) == 1
    run_effects(
        state,
        askanison,
        "start_of_turn",
        location=0,
        player=0,
    )
    assert state.cards[askanison].flags["askanison_created_cost"] == 2


def test_wolverine_horseman_objective_buffs_a_card_at_each_location() -> None:
    state, wolverine = _state_with_card("WolverineHorseman", location=1)
    left = state.new_card("Cyclops", 0, "board", location=0)
    right = state.new_card("Hulk", 0, "board", location=2)
    for eid in (left, right):
        state.cards[eid].revealed = True
        state.players[0].lanes[state.cards[eid].location].append(eid)
    state.cards[wolverine].power_delta += 2
    state.invalidate_power()
    before = sum(
        state.card_power(eid)
        for eid in state.players[0].lanes[0]
        + state.players[0].lanes[1]
        + state.players[0].lanes[2]
    )

    state.resolve_objectives()

    after = sum(
        state.card_power(eid)
        for eid in state.players[0].lanes[0]
        + state.players[0].lanes[1]
        + state.players[0].lanes[2]
    )
    assert after - before == 12


def test_juggernaut_horseman_objective_counts_distinct_other_powers() -> None:
    state, juggernaut = _state_with_card("JuggernautHorseman", location=0)
    for def_id, location in (
        ("MistyKnight", 0),
        ("Shocker", 0),
        ("Cyclops", 1),
        ("TheThing", 1),
        ("Abomination", 2),
        ("Hulk", 2),
    ):
        eid = state.new_card(def_id, 0, "board", location=location)
        state.cards[eid].revealed = True
        state.players[0].lanes[location].append(eid)

    state.resolve_objectives()

    assert state.card_power(juggernaut) == 8


def test_caliban_horseman_objective_afflicts_highest_cost_enemy() -> None:
    state, caliban = _state_with_card("CalibanHorseman", location=0)
    for def_id in ("TheThing", "Abomination", "Hulk"):
        eid = state.new_card(def_id, 0, "board", location=0)
        state.cards[eid].revealed = True
        state.players[0].lanes[0].append(eid)
    enemy = state.new_card("Hulk", 1, "board", location=1)
    state.cards[enemy].revealed = True
    state.players[1].lanes[1].append(enemy)

    state.resolve_objectives()

    assert state.card_power(enemy) == 6


def test_archangel_horseman_objective_resurrects_after_four_destroys() -> None:
    state, archangel = _state_with_card("ArchangelHorseman", location=0)
    for _ in range(4):
        rock = state.new_card("Rock", 0, "board", location=0)
        state.cards[rock].revealed = True
        state.players[0].lanes[0].append(rock)
        state.destroy(rock)

    revived = [
        eid
        for eid in state.players[0].lanes[0]
        if state.cards[eid].def_id == "Rock" and state.cards[eid].zone == "board"
    ]
    assert len(revived) == 1
    assert state.card_power(revived[0]) == 5


def test_storm_horseman_objective_buffs_here_and_hand_after_two_turns() -> None:
    state, storm = _state_with_card("StormHorseman", location=0)
    here = state.new_card("Cyclops", 0, "board", location=0)
    hand = state.new_card("Hulk", 0, "hand")
    state.cards[here].revealed = True
    state.players[0].lanes[0].append(here)
    state.players[0].hand.append(hand)
    state.players[0].ended_unspent_energy.extend((1, 2))

    state.resolve_objectives()

    assert state.card_power(here) == 6
    assert state._spec_of(hand).power + state.cards[hand].power_delta == 14


def test_selene_horseman_objective_steals_with_three_abilityless_cards() -> None:
    state, selene = _state_with_card("SeleneHorseman", location=0)
    for def_id in ("MistyKnight", "Cyclops", "Hulk"):
        eid = state.new_card(def_id, 0, "board", location=0)
        state.cards[eid].revealed = True
        state.players[0].lanes[0].append(eid)
    enemy = state.new_card("Hulk", 1, "board", location=0)
    state.cards[enemy].revealed = True
    state.players[1].lanes[0].append(enemy)

    state.resolve_objectives()

    assert state.card_power(selene) == 9
    assert state.card_power(enemy) == 7


def test_gambit_horseman_objective_spends_three_cost_on_enemy_destroy() -> None:
    state, gambit = _state_with_card("GambitHorseman")
    state.log.append({"event": "play", "player": 0, "eid": gambit})
    state.cards[gambit].created_turn = state.turn
    extra = state.new_card("Shocker", 0, "hand")
    state.cards[extra].created_turn = state.turn
    state.log.append({"event": "play", "player": 0, "eid": extra})
    for _ in range(3):
        rock = state.new_card("Rock", 1, "board", location=1)
        state.cards[rock].revealed = True
        state.players[1].lanes[1].append(rock)
    cyclops = state.new_card("Cyclops", 1, "board", location=1)
    state.cards[cyclops].revealed = True
    state.players[1].lanes[1].append(cyclops)

    state.resolve_objectives()

    destroyed = [
        entry
        for entry in state.log
        if entry.get("event") == "destroy" and entry.get("owner") == 1
    ]
    assert sum(state.cost_of(entry["eid"]) for entry in destroyed) <= 3
    assert destroyed


def test_stryfe_objective_uses_highest_cost_on_reveal_in_hand() -> None:
    state, stryfe = _state_with_card("Stryfe", location=0)
    reveal = state.new_card("Drax", 0, "hand")
    state.players[0].hand.append(reveal)
    for _ in range(3):
        played = state.new_card("Drax", 0, "hand")
        state.players[0].plays_in_order.append(played)
    enemy = state.new_card("Hulk", 1, "board", location=1)
    state.cards[enemy].revealed = True
    state.players[1].lanes[1].append(enemy)
    state.players[1].plays_by_location[0].append(enemy)

    state.resolve_objectives()

    assert state.card_power(stryfe) == 10
    assert state.cards[stryfe].copied_def_id is None


def test_polaris_objective_puts_hand_card_here_after_five_affliction() -> None:
    state, polaris = _state_with_card("PolarisHorseman", location=0)
    first = state.new_card("Hulk", 1, "board", location=1)
    second = state.new_card("Cyclops", 1, "board", location=2)
    state.cards[first].power_delta = -2
    state.cards[second].power_delta = -3
    for eid in (first, second):
        state.cards[eid].revealed = True
        state.players[1].lanes[state.cards[eid].location].append(eid)
    hand = state.new_card("Hulk", 0, "hand")
    state.players[0].hand.append(hand)

    state.resolve_objectives()

    assert hand not in state.players[0].hand
    assert hand in state.players[0].lanes[0]
    assert state.cards[hand].revealed


def test_sentry_cannot_play_right_and_adds_void_right() -> None:
    state, sentry = _state_with_card("Sentry", location=1)
    hand = state.new_card("Sentry", 0, "hand")
    state.players[0].hand.append(hand)
    state.players[0].energy = 9
    assert not state.can_play(0, hand, 2)
    assert state.can_play(0, hand, 1)

    run_effects(state, sentry, "on_reveal", location=1, player=0)

    voids = [
        eid
        for eid in state.players[0].lanes[2]
        if state.cards[eid].def_id == "TheVoid"
    ]
    assert len(voids) == 1
    assert state.card_power(voids[0]) == -9


def test_morph_becomes_random_opponent_hand_card() -> None:
    state, morph = _state_with_card("Morph")
    target = state.new_card("Hulk", 1, "hand")
    state.players[1].hand.append(target)

    run_effects(state, morph, "on_reveal", location=0, player=0)

    assert state.cards[morph].def_id == "Hulk"
    assert state.card_power(morph) == 12


def test_polymorph_transforms_lowest_power_character_one_cost_higher() -> None:
    state, spell = _state_with_card("Polymorph", location=0)
    low = state.new_card("Cyclops", 0, "board", location=0)
    high = state.new_card("Hulk", 0, "board", location=0)
    for eid in (low, high):
        state.cards[eid].revealed = True
        state.players[0].lanes[0].append(eid)

    run_effects(state, spell, "on_reveal", location=0, player=0)

    assert state.cards[low].def_id != "Cyclops"
    assert state.cost_of(low) == 4
    assert state.cards[high].def_id == "Hulk"


def test_sersi_transforms_other_characters_one_cost_higher() -> None:
    state, sersi = _state_with_card("Sersi", location=0)
    low = state.new_card("Shocker", 0, "board", location=0)
    mid = state.new_card("Cyclops", 0, "board", location=0)
    for eid in (low, mid):
        state.cards[eid].revealed = True
        state.players[0].lanes[0].append(eid)

    run_effects(state, sersi, "on_reveal", location=0, player=0)

    assert state.cost_of(low) == 3
    assert state.cost_of(mid) == 4
    assert state.cards[sersi].def_id == "Sersi"


def test_nightmare_replaces_each_hand_text_at_same_cost() -> None:
    state, nightmare = _state_with_card("Nightmare")
    hand = [
        state.new_card("MistyKnight", 0, "hand"),
        state.new_card("Hulk", 0, "hand"),
    ]
    state.players[0].hand.extend(hand)

    run_effects(state, nightmare, "on_reveal", location=0, player=0)

    assert state.cost_of(hand[0]) == 1
    assert state.cost_of(hand[1]) == 6
    assert all(state.cards[eid].copied_def_id for eid in hand)


def test_rogue_steals_random_enemy_ongoing_text() -> None:
    state, rogue = _state_with_card("Rogue")
    ongoing = state.new_card("KaZar", 1, "board", location=0)
    state.cards[ongoing].revealed = True
    state.players[1].lanes[0].append(ongoing)

    run_effects(state, rogue, "on_reveal", location=0, player=0)

    assert state.cards[rogue].copied_def_id == "KaZar"
    assert state.cards[ongoing].no_ability


def test_rogue_ignores_enemy_static_text_without_ongoing_keyword() -> None:
    state, rogue = _state_with_card("Rogue")
    percy = state.new_card("SirPercyBlackKnight", 1, "board", location=0)
    state.cards[percy].revealed = True
    state.players[1].lanes[0].append(percy)

    run_effects(state, rogue, "on_reveal", location=0, player=0)

    assert state.cards[rogue].copied_def_id is None
    assert not state.cards[percy].no_ability


def test_rogue_scion_steals_highest_cost_opponent_hand_text() -> None:
    state, rogue = _state_with_card("RogueScionOfDivision")
    high = state.new_card("Hulk", 1, "hand")
    low = state.new_card("Cyclops", 1, "hand")
    state.players[1].hand.extend((high, low))

    run_effects(state, rogue, "on_reveal", location=0, player=0)

    assert state.cards[rogue].copied_def_id == "Hulk"
    assert state.cards[high].no_ability
    assert not state.cards[low].no_ability


def test_tao_mandala_copies_ongoing_text_to_other_characters_here() -> None:
    state, tao = _state_with_card("TaoMandala", location=0)
    ongoing = state.new_card("KaZar", 0, "board", location=0)
    ally = state.new_card("Cyclops", 0, "board", location=0)
    for eid in (ongoing, ally):
        state.cards[eid].revealed = True
        state.players[0].lanes[0].append(eid)

    run_effects(state, tao, "on_reveal", location=0, player=0)

    assert state.cards[ally].copied_def_id == "KaZar"
    assert state.cards[tao].copied_def_id is None


def test_tao_mandala_ignores_static_text_without_ongoing_keyword() -> None:
    state, tao = _state_with_card("TaoMandala", location=0)
    percy = state.new_card("SirPercyBlackKnight", 0, "board", location=0)
    ally = state.new_card("Cyclops", 0, "board", location=0)
    for eid in (percy, ally):
        state.cards[eid].revealed = True
        state.players[0].lanes[0].append(eid)

    run_effects(state, tao, "on_reveal", location=0, player=0)

    assert state.cards[ally].copied_def_id is None
    assert not state.cards[percy].no_ability


def test_enchantress_recognizes_copied_ongoing_text() -> None:
    state, enchantress = _state_with_card("Enchantress", location=0)
    mystique = state.new_card("Mystique", 0, "board", location=0)
    state.cards[mystique].revealed = True
    state.cards[mystique].copied_def_id = "KaZar"
    state.players[0].lanes[0].append(mystique)

    run_effects(state, enchantress, "on_reveal", location=0, player=0)

    assert state.cards[mystique].no_ability


def test_mysterio_adds_illusion_and_activate_swaps_power() -> None:
    state, mysterio = _state_with_card("Mysterio", location=0)

    run_effects(state, mysterio, "on_reveal", location=0, player=0)

    illusions = [
        eid
        for eid in state.all_board_cards()
        if state.cards[eid].def_id == "MysterioIllusion"
    ]
    assert len(illusions) == 1
    illusion = illusions[0]
    assert state.can_activate(0, mysterio)

    assert state.activate_card(0, mysterio)

    assert state.card_power(mysterio) == 0
    assert state.card_power(illusion) == 5


def test_jim_hammond_scales_with_bonus_energy() -> None:
    state, jim = _state_with_card("JimHammond")
    state.turn = 3
    state.players[0].max_energy = 4

    run_effects(state, jim, "start_of_turn", location=0, player=0)

    assert state.card_power(jim) == 3


def test_superior_spider_man_gains_energy_with_increased_power_card() -> None:
    state, spider = _state_with_card("SuperiorSpiderMan")
    boosted = state.new_card("Cyclops", 0, "board", location=1)
    state.cards[boosted].revealed = True
    state.cards[boosted].power_delta = 2
    state.players[0].lanes[1].append(boosted)
    state.players[0].energy = 1
    state.players[0].max_energy = 3

    run_effects(state, spider, "start_of_turn", location=0, player=0)

    assert state.players[0].energy == 2
    assert state.players[0].max_energy == 4


def test_viv_buffs_hand_when_winning_or_moves_when_losing() -> None:
    winning, viv = _state_with_card("Viv", location=0)
    first = winning.new_card("Cyclops", 0, "hand")
    second = winning.new_card("Hulk", 0, "hand")
    winning.players[0].hand.extend((first, second))
    run_effects(winning, viv, "start_of_turn", location=0, player=0)
    assert winning._spec_of(first).power + winning.cards[first].power_delta == 5
    assert winning._spec_of(second).power + winning.cards[second].power_delta == 13

    losing, viv = _state_with_card("Viv", location=0)
    enemy = losing.new_card("Hulk", 1, "board", location=0)
    losing.cards[enemy].revealed = True
    losing.players[1].lanes[0].append(enemy)
    run_effects(losing, viv, "start_of_turn", location=0, player=0)
    assert losing.cards[viv].location in (1, 2)


def test_aunt_may_buffs_moveable_hand_card_after_movement() -> None:
    state, aunt_may = _state_with_card("AuntMay")
    mover = state.new_card("Vision", 0, "board", location=1)
    state.cards[mover].revealed = True
    state.cards[mover].moved_this_turn = True
    state.players[0].lanes[1].append(mover)
    target = state.new_card("Vision", 0, "hand")
    state.players[0].hand.append(target)

    run_effects(state, aunt_may, "end_of_turn", location=0, player=0)

    assert state.cost_of(target) == 4
    assert state._spec_of(target).power + state.cards[target].power_delta == 11


def test_hellcow_fractured_frontier_afflicts_then_destroys_nonpositive() -> None:
    state, hellcow = _state_with_card("HellcowFracturedFrontier", location=0)
    weak_ally = state.new_card("Rock", 0, "board", location=0)
    strong_ally = state.new_card("MistyKnight", 0, "board", location=0)
    enemy = state.new_card("Rock", 1, "board", location=0)
    for owner, eid in ((0, weak_ally), (0, strong_ally), (1, enemy)):
        state.cards[eid].revealed = True
        state.players[owner].lanes[0].append(eid)

    run_effects(state, hellcow, "end_of_turn", location=0, player=0)

    assert state.cards[weak_ally].zone == "destroyed"
    assert state.cards[enemy].zone == "board"
    assert state.card_power(enemy) == -1
    assert state.card_power(strong_ally) == 1


def test_human_torch_doubles_once_when_side_is_full() -> None:
    state, torch = _state_with_card("HumanTorchFirstSteps")
    for _ in range(3):
        eid = state.new_card("Rock", 0, "board", location=0)
        state.cards[eid].revealed = True
        state.players[0].lanes[0].append(eid)

    run_effects(state, torch, "end_of_turn", location=0, player=0)
    run_effects(state, torch, "end_of_turn", location=0, player=0)

    assert state.card_power(torch) == 5


def test_hydra_bob_moves_after_a_snap() -> None:
    state, bob = _state_with_card("HydraBob")
    state.players[0].snapped_turns.append(state.turn)

    run_effects(state, bob, "end_of_turn", location=0, player=0)

    assert state.cards[bob].location in (1, 2)


def test_mister_fantastic_reduces_cost_or_buffs_random_hand_card() -> None:
    state, fantastic = _state_with_card("MrFantasticFirstSteps")
    target = state.new_card("Hulk", 0, "hand")
    state.players[0].hand.append(target)

    run_effects(state, fantastic, "end_of_turn", location=0, player=0)

    assert (state.cost_of(target), state._spec_of(target).power + state.cards[target].power_delta) in {
        (5, 12),
        (6, 15),
    }


def test_tarantula_buffs_self_and_two_hand_characters_when_ahead() -> None:
    state, tarantula = _state_with_card("Tarantula")
    hand = [
        state.new_card("Cyclops", 0, "hand"),
        state.new_card("Hulk", 0, "hand"),
    ]
    state.players[0].hand.extend(hand)
    enemy = state.new_card("MistyKnight", 1, "board", location=2)
    state.cards[enemy].revealed = True
    state.players[1].lanes[2].append(enemy)
    state.cards[tarantula].power_delta = 10

    run_effects(state, tarantula, "end_of_turn", location=0, player=0)

    assert state.card_power(tarantula) == 13
    assert state._spec_of(hand[0]).power + state.cards[hand[0]].power_delta == 5
    assert state._spec_of(hand[1]).power + state.cards[hand[1]].power_delta == 13


def test_the_thing_once_destroys_weaker_enemy_when_side_full() -> None:
    state, thing = _state_with_card("TheThingFirstSteps")
    for _ in range(3):
        eid = state.new_card("Rock", 0, "board", location=0)
        state.cards[eid].revealed = True
        state.players[0].lanes[0].append(eid)
    enemy = state.new_card("MistyKnight", 1, "board", location=0)
    state.cards[enemy].revealed = True
    state.players[1].lanes[0].append(enemy)

    run_effects(state, thing, "end_of_turn", location=0, player=0)

    assert state.card_power(thing) == 8
    assert state.cards[enemy].zone == "destroyed"


def test_warrior_falls_end_of_turn_destroys_weakest_cards() -> None:
    state = MatchState(seed=7)
    state.locations = [
        LocationInPlay("WarriorFalls", revealed=True),
        LocationInPlay("Ruins", revealed=True),
        LocationInPlay("Ruins", revealed=True),
    ]
    state.turn = 4
    strong = state.new_card("Hulk", 0, "board", location=0)
    weak = state.new_card("MistyKnight", 1, "board", location=0)
    for owner, eid in ((0, strong), (1, weak)):
        state.cards[eid].revealed = True
        state.players[owner].lanes[0].append(eid)

    resolve_turn(state)

    assert state.cards[weak].zone == "destroyed"
    assert state.cards[strong].zone in {"board", "destroyed"}


def test_gorgon_increases_opponent_created_card_cost_to_six() -> None:
    state, gorgon = _state_with_card("Gorgon")
    created = state.new_card("Cyclops", 1, "hand", created=True)
    expensive = state.new_card("Hulk", 1, "hand", created=True)
    state.players[1].hand.extend((created, expensive))

    assert state.cost_of(created) == 4
    assert state.cost_of(expensive) == 6


def test_scorpion_brand_new_day_doubles_enemy_power_reductions() -> None:
    state, scorpion = _state_with_card("ScorpionBrandNewDay")
    enemy = state.new_card("Hulk", 1, "board", location=1)
    state.cards[enemy].revealed = True
    state.cards[enemy].power_delta = -3
    state.players[1].lanes[1].append(enemy)
    state.invalidate_power()

    assert state.card_power(enemy) == 6


def test_speed_counts_turns_ended_with_no_energy() -> None:
    state, speed = _state_with_card("Speed")
    state.players[0].ended_unspent_energy.extend((0, 2, 0))

    assert state.card_power(speed) == 5


def test_joaquin_torres_repeats_one_cost_on_reveal_here() -> None:
    state = MatchState(seed=7)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    state.turn = 4
    joaquin = state.new_card("JoaquinTorres", 0, "board", location=0)
    rocket = state.new_card("RocketRaccoon", 0, "board", location=0)
    for eid in (joaquin, rocket):
        state.cards[eid].revealed = True
        state.players[0].lanes[0].append(eid)
    state.cards[rocket].revealed = False
    state.players[0].plays_in_order.append(rocket)
    enemy_play = state.new_card("Hulk", 1, "hand")
    state.players[1].plays_by_location[0].append(enemy_play)

    resolve_turn(state)

    assert state.card_power(rocket) == 9


def test_gladiator_pulls_and_destroys_weaker_enemy_deck_card() -> None:
    state, gladiator = _state_with_card("Gladiator")
    target = state.new_card("MistyKnight", 1, "deck")
    state.players[1].deck.append(target)

    run_effects(state, gladiator, "on_reveal", location=0, player=0)

    assert target not in state.players[1].deck
    assert state.cards[target].zone == "destroyed"


def test_grand_master_moves_and_repeats_other_on_reveal() -> None:
    state, grand_master = _state_with_card("GrandMaster", location=0)
    rocket = state.new_card("RocketRaccoon", 0, "board", location=0)
    state.cards[rocket].revealed = True
    state.players[0].lanes[0].append(rocket)
    enemy_play = state.new_card("Hulk", 1, "hand")
    state.players[1].plays_by_location[1].append(enemy_play)

    run_effects(state, grand_master, "on_reveal", location=0, player=0)

    assert state.cards[rocket].location == 1
    assert state.card_power(rocket) == 5


def test_leader_copies_highest_power_enemy_cards_played_this_turn() -> None:
    state, leader = _state_with_card("Leader", location=0)
    high = state.new_card("Hulk", 1, "board", location=2)
    low = state.new_card("Cyclops", 1, "board", location=1)
    for eid in (high, low):
        state.cards[eid].revealed = True
        state.players[1].lanes[state.cards[eid].location].append(eid)
        state.players[1].plays_in_order.append(eid)

    run_effects(state, leader, "on_reveal", location=0, player=0)

    copies = [
        eid
        for eid in state.players[0].lanes[2]
        if state.cards[eid].def_id == "Hulk" and eid != leader
    ]
    assert len(copies) == 1
    assert not [
        eid for eid in state.players[0].lanes[1] if state.cards[eid].def_id == "Cyclops"
    ]


def test_shuri_doubles_next_card_played_at_her_location() -> None:
    state, shuri = _state_with_card("Shuri", location=1)
    run_effects(state, shuri, "on_reveal", location=1, player=0)
    target = state.new_card("Hulk", 0, "hand")
    state.players[0].hand.append(target)
    state.players[0].energy = 6

    assert state.play_card(0, target, 1)
    resolve_turn(state)

    assert state.card_power(target) == 24


def test_spider_sense_buffs_characters_and_costs_less_after_moveable_plays() -> None:
    state, spider_sense = _state_with_card("SpiderSense")
    ally = state.new_card("Cyclops", 0, "board", location=0)
    other = state.new_card("Hulk", 0, "board", location=1)
    for eid in (ally, other):
        state.cards[eid].revealed = True
        state.players[0].lanes[state.cards[eid].location].append(eid)
    for _ in range(2):
        played = state.new_card("Vision", 0, "hand")
        state.log.append({"event": "play", "player": 0, "eid": played})
    assert state.cost_of(spider_sense) == 3

    run_effects(state, spider_sense, "on_reveal", location=0, player=0)

    assert state.card_power(ally) == 7
    assert state.card_power(other) == 12


def test_arishem_adds_twelve_cards_and_grants_turn_three_energy() -> None:
    deck = ("Arishem",) + ("Hulk",) * 11
    state = new_match(deck, deck, seed=7)
    created = [
        card
        for card in state.cards.values()
        if card.created_turn == 0 and card.owner == 0
    ]
    assert len(created) == 12
    assert state.players[0].flags["arishem_energy_turn"] == 3

    start_turn(state)
    start_turn(state)

    assert state.turn == 3
    assert state.players[0].max_energy == 4
    assert state.players[0].flags["arishem_energy_granted"]


def test_hulkling_copies_random_six_cost_text_at_game_start() -> None:
    deck = ("Hulkling",) + ("Hulk",) * 11
    state = new_match(deck, deck, seed=8)
    hulkling = next(
        card
        for card in state.cards.values()
        if card.def_id == "Hulkling"
    )

    assert hulkling.copied_def_id is not None
    assert state._spec_of(hulkling.eid).text != state.registry.card("Hulkling").text


def test_uatu_reveals_location_identities_without_revealing_timing() -> None:
    deck = ("Uatu",) + ("Hulk",) * 11
    state = new_match(deck, deck, seed=9)
    env = SnapEnv(MatchConfig(deck0=deck, deck1=deck))
    env.state = state

    observation = env.observation()

    assert state.players[0].flags["see_unrevealed_locations"]
    assert any(
        location["def_id"] != "Unknown"
        for location in observation["locations"]
        if not location["revealed"]
    )
    assert any(
        not location["revealed"] for location in observation["locations"]
    )


def test_agamotto_shuffles_all_four_ancient_arcana_into_deck() -> None:
    deck = ("Agamotto",) + ("Hulk",) * 11
    state = new_match(deck, deck, seed=10)
    added = {
        card.def_id
        for card in state.cards.values()
        if card.owner == 0 and card.created_turn == 0
    }

    assert added == {
        "Spell01Agamotto",
        "Spell02Agamotto",
        "Spell03Agamotto",
        "Spell04Agamotto",
    }


def test_temporal_manipulation_buffs_agamotto_and_draws_him_from_deck() -> None:
    state, spell = _state_with_card("Spell02Agamotto")
    agamotto = state.new_card("Agamotto", 0, "deck")
    state.players[0].deck.append(agamotto)

    run_effects(state, spell, "on_reveal", location=0, player=0)

    assert state.cards[agamotto].power_delta == 3
    assert state.cards[agamotto].zone == "hand"
    assert agamotto in state.players[0].hand
    assert agamotto not in state.players[0].deck


def test_nebula_buffs_only_after_opponent_skips_her_location() -> None:
    state, nebula = _state_with_card("Nebula")
    state.cards[nebula].played_turn = state.turn

    run_effects(state, nebula, "end_of_turn", location=0, player=0)
    assert state.cards[nebula].power_delta == 0

    state.cards[nebula].played_turn = state.turn - 1
    run_effects(state, nebula, "end_of_turn", location=0, player=0)
    assert state.cards[nebula].power_delta == 2

    enemy = state.new_card("Hulk", 1, "board", location=0)
    state.cards[enemy].revealed = True
    state.players[1].lanes[0].append(enemy)
    state.players[1].plays_by_location[0].append(enemy)
    run_effects(state, nebula, "end_of_turn", location=0, player=0)
    assert state.cards[nebula].power_delta == 2


def test_nicholas_scratch_buffs_after_own_skill_resolves() -> None:
    state, nicholas = _state_with_card("NicholasScratch")
    skill = state.new_card("VibroShockGauntlets", 0, "hand")
    state.players[0].hand.append(skill)
    state.players[0].energy = 6
    state.players[0].max_energy = 6

    assert state.play_card(0, skill, 1)
    resolve_turn(state)

    assert state.cards[nicholas].power_delta == 1


def test_werewolf_moves_to_and_buffs_after_own_on_reveal_resolves() -> None:
    state, werewolf = _state_with_card("WerewolfByNight")
    reveal = state.new_card("Aero", 0, "hand")
    state.players[0].hand.append(reveal)
    state.players[0].energy = 6
    state.players[0].max_energy = 6

    assert state.play_card(0, reveal, 1)
    resolve_turn(state)

    assert state.cards[werewolf].location == 1
    assert state.cards[werewolf].power_delta == 2


def test_xorn_moves_any_resolved_three_or_four_cost_card_from_here() -> None:
    state, xorn = _state_with_card("Xorn")
    target = state.new_card("Cyclops", 1, "hand")
    state.players[1].hand.append(target)
    state.players[1].energy = 6
    state.players[1].max_energy = 6

    assert state.play_card(1, target, 0)
    resolve_turn(state)

    assert state.cards[target].location in {1, 2}


def test_wiccan_gains_two_max_energy_after_fully_spent_previous_turns() -> None:
    state, wiccan = _state_with_card("Wiccan")
    state.players[0].ended_unspent_energy = [0, 0]
    state.players[0].energy = 3
    state.players[0].max_energy = 4

    run_effects(state, wiccan, "on_reveal", location=0, player=0)

    assert state.players[0].energy == 5
    assert state.players[0].max_energy == 6


def test_ezekiel_buffs_and_moves_after_higher_power_card_resolves() -> None:
    state, ezekiel = _state_with_card("EzekielSims")
    hulk = state.new_card("Hulk", 0, "hand")
    state.players[0].hand.append(hulk)
    state.players[0].energy = 6
    state.players[0].max_energy = 6

    assert state.play_card(0, hulk, 0)
    resolve_turn(state)

    assert state.cards[ezekiel].power_delta == 2
    assert state.cards[ezekiel].location in {1, 2}


def test_hercules_moves_only_first_other_card_that_moves_here() -> None:
    state, hercules = _state_with_card("Hercules")
    mover = state.new_card("Hulk", 0, "board", location=1)
    state.cards[mover].revealed = True
    state.players[0].lanes[1].append(mover)

    assert state.move_card(mover, 0)
    assert state.cards[mover].location in {1, 2}

    assert state.move_card(mover, 0)
    assert state.cards[mover].location == 0


def test_redwing_puts_one_hand_card_at_old_location_on_first_move() -> None:
    state, redwing = _state_with_card("Redwing")
    hand_card = state.new_card("Hulk", 0, "hand")
    state.players[0].hand.append(hand_card)

    assert state.move_card(redwing, 1)

    assert state.cards[hand_card].zone == "board"
    assert state.cards[hand_card].location == 0
    assert hand_card in state.players[0].lanes[0]
    assert hand_card not in state.players[0].hand


def test_copycat_copies_bottom_enemy_deck_text_when_drawn() -> None:
    state = MatchState(seed=13)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    copycat = state.new_card("Copycat", 0, "deck")
    state.players[0].deck.append(copycat)
    for def_id in ("Cyclops", "Hulk"):
        enemy = state.new_card(def_id, 1, "deck")
        state.players[1].deck.append(enemy)

    state.draw(0, 1)

    assert state.cards[copycat].copied_def_id == "Hulk"


def test_scream_steals_power_from_first_enemy_move_each_turn() -> None:
    state, scream = _state_with_card("Scream")
    enemy = state.new_card("Hulk", 1, "board", location=0)
    state.cards[enemy].revealed = True
    state.players[1].lanes[0].append(enemy)

    assert state.move_card(enemy, 1)

    assert state.cards[enemy].power_delta == -2
    assert state.cards[scream].power_delta == 2

    assert state.move_card(enemy, 2)
    assert state.cards[enemy].power_delta == -2
    assert state.cards[scream].power_delta == 2


def test_super_adaptoid_steals_enemy_activate_text_here() -> None:
    state, adaptoid = _state_with_card("SuperAdaptoid")
    activate_card = state.new_card("BlackWidow", 1, "board", location=0)
    state.cards[activate_card].revealed = True
    state.players[1].lanes[0].append(activate_card)

    run_effects(state, adaptoid, "on_reveal", location=0, player=0)

    assert state.cards[adaptoid].copied_def_id == "BlackWidow"
    assert state.cards[activate_card].no_ability


def test_silver_surfer_copies_random_on_reveal_text_when_winning() -> None:
    state, surfer = _state_with_card("SilverSurferFirstSteps")
    on_reveal = state.new_card("Aero", 0, "board", location=0)
    state.cards[on_reveal].revealed = True
    state.players[0].lanes[0].append(on_reveal)

    run_effects(state, surfer, "end_of_turn", location=0, player=0)

    assert state.cards[surfer].copied_def_id == "Aero"


def test_frankie_raye_doubles_once_after_next_six_cost_card_resolves() -> None:
    state, frankie = _state_with_card("FrankieRaye")
    first = state.new_card("Hulk", 0, "board", location=1)
    state.cards[first].revealed = True
    state.players[0].lanes[1].append(first)

    state.fire_trigger(
        "after_card_resolved",
        card=first,
        location=1,
        player=0,
    )
    assert state.cards[frankie].power_delta == 3

    second = state.new_card("Hulk", 0, "board", location=2)
    state.cards[second].revealed = True
    state.players[0].lanes[2].append(second)
    state.fire_trigger(
        "after_card_resolved",
        card=second,
        location=2,
        player=0,
    )
    assert state.cards[frankie].power_delta == 3


def test_angel_replaces_own_destroyed_card_from_hand() -> None:
    state = MatchState(seed=14)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    angel = state.new_card("Angel", 0, "hand")
    state.players[0].hand.append(angel)
    destroyed = state.new_card("Hulk", 0, "board", location=1)
    state.cards[destroyed].revealed = True
    state.players[0].lanes[1].append(destroyed)

    assert state.destroy(destroyed)

    assert state.cards[angel].zone == "board"
    assert state.cards[angel].location == 1
    assert angel in state.players[0].lanes[1]


def test_firehair_uses_destroyed_own_card_on_reveal() -> None:
    state, firehair = _state_with_card("Firehair")
    daken = state.new_card("Daken", 0, "board", location=0)
    state.cards[daken].revealed = True
    state.players[0].lanes[0].append(daken)

    assert state.destroy(daken)

    assert any(
        state.cards[eid].def_id == "MuramasaShard"
        for eid in state.players[0].hand
    )


def test_marrow_splits_seven_negative_power_among_enemy_cards() -> None:
    state, marrow = _state_with_card("Marrow")
    enemies = []
    for def_id in ("Hulk", "Cyclops"):
        eid = state.new_card(def_id, 1, "board", location=0)
        state.cards[eid].revealed = True
        state.players[1].lanes[0].append(eid)
        enemies.append(eid)

    state.destroy(marrow)

    assert sum(state.cards[eid].power_delta for eid in enemies) == -7


def test_bruce_banner_hulks_out_with_unspent_energy() -> None:
    state, banner = _state_with_card("BruceBanner")
    state.players[0].energy = 1
    state.rng.seed(1)

    run_effects(state, banner, "end_of_turn", location=0, player=0)

    assert state.cards[banner].def_id == "BannerHulk"


def test_sandman_increases_costs_next_turn_up_to_six() -> None:
    state, sandman = _state_with_card("Sandman")
    cheap = state.new_card("Cyclops", 0, "hand")
    expensive = state.new_card("Hulk", 0, "hand")

    run_effects(state, sandman, "on_reveal", location=0, player=0)
    state.turn += 1

    assert state.cost_of(cheap) == 4
    assert state.cost_of(expensive) == 6


def test_shadowlands_daredevil_shuffles_demons_and_buffs_on_high_draw() -> None:
    state, daredevil = _state_with_card("ShadowlandsDaredevil")

    run_effects(state, daredevil, "on_reveal", location=0, player=0)

    assert sum(
        state.cards[eid].def_id == "Demon"
        for eid in state.players[0].deck
    ) == 3

    high = state.new_card("Hulk", 0, "deck")
    state.players[0].deck.insert(0, high)
    state.draw(0, 1)

    assert state.cards[daredevil].power_delta == 2


def test_captain_marvel_moves_to_a_game_winning_location() -> None:
    state, captain = _state_with_card("CaptainMarvel")
    hulk = state.new_card("Hulk", 0, "board", location=0)
    cyclops = state.new_card("Cyclops", 0, "board", location=0)
    enemy_high = state.new_card("Abomination", 1, "board", location=0)
    enemy_low = state.new_card("Shocker", 1, "board", location=0)
    enemy_low_2 = state.new_card("Shocker", 1, "board", location=0)
    enemy_mid = state.new_card("Shocker", 1, "board", location=1)
    full_lane = [
        state.new_card("MistyKnight", 1, "board", location=2)
        for _ in range(4)
    ]
    for eid in (
        hulk,
        cyclops,
        enemy_high,
        enemy_low,
        enemy_low_2,
        enemy_mid,
        *full_lane,
    ):
        state.cards[eid].revealed = True
        state.players[state.cards[eid].owner].lanes[state.cards[eid].location].append(eid)

    state.finish()

    assert state.cards[captain].location == 1
    assert state.winner == 0


def test_dracula_discards_random_hand_card_and_gains_its_power() -> None:
    state, dracula = _state_with_card("Dracula")
    hulk = state.new_card("Hulk", 0, "hand")
    state.players[0].hand.append(hulk)

    state.finish()

    assert state.cards[dracula].power_delta == 12
    assert state.cards[hulk].zone == "discard"


def test_mbaku_jumps_from_deck_to_lowest_power_open_location() -> None:
    state = MatchState(seed=15)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    mbaku = state.new_card("MBaku", 0, "deck")
    state.players[0].deck.append(mbaku)
    middle = state.new_card("Hulk", 0, "board", location=1)
    right = state.new_card("Cyclops", 0, "board", location=2)
    for eid in (middle, right):
        state.cards[eid].revealed = True
        state.players[0].lanes[state.cards[eid].location].append(eid)

    state.finish()

    assert state.cards[mbaku].zone == "board"
    assert state.cards[mbaku].location == 0
    assert mbaku not in state.players[0].deck


def test_martyr_moves_to_a_game_losing_location_when_possible() -> None:
    state, martyr = _state_with_card("Martyr")
    for def_id, owner, location in (
        ("Hulk", 0, 0),
        ("Abomination", 1, 0),
        ("TheThing", 1, 0),
        ("Hulk", 1, 1),
        ("Cyclops", 0, 2),
        ("MistyKnight", 0, 2),
        ("Shocker", 1, 2),
    ):
        eid = state.new_card(def_id, owner, "board", location=location)
        state.cards[eid].revealed = True
        state.players[owner].lanes[location].append(eid)

    state.finish()

    assert state.cards[martyr].location in {1, 2}
    assert state.winner == 1


def test_wilson_fisk_cost_handles_an_empty_board() -> None:
    state = MatchState(seed=7)
    fisk = state.new_card("WilsonFisk", 0, "hand")
    state.players[0].hand.append(fisk)

    assert state.cost_of(fisk) == 5
