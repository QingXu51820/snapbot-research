from snapbot.cards import Registry, default_registry
from snapbot.engine.effects import run_effects
from snapbot.engine.state import LocationInPlay, MatchState

REGISTRY = default_registry()


def make_state() -> MatchState:
    state = MatchState(seed=1, registry=REGISTRY)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    state.turn = 3
    return state


def place(state: MatchState, def_id: str, owner: int, location: int, *, revealed: bool = True, power_delta: int = 0):
    eid = state.new_card(def_id, owner, "board", location=location)
    card = state.cards[eid]
    card.revealed = revealed
    card.turn_resolved = state.turn
    card.power_delta = power_delta
    state.players[owner].lanes[location].append(eid)
    state.invalidate_power()
    return eid


def add_hand(state: MatchState, def_id: str, owner: int):
    eid = state.new_card(def_id, owner, "hand")
    state.players[owner].hand.append(eid)
    return eid


def test_blue_marvel_aura():
    state = make_state()
    place(state, "BlueMarvel", 0, 1)
    hulk = place(state, "Hulk", 0, 0)
    assert state.card_power(hulk) == 13
    enemy = place(state, "Hulk", 1, 0)
    assert state.card_power(enemy) == 12


def test_iron_man_doubles_lane():
    state = make_state()
    place(state, "IronMan", 0, 0)
    place(state, "Hulk", 0, 0)
    assert state.lane_power(0, 0) == 24
    assert state.lane_power(1, 0) == 0


def test_klaw_buffs_right_lane():
    state = make_state()
    place(state, "Klaw", 0, 0)
    assert state.lane_power(0, 1) == 6
    assert state.lane_power(0, 2) == 0


def test_namor_only_card_condition():
    state = make_state()
    namor = place(state, "Namor", 0, 0)
    assert state.card_power(namor) == 11
    place(state, "MistyKnight", 0, 0)
    assert state.card_power(namor) == 6


def test_lizard_condition():
    state = make_state()
    lizard = place(state, "Lizard", 0, 0)
    assert state.card_power(lizard) == 6
    for _ in range(4):
        place(state, "MistyKnight", 1, 0)
    assert state.card_power(lizard) == 2


def test_two_misery_cards_do_not_repeat_each_other_recursively():
    state = make_state()
    first = place(state, "Misery", 0, 0)
    second = place(state, "Misery", 0, 0)

    run_effects(state, first, "on_reveal", location=0, player=0)

    assert first in state.players[0].lanes[0]
    assert second not in state.players[0].lanes[0]


def test_two_on_reveal_repeaters_do_not_recurse_forever():
    state = make_state()
    first = place(state, "Odin", 0, 0)
    place(state, "Odin", 0, 0)
    place(state, "Ironheart", 0, 0)

    run_effects(state, first, "on_reveal", location=0, player=0)

    assert "_repeat_on_reveal_chain" not in state.flags


def test_punisher_per_enemy_card():
    state = make_state()
    punisher = place(state, "Punisher", 0, 0)
    for _ in range(3):
        place(state, "MistyKnight", 1, 0)
    assert state.card_power(punisher) == 6


def test_angela_triggers_on_play_here():
    state = make_state()
    angela = place(state, "Angela", 0, 0)
    card = add_hand(state, "MistyKnight", 0)
    state.players[0].energy = 5
    assert state.play_card(0, card, 0)
    assert state.card_power(angela) == 4


def test_gamora_conditional_on_opponent_play():
    state = make_state()
    opponent_card = place(state, "MistyKnight", 1, 2)
    state.players[1].plays_by_location[2].append(opponent_card)
    gamora = place(state, "Gamora", 0, 2)
    run_effects(state, gamora, "on_reveal", location=2, player=0)
    assert state.card_power(gamora) == 12


def test_cosmo_blocks_on_reveal():
    state = make_state()
    place(state, "Cosmo", 1, 2)
    opponent_card = place(state, "MistyKnight", 1, 2)
    state.players[1].plays_by_location[2].append(opponent_card)
    gamora = place(state, "Gamora", 0, 2)
    run_effects(state, gamora, "on_reveal", location=2, player=0)
    assert state.card_power(gamora) == 8


def test_carnage_destroys_own_cards_here():
    state = make_state()
    victim1 = place(state, "MistyKnight", 0, 1)
    victim2 = place(state, "Squirrel", 0, 1)
    carnage = place(state, "Carnage", 0, 1)
    run_effects(state, carnage, "on_reveal", location=1, player=0)
    assert state.cards[victim1].zone == "destroyed"
    assert state.cards[victim2].zone == "destroyed"
    assert state.card_power(carnage) == 6


def test_armor_prevents_destruction():
    state = make_state()
    place(state, "Armor", 0, 1)
    victim = place(state, "MistyKnight", 0, 1)
    assert not state.destroy(victim, cause="test")
    assert state.cards[victim].zone == "board"


def test_elektra_kills_one_cost_here():
    state = make_state()
    target = place(state, "MistyKnight", 1, 0)
    big = place(state, "Hulk", 1, 0)
    elektra = place(state, "Elektra", 0, 0)
    run_effects(state, elektra, "on_reveal", location=0, player=0)
    assert state.cards[target].zone == "destroyed"
    assert state.cards[big].zone == "board"


def test_squirrel_girl_fills_other_locations():
    state = make_state()
    squirrel_girl = place(state, "SquirrelGirl", 0, 1)
    run_effects(state, squirrel_girl, "on_reveal", location=1, player=0)
    assert len(state.players[0].lanes[0]) == 1
    assert len(state.players[0].lanes[2]) == 1
    assert len(state.players[0].lanes[1]) == 1


def test_hawkeye_watch_triggers_next_turn():
    state = make_state()
    hawkeye = place(state, "Hawkeye", 0, 0)
    run_effects(state, hawkeye, "on_reveal", location=0, player=0)
    state.turn += 1
    card = add_hand(state, "MistyKnight", 0)
    state.players[0].energy = 5
    from snapbot.engine.env import MatchConfig, SnapEnv

    env = SnapEnv(MatchConfig(deck0=("Hulk",) * 12, deck1=("Hulk",) * 12, registry=REGISTRY))
    env.state = state
    env._episode_steps = 0
    assert state.play_card(0, card, 0)
    # play_card alone does not run the pending-effect bookkeeping; the env does.
    state.cards[hawkeye].flags.pop("watch", None)
    state.cards[hawkeye].flags["watch"] = {"turn": state.turn, "location": 0, "amount": 3}
    env._apply_pending_on_play(0, card, 0)
    assert state.card_power(hawkeye) == 4


def test_korg_adds_rock_to_opponent_deck():
    state = make_state()
    korg = place(state, "Korg", 0, 0)
    run_effects(state, korg, "on_reveal", location=0, player=0)
    assert any(state.cards[eid].def_id == "Rock" for eid in state.players[1].deck)


def test_ironheart_buffs_two_others():
    state = make_state()
    a = place(state, "Hulk", 0, 0)
    b = place(state, "Hulk", 0, 1)
    c = place(state, "Hulk", 0, 2)
    ironheart = place(state, "Ironheart", 0, 1)
    run_effects(state, ironheart, "on_reveal", location=1, player=0)
    buffs = [state.card_power(eid) - 12 for eid in (a, b, c)]
    assert sorted(buffs) == [0, 3, 3]


def test_moon_girl_copies_hand():
    state = make_state()
    add_hand(state, "Hulk", 0)
    add_hand(state, "MistyKnight", 0)
    moon_girl = place(state, "MoonGirl", 0, 0)
    run_effects(state, moon_girl, "on_reveal", location=0, player=0)
    assert len(state.players[0].hand) == 4


def test_moon_girl_copy_respects_hand_limit():
    state = make_state()
    for card in (
        "Hulk",
        "MistyKnight",
        "Shocker",
        "Abomination",
        "Cyclops",
        "Nebula",
    ):
        add_hand(state, card, 0)
    moon_girl = place(state, "MoonGirl", 0, 0)

    run_effects(state, moon_girl, "on_reveal", location=0, player=0)

    assert len(state.players[0].hand) == 7


def test_blade_discards_rightmost():
    state = make_state()
    first = add_hand(state, "Hulk", 0)
    second = add_hand(state, "MistyKnight", 0)
    blade = place(state, "Blade", 0, 0)
    run_effects(state, blade, "on_reveal", location=0, player=0)
    assert second not in state.players[0].hand
    assert first in state.players[0].hand


def test_wolverine_regenerates():
    state = make_state()
    wolverine = place(state, "Wolverine", 0, 1)
    assert state.destroy(wolverine, cause="test")
    regenerated = [eid for eid in state.all_board_cards() if state.cards[eid].def_id == "Wolverine"]
    assert len(regenerated) == 1
    assert state.card_power(regenerated[0]) == 5


def test_multiple_man_copies_on_move():
    state = make_state()
    man = place(state, "MultipleMan", 0, 0)
    assert state.move_card(man, 1)
    copies = [eid for eid in state.players[0].lanes[0] if state.cards[eid].def_id == "MultipleMan"]
    assert len(copies) == 1


def test_scarlet_witch_replaces_location():
    state = make_state()
    state.location_deck = ["Xandar", "Wakanda"]
    witch = place(state, "ScarletWitch", 0, 1)
    before = state.locations[1].def_id
    run_effects(state, witch, "on_reveal", location=1, player=0)
    assert state.locations[1].def_id != before


def test_compiled_draw_effect_draws_for_source_owner():
    registry = Registry.from_json(
        [
            {
                "card_def_id": "Drawer",
                "name": "Drawer",
                "cost": 1,
                "power": 1,
                "series": "test",
                "triggers": [
                    {"event": "on_reveal", "effects": [{"op": "draw", "count": 1}]}
                ],
            },
            {
                "card_def_id": "Hulk",
                "name": "Hulk",
                "cost": 6,
                "power": 12,
                "series": "test",
            },
        ],
        [{"def_id": "Ruins", "name": "Ruins", "effects": []}],
    )
    state = MatchState(registry=registry)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    deck_card = state.new_card("Hulk", 0, "deck")
    state.players[0].deck.append(deck_card)
    drawer = state.new_card("Drawer", 0, "board", location=0)
    state.cards[drawer].revealed = True
    state.players[0].lanes[0].append(drawer)

    run_effects(state, drawer, "on_reveal", location=0, player=0)

    assert state.cards[deck_card].zone == "hand"


def test_compiled_local_aura_and_self_protection_execute():
    registry = Registry.from_json(
        [
            {
                "card_def_id": "Aura",
                "name": "Aura",
                "cost": 1,
                "power": 1,
                "series": "test",
                "statics": [{"op": "aura_other_cards_here", "amount": 2}],
            },
            {
                "card_def_id": "Protected",
                "name": "Protected",
                "cost": 1,
                "power": 2,
                "series": "test",
                "statics": [{"op": "self_cannot_be_destroyed"}],
            },
        ],
        [{"def_id": "Ruins", "name": "Ruins", "effects": []}],
    )
    state = MatchState(registry=registry)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    aura = state.new_card("Aura", 0, "board", location=0)
    neighbor = state.new_card("Protected", 0, "board", location=0)
    for eid in (aura, neighbor):
        state.cards[eid].revealed = True
        state.players[0].lanes[0].append(eid)

    assert state.card_power(neighbor) == 4
    assert not state.destroy(neighbor)


def test_compiled_double_and_return_to_hand_execute():
    registry = Registry.from_json(
        [
            {
                "card_def_id": "Doubler",
                "name": "Doubler",
                "cost": 2,
                "power": 3,
                "series": "test",
                "triggers": [
                    {
                        "event": "on_reveal",
                        "effects": [
                            {"op": "multiply_power", "target": "self", "factor": 2}
                        ],
                    }
                ],
            },
            {
                "card_def_id": "Returner",
                "name": "Returner",
                "cost": 2,
                "power": 2,
                "series": "test",
                "triggers": [
                    {
                        "event": "on_reveal",
                        "effects": [{"op": "return_to_hand", "target": "self"}],
                    }
                ],
            },
        ],
        [{"def_id": "Ruins", "name": "Ruins", "effects": []}],
    )
    state = MatchState(registry=registry)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    doubler = state.new_card("Doubler", 0, "board", location=0)
    returner = state.new_card("Returner", 0, "board", location=0)
    for eid in (doubler, returner):
        state.cards[eid].revealed = True
        state.players[0].lanes[0].append(eid)

    run_effects(state, doubler, "on_reveal", location=0, player=0)
    run_effects(state, returner, "on_reveal", location=0, player=0)

    assert state.card_power(doubler) == 6
    assert state.cards[returner].zone == "hand"
    assert returner in state.players[0].hand


def test_compiled_named_target_and_start_turn_energy_execute():
    registry = Registry.from_json(
        [
            {
                "card_def_id": "Hammer",
                "name": "Hammer",
                "cost": 0,
                "power": 0,
                "series": "test",
                "triggers": [
                    {
                        "event": "on_reveal",
                        "effects": [
                            {
                                "op": "modify_power",
                                "target": "owner_named_card",
                                "card_def_id": "Thor",
                                "amount": 7,
                            }
                        ],
                    }
                ],
            },
            {
                "card_def_id": "Thor",
                "name": "Thor",
                "cost": 3,
                "power": 4,
                "series": "test",
            },
            {
                "card_def_id": "Battery",
                "name": "Battery",
                "cost": 1,
                "power": 1,
                "series": "test",
                "triggers": [
                    {
                        "event": "start_of_turn",
                        "effects": [{"op": "gain_energy", "amount": 1}],
                    }
                ],
            },
        ],
        [{"def_id": "Ruins", "name": "Ruins", "effects": []}],
    )
    state = MatchState(registry=registry)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    thor = state.new_card("Thor", 0, "board", location=1)
    hammer = state.new_card("Hammer", 0, "board", location=0)
    battery = state.new_card("Battery", 0, "board", location=2)
    for eid in (thor, hammer, battery):
        state.cards[eid].revealed = True
        state.players[0].lanes[state.cards[eid].location].append(eid)

    run_effects(state, hammer, "on_reveal", location=0, player=0)
    run_effects(state, battery, "start_of_turn")

    assert state.card_power(thor) == 11
    assert state.players[0].energy == 1


def test_compiled_random_enemy_target_never_waits_for_player_choice():
    registry = Registry.from_json(
        [
            {
                "card_def_id": "Afflicter",
                "name": "Afflicter",
                "cost": 1,
                "power": 1,
                "series": "test",
                "triggers": [
                    {
                        "event": "on_reveal",
                        "effects": [
                            {
                                "op": "modify_power",
                                "target": "enemy_card_here_random",
                                "amount": -3,
                            }
                        ],
                    }
                ],
            },
            {
                "card_def_id": "Hulk",
                "name": "Hulk",
                "cost": 6,
                "power": 12,
                "series": "test",
            },
        ],
        [{"def_id": "Ruins", "name": "Ruins", "effects": []}],
    )
    state = MatchState(seed=4, registry=registry)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    source = state.new_card("Afflicter", 0, "board", location=0)
    enemies = [state.new_card("Hulk", 1, "board", location=0) for _ in range(2)]
    for eid in [source, *enemies]:
        state.cards[eid].revealed = True
        state.players[state.cards[eid].owner].lanes[0].append(eid)

    run_effects(state, source, "on_reveal", location=0, player=0)

    assert state.pending_choices == []
    assert sorted(state.card_power(eid) for eid in enemies) == [9, 12]


def test_compiled_side_switch_and_next_turn_energy_execute():
    registry = Registry.from_json(
        [
            {
                "card_def_id": "Arrow",
                "name": "Arrow",
                "cost": 1,
                "power": -2,
                "series": "test",
                "triggers": [
                    {
                        "event": "on_reveal",
                        "effects": [{"op": "switch_sides", "target": "self"}],
                    }
                ],
            },
            {
                "card_def_id": "Spell",
                "name": "Spell",
                "cost": 1,
                "power": 0,
                "series": "test",
                "triggers": [
                    {
                        "event": "on_reveal",
                        "effects": [{"op": "gain_energy_next_turn", "amount": 4}],
                    }
                ],
            },
        ],
        [{"def_id": "Ruins", "name": "Ruins", "effects": []}],
    )
    state = MatchState(registry=registry)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    arrow = state.new_card("Arrow", 0, "board", location=0)
    spell = state.new_card("Spell", 0, "board", location=1)
    for eid in (arrow, spell):
        state.cards[eid].revealed = True
        state.players[0].lanes[state.cards[eid].location].append(eid)

    run_effects(state, arrow, "on_reveal", location=0, player=0)
    run_effects(state, spell, "on_reveal", location=1, player=0)

    assert state.cards[arrow].owner == 1
    assert arrow in state.players[1].lanes[0]
    assert state.players[0].flags["energy_next_turn"] == 4


def test_compiled_destroyed_power_and_destroyed_location_statistics():
    registry = Registry.from_json(
        [
            {
                "card_def_id": "Knull",
                "name": "Knull",
                "cost": 6,
                "power": 0,
                "series": "test",
                "statics": [{"op": "per_destroyed_power", "amount": 1}],
            },
            {
                "card_def_id": "Muse",
                "name": "Muse",
                "cost": 3,
                "power": 0,
                "series": "test",
                "statics": [{"op": "per_destroyed_location", "amount": 3}],
            },
            {
                "card_def_id": "Hulk",
                "name": "Hulk",
                "cost": 6,
                "power": 12,
                "series": "test",
            },
        ],
        [{"def_id": "Ruins", "name": "Ruins", "effects": []}],
    )
    state = MatchState(registry=registry)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    knull = state.new_card("Knull", 0, "board", location=0)
    muse = state.new_card("Muse", 0, "board", location=1)
    hulk = state.new_card("Hulk", 0, "board", location=0)
    for eid in (knull, muse, hulk):
        state.cards[eid].revealed = True
        state.players[0].lanes[state.cards[eid].location].append(eid)

    state.destroy(hulk)

    assert state.card_power(knull) == 12
    assert state.card_power(muse) == 3


def test_compiled_apocalypse_and_swarm_discard_effects():
    registry = Registry.from_json(
        [
            {
                "card_def_id": "Apocalypse",
                "name": "Apocalypse",
                "cost": 6,
                "power": 8,
                "series": "test",
                "triggers": [
                    {
                        "event": "on_discarded",
                        "effects": [{"op": "return_with_bonus_power", "amount": 4}],
                    }
                ],
            },
            {
                "card_def_id": "Swarm",
                "name": "Swarm",
                "cost": 2,
                "power": 3,
                "series": "test",
                "triggers": [
                    {
                        "event": "on_discarded",
                        "effects": [{"op": "add_zero_cost_copies", "count": 2}],
                    }
                ],
            },
        ],
        [{"def_id": "Ruins", "name": "Ruins", "effects": []}],
    )
    state = MatchState(registry=registry)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    apocalypse = state.new_card("Apocalypse", 0, "hand")
    swarm = state.new_card("Swarm", 0, "hand")
    state.players[0].hand.extend([apocalypse, swarm])

    state.discard(apocalypse)
    state.discard(swarm)

    assert state.cards[apocalypse].zone == "hand"
    assert state.registry.card("Apocalypse").power + state.cards[apocalypse].power_delta == 12
    swarm_cards = [eid for eid in state.players[0].hand if state.cards[eid].def_id == "Swarm"]
    assert len(swarm_cards) == 2
    assert all(state.cost_of(eid) == 0 for eid in swarm_cards)


def test_compiled_wolfsbane_and_cerebro_statistics():
    registry = Registry.from_json(
        [
            {
                "card_def_id": "Wolfsbane",
                "name": "Wolfsbane",
                "cost": 3,
                "power": 1,
                "series": "test",
                "triggers": [
                    {
                        "event": "on_reveal",
                        "effects": [{"op": "modify_power_per_other_here", "amount": 2}],
                    }
                ],
            },
            {
                "card_def_id": "Cerebro",
                "name": "Cerebro",
                "cost": 3,
                "power": 2,
                "series": "test",
                "statics": [{"op": "aura_highest_power_cards", "amount": 3}],
            },
            {"card_def_id": "Hulk", "name": "Hulk", "cost": 6, "power": 12, "series": "test"},
        ],
        [{"def_id": "Ruins", "name": "Ruins", "effects": []}],
    )
    state = MatchState(registry=registry)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    wolf = state.new_card("Wolfsbane", 0, "board", location=0)
    hulk = state.new_card("Hulk", 0, "board", location=0)
    cerebro = state.new_card("Cerebro", 0, "board", location=1)
    for eid in (wolf, hulk, cerebro):
        state.cards[eid].revealed = True
        state.players[0].lanes[state.cards[eid].location].append(eid)

    run_effects(state, wolf, "on_reveal", location=0, player=0)

    assert state.card_power(wolf) == 3
    assert state.card_power(hulk) == 15


def test_wong_repeats_friendly_on_reveal_and_caiera_protects_costs():
    registry = Registry.from_json(
        [
            {
                "card_def_id": "Wong",
                "name": "Wong",
                "cost": 4,
                "power": 2,
                "series": "test",
                "statics": [{"op": "repeat_on_reveal_here"}],
            },
            {
                "card_def_id": "Grower",
                "name": "Grower",
                "cost": 1,
                "power": 1,
                "series": "test",
                "triggers": [
                    {
                        "event": "on_reveal",
                        "effects": [{"op": "modify_power", "target": "self", "amount": 1}],
                    }
                ],
            },
            {
                "card_def_id": "Caiera",
                "name": "Caiera",
                "cost": 3,
                "power": 4,
                "series": "test",
                "statics": [{"op": "protect_cost_1_6"}],
            },
        ],
        [{"def_id": "Ruins", "name": "Ruins", "effects": []}],
    )
    state = MatchState(registry=registry)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    wong = state.new_card("Wong", 0, "board", location=0)
    grower = state.new_card("Grower", 0, "board", location=0)
    caiera = state.new_card("Caiera", 0, "board", location=1)
    for eid in (wong, grower, caiera):
        state.players[0].lanes[state.cards[eid].location].append(eid)
    state.players[0].plays_in_order.extend([wong, grower])

    from snapbot.engine.rules import resolve_turn

    state.turn = 3
    resolve_turn(state)

    assert state.card_power(grower) == 3

    protector_state = MatchState(registry=registry)
    protector_state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    caiera2 = protector_state.new_card("Caiera", 0, "board", location=0)
    one_cost = protector_state.new_card("Grower", 0, "board", location=0)
    for eid in (caiera2, one_cost):
        protector_state.cards[eid].revealed = True
        protector_state.players[0].lanes[0].append(eid)

    assert not protector_state.destroy(one_cost)


def test_dynamic_cost_rules_use_match_history():
    registry = Registry.from_json(
        [
            {
                "card_def_id": "Death",
                "name": "Death",
                "cost": 8,
                "power": 12,
                "series": "test",
                "statics": [{"op": "cost_reduction_per_destroyed", "amount": 1}],
            },
            {
                "card_def_id": "Miles",
                "name": "Miles",
                "cost": 4,
                "power": 5,
                "series": "test",
                "statics": [{"op": "cost_set_if_moved_last_turn", "amount": 1}],
            },
            {
                "card_def_id": "Hulk",
                "name": "Hulk",
                "cost": 6,
                "power": 12,
                "series": "test",
            },
        ],
        [{"def_id": "Ruins", "name": "Ruins", "effects": []}],
    )
    state = MatchState(registry=registry)
    death = state.new_card("Death", 0, "hand")
    miles = state.new_card("Miles", 0, "hand")
    state.players[0].hand.extend([death, miles])
    hulk = state.new_card("Hulk", 0, "board", location=0)
    state.cards[hulk].revealed = True
    state.players[0].lanes[0].append(hulk)
    state.destroy(hulk)
    state.players[0].moved_last_turn = True

    assert state.cost_of(death) == 7
    assert state.cost_of(miles) == 1


def test_sir_percy_black_knight_counts_other_high_cost_hand_cards():
    state = make_state()
    sir_percy = add_hand(state, "SirPercyBlackKnight", 0)
    add_hand(state, "Hulk", 0)
    add_hand(state, "BlueMarvel", 0)
    add_hand(state, "Blade", 0)

    assert state.cost_of(sir_percy) == 4
