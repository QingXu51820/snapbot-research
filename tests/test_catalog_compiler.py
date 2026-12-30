from snapbot.catalog.compiler import compile_catalog
from snapbot.catalog.snapcomplete import CatalogEntity, SnapCompleteCatalog


def _entity(def_id: str, text: str, kind: str = "character") -> CatalogEntity:
    return CatalogEntity(
        def_id=def_id,
        kind=kind,
        released=True,
        ranked_legal=True,
        parent_def_ids=(),
        name=def_id,
        cost=1,
        power=1,
        text=text,
        source_hash=f"{def_id}-hash",
    )


def _manifest(*entities: CatalogEntity):
    catalog = SnapCompleteCatalog(
        version="test",
        fetched_at=1.0,
        entities=entities,
    )
    return compile_catalog(catalog)


def test_compiles_draw_and_flavor_as_exact_passes():
    manifest = _manifest(
        _entity("Drawer", "On Reveal: Draw a card."),
        _entity("Flavor", '"HULK SMASH!"'),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["Drawer"]["effects"][0]["triggers"][0]["effects"][0]["op"] == "draw"
    assert by_id["Flavor"]["effects"] == [{"passive": True}]
    assert manifest["unresolved"] == []


def test_compiles_yelena_belova_exactly_two_played_cards_buff() -> None:
    manifest = _manifest(
        _entity(
            "YelenaBelovaDoomsday",
            "End of Turn: If you played (exactly) 2 cards, give them +1 Power.",
        )
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}
    trigger = by_id["YelenaBelovaDoomsday"]["effects"][0]["triggers"][0]

    assert trigger["event"] == "end_of_turn"
    assert trigger["condition"] == {"op": "played_exactly_this_turn", "n": 2}
    assert trigger["effects"][0] == {
        "op": "buff_cards_played_this_turn",
        "amount": 1,
    }
    assert manifest["unresolved"] == []


def test_compiles_cyclops_doomsday_and_optic_blast_after_ota() -> None:
    manifest = _manifest(
        _entity(
            "CyclopsDoomsday",
            "Start of Turn: If you have 6 or more Energy, "
            "add an Optic Blast to hand.",
        ),
        _entity(
            "OpticBlast",
            "On Reveal: Afflict an enemy here with -7 Power.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["CyclopsDoomsday"]["effects"] == [
        {
            "triggers": [
                {
                    "event": "start_of_turn",
                    "condition": {"op": "energy_at_least", "n": 6},
                    "effects": [
                        {
                            "op": "add_to_hand",
                            "source": "card_def",
                            "card_def_id": "OpticBlast",
                            "count": 1,
                        }
                    ],
                }
            ]
        }
    ]
    assert by_id["OpticBlast"]["effects"] == [
        {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "afflict_random_enemy_here",
                            "amount": -7,
                        }
                    ],
                }
            ]
        }
    ]
    assert manifest["unresolved"] == []


def test_compiles_mr_fantastic_and_beast_frontline_backline() -> None:
    manifest = _manifest(
        _entity(
            "MrFantasticAndBeast",
            "Frontline | On Reveal: Add a character to your hand with "
            "+3 Power. Backline | Ongoing: This has +1 Power for each "
            "allied created card.",
        )
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["MrFantasticAndBeast"]["effects"] == [
        {
            "triggers": [
                {
                    "event": "on_reveal",
                    "condition": {"op": "self_in_front_row"},
                    "effects": [
                        {
                            "op": "add_random_character_to_hand",
                            "power_delta": 3,
                        }
                    ],
                }
            ],
            "statics": [
                {
                    "op": "per_created_ally",
                    "amount": 1,
                    "row": "back",
                }
            ],
        }
    ]
    assert manifest["unresolved"] == []


def test_compiles_simple_power_and_location_templates():
    manifest = _manifest(
        _entity("Buffer", "On Reveal: Give your other cards here +2 Power."),
        _entity("Aura", "Ongoing: Your other cards here have +1 Power."),
        _entity("Land", "It costs 1 more to play a card here.", kind="location"),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["Buffer"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "modify_power",
        "target": "your_other_cards_here",
        "amount": 2,
    }
    assert by_id["Aura"]["effects"][0]["statics"][0]["op"] == "aura_other_cards_here"
    assert by_id["Land"]["effects"][0]["effects"][0] == {
        "op": "location_cost_delta",
        "amount": 1,
    }


def test_compiles_safe_destroy_move_and_return_templates():
    manifest = _manifest(
        _entity("Doubler", "On Reveal: Double this card's Power."),
        _entity("Mover", "When this card moves, +4 Power."),
        _entity("Returner", "On Reveal: Return this to your hand."),
        _entity(
            "RockMaker",
            "On Reveal: Add a Rock to each other location.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["Doubler"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "multiply_power",
        "target": "self",
        "factor": 2,
    }
    assert by_id["Mover"]["effects"][0]["triggers"][0]["event"] == "on_self_moved"
    assert by_id["Returner"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "return_to_hand",
        "target": "self",
    }
    assert by_id["RockMaker"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "add_to_other_locations",
        "card_def_id": "Rock",
        "count": 1,
    }


def test_compiles_targeted_power_and_start_of_turn_templates():
    manifest = _manifest(
        _entity("Hammer", "On Reveal: Give Thor +7 Power."),
        _entity("Storm", "On Reveal: Double Beta Ray Bill's Power."),
        _entity(
            "Cells",
            "Ongoing: If your side of this location is full, +3 Power.",
        ),
        _entity(
            "Battery",
            "Start of Turn: +1 Energy. Then destroy this if your side is full here.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["Hammer"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "modify_power",
        "target": "owner_named_card",
        "card_def_id": "Thor",
        "amount": 7,
    }
    assert by_id["Storm"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "multiply_power",
        "target": "owner_named_card",
        "card_def_id": "BetaRayBill",
        "factor": 2,
    }
    assert by_id["Cells"]["effects"][0]["statics"][0] == {
        "op": "conditional_power",
        "amount": 3,
        "condition": {"op": "side_full_here"},
    }
    assert [effect["op"] for effect in by_id["Battery"]["effects"][0]["triggers"][0]["effects"]] == [
        "gain_energy",
        "destroy_self_if_full_here",
    ]


def test_compiles_choice_effects_without_random_fallback():
    manifest = _manifest(
        _entity("Chooser", "On Reveal: Discard a card from your hand."),
        _entity("Smasher", "On Reveal: Destroy your other cards here."),
        _entity("Returned", "When Destroyed: Return this to your hand."),
        _entity("Afflicter", "On Reveal: Afflict an enemy card here with -3 Power."),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["Chooser"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "discard",
        "target": "hand_random",
        "count": 1,
    }
    assert by_id["Smasher"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "destroy",
        "target": "your_other_cards_here",
    }
    assert by_id["Returned"]["effects"][0]["triggers"][0]["event"] == "on_destroyed"
    assert by_id["Afflicter"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "modify_power",
        "target": "enemy_card_here_random",
        "amount": -3,
    }


def test_compiles_ordered_multi_target_destroy_and_afflict_templates():
    manifest = _manifest(
        _entity(
            "Mines",
            "On Reveal: Afflict the 2 highest-Power enemy cards here with -2 Power.",
        ),
        _entity("Killer", "On Reveal: Destroy ALL 1-Cost cards."),
        _entity(
            "Striker",
            "On Reveal: Destroy each card here with 3 or less Power.",
        ),
        _entity("Weakest", "Destroy the weakest enemy card here."),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["Mines"]["effects"][0]["triggers"][0]["effects"][0]["target"] == "enemy_cards_highest_power_here"
    assert by_id["Mines"]["effects"][0]["triggers"][0]["effects"][0]["count"] == 2
    assert by_id["Killer"]["effects"][0]["triggers"][0]["effects"][0]["target"] == "all_cards"
    assert by_id["Killer"]["effects"][0]["triggers"][0]["effects"][0]["max_cost"] == 1
    assert by_id["Striker"]["effects"][0]["triggers"][0]["effects"][0]["max_power"] == 3
    assert by_id["Weakest"]["effects"][0]["triggers"][0]["effects"][0]["target"] == "enemy_lowest_power_here"


def test_compiles_side_switch_aura_and_next_turn_energy_templates():
    manifest = _manifest(
        _entity("Arrow", "On Reveal: Switch sides."),
        _entity("Wolf", "Ongoing: -2 Power for each other card you have here."),
        _entity("Upgrade", "End of Turn: Give your other cards here +1 Power."),
        _entity("Spell", "On Reveal: Next turn, you get +4 Energy."),
        _entity("Reality", "On Reveal: Replace this location with a new one.", kind="card_token"),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["Arrow"]["effects"][0]["triggers"][0]["effects"][0]["op"] == "switch_sides"
    assert by_id["Wolf"]["effects"][0]["statics"][0] == {
        "op": "per_other_card_here",
        "amount": -2,
    }
    assert by_id["Upgrade"]["effects"][0]["triggers"][0]["event"] == "end_of_turn"
    assert by_id["Spell"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "gain_energy_next_turn",
        "amount": 4,
    }
    assert by_id["Reality"]["effects"][0]["triggers"][0]["effects"][0]["op"] == "replace_location"


def test_compiles_named_cost_copy_and_delayed_trigger_templates():
    manifest = _manifest(
        _entity("Harness", "On Reveal: Give your highest-Power card here +1 Power and move it to the right."),
        _entity("Arrow", "On Reveal: If you play a card at this location next turn, +4 Power."),
        _entity("CopyShot", "Make a copy of your other lowest Cost card here."),
        _entity("TimeShot", "Reduce the cost of your cards in hand by 1."),
        _entity("Stone", "On Reveal: Draw a card. Give Thanos -1 Cost."),
        _entity("DoomBot2099", "Ongoing: Your other DoomBots and Doom have +1 Power."),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["Harness"]["effects"][0]["triggers"][0]["effects"][0]["op"] == "modify_and_move_highest_here"
    assert by_id["Arrow"]["effects"][0]["triggers"][0]["effects"][0]["op"] == "arm_watch_here"
    assert by_id["CopyShot"]["effects"][0]["triggers"][0]["effects"][0]["op"] == "copy_lowest_cost_other_here"
    assert by_id["TimeShot"]["effects"][0]["triggers"][0]["effects"][0]["op"] == "modify_hand_cost"
    assert [effect["op"] for effect in by_id["Stone"]["effects"][0]["triggers"][0]["effects"]] == [
        "draw",
        "modify_cost",
    ]
    assert by_id["DoomBot2099"]["effects"][0]["statics"][0]["op"] == "aura_named_owner_cards"


def test_compiles_name_resolved_generation_and_hand_order_templates():
    manifest = _manifest(
        _entity("Maker", "On Reveal: Add Mjolnir to your hand."),
        _entity("Shuffler", "On Reveal: Shuffle Stormbreaker into your deck."),
        _entity(
            "LeftBuff",
            "On Reveal: Give the leftmost card in your hand +3 Power. If it’s 5-Cost or more, -1 Cost too.",
        ),
        _entity("HandBuff", "On Reveal: Give all cards in your hand +2 Power."),
        _entity("Mjolnir", "", kind="card_token"),
        _entity("Stormbreaker", "", kind="card_token"),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["Maker"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "add_to_hand",
        "source": "card_def",
        "card_def_id": "Mjolnir",
        "count": 1,
    }
    assert by_id["Shuffler"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "add_to_deck",
        "card_def_id": "Stormbreaker",
        "count": 1,
        "shuffle": True,
    }
    assert by_id["LeftBuff"]["effects"][0]["triggers"][0]["effects"][0]["op"] == "buff_leftmost_hand"
    assert by_id["HandBuff"]["effects"][0]["triggers"][0]["effects"][0]["target"] == "your_hand"


def test_compiles_location_cost_capacity_and_condition_restrictions():
    manifest = _manifest(
        _entity("LowCost", "Cards that cost 3 or less can't be played here.", kind="location"),
        _entity("HighCost", "Cards that cost 4 or more can't be played here.", kind="location"),
        _entity("OneCost", "Cards that cost 1 can't be played here.", kind="location"),
        _entity("OnlySix", "Only cards that cost 6 can be played here.", kind="location"),
        _entity("Throne", "Only one card can be here for each player.", kind="location"),
        _entity("Winning", "You can't play cards here if you're winning.", kind="location"),
        _entity("NoReveal", "On Reveal effects do not happen at this location.", kind="location"),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["LowCost"]["effects"][0]["effects"][0]["op"] == "location_block_cost_le"
    assert by_id["HighCost"]["effects"][0]["effects"][0]["op"] == "location_block_cost_ge"
    assert by_id["OneCost"]["effects"][0]["effects"][0]["op"] == "location_block_cost_eq"
    assert by_id["OnlySix"]["effects"][0]["effects"][0]["op"] == "location_only_cost_eq"
    assert by_id["Throne"]["effects"][0]["effects"][0]["amount"] == 1
    assert by_id["Winning"]["effects"][0]["effects"][0]["op"] == "location_block_if_winning"
    assert by_id["NoReveal"]["effects"][0]["effects"][0]["op"] == "location_block_on_reveal"


def test_compiles_scheduled_location_effects():
    manifest = _manifest(
        _entity("Murderworld", "After turn 3, destroy all cards here.", kind="location"),
        _entity("Camelot", "After turn 5, set all cards here to 5 Power.", kind="location"),
        _entity("Bifrost", "After turn 4, move all cards one location to the right.", kind="location"),
        _entity("Hala", "After turn 4, destroy all cards on the losing side here.", kind="location"),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    murder = by_id["Murderworld"]["effects"][0]["effects"][0]
    assert murder["op"] == "location_scheduled_effect"
    assert murder["turn"] == 3
    assert murder["effects"][0] == {"op": "destroy_all_here"}
    assert by_id["Camelot"]["effects"][0]["effects"][0]["effects"][0]["op"] == "set_power_here"
    assert by_id["Bifrost"]["effects"][0]["effects"][0]["effects"][0]["op"] == "move_all_right"
    assert by_id["Hala"]["effects"][0]["effects"][0]["effects"][0]["op"] == "destroy_losing_side"


def test_compiles_location_play_triggers_to_reusable_effects():
    manifest = _manifest(
        _entity("PleasantHill", "After you play a card here, draw a card.", kind="location"),
        _entity("OrchisForge", "After you play a card here, add a Sentinel to your hand.", kind="location"),
        _entity("VibraniumMines", "After you play here, shuffle 3 Vibranium into your deck.", kind="location"),
        _entity("CloningVats", "After you play a card here, add a copy to your hand.", kind="location"),
        _entity("CounterEarth", "After you play a card here, create a copy at this location.", kind="location"),
        _entity("LukesBar", "After you play a card here, return it to your hand.", kind="location"),
        _entity("BarSinister", "After you play a card here, fill this location with copies of it.", kind="location"),
        _entity("Sentinel", "", kind="card_token"),
        _entity("Vibranium", "", kind="card_token"),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["PleasantHill"]["effects"][0]["effects"][0]["op"] == "location_when_card_played_here"
    assert by_id["PleasantHill"]["effects"][0]["effects"][0]["effects"][0]["op"] == "draw"
    assert by_id["OrchisForge"]["effects"][0]["effects"][0]["effects"][0]["card_def_id"] == "Sentinel"
    assert by_id["VibraniumMines"]["effects"][0]["effects"][0]["effects"][0]["count"] == 3
    assert by_id["CloningVats"]["effects"][0]["effects"][0]["effects"][0]["op"] == "copy_source_to_hand"
    assert by_id["CounterEarth"]["effects"][0]["effects"][0]["effects"][0]["op"] == "copy_source_here"
    assert by_id["LukesBar"]["effects"][0]["effects"][0]["effects"][0]["op"] == "return_to_hand"
    assert by_id["BarSinister"]["effects"][0]["effects"][0]["effects"][0]["op"] == "fill_here_with_copies"


def test_compiles_more_location_play_trigger_operations():
    manifest = _manifest(
        _entity("SpiderIsland", "After you play a card here, move it.", kind="location"),
        _entity("QuantumRealm", "After you play a card here, set its base Power to 2.", kind="location"),
        _entity("ShurisLab", "After you play a card here, double its Power.", kind="location"),
        _entity("Machineworld", "After you play a card here, add a copy to the opponent's hand.", kind="location"),
        _entity("SinisterLondon", "After you play a card here, add a copy to another location.", kind="location"),
        _entity("Feast", "After you play a card here, ALL players get +1 Energy next turn.", kind="location"),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    effects = lambda key: by_id[key]["effects"][0]["effects"][0]["effects"][0]
    assert effects("SpiderIsland")["op"] == "move_source_random"
    assert effects("QuantumRealm")["op"] == "set_power"
    assert effects("ShurisLab")["op"] == "multiply_power"
    assert effects("Machineworld")["op"] == "copy_source_to_opponent_hand"
    assert effects("SinisterLondon")["op"] == "copy_source_other_location"
    assert effects("Feast")["op"] == "gain_energy_next_turn"
    assert effects("Feast")["both_players"] is True


def test_compiles_ongoing_count_based_power_templates():
    manifest = _manifest(
        _entity("Ajax", "Ongoing: +1 Power for each card in play afflicted with negative Power."),
        _entity("Darkhawk", "Ongoing: +2 Power for each card in your opponent's deck."),
        _entity("Dazzler", "Ongoing: +2 Power for each location that's full on your side."),
        _entity("Knull", "Ongoing: Has the combined Power of all cards destroyed this game."),
        _entity("Muse", "Ongoing: +3 Power for each location where one of your cards has been destroyed."),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["Ajax"]["effects"][0]["statics"][0]["op"] == "per_negative_power_card"
    assert by_id["Darkhawk"]["effects"][0]["statics"][0]["op"] == "per_opponent_deck_card"
    assert by_id["Dazzler"]["effects"][0]["statics"][0]["op"] == "per_full_location"
    assert by_id["Knull"]["effects"][0]["statics"][0]["op"] == "per_destroyed_power"
    assert by_id["Muse"]["effects"][0]["statics"][0]["op"] == "per_destroyed_location"


def test_compiles_random_generation_templates():
    manifest = _manifest(
        _entity("Agent13", "On Reveal: Add a random card to your hand."),
        _entity("Coulson", "On Reveal: Add a random 4-Cost and 5-Cost card to your hand."),
        _entity("Sandstorm", "On Reveal: Add 2 Rocks to your hand."),
        _entity("Asgard", "After turn 4, whoever is winning here draws 2 cards.", kind="location"),
        _entity("Rock", "", kind="card_token"),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["Agent13"]["effects"][0]["triggers"][0]["effects"][0]["source"] == "random_card"
    assert by_id["Coulson"]["effects"][0]["triggers"][0]["effects"][0]["costs"] == [4, 5]
    assert by_id["Sandstorm"]["effects"][0]["triggers"][0]["effects"][0]["card_def_id"] == "Rock"
    assert by_id["Sandstorm"]["effects"][0]["triggers"][0]["effects"][0]["count"] == 2


def test_compiles_native_same_power_and_opponent_side_token_templates():
    manifest = _manifest(
        _entity("Brood", "On Reveal: Add 2 Broodlings here with the same Power."),
        _entity("Broodling", '"We are Brood, from Broodworld. You are lunch."', kind="card_token"),
        _entity("MrSinister", "On Reveal: Add a Sinister Clone here with the same Power."),
        _entity(
            "SinisterClone",
            '"Sinister is a system. Sinister is a species. Everything is Sinister."',
            kind="card_token",
        ),
        _entity(
            "WhiteWidow",
            "On Reveal: Add a Widow's Kiss to your opponent's side of this location.",
        ),
        _entity(
            "WidowsKiss",
            "Destroy this when your side of this location is full.",
            kind="card_token",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["Brood"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "create_tokens_here",
        "card_def_id": "Broodling",
        "count": 2,
        "copy_current_power": True,
    }
    assert by_id["MrSinister"]["effects"][0]["triggers"][0]["effects"][0][
        "copy_current_power"
    ] is True
    assert by_id["WhiteWidow"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "create_tokens_here",
        "owner": "opponent",
        "card_def_id": "WidowsKiss",
        "count": 1,
    }
    assert {
        trigger["event"] for trigger in by_id["WidowsKiss"]["effects"][0]["triggers"]
    } == {"after_you_play", "when_card_moved_here", "start_of_turn", "end_of_turn"}
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_last_played_deck_cost_moveability_and_power_templates():
    manifest = _manifest(
        _entity("Hood", "On Reveal: Add a Demon to your hand."),
        _entity("Demon", '"A deal is a deal."', kind="card_token"),
        _entity(
            "Frigga",
            "On Reveal: Add a copy of the last card you played to your hand. (if able)",
        ),
        _entity(
            "GhostSpider",
            "On Reveal: The last card you played moves here.",
        ),
        _entity(
            "HydroMan",
            "On Reveal: Set the Cost of EACH deck's top card to 1.",
        ),
        _entity(
            "Cloak",
            "On Reveal: Next turn, all cards are Moveable to this location.",
        ),
        _entity("Mojo", "Ongoing: If both sides here are full, +6 Power."),
        _entity("Orka", "Ongoing: +7 Power if this is your only card here."),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["Hood"]["effects"][0]["triggers"][0]["effects"][0]["card_def_id"] == "Demon"
    assert by_id["Frigga"]["effects"][0]["triggers"][0]["effects"][0]["op"] == "copy_last_played_to_hand"
    assert by_id["GhostSpider"]["effects"][0]["triggers"][0]["effects"][0]["op"] == "move_last_played_here"
    assert by_id["HydroMan"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "set_top_deck_costs",
        "amount": 1,
    }
    assert by_id["Cloak"]["effects"][0]["triggers"][0]["effects"][0]["both_players"] is True
    assert by_id["Mojo"]["effects"][0]["statics"][0]["condition"] == {
        "op": "both_sides_full_here"
    }
    assert by_id["Orka"]["effects"][0]["statics"][0]["amount"] == 7
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_location_power_auras():
    manifest = _manifest(
        _entity(
            "OmegaRed",
            "Ongoing: If you're winning here, +3 Power to other locations.",
        ),
        _entity(
            "MsMarvel",
            "Ongoing: Your adjacent locations with 2+ cards and no repeated Costs have +6 Power.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["OmegaRed"]["effects"][0]["statics"][0] == {
        "op": "aura_other_locations_if_winning_here",
        "amount": 3,
    }
    assert by_id["MsMarvel"]["effects"][0]["statics"][0] == {
        "op": "aura_adjacent_locations_no_repeated_costs",
        "amount": 6,
        "min_cards": 2,
    }
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_hand_end_turn_and_opponent_location_aura():
    manifest = _manifest(
        _entity("BlackCat", "End of Turn: Discard this from your hand."),
        _entity(
            "Moondragon",
            "End of Turn: +2 Power if you played 1 card this turn and spent all your Energy.",
        ),
        _entity(
            "Starbrand",
            "Ongoing: Your opponent has +3 Power at each other location.",
        ),
        _entity(
            "DoomWitch",
            "Ongoing: Your opponent has -4 Power at each other location.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["BlackCat"]["effects"][0]["triggers"][0]["event"] == "end_of_turn"
    assert by_id["Moondragon"]["effects"][0]["triggers"][0]["condition"] == {
        "op": "played_exactly_with_no_energy",
        "n": 1,
    }
    assert by_id["Starbrand"]["effects"][0]["statics"][0] == {
        "op": "aura_opponent_other_locations",
        "amount": 3,
    }
    assert by_id["DoomWitch"]["effects"][0]["statics"][0] == {
        "op": "aura_opponent_other_locations",
        "amount": -4,
    }
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_ozymandias_rock_aura():
    manifest = _manifest(
        _entity("Ozymandias", "Ongoing: Your Rocks have +3 Power."),
    )
    entity = manifest["entities"][0]
    assert entity["effects"][0]["statics"][0] == {
        "op": "aura_named_owner_cards",
        "card_def_id": "Rock",
        "amount": 3,
    }
    assert entity["unresolved"] == []


def test_compiles_living_tribunal_power_split():
    manifest = _manifest(
        _entity(
            "LivingTribunal",
            "Ongoing: Split your total Power evenly among all locations.",
        ),
    )
    entity = manifest["entities"][0]
    assert entity["effects"][0]["statics"][0] == {
        "op": "split_total_power_evenly"
    }
    assert entity["unresolved"] == []


def test_compiles_cassandra_and_dragon_power_steal_targets():
    manifest = _manifest(
        _entity(
            "CassandraNova",
            "On Reveal: Steal 1 Power from each card in your opponent's deck.",
        ),
        _entity(
            "DragonOfTheMoon",
            "On Reveal: Steal 1 Power from even-costed cards in ALL hands.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}
    assert by_id["CassandraNova"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "steal_power_from_cards",
        "target": "opponent_deck",
        "amount": 1,
    }
    assert by_id["DragonOfTheMoon"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "steal_power_from_cards",
        "target": "all_hands_even_cost",
        "amount": 1,
    }
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_resurrection_templates():
    manifest = _manifest(
        _entity(
            "GhostRider",
            "On Reveal: Bring back one of your discarded cards to this location.",
        ),
        _entity(
            "Firelord",
            "On Reveal: Revive one of your discarded or destroyed 3-Cost cards here.",
        ),
        _entity(
            "Elixir",
            "On Reveal: One of your cards destroyed last turn gets revived here.",
        ),
        _entity(
            "Hela",
            "On Reveal: For each different Cost among them, resurrect a card you discarded to a random location.",
        ),
        _entity(
            "AdamantiumInfusion",
            "On Reveal: Banish this to revive your highest-Power destroyed card here with its Power doubled.",
            kind="skill",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}
    operations = {
        def_id: by_id[def_id]["effects"][0]["triggers"][0]["effects"][0]["op"]
        for def_id in ("GhostRider", "Firelord", "Elixir", "Hela", "AdamantiumInfusion")
    }
    assert operations == {
        "GhostRider": "resurrect_random_discard_here",
        "Firelord": "resurrect_random_three_cost_here",
        "Elixir": "resurrect_destroyed_last_turn_here",
        "Hela": "resurrect_discarded_by_cost",
        "AdamantiumInfusion": "banish_to_resurrect_highest_here",
    }
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_all_destroyed_character_resurrection():
    manifest = _manifest(
        _entity(
            "DeathFracturedFrontier",
            "On Reveal: Resurrect all your destroyed characters to random locations.",
        ),
    )
    entity = manifest["entities"][0]
    assert entity["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "resurrect_all_destroyed_random_locations"
    )
    assert entity["unresolved"] == []


def test_compiles_merge_family():
    manifest = _manifest(
        _entity(
            "Blob",
            "On Reveal: Merge cards from your deck into this until it gains 13 or more Power.",
        ),
        _entity(
            "Hulkbuster",
            "On Reveal: Merge this into one of your cards here.",
        ),
        _entity(
            "Agony",
            "After you play a card here, merge this into it.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}
    assert by_id["Blob"]["effects"][0]["triggers"][0]["effects"][0]["min_power"] == 13
    assert by_id["Hulkbuster"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "merge_self_into_random_ally_here"
    )
    assert by_id["Agony"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "merge_self_into_trigger_card"
    )
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_galactus_location_destruction():
    manifest = _manifest(
        _entity(
            "Galactus",
            "On Reveal: If you're winning this location and this is your only card here, destroy all other locations.",
        ),
    )
    entity = manifest["entities"][0]
    assert entity["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "destroy_other_locations_entities"
    )
    assert entity["unresolved"] == []


def test_compiles_native_hand_and_recruit_family():
    manifest = _manifest(
        _entity(
            "CorvusGlaive",
            "On Reveal: Discard 2 cards from your hand to get +1 Max Energy.",
        ),
        _entity(
            "Gwenpool",
            "On Reveal: Pick a random character in your hand 3 times. Give +2 Power each time.",
        ),
        _entity(
            "Bastion",
            "On Reveal: Add copies of your other cards here to your hand. Set their Costs to 2 and Power to 3.",
        ),
        _entity(
            "BaronZemo",
            "On Reveal: Recruit a card that costs the least from your opponent's deck to your side of this location.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}
    assert by_id["CorvusGlaive"]["effects"][0]["triggers"][0]["effects"][0][
        "op"
    ] == "discard_fixed_for_energy"
    assert by_id["Gwenpool"]["effects"][0]["triggers"][0]["effects"][0]["count"] == 3
    assert by_id["Bastion"]["effects"][0]["triggers"][0]["effects"][0][
        "cost"
    ] == 2
    assert by_id["BaronZemo"]["effects"][0]["triggers"][0]["effects"][0][
        "op"
    ] == "recruit_lowest_cost_opponent_deck_here"
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_annihilus_mordo_and_copy_text_family():
    manifest = _manifest(
        _entity(
            "Annihilus",
            "On Reveal: Your cards with Power below 0 switch sides. Destroy those that can't.",
        ),
        _entity(
            "BaronMordo",
            "On Reveal: The top card of your opponent's deck costs 6 until turn 6.",
        ),
        _entity(
            "IronLad",
            "On Reveal: Copy the text of your deck's top card.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}
    assert by_id["Annihilus"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "switch_negative_cards_or_destroy"
    )
    assert by_id["BaronMordo"]["effects"][0]["triggers"][0]["effects"][0][
        "until_turn"
    ] == 6
    assert by_id["IronLad"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "copy_deck_top_text"
    )
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_additional_runtime_copy_text_family():
    manifest = _manifest(
        _entity(
            "Chameleon",
            "On Reveal: Copy the text of another card here you revealed this turn.",
        ),
        _entity(
            "AbsorbingMan",
            "On Reveal: If the last card you played has an On Reveal , copy its text. (if able)",
        ),
        _entity(
            "AstralProjection",
            "On Reveal: Copy the text of an On Reveal card in your hand.",
            kind="skill",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}
    assert by_id["Chameleon"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "copy_text_same_location_revealed_this_turn"
    )
    assert by_id["AbsorbingMan"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "copy_text_last_played_on_reveal"
    )
    assert by_id["AstralProjection"]["effects"][0]["triggers"][0]["effects"][0][
        "op"
    ] == "copy_text_random_on_reveal_hand"
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_generation_move_and_ongoing_copy_family():
    manifest = _manifest(
        _entity("MariaHill", "On Reveal: Add a random 2-Cost card to your hand."),
        _entity("NickFury", "On Reveal: Add 3 random 6-Cost cards to your hand."),
        _entity("MasterMold", "On Reveal: Add 2 Sentinel to your opponent's hand."),
        _entity(
            "Mystique",
            "On Reveal: If the last card you played has an Ongoing , copy its text. (if able)",
        ),
        _entity(
            "Magneto",
            "On Reveal: Move all enemy 3 and 4-Cost cards to this location.",
        ),
        _entity(
            "Namora",
            "On Reveal: Give +5 Power to each of your cards alone at another location.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}
    assert by_id["MariaHill"]["effects"][0]["triggers"][0]["effects"][0]["costs"] == [2]
    assert by_id["NickFury"]["effects"][0]["triggers"][0]["effects"][0]["count"] == 3
    assert by_id["MasterMold"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "add_to_opponent_hand"
    )
    assert by_id["Mystique"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "copy_text_last_played_ongoing"
    )
    assert by_id["Magneto"]["effects"][0]["triggers"][0]["effects"][0]["costs"] == [3, 4]
    assert by_id["Namora"]["effects"][0]["triggers"][0]["effects"][0]["amount"] == 5
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_copy_delayed_and_merge_last_card_family():
    manifest = _manifest(
        _entity(
            "MotherAskani",
            "On Reveal: Copy the leftmost card in your hand. Give the copy -1 Cost and +2 Power.",
        ),
        _entity(
            "ManSpider",
            "On Reveal: Merge the last card you played into this. When this merges, double its Power.",
        ),
        _entity(
            "JessicaJones",
            "On Reveal: If you don't play a card at this location next turn, +5 Power.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}
    assert by_id["MotherAskani"]["effects"][0]["triggers"][0]["effects"][0][
        "cost_delta"
    ] == -1
    assert by_id["ManSpider"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "merge_last_card_into_self_and_double"
    )
    assert by_id["JessicaJones"]["effects"][0]["triggers"][1]["condition"]["op"] == (
        "skip_watch_due"
    )
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_hand_placement_deck_copy_and_banish_rewards():
    manifest = _manifest(
        _entity("DragonLord", "On Reveal: Put a card from your hand here."),
        _entity(
            "AntiPolarMagneto",
            "On Reveal: Add a 3 or 4-Cost card from your hand to each other location.",
        ),
        _entity(
            "EsmeCuckoo",
            "On Reveal: Copy a card from your deck into your hand. Set its Cost to 3 and Power to 4.",
        ),
        _entity(
            "Kraglin",
            "On Reveal: Banish the top card of your deck. If it was 4-Cost or more, +2 Energy next turn, otherwise give this +4 Power.",
        ),
        _entity("MindShot", "Draw 1 card.", kind="card_token"),
        _entity(
            "Lamentis1",
            "Draw 3 cards. Banish both decks.",
            kind="location",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}
    assert by_id["DragonLord"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "play_random_hand_card_here"
    )
    assert by_id["AntiPolarMagneto"]["effects"][0]["triggers"][0]["effects"][0][
        "costs"
    ] == [3, 4]
    assert by_id["EsmeCuckoo"]["effects"][0]["triggers"][0]["effects"][0]["cost"] == 3
    assert by_id["Kraglin"]["effects"][0]["triggers"][0]["effects"][0]["energy"] == 2
    assert by_id["MindShot"]["effects"][0]["triggers"][0]["effects"][0]["op"] == "draw"
    assert by_id["Lamentis1"]["effects"][0]["effects"][0]["op"] == (
        "location_draw_then_banish_decks"
    )
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_luna_snow_and_ice_cube_tokens():
    manifest = _manifest(
        _entity(
            "LunaSnow",
            "On Reveal: Add an Ice Cube to each side of this location.",
        ),
        _entity(
            "IceCube",
            "Start of Turn: +1 Energy. Then destroy this if your side is full here.",
            kind="card_token",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}
    assert len(by_id["LunaSnow"]["effects"][0]["triggers"][0]["effects"]) == 2
    assert by_id["IceCube"]["effects"][0]["triggers"][0]["event"] == "start_of_turn"
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_run_graveyard_counter_and_reveal_repeat_family():
    manifest = _manifest(
        _entity(
            "Makkari",
            "End of Turn: Runs from your hand to a random location. (if possible)",
        ),
        _entity(
            "MorganLeFay",
            "On Reveal: Return all your discarded and destroyed cards to hand with +3 Power.",
        ),
        _entity(
            "NegasonicTeenageWarhead",
            "After an enemy character is played here, destroy it. (once per game)",
        ),
        _entity(
            "OnceAndFuture",
            "On Reveal: Shuffle your lowest-Power card here into your deck to get +2 Energy next turn.",
            kind="card_token",
        ),
        _entity(
            "Odin",
            "On Reveal: Repeat the On Reveal abilities of your other cards here.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}
    assert by_id["Makkari"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "run_from_hand_to_random_location"
    )
    assert by_id["MorganLeFay"]["effects"][0]["triggers"][0]["effects"][0]["amount"] == 3
    assert by_id["NegasonicTeenageWarhead"]["effects"][0]["triggers"][0]["params"][
        "once_per_game"
    ] is True
    assert by_id["OnceAndFuture"]["effects"][0]["triggers"][0]["effects"][0][
        "energy"
    ] == 2
    assert by_id["Odin"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "repeat_other_on_reveal_here"
    )
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_filtered_ongoing_aura_family():
    manifest = _manifest(
        _entity(
            "Diamondback",
            "Ongoing: Enemy cards here afflicted with negative Power have an additional -2 Power.",
        ),
        _entity(
            "JackFlag",
            "Ongoing: Your cards here with increased Power have +2 Power.",
        ),
        _entity(
            "VictoriaHand",
            "Ongoing: Your cards that were created in your hand have +2 Power.",
        ),
        _entity(
            "SwordOfFuXi",
            "Ongoing: If Lin Lie Iron Fist is here, he has +8 Power.",
            kind="card_token",
        ),
        _entity(
            "LinLie",
            "On Reveal: Add the Sword of Fu Xi to another location.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}
    assert by_id["Diamondback"]["effects"][0]["statics"][0]["negative_power"] is True
    assert by_id["JackFlag"]["effects"][0]["statics"][0]["increased_power"] is True
    assert by_id["VictoriaHand"]["effects"][0]["statics"][0]["created_in_hand"] is True
    assert by_id["SwordOfFuXi"]["effects"][0]["statics"][0]["location"] == "here"
    assert by_id["LinLie"]["effects"][0]["triggers"][0]["effects"][0]["card_def_id"] == (
        "SwordOfFuXi"
    )
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_end_of_turn_conditions_and_location_actions():
    manifest = _manifest(
        _entity(
            "RedHulk",
            "End of Turn: If your opponent has unspent Energy, +3 Power. (if in hand or in play)",
        ),
        _entity(
            "Isca",
            "End of Turn: If you’re losing this location, double this card’s Power.",
        ),
        _entity(
            "MaryJane",
            "End of Turn: Give each of your cards that moved this turn +1 Power.",
        ),
        _entity(
            "ZombiePowerMan",
            "End of Turn: If you're winning here, discard the leftmost card from your hand.",
        ),
        _entity(
            "Madripoor",
            "End of Turn: Give each highest-Cost card here +2 Power.",
            kind="location",
        ),
        _entity(
            "StarkIsland",
            "End of Turn: Give a card in each hand -1 Cost.",
            kind="location",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}
    assert by_id["RedHulk"]["effects"][0]["triggers"][0]["condition"]["op"] == (
        "opponent_unspent_energy"
    )
    assert by_id["Isca"]["effects"][0]["triggers"][0]["condition"]["op"] == "losing_here"
    assert by_id["MaryJane"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "buff_own_moved_this_turn"
    )
    assert by_id["ZombiePowerMan"]["effects"][0]["triggers"][0]["condition"]["op"] == (
        "winning_here"
    )
    assert by_id["Madripoor"]["effects"][0]["effects"][0]["op"] == (
        "location_end_turn_highest_cost_power"
    )
    assert by_id["StarkIsland"]["effects"][0]["effects"][0]["op"] == (
        "location_end_turn_reduce_each_hand_cost"
    )
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_here_only_play_trigger_family():
    manifest = _manifest(
        _entity(
            "Titania",
            "After ANY card is played here, this card switches sides.",
        ),
        _entity(
            "ElsaBloodstone",
            "Each card you play to fill your side of a location gains +2 Power.",
        ),
        _entity(
            "Echo",
            "After your opponent plays an Ongoing card here, remove its abilities.",
        ),
        _entity(
            "Lockheed",
            "End of Turn: If you played a 1-Cost card this turn, afflict an enemy card here with -2 Power.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}
    assert by_id["Titania"]["effects"][0]["triggers"][0]["params"]["here_only"] is True
    assert by_id["ElsaBloodstone"]["effects"][0]["triggers"][0]["params"][
        "owner_matches_event"
    ] is True
    assert by_id["Echo"]["effects"][0]["triggers"][0]["params"][
        "requires_ongoing"
    ] is True
    assert by_id["Lockheed"]["effects"][0]["triggers"][0]["condition"]["op"] == (
        "played_one_cost_this_turn"
    )
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_end_turn_draw_and_created_card_flow():
    manifest = _manifest(
        _entity(
            "ThaddeusRoss",
            "End of Turn: If your opponent has unspent Energy, draw a card with 10 or more Power.",
        ),
        _entity(
            "MarvelBoy",
            "End of Turn: Give 3 of your 1-Cost cards +1 Power.",
        ),
        _entity(
            "Eson",
            "End of Turn: Put a created card from your hand here.",
        ),
        _entity(
            "TaLo",
            "End of Turn: +1 Power to a character in each hand.",
            kind="location",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}
    assert by_id["ThaddeusRoss"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "draw_card_min_power"
    )
    assert by_id["MarvelBoy"]["effects"][0]["triggers"][0]["effects"][0]["count"] == 3
    assert by_id["Eson"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "put_created_card_from_hand_here"
    )
    assert by_id["TaLo"]["effects"][0]["effects"][0]["op"] == (
        "location_end_turn_buff_each_hand"
    )
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_first_fill_and_chance_location_effects():
    manifest = _manifest(
        _entity(
            "TheAbbey",
            "First to put exactly 2 cards here draws a card.",
            kind="location",
        ),
        _entity(
            "WhiteHotRoom",
            "First to fill this gets +3 Max Energy.",
            kind="location",
        ),
        _entity(
            "Clubhouse",
            "Fill this to give your cards at other locations +1 Power.",
            kind="location",
        ),
        _entity(
            "DangerRoom",
            "Cards played here have a 25% chance to be destroyed.",
            kind="location",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}
    assert by_id["TheAbbey"]["effects"][0]["effects"][0]["effects"][0]["op"] == (
        "first_exactly_two_draw"
    )
    assert by_id["WhiteHotRoom"]["effects"][0]["effects"][0]["effects"][0]["op"] == (
        "first_fill_gain_max_energy"
    )
    assert by_id["Clubhouse"]["effects"][0]["effects"][0]["effects"][0]["op"] == (
        "first_fill_buff_other_locations"
    )
    assert by_id["DangerRoom"]["effects"][0]["effects"][0]["chance"] == 0.25
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_cross_location_winner_and_power_share_auras():
    manifest = _manifest(
        _entity(
            "BaxterBuilding",
            "Whoever is winning this location gets +4 Power at the others.",
            kind="location",
        ),
        _entity(
            "CrownCity",
            "Whoever is winning here gets +4 Power at adjacent locations.",
            kind="location",
        ),
        _entity(
            "ClownCity",
            "Whoever is losing here has +4 Power at adjacent locations.",
            kind="location",
        ),
        _entity(
            "TheNexus",
            "Your Power here is granted to other locations as well.",
            kind="location",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}
    assert by_id["BaxterBuilding"]["effects"][0]["effects"][0]["op"] == (
        "location_win_power_others"
    )
    assert by_id["CrownCity"]["effects"][0]["effects"][0]["op"] == (
        "location_win_power_adjacent"
    )
    assert by_id["ClownCity"]["effects"][0]["effects"][0]["op"] == (
        "location_lose_power_adjacent"
    )
    assert by_id["TheNexus"]["effects"][0]["effects"][0]["op"] == (
        "location_power_share"
    )
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_snapped_energy_and_turn_limited_moveability():
    manifest = _manifest(
        _entity(
            "SouperFlow",
            "You get +1 Energy each turn if you Snapped this game.",
            kind="location",
        ),
        _entity(
            "Souperflow",
            "You get +1 Energy each turn if you Snapped this game.",
            kind="location",
        ),
        _entity(
            "DuckWorld",
            "At the start of the turn, whoever is winning here gains 1 energy.",
            kind="location",
        ),
        _entity(
            "NewYork",
            "On turn 6, cards are Moveable to here.",
            kind="location",
        ),
        _entity(
            "JeanGreySchool",
            "On turn 5, cards here are Moveable.",
            kind="location",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}
    assert by_id["SouperFlow"]["effects"][0]["effects"][0]["op"] == (
        "location_energy_if_snapped"
    )
    assert by_id["DuckWorld"]["effects"][0]["effects"][0]["op"] == (
        "location_energy_if_winning"
    )
    assert by_id["NewYork"]["effects"][0]["effects"][0]["turn"] == 6
    assert by_id["JeanGreySchool"]["effects"][0]["effects"][0]["turn"] == 5
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_global_location_hand_and_deck_effects():
    manifest = _manifest(
        _entity("Subterranea", "Shuffle 4 rocks into each deck.", kind="location"),
        _entity("TheHub", "Add a random card to each player's hand.", kind="location"),
        _entity(
            "Triskelion",
            "Fill each player's hand with random cards.",
            kind="location",
        ),
        _entity(
            "ThePeak",
            "Steal the leftmost card from your opponent's hand.",
            kind="location",
        ),
        _entity(
            "Weirdworld",
            "Draw 2 cards from your opponent's deck.",
            kind="location",
        ),
        _entity("Worldship", "Destroy the other locations.", kind="location"),
        _entity(
            "DailyBugle",
            "Get a copy of a card in your opponent's hand.",
            kind="location",
        ),
        _entity(
            "GreatPortal",
            "Add a random card with 10 or more Power to your hand.",
            kind="location",
        ),
        _entity(
            "DistrictX",
            "Replace both decks with 10 random cards.",
            kind="location",
        ),
        _entity(
            "Transia",
            "Swap the positions of each location.",
            kind="location",
        ),
        _entity(
            "WorldForge",
            "Replace one of the other locations each turn.",
            kind="location",
        ),
        _entity(
            "XMansion",
            "After turn 3, add a random card here for each player.",
            kind="location",
        ),
        _entity(
            "Sakaar",
            "After this turn, put a card from each player's hand here.",
            kind="location",
        ),
        _entity(
            "MirrorDimension",
            "On turn 4, transform into one of the other locations.",
            kind="location",
        ),
        _entity(
            "LosDiablos",
            "After turn 3, ruin a random location.",
            kind="location",
        ),
        _entity(
            "NoobDimension",
            "Add a Series 1 card to your hand. It costs 0.",
            kind="location",
        ),
        _entity(
            "TVA",
            "At the end of turn 4, end the game.",
            kind="location",
        ),
        _entity("Tva", "After turn 4, end the game.", kind="location"),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}
    operations = {
        "Subterranea": "location_shuffle_rocks_each_deck",
        "TheHub": "location_add_random_card_each_hand",
        "Triskelion": "location_fill_each_hand_random",
        "ThePeak": "location_swap_leftmost_cards",
        "Weirdworld": "location_draw_opponent_deck_each",
        "Worldship": "location_destroy_other_locations",
        "DailyBugle": "location_copy_random_opponent_hand",
        "GreatPortal": "location_add_random_high_power_card_each_hand",
        "DistrictX": "location_replace_decks_random",
        "Transia": "location_shuffle_entire_board",
        "WorldForge": "location_replace_other_each_turn",
        "XMansion": "location_scheduled_effect",
        "Sakaar": "location_schedule_after_this_turn",
        "MirrorDimension": "location_scheduled_effect",
        "LosDiablos": "location_scheduled_effect",
        "NoobDimension": "location_add_series_one_zero_cost_each_hand",
        "TVA": "location_scheduled_effect",
        "Tva": "location_end_game_after_turn",
    }
    compiled_operations = {}
    for def_id in operations:
        assert by_id[def_id]["effects"], def_id
        first = by_id[def_id]["effects"][0]
        compiled_operations[def_id] = (
            first["effects"][0]["op"]
            if "effects" in first
            else first["op"]
        )
    assert compiled_operations == operations
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_discard_destroy_and_conditional_end_turn_templates():
    manifest = _manifest(
        _entity(
            "AdamWarlock",
            "End of Turn: Draw a card if you're winning here. Otherwise, +1 Power.",
        ),
        _entity("Apocalypse", "When Discarded: Put this back with +4 Power."),
        _entity("Swarm", "When Discarded: Add two copies of this that cost 0 to your hand."),
        _entity(
            "X23",
            "When Discarded or Destroyed: Regenerate this at a random location and you get +1 Energy next turn.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["AdamWarlock"]["effects"][0]["triggers"][0]["effects"][0]["op"] == "draw_or_buff_if_losing_here"
    assert by_id["Apocalypse"]["effects"][0]["triggers"][0]["effects"][0]["op"] == "return_with_bonus_power"
    assert by_id["Swarm"]["effects"][0]["triggers"][0]["effects"][0]["op"] == "add_zero_cost_copies"
    assert [trigger["event"] for trigger in by_id["X23"]["effects"][0]["triggers"]] == [
        "on_discarded",
        "on_destroyed",
    ]


def test_compiles_scaling_repeat_and_protection_statics():
    manifest = _manifest(
        _entity("Wolfsbane", "On Reveal: +2 Power for each other card you have here."),
        _entity("Cerebro", "Ongoing: Your highest-Power cards have +3 Power."),
        _entity("Wong", "Ongoing: Your On Reveal abilities here repeat."),
        _entity("WarMachine", "Ongoing: Nothing can stop you from playing cards anywhere."),
        _entity("Caiera", "Ongoing: Your 1 and 6-Cost cards can't be destroyed."),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["Wolfsbane"]["effects"][0]["triggers"][0]["effects"][0]["op"] == "modify_power_per_other_here"
    assert by_id["Cerebro"]["effects"][0]["statics"][0]["op"] == "aura_highest_power_cards"
    assert by_id["Wong"]["effects"][0]["statics"][0]["op"] == "repeat_on_reveal_here"
    assert by_id["WarMachine"]["effects"][0]["statics"][0]["op"] == "ignore_location_play_restrictions"
    assert by_id["Caiera"]["effects"][0]["statics"][0]["op"] == "protect_cost_1_6"


def test_compiles_dynamic_cost_statics():
    manifest = _manifest(
        _entity("Death", "Costs 1 less for each card destroyed this game."),
        _entity("Miles", "If a card moved last turn, this costs 1."),
        _entity("Stature", "Costs 1 if your opponent discarded a card this game."),
        _entity("Sasquatch", "Costs 1 less for each card you played last turn."),
        _entity("SheHulk", "Costs 1 less for each unspent Energy last turn."),
        _entity(
            "SirPercyBlackKnight",
            "Costs 1 less for each other 4-Cost or more card you have in hand.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["Death"]["effects"][0]["statics"][0]["op"] == "cost_reduction_per_destroyed"
    assert by_id["Miles"]["effects"][0]["statics"][0]["op"] == "cost_set_if_moved_last_turn"
    assert by_id["Stature"]["effects"][0]["statics"][0]["op"] == "cost_set_if_opponent_discarded"
    assert by_id["Sasquatch"]["effects"][0]["statics"][0]["op"] == "cost_reduction_per_played_last_turn"
    assert by_id["SheHulk"]["effects"][0]["statics"][0]["op"] == "cost_reduction_per_unspent_energy"
    assert by_id["SirPercyBlackKnight"]["effects"][0]["statics"][0]["op"] == (
        "cost_reduction_per_other_high_cost_hand_card"
    )


def test_compiles_conditional_destroy_and_move_templates():
    manifest = _manifest(
        _entity(
            "ShangChi",
            "On Reveal: Destroy an enemy card here that has 10 or more Power.",
        ),
        _entity(
            "Attuma",
            "End of Turn: Destroy one of your cards here with less Power.",
        ),
        _entity(
            "Gambit",
            "On Reveal: Discard a card from your hand to destroy a random enemy card.",
        ),
        _entity(
            "Cannonball",
            "On Reveal: Move the highest-Power enemy card here away. If you can't, destroy it with a Rock.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["ShangChi"]["effects"][0]["triggers"][0]["effects"][0]["target"] == "enemy_card_here_min_power"
    assert by_id["Attuma"]["effects"][0]["triggers"][0]["effects"][0]["target"] == "your_card_here_less_power_random"
    assert by_id["Gambit"]["effects"][0]["triggers"][0]["effects"][0]["op"] == "discard_to_destroy_random_enemy"
    assert by_id["Cannonball"]["effects"][0]["triggers"][0]["effects"][0]["op"] == "move_highest_enemy_here_or_destroy"


def test_compiles_native_random_hand_cost_and_discard_templates():
    manifest = _manifest(
        _entity(
            "Kahhori",
            "On Reveal: Each card in your hand gives one of your other cards in play +1 Power.",
        ),
        _entity(
            "KarenPage",
            "On Reveal: Give one of your 1, 2, and 3-Cost characters +2 Power each.",
        ),
        _entity(
            "Kluh",
            "On Reveal: EACH player randomly gives a card in their hand -1 Cost "
            "for each different Cost among their cards in play.",
        ),
        _entity(
            "LadyBullseye",
            "On Reveal: Afflict an enemy card with -2 Power. Repeat on a different "
            "enemy for each of your unspent Energy.",
        ),
        _entity(
            "Miek",
            "When you discard a card, this gains +1 Power and Moveable next turn.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["Kahhori"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "buff_random_other_per_hand_card",
        "amount": 1,
    }
    assert by_id["KarenPage"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "buff_random_character_per_cost",
        "costs": [1, 2, 3],
        "amount": 2,
    }
    assert by_id["Kluh"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "reduce_random_hand_costs_by_play_cost_variety",
        "amount": 1,
    }
    assert by_id["LadyBullseye"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "afflict_random_enemies_per_unspent_energy",
        "amount": -2,
    }
    assert by_id["Miek"]["effects"][0]["triggers"][0] == {
        "event": "after_you_discard",
        "effects": [
            {
                "op": "buff_self_and_enable_next_turn_move",
                "amount": 1,
            }
        ],
    }
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_lowest_power_and_spider_man_templates():
    manifest = _manifest(
        _entity(
            "GhostTheFirstRider",
            "On Reveal: Discard the lowest-Power character from your hand. "
            "Remove that card's Power from this.",
        ),
        _entity(
            "Shanna",
            "On Reveal: Add a random 1-Cost character to each location.",
        ),
        _entity(
            "TheInversion",
            "On Reveal: Invert the Power of the lowest-Power card(s) here. "
            "(positive becomes negative and vice versa)",
        ),
        _entity(
            "Tombstone",
            "On Reveal: Destroy your lowest-Power card at each other location.",
        ),
        _entity(
            "SpiderMan",
            "On Reveal: Move to another location and pull an enemy card from "
            "here to there.",
        ),
        _entity("UncleBen", "When Destroyed: Replace this with Spider-Man."),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["GhostTheFirstRider"]["effects"][0]["triggers"][0]["effects"][0][
        "op"
    ] == "discard_lowest_character_and_reduce_self"
    assert by_id["Shanna"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "add_random_character_to_each_location",
        "cost": 1,
    }
    assert by_id["TheInversion"]["effects"][0]["triggers"][0]["effects"][0][
        "op"
    ] == "invert_lowest_power_here"
    assert by_id["Tombstone"]["effects"][0]["triggers"][0]["effects"][0][
        "op"
    ] == "destroy_lowest_power_at_other_locations"
    assert by_id["SpiderMan"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "move_with_random_enemy"
    )
    assert by_id["UncleBen"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "replace_self_with_named",
        "card_def_id": "SpiderMan",
    }
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_energy_distinct_power_and_side_switch_templates():
    manifest = _manifest(
        _entity(
            "FallenOne",
            "On Reveal: Set your Max Energy equal to this card's Power.",
        ),
        _entity(
            "Sage",
            "On Reveal: +2 Power for each different Power among all other "
            "cards here.",
        ),
        _entity(
            "Starhawk",
            "On Reveal: +1 Power to your cards at the left location if it's an "
            "odd turn, otherwise give to the right location.",
        ),
        _entity(
            "VibroShockGauntlets",
            "On Reveal: Give your highest-Power card here +2 Power. You get +1 "
            "Energy next turn.",
        ),
        _entity(
            "Viper",
            "On Reveal: One of your other cards here with the lowest Power "
            "switches sides.",
        ),
        _entity(
            "Spell01Agamotto",
            "On Reveal: Afflict an enemy card here with -5 Power and move it right.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["FallenOne"]["effects"][0]["triggers"][0]["effects"][0][
        "op"
    ] == "set_max_energy_to_self_power"
    assert by_id["Sage"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "buff_self_for_distinct_power_here",
        "amount": 2,
    }
    assert by_id["Starhawk"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "buff_cards_at_turn_side",
        "amount": 1,
    }
    assert by_id["VibroShockGauntlets"]["effects"][0]["triggers"][0]["effects"] == [
        {
            "op": "modify_power",
            "target": "your_highest_power_here",
            "amount": 2,
        },
        {"op": "gain_energy_next_turn", "amount": 1},
    ]
    assert by_id["Viper"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "switch_lowest_power_other_here"
    )
    assert by_id["Spell01Agamotto"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "afflict_random_enemy_here_and_move_right",
        "amount": -5,
    }
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_discard_replacement_and_global_cost_templates():
    manifest = _manifest(
        _entity(
            "RedShift",
            "On Reveal: Discard the leftmost card in your hand to add a random "
            "card with the same Cost to your hand.",
        ),
        _entity(
            "Zero",
            "On Reveal: Remove the abilities on the next card you play.",
        ),
        _entity(
            "Terrax",
            "On Reveal: For each location, shuffle a Rock into the losing "
            "player's deck.",
        ),
        _entity(
            "ToxieDoxie",
            "On Reveal: Give 2 characters in your hand +2 Power. You can't "
            "play them next turn.",
        ),
        _entity(
            "Wave",
            "On Reveal: All cards cost a maximum of 4 until the end of next turn.",
        ),
        _entity(
            "UltronSoulStone",
            "On Reveal: For each of your full locations, give one of your "
            "cards there +3 Power.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["RedShift"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "discard_leftmost_and_add_same_cost"
    )
    assert by_id["Zero"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "arm_next_card_no_ability"
    )
    assert by_id["Terrax"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "shuffle_rocks_into_losing_decks"
    )
    assert by_id["ToxieDoxie"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "buff_random_characters_in_hand_and_lock",
        "count": 2,
        "amount": 2,
    }
    assert by_id["Wave"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "limit_all_card_costs_through_next_turn",
        "maximum": 4,
    }
    assert by_id["UltronSoulStone"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "buff_random_card_at_each_full_location",
        "amount": 3,
    }
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_silence_repeat_transform_and_vampire_templates():
    manifest = _manifest(
        _entity(
            "DeafeningChord",
            "On Reveal: Remove the text of a 3-Cost or lower enemy character here.",
        ),
        _entity(
            "FastballSpecial",
            "On Reveal: Destroy your highest-Power card here to afflict an "
            "enemy card here with that much negative Power.",
        ),
        _entity(
            "Misery",
            "On Reveal: Repeat the On Reveal abilities of your other cards "
            "here, then destroy them.",
        ),
        _entity(
            "Spell03Agamotto",
            "On Reveal: Transform your other cards here into copies of the "
            "highest-Power one.",
        ),
        _entity(
            "Stick",
            "On Reveal: Give the next card you play Power equal to this card's Power.",
        ),
        _entity(
            "UltronTimeStone",
            "On Reveal: Put a card from your hand here.",
        ),
        _entity(
            "VampireAmericaChavez",
            "On Reveal: For each location you're winning, steal 1 Power from "
            "the top character of your opponent’s deck.",
        ),
        _entity(
            "VampireEnchantress",
            "On Reveal: For each different Cost among your cards in play, "
            "steal 1 Power from an enemy card here.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["DeafeningChord"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "silence_random_enemy_character_here",
        "max_cost": 3,
    }
    assert by_id["FastballSpecial"]["effects"][0]["triggers"][0]["effects"][0][
        "op"
    ] == "destroy_highest_here_to_afflict_random_enemy"
    assert by_id["Misery"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "repeat_other_on_reveal_here_and_destroy"
    )
    assert by_id["Spell03Agamotto"]["effects"][0]["triggers"][0]["effects"][0][
        "op"
    ] == "transform_others_to_highest_power_copy"
    assert by_id["Stick"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "arm_next_card_power_from_self"
    )
    assert by_id["UltronTimeStone"]["effects"][0]["triggers"][0]["effects"][0][
        "op"
    ] == "put_random_hand_card_here"
    assert by_id["VampireAmericaChavez"]["effects"][0]["triggers"][0]["effects"][0][
        "op"
    ] == "steal_from_first_deck_character_per_winning_location"
    assert by_id["VampireEnchantress"]["effects"][0]["triggers"][0]["effects"][0][
        "op"
    ] == "steal_from_random_enemy_here_per_distinct_own_cost"
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_activate_trigger_templates():
    manifest = _manifest(
        _entity("JenniferKale", "Activate: Next turn, you get +1 Energy."),
        _entity("Hellcow", "Activate: Discard a card from your hand."),
        _entity(
            "BlackWidow",
            "Activate: Add a Widow's Bite to your opponent's hand.",
        ),
        _entity(
            "KarimaShapandar",
            "Activate: Afflict the highest-Power enemy card with -7 Power.",
        ),
        _entity(
            "Lasher",
            "Activate: Afflict an enemy card here with negative Power equal "
            "to this card's Power.",
        ),
        _entity(
            "Warlock",
            "Activate: For each unspent Energy, give a card in your hand -1 Cost.",
        ),
        _entity(
            "Fantasticar",
            "Activate: Give your End of Turn cards +2 Power.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["JenniferKale"]["effects"][0]["triggers"][0]["event"] == "activate"
    assert by_id["Hellcow"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "discard",
        "target": "hand_random",
        "count": 1,
    }
    assert by_id["BlackWidow"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "add_to_opponent_hand",
        "card_def_id": "WidowsBite",
        "count": 1,
    }
    assert by_id["KarimaShapandar"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "modify_power",
        "target": "highest_power_enemy",
        "amount": -7,
    }
    assert by_id["Lasher"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "afflict_random_enemy_here_equal_self_power"
    )
    assert by_id["Warlock"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "reduce_random_hand_cost_per_unspent_energy"
    )
    assert by_id["Fantasticar"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "buff_end_of_turn_cards",
        "amount": 2,
    }
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_activate_board_and_hand_templates():
    manifest = _manifest(
        _entity(
            "AwesomeAndy",
            "Activate: Give one of your cards at each other location +2 Power.",
        ),
        _entity(
            "BlackSwan",
            "Activate: Until the end of next turn, your 1-Cost cards cost 0.",
        ),
        _entity(
            "Bullseye",
            "Activate: Discard all cards that cost 1 or less from your hand. "
            "Afflict that many different enemy cards with -2 Power.",
        ),
        _entity(
            "Chamber",
            "Activate: +2 Power for each 5-Cost or more card you have here and in hand.",
        ),
        _entity("Cobra", "Activate: Destroy an enemy created card here."),
        _entity(
            "Danger",
            "Activate: Destroy an enemy card here with less Power.",
        ),
        _entity(
            "FanFei",
            "Activate: Give your other cards here +1 Power and move them to the right.",
        ),
        _entity("KingEitri", "Activate: Draw a created card from your deck."),
        _entity(
            "Maverick",
            "Activate: Give the next card you play Power equal to this card’s Power.",
        ),
        _entity(
            "ScarletSpider",
            "Activate: Add an exact clone of this to another location.",
        ),
        _entity(
            "SpiderHam",
            "Activate: Replace the text of a random character in your "
            "opponent's hand with \"oink!\"",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["AwesomeAndy"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "buff_random_card_at_each_other_location",
        "amount": 2,
    }
    assert by_id["BlackSwan"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "zero_one_cost_through_next_turn"
    )
    assert by_id["Bullseye"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "discard_low_cost_and_afflict_distinct_enemies",
        "max_cost": 1,
        "amount": -2,
    }
    assert by_id["Chamber"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "buff_self_per_high_cost_here_and_hand",
        "amount": 2,
        "minimum_cost": 5,
    }
    assert by_id["Cobra"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "destroy_random_created_enemy_here"
    )
    assert by_id["Danger"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "destroy_random_weaker_enemy_here"
    )
    assert by_id["FanFei"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "buff_other_here_and_move_right",
        "amount": 1,
    }
    assert by_id["KingEitri"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "draw_random_created_card"
    )
    assert by_id["Maverick"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "arm_next_card_power_from_self"
    )
    assert by_id["ScarletSpider"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "copy_source_exact_other_location"
    )
    assert by_id["SpiderHam"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "silence_random_character_in_opponent_hand"
    )
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_activate_repeat_and_graveyard_templates():
    manifest = _manifest(
        _entity(
            "Jocasta",
            "Activate: Immediately Activate your other cards here. "
            "(without using up their Activate abilities)",
        ),
        _entity(
            "InvisibleWomanFirstSteps",
            "Activate: This turn, your End of Turn abilities repeat.",
        ),
        _entity(
            "Sparky",
            "Activate: Give your card that last moved +2 Power and move it "
            "back to its previous location.",
        ),
        _entity(
            "ZombieCaptainMarvel",
            "Activate: Destroy your other cards here to get +3 Power for "
            "each. Move to a location you're losing.",
        ),
        _entity(
            "FenrisWolf",
            "Activate: Resurrect your opponent's highest-Power discarded or "
            "destroyed card on your side of this location.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["Jocasta"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "activate_other_cards_here_without_consuming"
    )
    assert by_id["InvisibleWomanFirstSteps"]["effects"][0]["triggers"][0][
        "effects"
    ][0] == {
        "op": "repeat_end_of_turn_this_turn",
        "amount": 1,
    }
    assert by_id["Sparky"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "buff_and_return_last_moved",
        "amount": 2,
    }
    assert by_id["ZombieCaptainMarvel"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "destroy_other_here_and_move_losing",
        "amount": 3,
    }
    assert by_id["FenrisWolf"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "resurrect_highest_enemy_graveyard_here"
    )
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_complex_activate_lifecycle_templates():
    manifest = _manifest(
        _entity(
            "Arana",
            "Activate: After you play your next card, give it +1 Power and "
            "move it to the right.",
        ),
        _entity(
            "KidOmega",
            "Activate: Destroy the next card you play this turn to gain its Power.",
        ),
        _entity(
            "Lockjaw",
            "Activate: After you play your next character, swap it with one "
            "from your deck.",
        ),
        _entity(
            "Magus",
            "Activate: Copy the text of a character in your deck with Cost "
            "equal to your unspent Energy. (without using its On Reveal )",
        ),
        _entity(
            "SymbioteSpiderMan",
            "Activate: Merge your lowest-Cost card here into this. Copy its "
            "text like it just revealed.",
        ),
        _entity(
            "Askanison",
            "Activate: Create a 1-Cost card at another location. Increase "
            "the Cost each time you're winning here as the turn starts.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["Arana"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "arm_next_card_bonus_and_move_right"
    )
    assert by_id["KidOmega"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "arm_next_card_destroy_for_source"
    )
    assert by_id["Lockjaw"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "arm_next_character_swap"
    )
    assert by_id["Magus"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "copy_text_from_deck_by_unspent_energy"
    )
    assert by_id["SymbioteSpiderMan"]["effects"][0]["triggers"][0]["effects"][0][
        "op"
    ] == "merge_lowest_cost_other_into_self_and_copy"
    assert [trigger["event"] for trigger in by_id["Askanison"]["effects"][0]["triggers"]] == [
        "activate",
        "start_of_turn",
    ]
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_objective_templates():
    manifest = _manifest(
        _entity(
            "WolverineHorseman",
            "Objective: This has 6 or more Power ➤ Give one of your cards at "
            "each location +4 Power.",
        ),
        _entity(
            "JuggernautHorseman",
            "Objective: Have 6 different Powers among your other cards in "
            "play ➤ +6 Power.",
        ),
        _entity(
            "CalibanHorseman",
            "Objective: Have 3 cards that are 4-Cost or more in play ➤ "
            "Afflict the highest-Cost enemy card with -6 Power.",
        ),
        _entity(
            "ArchangelHorseman",
            "Objective: Your cards are destroyed 4 times ➤ Resurrect one "
            "here with +5 Power.",
        ),
        _entity(
            "StormHorseman",
            "Objective: End 2 turns in a row with unspent Energy ➤ Give your "
            "other cards here and in your hand +2 Power.",
        ),
        _entity(
            "SeleneHorseman",
            "Objective: Have 3 cards with no abilities in play ➤ Steal 5 "
            "Power from an enemy card here.",
        ),
        _entity(
            "GambitHorseman",
            "Objective: Play 6 total Cost of created cards ➤ Randomly "
            "destroy up to 3 total Cost of enemy cards.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["WolverineHorseman"]["effects"][0]["triggers"][0]["condition"] == {
        "op": "power_at_least",
        "n": 6,
    }
    assert by_id["JuggernautHorseman"]["effects"][0]["triggers"][0]["condition"] == {
        "op": "distinct_other_powers_at_least",
        "n": 6,
    }
    assert by_id["CalibanHorseman"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "afflict_highest_cost_enemy",
        "amount": -6,
    }
    assert by_id["ArchangelHorseman"]["effects"][0]["triggers"][0]["condition"] == {
        "op": "owner_cards_destroyed_at_least",
        "n": 4,
    }
    assert by_id["StormHorseman"]["effects"][0]["triggers"][0]["condition"] == {
        "op": "ended_unspent_energy_streak_at_least",
        "n": 2,
    }
    assert by_id["SeleneHorseman"]["effects"][0]["triggers"][0]["condition"] == {
        "op": "no_ability_cards_in_play_at_least",
        "n": 3,
    }
    assert by_id["GambitHorseman"]["effects"][0]["triggers"][0]["condition"] == {
        "op": "played_created_cost_at_least",
        "n": 6,
    }
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_hand_on_reveal_and_affliction_objectives():
    manifest = _manifest(
        _entity(
            "Stryfe",
            "Objective: Play 3 On Reveal cards ➤ Use the highest-Cost On "
            "Reveal in your hand.",
        ),
        _entity(
            "PolarisHorseman",
            "Objective: Cards in play are afflicted with -5 Power ➤ Put a "
            "card from your hand here.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["Stryfe"]["effects"][0]["triggers"][0]["condition"] == {
        "op": "played_on_reveal_count_at_least",
        "n": 3,
    }
    assert by_id["Stryfe"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "use_highest_cost_on_reveal_in_hand"
    )
    assert by_id["PolarisHorseman"]["effects"][0]["triggers"][0]["condition"] == {
        "op": "total_power_reduction_in_play_at_least",
        "n": 5,
    }
    assert by_id["PolarisHorseman"]["effects"][0]["triggers"][0]["effects"][0][
        "op"
    ] == "put_random_hand_card_here"
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_transform_steal_and_illusion_templates():
    manifest = _manifest(
        _entity(
            "Sentry",
            "You can't play this at the right location. On Reveal: Add a "
            "-9 Power Void to the right location.",
        ),
        _entity(
            "Morph",
            "On Reveal: Become a copy of a card in your opponent's hand.",
        ),
        _entity(
            "Polymorph",
            "On Reveal: Transform your lowest-Power character here into one "
            "that costs 1 more.",
        ),
        _entity(
            "Sersi",
            "On Reveal: Transform your other characters here into random ones "
            "that cost 1 more. (if possible)",
        ),
        _entity(
            "Nightmare",
            "On Reveal: Replace the text of each card in your hand with text "
            "from a random card of the same Cost.",
        ),
        _entity(
            "Rogue",
            "On Reveal: Steal the text from an enemy Ongoing card here.",
        ),
        _entity(
            "RogueScionOfDivision",
            "On Reveal: Steal the text of the highest-Cost card in your "
            "opponent's hand.",
        ),
        _entity(
            "TaoMandala",
            "On Reveal: Copy the text of one of your Ongoing cards here onto "
            "your other characters here.",
        ),
        _entity(
            "Mysterio",
            "On Reveal: Add an Illusion to another location. Activate: Swap "
            "Power with it.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["Sentry"]["effects"][0]["statics"][0] == {
        "op": "play_cannot_location",
        "location": 2,
    }
    assert by_id["Morph"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "morph_into_random_opponent_hand"
    )
    assert by_id["Polymorph"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "transform_lowest_power_here_cost_plus_one"
    )
    assert by_id["Sersi"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "transform_other_characters_here_cost_plus_one"
    )
    assert by_id["Nightmare"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "replace_hand_text_same_cost"
    )
    assert by_id["Rogue"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "steal_text_random_enemy_ongoing_here"
    )
    assert by_id["RogueScionOfDivision"]["effects"][0]["triggers"][0][
        "effects"
    ][0]["op"] == "steal_text_highest_cost_opponent_hand"
    assert by_id["TaoMandala"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "copy_random_ongoing_text_to_other_characters_here"
    )
    assert [trigger["event"] for trigger in by_id["Mysterio"]["effects"][0]["triggers"]] == [
        "on_reveal",
        "activate",
    ]
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_start_and_end_of_turn_templates():
    manifest = _manifest(
        _entity(
            "JimHammond",
            "Start of Turn: +1 Power for each bonus Energy you have.",
        ),
        _entity(
            "SuperiorSpiderMan",
            "Start of Turn: +1 Energy if you have any cards with increased "
            "Power in play.",
        ),
        _entity(
            "Viv",
            "Start of Turn: Give all cards in your hand +1 Power if you’re "
            "winning here. Otherwise, move this to another location.",
        ),
        _entity(
            "AuntMay",
            "End of Turn: If you used a Moveable ability, give a Moveable "
            "card in your hand -1 Cost and +2 Power.",
        ),
        _entity(
            "HellcowFracturedFrontier",
            "End of Turn: Afflict ALL other cards here with -1 Power. Then "
            "destroy your other cards here with 0 Power or less.",
        ),
        _entity(
            "HumanTorchFirstSteps",
            "End of Turn: +1 Power. Once per game, if your side here is full, "
            "double this card’s Power instead.",
        ),
        _entity("HydraBob", "End of Turn: This moves if a player Snapped."),
        _entity(
            "MrFantasticFirstSteps",
            "End of Turn: Give a card in your hand -1 Cost or +3 Power.",
        ),
        _entity(
            "Tarantula",
            "End of Turn: If you have the highest Power among cards in play, "
            "give this and 2 characters in your hand +1 Power.",
        ),
        _entity(
            "TheThingFirstSteps",
            "End of Turn: +2 Power. Once per game, if your side here is full, "
            "destroy an enemy card here with less Power.",
        ),
        _entity(
            "WarriorFalls",
            "End of Turn: Cards here FIGHT! Destroy the weakest one(s).",
            kind="location",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["JimHammond"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "buff_self_per_bonus_energy"
    )
    assert by_id["SuperiorSpiderMan"]["effects"][0]["triggers"][0]["effects"][0][
        "op"
    ] == "gain_energy_if_increased_power_in_play"
    assert by_id["Viv"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "buff_hand_if_winning_else_move_self"
    )
    assert by_id["AuntMay"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "buff_random_moveable_hand_if_moved"
    )
    assert by_id["HellcowFracturedFrontier"]["effects"][0]["triggers"][0][
        "effects"
    ][0]["op"] == "afflict_other_here_then_destroy_nonpositive"
    assert by_id["HumanTorchFirstSteps"]["effects"][0]["triggers"][0]["effects"][0][
        "op"
    ] == "buff_self_or_double_once_if_full"
    assert by_id["HydraBob"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "move_self_if_snapped"
    )
    assert by_id["MrFantasticFirstSteps"]["effects"][0]["triggers"][0]["effects"][0][
        "op"
    ] == "reduce_cost_or_buff_random_hand"
    assert by_id["Tarantula"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "buff_self_and_two_hand_if_highest_power"
    )
    assert by_id["TheThingFirstSteps"]["effects"][0]["triggers"][0]["effects"][0][
        "op"
    ] == "buff_self_once_full_destroy_weaker_enemy"
    assert by_id["WarriorFalls"]["effects"][0]["effects"][0]["op"] == (
        "location_end_turn_fight"
    )
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_ongoing_and_play_copy_templates():
    manifest = _manifest(
        _entity(
            "Gorgon",
            "Ongoing: Your opponent's created cards cost 1 more. (maximum 6)",
        ),
        _entity(
            "ScorpionBrandNewDay",
            "Ongoing: Double the Power reductions on all enemy cards.",
        ),
        _entity(
            "Speed",
            "Ongoing: +1 Power for each turn in which you spent all your Energy.",
        ),
        _entity(
            "JoaquinTorres",
            "Ongoing: The On Reveal abilities of your 1-Cost cards here repeat.",
        ),
        _entity(
            "Gladiator",
            "On Reveal: Add a card from your opponent's deck to their side of "
            "this location. If it has less Power, destroy it.",
        ),
        _entity(
            "GrandMaster",
            "On Reveal: Move one of your other On Reveal cards here to the "
            "middle location. Its ability happens again.",
        ),
        _entity(
            "Leader",
            "On Reveal: Copy the enemy card(s) with the highest Power played "
            "this turn, but on your side.",
        ),
        _entity(
            "Shuri",
            "On Reveal: If you play your next card at this location, double "
            "its Power.",
        ),
        _entity(
            "SpiderSense",
            "On Reveal: Give your characters here +3 Power. Costs 1 less for "
            "each Moveable card you've played.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["Gorgon"]["effects"][0]["statics"][0]["op"] == (
        "increase_enemy_created_cost"
    )
    assert by_id["ScorpionBrandNewDay"]["effects"][0]["statics"][0]["op"] == (
        "double_enemy_power_reduction"
    )
    assert by_id["Speed"]["effects"][0]["statics"][0]["op"] == (
        "per_turn_spent_all_energy"
    )
    assert by_id["JoaquinTorres"]["effects"][0]["statics"][0]["op"] == (
        "repeat_cost_one_on_reveal_here"
    )
    assert by_id["Gladiator"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "gladiator_add_random_enemy_deck_card"
    )
    assert by_id["GrandMaster"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "grandmaster_move_and_repeat_here"
    )
    assert by_id["Leader"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "leader_copy_highest_power_played_this_turn"
    )
    assert by_id["Shuri"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "arm_next_double_at_self_location"
    )
    assert by_id["SpiderSense"]["effects"][0]["statics"][0]["op"] == (
        "cost_reduction_per_moveable_played"
    )
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_game_start_templates():
    manifest = _manifest(
        _entity(
            "Arishem",
            "Game Start: Shuffle 12 new cards into your deck. On turn 3, get "
            "+1 Max Energy.",
        ),
        _entity(
            "Hulkling",
            "Game Start: Copy the text of a random 6-Cost card.",
        ),
        _entity(
            "Uatu",
            "Game Start: You can see the unrevealed locations.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["Arishem"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "arishem_add_twelve_cards",
        "count": 12,
        "turn": 3,
    }
    assert by_id["Hulkling"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "copy_random_six_cost_text"
    )
    assert by_id["Uatu"]["effects"][0]["triggers"][0]["effects"][0]["op"] == (
        "see_unrevealed_locations"
    )
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_agamotto_native_token_and_temporal_manipulation_templates():
    manifest = _manifest(
        _entity(
            "Agamotto",
            "Game Start: Shuffle 4 Ancient Arcana into your deck.",
        ),
        _entity(
            "Spell02Agamotto",
            "On Reveal: Give Agamotto +3 Power. Put him into your hand if "
            "he’s not in play.",
            kind="card_token",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["Agamotto"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "shuffle_cards_into_deck",
        "card_def_ids": [
            "Spell01Agamotto",
            "Spell02Agamotto",
            "Spell03Agamotto",
            "Spell04Agamotto",
        ],
    }
    assert by_id["Spell02Agamotto"]["effects"][0]["triggers"][0]["effects"] == [
        {
            "op": "buff_owner_card_and_put_in_hand_if_not_in_play",
            "card_def_id": "Agamotto",
            "amount": 3,
        }
    ]
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_resolved_card_trigger_templates():
    manifest = _manifest(
        _entity(
            "Nebula",
            "Each turn your opponent doesn't play a card here, +2 Power. "
            "(except the turn you play this)",
        ),
        _entity(
            "NicholasScratch",
            "After you play a skill, +1 Power.",
        ),
        _entity(
            "Xorn",
            "After ANY 3 or 4-Cost card is played here, move it to another "
            "location.",
        ),
        _entity(
            "WerewolfByNight",
            "After you play a card, move there to gain +2 Power if it has "
            "an On Reveal .",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["Nebula"]["effects"][0]["triggers"][0] == {
        "event": "end_of_turn",
        "condition": {
            "op": "opponent_did_not_play_here_and_source_not_played_this_turn"
        },
        "effects": [{"op": "modify_power", "target": "self", "amount": 2}],
    }
    assert by_id["NicholasScratch"]["effects"][0]["triggers"][0] == {
        "event": "after_card_resolved",
        "condition": {
            "op": "event_card_owner_matches",
            "kind": "skill",
        },
        "effects": [{"op": "modify_power", "target": "self", "amount": 1}],
    }
    assert by_id["Xorn"]["effects"][0]["triggers"][0] == {
        "event": "after_card_resolved",
        "condition": {
            "op": "event_card_at_source_location_with_cost",
            "costs": [3, 4],
        },
        "effects": [{"op": "move_trigger_card_to_other_location"}],
    }
    assert by_id["WerewolfByNight"]["effects"][0]["triggers"][0] == {
        "event": "after_card_resolved",
        "condition": {
            "op": "event_card_owner_matches",
            "on_reveal": True,
        },
        "effects": [
            {"op": "move_self_to_trigger_card_and_buff", "amount": 2}
        ],
    }
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_power_and_move_dependency_templates():
    manifest = _manifest(
        _entity(
            "Wiccan",
            "On Reveal: If you've spent all your Energy on previous turns, "
            "+2 Max Energy.",
        ),
        _entity(
            "EzekielSims",
            "After you play a card with higher Power here, give this +2 "
            "Power and move this to another location.",
        ),
        _entity(
            "Hercules",
            "The first time another one of your cards moves here each turn, "
            "move it to another location.",
        ),
        _entity(
            "Redwing",
            "The first time this moves, add a card from your hand to the old "
            "location.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["Wiccan"]["effects"][0]["triggers"][0] == {
        "event": "on_reveal",
        "condition": {"op": "spent_all_energy_previous_turns"},
        "effects": [{"op": "gain_energy", "amount": 2}],
    }
    assert by_id["EzekielSims"]["effects"][0]["triggers"][0] == {
        "event": "after_card_resolved",
        "condition": {
            "op": "event_card_same_owner_at_source_location_with_higher_power"
        },
        "effects": [
            {"op": "modify_power", "target": "self", "amount": 2},
            {"op": "move_self_random"},
        ],
    }
    assert by_id["Hercules"]["effects"][0]["triggers"][0] == {
        "event": "when_card_moved_here",
        "condition": {
            "op": "owner_other_card_moved_here_first_time_this_turn"
        },
        "effects": [{"op": "move_moved_card_random_once_per_turn"}],
    }
    assert by_id["Redwing"]["effects"][0]["triggers"][0] == {
        "event": "on_self_moved",
        "effects": [{"op": "put_random_hand_card_into_old_location"}],
    }
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_snap_and_location_setup_templates():
    manifest = _manifest(
        _entity(
            "WeaponXFacility",
            "Discard a card to draw a card.",
            kind="location",
        ),
        _entity(
            "SeventhCosmos",
            "Replace ALL locations.",
            kind="location",
        ),
        _entity(
            "MountVeSPEWvious",
            "Players can't Snap after turn 3.",
            kind="location",
        ),
        _entity(
            "MountVespewvius",
            "Players can't Snap after turn 5.",
            kind="location",
        ),
        _entity(
            "MountVesuvius",
            "Players can't retreat after turn 5.",
            kind="location",
        ),
        _entity(
            "SanctumSnaptorem",
            "You can't play cards here unless you Snapped last turn.",
            kind="location",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["WeaponXFacility"]["effects"][0]["effects"] == [
        {"op": "location_reveal_discard_random_draw"}
    ]
    assert by_id["SeventhCosmos"]["effects"][0]["effects"] == [
        {"op": "location_replace_all_on_reveal"}
    ]
    assert by_id["MountVeSPEWvious"]["effects"][0]["effects"] == [
        {"op": "location_prevent_snap_after_turn", "turn": 3}
    ]
    assert by_id["MountVespewvius"]["effects"][0]["effects"] == [
        {"op": "location_prevent_snap_after_turn", "turn": 5}
    ]
    assert by_id["MountVesuvius"]["effects"][0]["effects"] == [
        {"op": "location_prevent_retreat_after_turn", "turn": 5}
    ]
    assert by_id["SanctumSnaptorem"]["effects"][0]["effects"] == [
        {"op": "location_require_snap_last_turn"}
    ]
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_created_and_rightmost_cost_templates():
    manifest = _manifest(
        _entity(
            "TheSandbar",
            "Created cards cost 1 more. (max 6)",
            kind="location",
        ),
        _entity(
            "FracturedFrontier",
            "Your rightmost card has -2 Cost this turn.",
            kind="location",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["TheSandbar"]["effects"][0]["effects"] == [
        {
            "op": "location_created_card_cost",
            "amount": 1,
            "max_cost": 6,
        }
    ]
    assert by_id["FracturedFrontier"]["effects"][0]["effects"] == [
        {
            "op": "location_rightmost_hand_cost",
            "amount": -2,
            "this_turn": True,
        }
    ]
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_draw_copy_activate_steal_and_movement_drain():
    manifest = _manifest(
        _entity(
            "Copycat",
            "When you draw this, copy the text from the bottom card of your "
            "opponent's deck.",
        ),
        _entity(
            "Scream",
            "When an enemy card moves, steal 2 Power from it. (once per turn)",
        ),
        _entity(
            "SuperAdaptoid",
            "On Reveal: Steal the text from an enemy Activate card here.",
        ),
        _entity(
            "SilverSurferFirstSteps",
            "End of Turn: If you're winning this location with an On Reveal "
            "card, copy its text.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["Copycat"]["effects"][0]["triggers"][0] == {
        "event": "on_self_drawn",
        "effects": [{"op": "copy_bottom_enemy_deck_text"}],
    }
    assert by_id["Scream"]["effects"][0]["triggers"][0] == {
        "event": "when_any_card_moved",
        "condition": {"op": "moved_enemy_card_first_time_this_turn"},
        "effects": [
            {"op": "steal_power_from_moved_card", "amount": 2}
        ],
    }
    assert by_id["SuperAdaptoid"]["effects"][0]["triggers"][0] == {
        "event": "on_reveal",
        "effects": [{"op": "steal_text_random_enemy_activate_here"}],
    }
    assert by_id["SilverSurferFirstSteps"]["effects"][0]["triggers"][0] == {
        "event": "end_of_turn",
        "condition": {"op": "winning_here_with_on_reveal"},
        "effects": [{"op": "copy_random_on_reveal_here_text"}],
    }
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_next_six_cost_double_template():
    manifest = _manifest(
        _entity(
            "FrankieRaye",
            "After the next time you play a 6-Cost card, double this "
            "card's Power.",
        )
    )
    entity = manifest["entities"][0]

    assert entity["effects"][0]["triggers"][0] == {
        "event": "after_card_resolved",
        "condition": {
            "op": "event_card_owner_matches",
            "cost": 6,
            "once": True,
        },
        "effects": [{"op": "double_self_once_on_trigger"}],
    }
    assert entity["unresolved"] == []


def test_compiles_native_scheduled_location_templates():
    manifest = _manifest(
        _entity(
            "CaveOfTheDragon",
            "After turn 4, add a random 5-Cost+ card to each side.",
            kind="location",
        ),
        _entity(
            "CelestialCircuit",
            "After turn 4, give your hand -1 Cost if 12+ Power here.",
            kind="location",
        ),
        _entity(
            "Genosha",
            "After turn 5, all but your highest-Cost here are destroyed.",
            kind="location",
        ),
        _entity(
            "RocketPad",
            "After turn 4, give cards on the winning side here +1 Power.",
            kind="location",
        ),
        _entity(
            "StarlightCitadel",
            "After turn 4, swap the position of each location.",
            kind="location",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    cave = by_id["CaveOfTheDragon"]["effects"][0]["effects"][0]
    circuit = by_id["CelestialCircuit"]["effects"][0]["effects"][0]
    genosha = by_id["Genosha"]["effects"][0]["effects"][0]
    rocket = by_id["RocketPad"]["effects"][0]["effects"][0]
    citadel = by_id["StarlightCitadel"]["effects"][0]["effects"][0]

    assert cave["effects"] == [
        {"op": "add_random_min_cost_each_side", "min_cost": 5}
    ]
    assert circuit["effects"] == [
        {
            "op": "reduce_hand_cost_if_power_here",
            "min_power": 12,
            "amount": -1,
        }
    ]
    assert genosha["turn"] == 5
    assert genosha["effects"] == [{"op": "destroy_all_but_highest_cost_here"}]
    assert rocket["turn"] == 4
    assert rocket["effects"] == [{"op": "buff_winning_side_here", "amount": 1}]
    assert citadel["turn"] == 4
    assert citadel["effects"] == [{"op": "shuffle_location_positions"}]
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_destroy_replacement_split_and_draw_templates():
    manifest = _manifest(
        _entity(
            "Angel",
            "When one of your cards is destroyed, this flies out of your "
            "hand or deck to replace it.",
        ),
        _entity(
            "Firehair",
            "When one of your cards is destroyed, this uses that card’s "
            "On Reveal .",
        ),
        _entity(
            "Marrow",
            "When Discarded or Destroyed: Randomly split -7 Power among "
            "enemy cards.",
        ),
        _entity(
            "BruceBanner",
            "End of Turn: If you have unspent Energy, 33% chance to HULK "
            "OUT!",
        ),
        _entity(
            "Sandman",
            "On Reveal: Next turn, cards cost 1 more. (maximum 6)",
        ),
        _entity(
            "ShadowlandsDaredevil",
            "On Reveal: Shuffle in 3 Demons. When you draw a card with 6 or "
            "more Power, +2 Power.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["Angel"]["effects"][0]["triggers"][0] == {
        "event": "after_any_card_destroyed",
        "condition": {"op": "destroyed_own_other_card"},
        "effects": [{"op": "angel_replace_destroyed_card"}],
    }
    assert by_id["Firehair"]["effects"][0]["triggers"][0] == {
        "event": "after_any_card_destroyed",
        "condition": {
            "op": "destroyed_own_other_card",
            "on_reveal": True,
        },
        "effects": [{"op": "use_destroyed_card_on_reveal"}],
    }
    assert by_id["Marrow"]["effects"][0]["triggers"] == [
        {
            "event": "on_destroyed",
            "effects": [
                {
                    "op": "split_negative_power_among_enemies",
                    "amount": -7,
                }
            ],
        },
        {
            "event": "on_discarded",
            "effects": [
                {
                    "op": "split_negative_power_among_enemies",
                    "amount": -7,
                }
            ],
        },
    ]
    assert by_id["BruceBanner"]["effects"][0]["triggers"][0] == {
        "event": "end_of_turn",
        "condition": {"op": "owner_has_unspent_energy"},
        "effects": [
            {
                "op": "chance_transform_self",
                "card_def_id": "BannerHulk",
                "chance": 0.33,
            }
        ],
    }
    assert by_id["Sandman"]["effects"][0]["triggers"][0] == {
        "event": "on_reveal",
        "effects": [
            {
                "op": "increase_all_costs_next_turn",
                "amount": 1,
                "maximum": 6,
            }
        ],
    }
    assert by_id["ShadowlandsDaredevil"]["effects"][0]["triggers"] == [
        {
            "event": "on_reveal",
            "effects": [
                {
                    "op": "shuffle_cards_into_deck",
                    "card_def_ids": ["Demon", "Demon", "Demon"],
                }
            ],
        },
        {
            "event": "on_any_card_drawn",
            "condition": {
                "op": "event_card_owner_matches",
                "min_power": 6,
            },
            "effects": [{"op": "modify_power", "target": "self", "amount": 2}],
        },
    ]
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_game_end_templates():
    manifest = _manifest(
        _entity(
            "CaptainMarvel",
            "At the end of the game, move to a location that wins you the "
            "game. (If possible)",
        ),
        _entity(
            "Dracula",
            "At the end of the game, discard a card from your hand to gain "
            "its Power.",
        ),
        _entity(
            "MBaku",
            "At the end of the game, this jumps from your deck to your "
            "lowest-Power location. (that isn't full)",
        ),
        _entity(
            "Martyr",
            "At the end of the game, move to a location that LOSES you the "
            "game. (if possible)",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["CaptainMarvel"]["effects"][0]["triggers"][0] == {
        "event": "game_end",
        "effects": [{"op": "move_self_to_winning_game_location"}],
    }
    assert by_id["Dracula"]["effects"][0]["triggers"][0] == {
        "event": "game_end",
        "effects": [{"op": "discard_random_and_gain_power"}],
    }
    assert by_id["MBaku"]["effects"][0]["triggers"][0] == {
        "event": "game_end",
        "effects": [{"op": "jump_from_deck_to_lowest_power_location"}],
    }
    assert by_id["Martyr"]["effects"][0]["triggers"][0] == {
        "event": "game_end",
        "effects": [{"op": "move_self_to_losing_game_location"}],
    }
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_end_of_turn_snap_location_templates():
    manifest = _manifest(
        _entity(
            "IsleOfShhhhh",
            "After each Snap, move a card away from here.",
            kind="location",
        ),
        _entity(
            "PoolsSchool",
            "After your next Snap, your highest-Power card(s) move to here.",
            kind="location",
        ),
        _entity(
            "ThePeek",
            "After your next Snap, copy the top card of the opponent's deck.",
            kind="location",
        ),
        _entity(
            "WeaponXIFacility",
            "Snap to destroy your lowest-Cost card. It's replaced at +1 Cost.",
            kind="location",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["IsleOfShhhhh"]["effects"][0]["effects"] == [
        {"op": "location_end_turn_move_per_snapper"}
    ]
    assert by_id["PoolsSchool"]["effects"][0]["effects"] == [
        {"op": "location_end_turn_move_highest_per_snapper"}
    ]
    assert by_id["ThePeek"]["effects"][0]["effects"] == [
        {"op": "location_end_turn_copy_opponent_deck_top_per_snapper"}
    ]
    assert by_id["WeaponXIFacility"]["effects"][0]["effects"] == [
        {
            "op": "location_end_turn_destroy_lowest_and_replace_per_snapper",
            "cost_increase": 1,
        }
    ]
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_reveal_repeat_and_play_limit_location_templates():
    manifest = _manifest(
        _entity(
            "Flooding",
            "This is the last turn cards can be played here.",
            kind="location",
        ),
        _entity(
            "JosiesBar",
            "Playing 2 cards here in a turn reveals them with +2 Power.",
            kind="location",
        ),
        _entity(
            "KamarTaj",
            "On Reveal effects at this location repeat.",
            kind="location",
        ),
        _entity(
            "Mindscape",
            "At the start of turn 6, swap hands.",
            kind="location",
        ),
        _entity(
            "ParkerIndustries",
            "+2 Energy this turn, but you can only play 1 card.",
            kind="location",
        ),
        _entity(
            "PetAvengersMansion",
            "This turn, all cards must be played here.",
            kind="location",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["Flooding"]["effects"][0]["effects"] == [
        {"op": "location_morph_to_flooded_after_reveal_turn"}
    ]
    assert by_id["JosiesBar"]["effects"][0]["effects"] == [
        {
            "op": "location_end_turn_buff_exactly_two_played",
            "count": 2,
            "amount": 2,
        }
    ]
    assert by_id["KamarTaj"]["effects"][0]["effects"] == [
        {"op": "location_repeat_on_reveal"}
    ]
    assert by_id["Mindscape"]["effects"][0]["effects"] == [
        {"op": "location_start_turn_swap_hands", "turn": 6}
    ]
    assert by_id["ParkerIndustries"]["effects"][0]["effects"] == [
        {
            "op": "location_reveal_gain_energy_limit_one",
            "amount": 2,
            "play_limit": 1,
        }
    ]
    assert by_id["PetAvengersMansion"]["effects"][0]["effects"] == [
        {"op": "location_force_play_here_this_turn"}
    ]
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_copy_split_and_first_fill_location_templates():
    manifest = _manifest(
        _entity(
            "AstralPlane",
            "After this turn, add a 0-Power copy of a card from hand here.",
            kind="location",
        ),
        _entity(
            "GreatWeb",
            "End of Turn: Move one card to the Web for a random player.",
            kind="location",
        ),
        _entity(
            "Raft",
            "First to fill this breaks out a 6-Cost card. It costs 0.",
            kind="location",
        ),
        _entity(
            "StarkIndustries",
            "After turn 4, split +8 Power among ALL cards here.",
            kind="location",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    astral = by_id["AstralPlane"]["effects"][0]["effects"][0]
    stark = by_id["StarkIndustries"]["effects"][0]["effects"][0]

    assert astral["op"] == "location_schedule_after_this_turn"
    assert astral["effects"] == [
        {
            "op": "add_zero_power_copy_from_each_hand",
            "power": 0,
        }
    ]
    assert by_id["GreatWeb"]["effects"][0]["effects"] == [
        {"op": "location_end_turn_move_random_movable_card_here"}
    ]
    assert by_id["Raft"]["effects"][0]["effects"] == [
        {
            "op": "location_when_card_played_here",
            "effects": [
                {
                    "op": "first_fill_add_random_card_cost_zero",
                    "cost": 6,
                }
            ],
        }
    ]
    assert stark["op"] == "location_scheduled_effect"
    assert stark["turn"] == 4
    assert stark["effects"] == [
        {"op": "split_power_among_all_here", "amount": 8}
    ]
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_post_resolution_location_templates():
    manifest = _manifest(
        _entity(
            "BlackVortex",
            "The next card you play here becomes a random 6-Cost card.",
            kind="location",
        ),
        _entity(
            "CrimsonCitadel",
            "Your next play here steals 2 Power from a random enemy.",
            kind="location",
        ),
        _entity(
            "Krakoa",
            "Your next play here adds its Power to the top of your deck.",
            kind="location",
        ),
        _entity(
            "Tarnax",
            "After you play a character here, transform it into another one "
            "of the same Cost.",
            kind="location",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["BlackVortex"]["effects"][0]["effects"] == [
        {
            "op": "location_after_card_resolved",
            "once_per_player": True,
            "effects": [
                {
                    "op": "transform_trigger_card_to_random_cost",
                    "cost": 6,
                }
            ],
        }
    ]
    assert by_id["CrimsonCitadel"]["effects"][0]["effects"] == [
        {
            "op": "location_after_card_resolved",
            "once_per_player": True,
            "effects": [
                {
                    "op": "steal_power_from_random_revealed_enemy",
                    "amount": 2,
                }
            ],
        }
    ]
    assert by_id["Krakoa"]["effects"][0]["effects"] == [
        {
            "op": "location_after_card_resolved",
            "once_per_player": True,
            "effects": [
                {"op": "add_trigger_card_power_to_owner_deck_top"}
            ],
        }
    ]
    assert by_id["Tarnax"]["effects"][0]["effects"] == [
        {
            "op": "location_after_card_resolved",
            "effects": [
                {
                    "op": "transform_trigger_card_to_random_same_cost_character"
                }
            ],
        }
    ]
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_reverse_engineered_location_templates():
    manifest = _manifest(
        _entity(
            "QuantumTunnel",
            "After you play a card here, swap it with a card in your deck.",
            kind="location",
        ),
        _entity(
            "XMansionRuins",
            "After turn 4, destroy an ally here to get a higher-Cost one.",
            kind="location",
        ),
        _entity(
            "YashidaBase",
            "At the end of the game, destroy the last card to get here.",
            kind="location",
        ),
        _entity(
            "ValleyOfTheHand",
            "After turn 5, your destroyed cards revive here.",
            kind="location",
        ),
        _entity(
            "DestroyedMansion",
            "Add a Rock here and a Vibranium to your hand.",
            kind="location",
        ),
        _entity(
            "VibraniumMines",
            "After you play here, shuffle 3 Vibranium into your deck.",
            kind="location",
        ),
        _entity(
            "Lemuria",
            "No cards are revealed this turn.",
            kind="location",
        ),
        _entity(
            "Valhalla",
            "After turn 4, cards here repeat their On Reveal abilities.",
            kind="location",
        ),
        _entity(
            "TimeTheater",
            "Instead of your next draw, copy the last card you drew.",
            kind="location",
        ),
        _entity(
            "EssexsLab",
            "After turn 4, destroy a card. Your others here split its Power.",
            kind="location",
        ),
        _entity(
            "Skrullos",
            "At the end of turn 4, all cards here transform into random ones.",
            kind="location",
        ),
        _entity(
            "Kvch",
            "Add a random Activate card here for each player.",
            kind="location",
        ),
        _entity(
            "Hospice",
            "Changes to card Power are doubled here.",
            kind="location",
        ),
        _entity(
            "RedRoom",
            "You must play your first card here each turn, if possible.",
            kind="location",
        ),
        _entity(
            "RoxxonPlaza",
            "You can move any of your cards for 1 Energy.",
            kind="location",
        ),
        _entity(
            "SanctumInfinitum",
            "Discard a card. Fill this to return it with +5 Power.",
            kind="location",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["QuantumTunnel"]["effects"][0]["effects"] == [
        {
            "op": "location_after_card_resolved",
            "effects": [
                {"op": "swap_trigger_card_with_random_owner_deck_card"}
            ],
        }
    ]
    assert by_id["XMansionRuins"]["effects"][0]["effects"][0] == {
        "op": "location_scheduled_effect",
        "turn": 4,
        "effects": [
            {"op": "destroy_random_revealed_here_replace_higher_cost"}
        ],
    }
    assert by_id["YashidaBase"]["effects"][0]["effects"] == [
        {"op": "location_end_of_game_destroy_latest_resolution"}
    ]
    assert by_id["ValleyOfTheHand"]["effects"][0]["effects"][0] == {
        "op": "location_scheduled_effect",
        "turn": 5,
        "effects": [
            {
                "op": (
                    "resurrect_owner_destroyed_cards_from_location_or_"
                    "deck_here"
                )
            }
        ],
    }
    assert by_id["DestroyedMansion"]["effects"][0]["effects"] == [
        {
            "op": "location_reveal_add_named_here_and_hand",
            "here": "Rock",
            "hand": "Vibranium",
        }
    ]
    assert by_id["VibraniumMines"]["effects"][0]["effects"] == [
        {
            "op": "location_when_card_played_here",
            "effects": [
                {
                    "op": "add_to_deck",
                    "card_def_id": "Vibranium",
                    "count": 3,
                }
            ],
        }
    ]
    assert by_id["Lemuria"]["effects"][0]["effects"] == [
        {"op": "location_delay_all_reveals_this_turn"}
    ]
    assert by_id["Valhalla"]["effects"][0]["effects"][0] == {
        "op": "location_scheduled_effect",
        "turn": 4,
        "effects": [{"op": "repeat_on_reveal_all_revealed_here"}],
    }
    assert by_id["TimeTheater"]["effects"][0]["effects"] == [
        {"op": "location_next_draw_copies_last"}
    ]
    assert by_id["EssexsLab"]["effects"][0]["effects"][0] == {
        "op": "location_scheduled_effect",
        "turn": 4,
        "effects": [
            {
                "op": (
                    "destroy_random_revealed_here_distribute_power_"
                    "same_side"
                )
            }
        ],
    }
    assert by_id["Skrullos"]["effects"][0]["effects"][0] == {
        "op": "location_scheduled_effect",
        "turn": 4,
        "effects": [{"op": "transform_all_revealed_here_random"}],
    }
    assert by_id["Kvch"]["effects"][0]["effects"] == [
        {"op": "location_reveal_add_random_activate_here_each_player"}
    ]
    assert by_id["Hospice"]["effects"][0]["effects"] == [
        {"op": "location_double_power_changes_here"}
    ]
    assert by_id["RedRoom"]["effects"][0]["effects"] == [
        {"op": "location_require_first_play"}
    ]
    assert by_id["RoxxonPlaza"]["effects"][0]["effects"] == [
        {"op": "location_move_for_one_energy"}
    ]
    assert by_id["SanctumInfinitum"]["effects"][0]["effects"] == [
        {"op": "location_reveal_discard_random_each_store"},
        {
            "op": "location_when_card_played_here",
            "effects": [
                {"op": "return_sanctum_discard_if_full", "amount": 5}
            ],
        },
    ]
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_return_swap_and_discard_card_templates():
    manifest = _manifest(
        _entity(
            "Beast",
            "On Reveal: Return your other cards here to your hand. They "
            "cost 1 less next turn.",
        ),
        _entity(
            "BlackKnight",
            "After you discard a card, add the Ebony Blade to your hand with "
            "that card's Power. (once per game)",
        ),
        _entity(
            "Blink",
            "On Reveal: Swap the last card you played with a card that costs "
            "the same or more from your deck.",
        ),
        _entity(
            "Boomerang",
            "When this returns to your hand, randomly steal 4 Power from "
            "characters in your opponent's hand. Activate: Return this to "
            "your hand.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["Beast"]["effects"][0]["triggers"] == [
        {
            "event": "on_reveal",
            "effects": [
                {
                    "op": "beast_return_other_revealed_here_next_turn_cost",
                    "amount": 1,
                }
            ],
        }
    ]
    assert by_id["BlackKnight"]["effects"][0]["triggers"] == [
        {
            "event": "after_you_discard",
            "effects": [{"op": "add_ebony_blade_from_discarded_card"}],
        }
    ]
    assert by_id["Blink"]["effects"][0]["triggers"] == [
        {
            "event": "on_reveal",
            "effects": [
                {"op": "blink_swap_last_played_with_deck_cost_at_least"}
            ],
        }
    ]
    assert by_id["Boomerang"]["effects"][0]["triggers"] == [
        {
            "event": "on_returned_to_hand",
            "effects": [
                {
                    "op": "steal_random_power_from_opponent_hand",
                    "amount": 4,
                }
            ],
        },
        {
            "event": "activate",
            "effects": [{"op": "return_to_hand", "target": "self"}],
        },
    ]
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_generated_card_and_destruction_templates():
    manifest = _manifest(
        _entity(
            "ProjectUnicorn",
            "Add Gwenpool to both sides.",
            kind="location",
        ),
        _entity(
            "SanctuaryII",
            "Add a random Infinity Stone to your hand.",
            kind="location",
        ),
        _entity(
            "Valentina",
            "On Reveal: Add a random 6-Cost card to your hand. Give it -2 "
            "Cost and -2 Power.",
        ),
        _entity(
            "WeaponXWolverine",
            "After one of your other cards is destroyed, +1 Power. After "
            "every 3rd time, improve this effect by 1. (0/3)",
        ),
        _entity(
            "Ultron",
            "On Reveal: Deploy four 2-Power Drones to each other location.",
        ),
        _entity("PowerShot", "+3 Power.", kind="card_token"),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["ProjectUnicorn"]["effects"][0]["effects"] == [
        {
            "op": "location_add_named_each_side",
            "card_def_id": "Gwenpool",
        }
    ]
    sanctuary = by_id["SanctuaryII"]["effects"][0]["effects"][0]
    assert sanctuary["op"] == "location_add_distinct_random_from_pool_each_player"
    assert sanctuary["card_def_ids"] == [
        "PowerStone",
        "TimeStone",
        "SpaceStone",
        "SoulStone",
        "RealityStone",
        "MindStone",
    ]
    assert by_id["Valentina"]["effects"][0]["triggers"] == [
        {
            "event": "on_reveal",
            "effects": [
                {
                    "op": "add_random_main_card_to_hand_adjusted",
                    "cost": 6,
                    "cost_delta": -2,
                    "power_delta": -2,
                }
            ],
        }
    ]
    assert by_id["WeaponXWolverine"]["effects"][0]["triggers"] == [
        {
            "event": "after_any_card_destroyed",
            "condition": {"op": "destroyed_own_other_card"},
            "effects": [{"op": "weapon_x_wolverine_rage"}],
        }
    ]
    assert by_id["Ultron"]["effects"][0]["triggers"] == [
        {
            "event": "on_reveal",
            "effects": [
                {
                    "op": "add_to_other_locations",
                    "card_def_id": "Drone",
                    "count": 4,
                }
            ],
        }
    ]
    assert by_id["PowerShot"]["effects"][0]["triggers"] == [
        {
            "event": "on_reveal",
            "effects": [
                {"op": "modify_power", "target": "self", "amount": 3}
            ],
        }
    ]
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_snowguard_token_templates():
    manifest = _manifest(
        _entity(
            "Snowguard",
            "On Reveal: Add the Hawk and Bear auroras to your hand.",
        ),
        _entity(
            "SnowguardBear",
            "On Reveal: Trigger the effect of this location.",
            kind="card_token",
        ),
        _entity(
            "SnowguardHawk",
            "On Reveal: Ignore all location abilities until the end of next "
            "turn. (They resume if the game ends.)",
            kind="card_token",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["Snowguard"]["effects"][0]["triggers"] == [
        {
            "event": "on_reveal",
            "effects": [
                {
                    "op": "add_named_cards_to_hand",
                    "card_def_ids": ["SnowguardHawk", "SnowguardBear"],
                }
            ],
        }
    ]
    assert by_id["SnowguardBear"]["effects"][0]["triggers"] == [
        {
            "event": "on_reveal",
            "effects": [{"op": "trigger_this_location_effect"}],
        }
    ]
    assert by_id["SnowguardHawk"]["effects"][0]["triggers"] == [
        {
            "event": "on_reveal",
            "effects": [{"op": "silence_locations_through_next_turn"}],
        }
    ]
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_arrow_and_deck_drain_templates():
    manifest = _manifest(
        _entity("KateBishop", "On Reveal: Add 2 Arrows to your hand."),
        _entity(
            "CassandrasNovaRoma",
            "Draw a card. It steals 1 Power from cards in the enemy deck.",
            kind="location",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["KateBishop"]["effects"][0]["triggers"] == [
        {
            "event": "on_reveal",
            "effects": [
                {
                    "op": "add_distinct_random_tokens_to_hand",
                    "card_def_ids": [
                        "AcidArrow",
                        "BasicArrow",
                        "GrappleArrow",
                        "PymParticleArrow",
                    ],
                    "count": 2,
                }
            ],
        }
    ]
    assert by_id["CassandrasNovaRoma"]["effects"][0]["effects"] == [
        {
            "op": "location_draw_each_then_drawn_card_steals_enemy_deck",
            "amount": 1,
        }
    ]
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_grapple_mind_stone_and_rocket_templates():
    manifest = _manifest(
        _entity(
            "GrappleArrow",
            "On Reveal: After you play your next card, move it to this "
            "location.",
            kind="card_token",
        ),
        _entity(
            "MindStone",
            "On Reveal: Draw 2 Stones from your deck.",
            kind="card_token",
        ),
        _entity(
            "RocketAndGroot",
            "Moveable once. After your opponent plays a card here, steal 1 "
            "Power from it.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["GrappleArrow"]["effects"][0]["triggers"] == [
        {
            "event": "on_reveal",
            "effects": [{"op": "arm_next_played_card_move_to_here"}],
        }
    ]
    assert by_id["MindStone"]["effects"][0]["triggers"] == [
        {
            "event": "on_reveal",
            "effects": [{"op": "draw_stones_from_deck", "count": 2}],
        }
    ]
    assert by_id["RocketAndGroot"]["effects"][0]["statics"] == [
        {"op": "moveable", "amount": 1}
    ]
    assert by_id["RocketAndGroot"]["effects"][0]["triggers"] == [
        {
            "event": "after_card_resolved",
            "condition": {
                "op": "event_card_opponent_at_source_location"
            },
            "effects": [
                {
                    "op": "steal_power_from_trigger_card",
                    "amount": 1,
                }
            ],
        }
    ]
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_delayed_game_end_reveal_templates():
    manifest = _manifest(
        _entity(
            "DarkDimension",
            "Cards here are not revealed until the game ends.",
            kind="location",
        ),
        _entity(
            "InvisibleWoman",
            "Ongoing: Cards you play here are not revealed until the game "
            "ends.",
        ),
        _entity(
            "Supergiant",
            "On Reveal: All cards played next turn don't reveal until the "
            "game ends.",
        ),
        _entity(
            "Malekith",
            "On Reveal: Add a 3-Cost or less card from your deck here, but "
            "don't reveal it until the game ends.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["DarkDimension"]["effects"][0]["effects"] == [
        {"op": "location_delay_reveal_until_game_end"}
    ]
    assert by_id["InvisibleWoman"]["effects"][0]["statics"] == [
        {"op": "delay_own_plays_here_until_game_end"}
    ]
    assert by_id["Supergiant"]["effects"][0]["triggers"] == [
        {
            "event": "on_reveal",
            "effects": [
                {"op": "delay_all_cards_played_next_turn_until_game_end"}
            ],
        }
    ]
    assert by_id["Malekith"]["effects"][0]["triggers"] == [
        {
            "event": "on_reveal",
            "effects": [
                {
                    "op": "add_random_main_card_from_deck_here_hidden",
                    "max_cost": 3,
                }
            ],
        }
    ]
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_zombie_horde_family():
    manifest = _manifest(
        _entity("TheHunger", "On Reveal: Horde +3 ."),
        _entity(
            "ZombieNova",
            "On Reveal and When Destroyed: Horde +3 .",
        ),
        _entity(
            "ZombieGiantMan",
            "On Reveal: Horde +2 , then this gains Power equal to your "
            "Zombie Horde.",
        ),
        _entity(
            "ZombieMisterFantastic",
            "On Reveal: Horde +2 . Activate: Give 4 of your created cards "
            "+1 Power.",
        ),
        _entity(
            "ZombieScarletWitch",
            "After you play a card here, Horde +2 .",
        ),
        _entity(
            "ZombieSentry",
            "On Reveal: Horde +1 for each of your cards at the right "
            "location.",
        ),
        _entity(
            "ZombieVenom",
            "On Reveal: Destroy your first other card here. After one of "
            "your other cards is destroyed, Horde +3 .",
        ),
        _entity(
            "ZombieBlade",
            "End of Turn: If you played an On Reveal , your Zombie Horde "
            "steals 1 Power from a character in your opponent's hand. "
            "( Horde first if necessary)",
        ),
        _entity(
            "TheDeadlands",
            "End of Turn: Horde +1.",
            kind="location",
        ),
        _entity(
            "SurvivorsCamp",
            "After turn 4, draw if you're winning here. If not, Horde +2.",
            kind="location",
        ),
        _entity(
            "UndeadMetropolis",
            "After you play a card here, Horde +1.",
            kind="location",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["TheHunger"]["effects"][0]["triggers"] == [
        {
            "event": "on_reveal",
            "effects": [{"op": "grow_zombie_horde", "amount": 3}],
        }
    ]
    assert by_id["ZombieNova"]["effects"][0]["triggers"] == [
        {
            "event": "on_reveal",
            "effects": [{"op": "grow_zombie_horde", "amount": 3}],
        },
        {
            "event": "on_destroyed",
            "effects": [{"op": "grow_zombie_horde", "amount": 3}],
        },
    ]
    assert by_id["ZombieGiantMan"]["effects"][0]["triggers"] == [
        {
            "event": "on_reveal",
            "effects": [
                {
                    "op": "grow_zombie_horde_and_self_by_its_power",
                    "amount": 2,
                }
            ],
        }
    ]
    assert by_id["ZombieMisterFantastic"]["effects"][0]["triggers"] == [
        {
            "event": "on_reveal",
            "effects": [{"op": "grow_zombie_horde", "amount": 2}],
        },
        {
            "event": "activate",
            "effects": [
                {
                    "op": "buff_random_created_cards",
                    "count": 4,
                    "amount": 1,
                }
            ],
        },
    ]
    assert by_id["ZombieScarletWitch"]["effects"][0]["triggers"] == [
        {
            "event": "after_card_resolved",
            "condition": {
                "op": "event_card_owner_at_source_location"
            },
            "effects": [{"op": "grow_zombie_horde", "amount": 2}],
        }
    ]
    assert by_id["ZombieSentry"]["effects"][0]["triggers"] == [
        {
            "event": "on_reveal",
            "effects": [
                {
                    "op": "grow_zombie_horde_per_right_location",
                    "amount": 1,
                }
            ],
        }
    ]
    assert by_id["ZombieVenom"]["effects"][0]["triggers"] == [
        {
            "event": "on_reveal",
            "effects": [{"op": "destroy_first_other_here"}],
        },
        {
            "event": "after_any_card_destroyed",
            "condition": {"op": "destroyed_own_other_card"},
            "effects": [{"op": "grow_zombie_horde", "amount": 3}],
        },
    ]
    assert by_id["ZombieBlade"]["effects"][0]["triggers"] == [
        {
            "event": "end_of_turn",
            "condition": {
                "op": "played_on_reveal_count_at_least",
                "n": 1,
            },
            "effects": [
                {
                    "op": (
                        "zombie_horde_steals_random_power_"
                        "from_opponent_hand"
                    ),
                    "amount": 1,
                }
            ],
        }
    ]
    assert by_id["TheDeadlands"]["effects"][0]["effects"] == [
        {"op": "location_end_turn_grow_horde", "amount": 1}
    ]
    survivors = by_id["SurvivorsCamp"]["effects"][0]["effects"][0]
    assert survivors["op"] == "location_scheduled_effect"
    assert survivors["turn"] == 4
    assert survivors["effects"] == [
        {
            "op": "draw_if_winning_else_grow_horde",
            "amount": 2,
        }
    ]
    assert by_id["UndeadMetropolis"]["effects"][0]["effects"] == [
        {
            "op": "location_when_card_played_here",
            "effects": [{"op": "grow_zombie_horde", "amount": 1}],
        }
    ]
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_thanos_and_ultron_stone_templates():
    manifest = _manifest(
        _entity(
            "Thanos",
            "Game Start: Shuffle the six Infinity Stones into your deck.",
        ),
        _entity(
            "SoulStone",
            "On Reveal: Draw a card. Ongoing: Thanos can't be discarded or "
            "destroyed.",
            kind="card_token",
        ),
        _entity(
            "SpaceStone",
            "On Reveal: Draw Thanos. Ongoing: Nothing can stop you from "
            "playing Thanos.",
            kind="card_token",
        ),
        _entity(
            "PowerStone",
            "Ongoing: If you've played all 6 stones, Thanos has +10 Power. "
            "(wherever he is)",
            kind="card_token",
        ),
        _entity(
            "InfinityUltron",
            "On Reveal: Add 2 of Ultron's Stones to your hand.",
        ),
        _entity(
            "UltronPowerStone",
            "On Reveal: Double Infinity Ultron’s Power.",
            kind="card_token",
        ),
        _entity(
            "UltronRealityStone",
            "On Reveal: Add a Drone here. Set its Power to Infinity "
            "Ultron's.",
            kind="card_token",
        ),
        _entity(
            "UltronSpaceStone",
            "On Reveal: Move the lowest-Power enemy card here to the "
            "location of Infinity Ultron.",
            kind="card_token",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["Thanos"]["effects"][0]["triggers"] == [
        {
            "event": "game_start",
            "effects": [
                {
                    "op": "shuffle_cards_into_deck",
                    "card_def_ids": [
                        "PowerStone",
                        "TimeStone",
                        "SpaceStone",
                        "SoulStone",
                        "RealityStone",
                        "MindStone",
                    ],
                }
            ],
        }
    ]
    assert by_id["SoulStone"]["effects"][0]["triggers"] == [
        {"event": "on_reveal", "effects": [{"op": "draw", "count": 1}]}
    ]
    assert by_id["SoulStone"]["effects"][0]["statics"] == [
        {
            "op": "protect_named_card_from_discard_and_destroy",
            "card_def_id": "Thanos",
        }
    ]
    assert by_id["SpaceStone"]["effects"][0]["triggers"] == [
        {
            "event": "on_reveal",
            "effects": [
                {
                    "op": "draw_named_card_from_deck",
                    "card_def_id": "Thanos",
                }
            ],
        }
    ]
    assert by_id["SpaceStone"]["effects"][0]["statics"] == [
        {
            "op": "ignore_play_restrictions_for_named_card",
            "card_def_id": "Thanos",
        }
    ]
    assert by_id["PowerStone"]["effects"][0]["statics"] == [
        {
            "op": "buff_named_card_if_stones_played",
            "card_def_id": "Thanos",
            "amount": 10,
            "required_card_def_ids": [
                "PowerStone",
                "TimeStone",
                "SpaceStone",
                "SoulStone",
                "RealityStone",
                "MindStone",
            ],
        }
    ]
    assert by_id["InfinityUltron"]["effects"][0]["triggers"] == [
        {
            "event": "on_reveal",
            "effects": [
                {
                    "op": "add_distinct_random_tokens_to_hand",
                    "card_def_ids": [
                        "UltronMindStone",
                        "UltronPowerStone",
                        "UltronRealityStone",
                        "UltronSoulStone",
                        "UltronSpaceStone",
                        "UltronTimeStone",
                    ],
                    "count": 2,
                }
            ],
        }
    ]
    assert by_id["UltronPowerStone"]["effects"][0]["triggers"] == [
        {
            "event": "on_reveal",
            "effects": [
                {
                    "op": "double_named_card_power",
                    "card_def_id": "InfinityUltron",
                }
            ],
        }
    ]
    assert by_id["UltronRealityStone"]["effects"][0]["triggers"] == [
        {
            "event": "on_reveal",
            "effects": [
                {
                    "op": "add_drone_here_with_named_card_power",
                    "card_def_id": "InfinityUltron",
                }
            ],
        }
    ]
    assert by_id["UltronSpaceStone"]["effects"][0]["triggers"] == [
        {
            "event": "on_reveal",
            "effects": [
                {
                    "op": "move_lowest_enemy_here_to_named_card",
                    "card_def_id": "InfinityUltron",
                }
            ],
        }
    ]
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_front_and_back_row_templates():
    manifest = _manifest(
        _entity(
            "CaptainCarter",
            "Ongoing: Add this card's Power to your back-row cards here. "
            "(can't add to itself)",
        ),
        _entity(
            "CosmicGhostRider",
            "On Reveal: Remove the text from front-row enemy cards here.",
        ),
        _entity(
            "CrimsonBehemoth",
            "On Reveal: Steal all the Power of a front-row enemy card here.",
        ),
        _entity(
            "FinFangFoom",
            "On Reveal: Gain the Power of a front-row enemy card here.",
        ),
        _entity(
            "MoshPit",
            "End of Turn: Give front-row cards here +1 Power.",
            kind="location",
        ),
        _entity(
            "Prodigy",
            "On Reveal: If this is in the back row, copy the text of the card "
            "in front of it.",
        ),
        _entity(
            "Sandstorm",
            "On Reveal: Add 2 Rocks to your hand. Give them +1 Power for each "
            "of your front-Row characters.",
        ),
        _entity(
            "EnSabahNur",
            "Objective: Have a full front row at each location ➤ Transform "
            "into Apocalypse, Celestials' Chosen.",
        ),
        _entity(
            "ApocalypseCelestialsChosen",
            "On Reveal: Swap the lowest-Power character in your front row at "
            "any location with one from your deck.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["CaptainCarter"]["effects"][0]["statics"] == [
        {"op": "add_power_to_back_row_here", "exclude_self": True}
    ]
    assert by_id["CosmicGhostRider"]["effects"][0]["triggers"] == [
        {
            "event": "on_reveal",
            "effects": [{"op": "silence_first_front_enemy_cards_here", "count": 2}],
        }
    ]
    assert by_id["CrimsonBehemoth"]["effects"][0]["triggers"] == [
        {
            "event": "on_reveal",
            "effects": [{"op": "steal_all_power_from_random_front_enemy_here"}],
        }
    ]
    assert by_id["FinFangFoom"]["effects"][0]["triggers"] == [
        {
            "event": "on_reveal",
            "effects": [{"op": "gain_power_of_random_front_enemy_here"}],
        }
    ]
    assert by_id["MoshPit"]["effects"][0]["effects"] == [
        {"op": "location_end_turn_buff_front_row", "amount": 1}
    ]
    assert by_id["Prodigy"]["effects"][0]["triggers"] == [
        {
            "event": "on_reveal",
            "condition": {"op": "self_in_back_row"},
            "effects": [{"op": "copy_and_activate_card_in_front"}],
        }
    ]
    assert by_id["Sandstorm"]["effects"][0]["triggers"] == [
        {
            "event": "on_reveal",
            "effects": [
                {
                    "op": "add_rocks_buffed_per_front_characters",
                    "count": 2,
                    "amount": 1,
                }
            ],
        }
    ]
    assert by_id["EnSabahNur"]["effects"][0]["triggers"] == [
        {
            "event": "objective",
            "condition": {"op": "full_front_row_each_location"},
            "effects": [{"op": "morph_self_to_named", "card_def_id": "ApocalypseCelestialsChosen"}],
        }
    ]
    assert by_id["ApocalypseCelestialsChosen"]["effects"][0]["triggers"] == [
        {
            "event": "on_reveal",
            "effects": [{"op": "swap_lowest_front_row_card_with_deck"}],
        }
    ]
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_discard_destroy_and_opening_hand_templates():
    manifest = _manifest(
        _entity(
            "ColonelAmerica",
            "Ongoing: Your other cards here have +1 Power for each turn "
            "you've discarded a card.",
        ),
        _entity(
            "Fantomex",
            "Activate: If you've had cards discarded and destroyed, afflict "
            "front-row enemy cards at each location with -2 Power.",
        ),
        _entity(
            "MoiraX",
            "When Destroyed: Get a copy of your opening hand.",
        ),
        _entity(
            "TechnoOrganicVirusInfection",
            "Ongoing: +1 Power for each Techno-Organic Virus you've played. "
            "(+0)",
            kind="card_token",
        ),
        _entity(
            "CelestialBurialGround",
            "Discard a card. Replace it with one of the same Cost.",
            kind="location",
        ),
        _entity(
            "Tahiti",
            "When a card is discarded or destroyed, add a copy here.",
            kind="location",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["ColonelAmerica"]["effects"][0]["statics"] == [
        {
            "op": "buff_other_here_per_discard_turn",
            "amount": 1,
        }
    ]
    assert by_id["Fantomex"]["effects"][0]["triggers"] == [
        {
            "event": "activate",
            "condition": {"op": "owner_has_discarded_and_destroyed"},
            "effects": [
                {
                    "op": "afflict_front_row_enemies_all_locations",
                    "amount": -2,
                }
            ],
        }
    ]
    assert by_id["MoiraX"]["effects"][0]["triggers"] == [
        {
            "event": "on_destroyed",
            "effects": [{"op": "copy_opening_hand_to_hand"}],
        }
    ]
    assert by_id["TechnoOrganicVirusInfection"]["effects"][0]["statics"] == [
        {
            "op": "power_per_played_named_card",
            "card_def_id": "TechnoOrganicVirus",
            "amount": 1,
        }
    ]
    assert by_id["CelestialBurialGround"]["effects"][0]["effects"] == [
        {"op": "location_discard_replace_same_cost"}
    ]
    assert by_id["Tahiti"]["effects"][0]["effects"] == [
        {"op": "location_copy_zone_departures_here"}
    ]
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_sacred_timeline_template():
    entity = _manifest(
        _entity(
            "SacredTimeline",
            "First to fill this gets a copy of their opening hand.",
            kind="location",
        )
    )["entities"][0]

    assert entity["effects"][0]["effects"] == [
        {"op": "location_first_fill_copy_opening_hand"}
    ]
    assert entity["unresolved"] == []


def test_compiles_native_turn_history_and_vampire_templates():
    manifest = _manifest(
        _entity(
            "ShouLao",
            "On Reveal: Give the last character you played +2 Power for each "
            "turn you played 2 or more cards. (+0)",
        ),
        _entity(
            "StarlordMasterOfTheSun",
            "On Reveal: Next turn, you get +1 Energy for each turn you've "
            "ended with unspent Energy.",
        ),
        _entity(
            "VampireKillmonger",
            "End of Turn: If you spent all your Energy, get a Vampiric Spear.",
        ),
        _entity(
            "VampiricSpear",
            "On Reveal: Vampire Killmonger steals 2 Power from a character "
            "in your opponent's hand.",
            kind="card_token",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["ShouLao"]["effects"][0]["triggers"] == [
        {
            "event": "on_reveal",
            "effects": [
                {
                    "op": "buff_last_character_per_two_card_turn",
                    "amount": 2,
                }
            ],
        }
    ]
    assert by_id["StarlordMasterOfTheSun"]["effects"][0]["triggers"] == [
        {
            "event": "on_reveal",
            "effects": [
                {
                    "op": "gain_next_turn_energy_per_unspent_turn",
                    "amount": 1,
                }
            ],
        }
    ]
    assert by_id["VampireKillmonger"]["effects"][0]["triggers"] == [
        {
            "event": "end_of_turn",
            "condition": {"op": "owner_spent_all_energy"},
            "effects": [
                {
                    "op": "add_to_hand",
                    "card_def_id": "VampiricSpear",
                }
            ],
        }
    ]
    assert by_id["VampiricSpear"]["effects"][0]["triggers"] == [
        {
            "event": "on_reveal",
            "effects": [
                {
                    "op": "vampire_killmonger_steals_opponent_hand_power",
                    "amount": 2,
                }
            ],
        }
    ]
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_native_galacta_and_iron_patriot_templates():
    manifest = _manifest(
        _entity(
            "Galacta",
            "Each turn, the first card you play at another location reveals "
            "with +2 Power.",
        ),
        _entity(
            "IronPatriot",
            "On Reveal: Add a random 4-Cost or more card to your hand. If "
            "you’re winning here after next turn, give it -3 Cost.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["Galacta"]["effects"][0]["statics"] == [
        {
            "op": "galacta_buff_first_other_location",
            "amount": 2,
        }
    ]
    assert by_id["IronPatriot"]["effects"][0]["triggers"] == [
        {
            "event": "on_reveal",
            "effects": [
                {
                    "op": "add_random_min_cost_with_delayed_discount",
                    "min_cost": 4,
                    "cost_delta": -3,
                }
            ],
        }
    ]
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_version_58_15_arthur_family_templates():
    manifest = _manifest(
        _entity(
            "ArthurPendragon",
            "On Reveal: Pull Excalibur free to here.",
        ),
        _entity("Excalibur", "Ongoing: Your 4-Cost or more cards have +2 Power."),
        _entity(
            "CaptainBritain",
            "After you play a 4-Cost or more card, give it +1 Power and a card "
            "in your hand -1 Cost.",
        ),
        _entity(
            "TheGrandDesign",
            "Costs 1 less per created card played. On Reveal: Give one of your "
            "cards at each other location +5 Power.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["ArthurPendragon"]["effects"][0]["triggers"][0]["effects"] == [
        {"op": "add_to_self_location", "card_def_id": "Excalibur"}
    ]
    assert by_id["Excalibur"]["effects"][0]["statics"] == [
        {
            "op": "aura_filtered_cards",
            "owner": "your",
            "cost_min": 4,
            "amount": 2,
        }
    ]
    assert by_id["CaptainBritain"]["effects"][0]["triggers"][0] == {
        "event": "after_card_resolved",
        "condition": {
            "op": "event_card_owner_matches",
            "min_cost": 4,
        },
        "effects": [
            {"op": "modify_power", "target": "trigger_card", "amount": 1},
            {
                "op": "modify_cost",
                "target": "hand_random_positive_then_zero",
                "amount": -1,
            },
        ],
    }
    assert by_id["TheGrandDesign"]["effects"][0] == {
        "statics": [
            {"op": "cost_reduction_per_played_created", "amount": 1}
        ],
        "triggers": [
            {
                "event": "on_reveal",
                "effects": [
                    {
                        "op": "buff_random_card_at_each_other_location",
                        "amount": 5,
                    }
                ],
            }
        ],
    }
    assert all(entity["unresolved"] == [] for entity in by_id.values())


def test_compiles_global_increased_power_and_higher_cost_ongoing_templates():
    manifest = _manifest(
        _entity(
            "Lancelot",
            "Ongoing: Your cards with increased Power have +1 Power.",
        ),
        _entity(
            "Mordred",
            "Ongoing: +2 Power for each higher-Cost card here.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["Lancelot"]["effects"][0]["statics"] == [
        {
            "op": "aura_filtered_cards",
            "owner": "your",
            "increased_power": True,
            "amount": 1,
        }
    ]
    assert by_id["Mordred"]["effects"][0]["statics"] == [
        {"op": "per_higher_cost_card_here", "amount": 2}
    ]
    assert all(entity["unresolved"] == [] for entity in by_id.values())
