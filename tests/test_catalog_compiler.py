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
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["Death"]["effects"][0]["statics"][0]["op"] == "cost_reduction_per_destroyed"
    assert by_id["Miles"]["effects"][0]["statics"][0]["op"] == "cost_set_if_moved_last_turn"
    assert by_id["Stature"]["effects"][0]["statics"][0]["op"] == "cost_set_if_opponent_discarded"
    assert by_id["Sasquatch"]["effects"][0]["statics"][0]["op"] == "cost_reduction_per_played_last_turn"
    assert by_id["SheHulk"]["effects"][0]["statics"][0]["op"] == "cost_reduction_per_unspent_energy"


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
