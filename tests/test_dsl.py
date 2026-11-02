from snapbot.cards import default_registry
from snapbot.engine.effects import EFFECTS
from snapbot.engine.state import MatchState

KNOWN_TRIGGERS = {
    "game_start",
    "on_reveal",
    "after_you_play",
    "when_card_moved_here",
    "on_self_moved",
    "on_destroyed",
    "on_discarded",
    "end_of_turn",
    "when_any_card_moved",
    "when_card_played_here",
    "start_of_turn",
}

KNOWN_STATICS = {
    "conditional_power",
    "per_hand_card",
    "per_enemy_card_here",
    "per_other_card_here",
    "per_negative_power_card",
    "per_opponent_deck_card",
    "per_full_location",
    "per_destroyed_power",
    "per_destroyed_location",
    "aura_other_cards",
    "aura_other_cards_here",
    "aura_named_owner_cards",
    "aura_highest_power_cards",
    "repeat_on_reveal_here",
    "ignore_location_play_restrictions",
    "protect_cost_1_6",
    "cost_reduction_per_destroyed",
    "cost_set_if_moved_last_turn",
    "cost_set_if_opponent_discarded",
    "cost_reduction_per_played_last_turn",
    "cost_reduction_per_unspent_energy",
    "aura_ongoing_cards_here",
    "aura_location_right",
    "double_location_power",
    "doubles_ongoing_here",
    "protect_destroy_here",
    "immovable",
    "block_on_reveal_here",
    "lock_location_here",
    "self_cannot_be_destroyed",
    "moveable",
    "per_card_move",
    "prevent_cost_increase",
    "prevent_cost_reduction",
}

KNOWN_CONDITIONS = {
    "always",
    "side_full_here",
    "only_card_here",
    "enemy_cards_here_at_least",
    "hand_size_at_most",
    "is_middle_location",
    "opponent_played_here_this_turn",
    "played_here_this_turn",
    "next_turn_played_here",
}

KNOWN_LOCATION_EFFECTS = {
    "location_power_aura",
    "location_protect_destroy",
    "location_block_play",
    "location_block_play_on_turn",
    "location_block_play_after_turn",
    "location_extra_turn",
    "location_least_power_wins",
    "location_end_turn_power",
    "location_cost_delta",
    "location_doubles_ongoing",
    "location_reveal_energy",
    "location_reveal_draw",
    "location_add_to_each",
    "location_destroy_played_here",
    "location_discard_each",
    "location_end_game_after_turn",
    "location_draw_one_cost",
    "location_transform_turn",
    "location_ongoing_disabled",
    "location_capacity",
    "location_block_cost_le",
    "location_block_cost_ge",
    "location_block_cost_eq",
    "location_only_cost_eq",
    "location_block_if_winning",
    "location_block_on_reveal",
    "location_disable_discard",
    "location_scheduled_effect",
    "location_when_card_played_here",
}


def _check_condition(condition):
    if not condition:
        return
    assert condition["op"] in KNOWN_CONDITIONS, condition


def test_cards_load():
    registry = default_registry()
    assert len(registry.cards) >= 50
    assert len(registry.locations) >= 20
    assert registry.card("Hulk").power == 12
    assert registry.card("hulk").cost == 6
    assert registry.card("Ant Man").card_def_id == "AntMan"


def test_every_effect_op_is_implemented():
    registry = default_registry()
    for card in registry.cards.values():
        for trigger in card.triggers:
            assert trigger["event"] in KNOWN_TRIGGERS, (card.card_def_id, trigger)
            _check_condition(trigger.get("condition"))
            for effect in trigger.get("effects", ()):
                assert effect["op"] in EFFECTS, (card.card_def_id, effect)
        for static in card.statics:
            assert static["op"] in KNOWN_STATICS, (card.card_def_id, static)
            _check_condition(static.get("condition"))


def test_every_location_effect_is_implemented():
    registry = default_registry()
    for location in registry.locations.values():
        for effect in location.effects:
            assert effect["op"] in KNOWN_LOCATION_EFFECTS, (location.def_id, effect)


def test_state_condition_ops_are_known():
    state = MatchState()
    for op in ("side_full_here", "only_card_here", "is_middle_location"):
        state._condition({"op": op}, eid=_first_card(state))


def _first_card(state: MatchState) -> int:
    eid = state.new_card("Hulk", 0, "board", location=0)
    state.players[0].lanes[0].append(eid)
    state.cards[eid].revealed = True
    return eid
