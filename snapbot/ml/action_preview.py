"""Counterfactual action previews shared by training and live inference.

The preview engine is deliberately rules-light and pure Python.  It does not
choose actions or add rewards.  It exposes observable consequences that are
otherwise difficult for PPO to infer from delayed terminal Cube rewards:

* whether a pull/placement effect has room after the played card;
* whether the current play prevents an already staged friendly effect;
* how many deterministic end-of-turn terrain gains remain this game;
* whether occupying now forfeits an empty-lane income or completes a
  full-lane income, so early and late plays have opposite signed timing value.
* how a placement changes the three-lane scoreboard relative to the opponent's
  visible power allocation, including lane flips and the second-lane margin.

Only effects whose spatial outcome is determined by the visible observation
are reported as exact.  Random or conditional outcomes set uncertainty instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import blake2b
import json
from typing import Any, Mapping, Sequence

import numpy as np

from snapbot.cards import (
    CardSpec,
    Registry,
    default_registry,
    location_lane_capacity,
)
from snapbot.engine.state import BOARD_LOCATIONS, LANE_CAPACITY
from snapbot.ml.actions import CANDIDATE_COUNT, HAND_SLOTS, LOCATIONS


EXACT_BOARD_PLACEMENT_OPS = frozenset(
    {
        "add_to_self_location",
        "copy_source_here",
        "create_tokens_here",
        "fill_here_with_copies",
        "play_deck_top_here",
        "play_random_cost_hand_to_other_locations",
        "play_random_hand_card_here",
        "put_random_hand_card_here",
    }
)

BOARD_PLACEMENT_EFFECT_OPS = EXACT_BOARD_PLACEMENT_OPS | frozenset(
    {
        "add_card_from_each_hand",
        "add_copy_to_old_location",
        "add_copy_to_other_locations",
        "add_drone_here_with_named_card_power",
        "add_named_to_location",
        "add_named_to_losing_side",
        "add_named_to_winning_side",
        "add_random_card_each_side_here",
        "add_random_character_to_each_location",
        "add_random_main_card_from_deck_here_hidden",
        "add_random_min_cost_each_side",
        "add_to_another_location",
        "add_to_other_locations",
        "add_to_random_location",
        "add_zero_power_copy_from_each_hand",
        "askanison_spawn_one_cost_card_at_another_location",
        "banish_to_resurrect_highest_here",
        "copy_source_exact_other_location",
        "copy_source_other_location",
        "destroy_other_here_copy_other_locations",
        "jump_from_deck_to_lowest_power_location",
        "jump_to_lowest_power_location",
        "leader_copy_highest_power_played_this_turn",
        "location_add_to_each",
        "location_pull_enemy_card_on_next_play_here",
        "location_pull_play_cost_in",
        "location_reveal_add_guardian_each_player",
        "location_reveal_add_named_here_and_hand",
        "location_reveal_add_random_activate_here_each_player",
        "location_reveal_fill_each_side",
        "merge_lowest_cost_other_into_self_and_copy",
        "mysterio_add_illusion",
        "pull_lowest_power_opponent_hand_here",
        "put_created_card_from_hand_here",
        "put_random_hand_card_into_old_location",
        "recruit_lowest_cost_opponent_deck_here",
        "resurrect_all_destroyed_random_locations",
        "resurrect_destroyed_last_turn_here",
        "resurrect_discarded_by_cost",
        "resurrect_discarded_character_other_location_set_base_power",
        "resurrect_highest_enemy_graveyard_here",
        "resurrect_owner_destroyed_cards_from_location_or_deck_here",
        "resurrect_random_destroyed_here_buffed",
        "resurrect_random_discard_here",
        "resurrect_random_three_cost_here",
        "return_and_buff_self_and_random_play",
        "run_from_hand_to_random_location",
        "techno_organic_infect_and_copy",
        "zombie_black_cat_discard_another_and_jump_to_fewest",
    }
)

COPY_CAPACITY_EFFECT_OPS = frozenset(
    {
        "copy_and_activate_card_in_front",
        "copy_bottom_enemy_deck_text",
        "copy_deck_top_text",
        "copy_highest_cost_on_reveal_and_ongoing",
        "copy_random_on_reveal_here_text",
        "copy_random_six_cost_text",
        "copy_text_from_deck_by_unspent_energy",
        "copy_text_last_played_on_reveal",
        "copy_text_random_on_reveal_hand",
        "copy_text_same_location_revealed_this_turn",
    }
)

HAND_OR_DECK_ONLY_EFFECT_OPS = frozenset(
    {
        "add_distinct_random_tokens_to_hand",
        "add_ebony_blade_from_discarded_card",
        "add_extremely_random_skill",
        "add_guardians_to_hand",
        "add_named_cards_to_hand",
        "add_random_character_to_hand",
        "add_random_incantation",
        "add_random_main_card_to_hand_adjusted",
        "add_random_min_cost_with_delayed_discount",
        "add_rocks_buffed_per_front_characters",
        "add_to_deck",
        "add_to_hand",
        "add_to_opponent_hand",
        "add_trigger_card_power_to_owner_deck_top",
        "add_zero_cost_copies",
        "arishem_add_twelve_cards",
        "buff_owner_card_and_put_in_hand_if_not_in_play",
        "clea_add_flames",
        "copy_hand",
        "copy_last_played_to_hand",
        "copy_leftmost_hand_adjust",
        "copy_lowest_cost_opponent_hand",
        "copy_opening_hand_to_hand",
        "copy_other_revealed_here_to_hand",
        "copy_random_deck_to_hand_set",
        "copy_random_ongoing_text_to_other_characters_here",
        "copy_source_to_hand",
        "copy_source_to_opponent_hand",
        "discard_leftmost_and_add_same_cost",
        "fill_hand_random",
        "first_fill_add_random_card_cost_zero",
        "gladiator_add_random_enemy_deck_card",
        "location_add_random_card_each_hand",
        "location_add_random_cost_each_hand",
        "location_add_random_high_power_card_each_hand",
        "location_first_fill_copy_opening_hand",
        "location_reveal_add_named_to_hand_each_player",
        "mole_man_banish_top_and_create_rocks",
        "prowler_add_thief_tools",
        "shang_chi_add_ten_rings",
        "sub_mariner_add_one_cost",
    }
)

LOCATION_EFFECT_SIGNATURE_BUCKETS = 128

_FEATURE_NAMES = (
    "current_free_slots",
    "free_slots_after_candidate",
    "projected_free_slots_end_turn",
    "deck_available",
    "hand_after_payment",
    "required_total_slots",
    "predicted_successful_deploys",
    "predicted_empty_deploys",
    "pending_deploys_now",
    "pending_deploys_with_candidate",
    "pending_deploy_delta",
    "blocks_pending_deploy",
    "min_other_free_slots",
    "other_regions_with_space",
    "eligible_remaining_hand",
    "predicted_other_region_deploys",
    "preview_uncertain",
    "terrain_per_tick_candidate",
    "terrain_per_tick_existing",
    "remaining_terrain_ticks",
    "cumulative_terrain_candidate",
    "cumulative_terrain_existing",
    "delay_terrain_loss",
    "immediate_power_delta",
    "power_share_fanout",
    "power_share_total_delta",
    "power_share_other_lanes_delta",
    "power_share_source",
    "target_opponent_lane_power",
    "target_opponent_power_share",
    "target_opponent_power_vs_other_max",
    "target_opponent_card_count",
    "target_own_lane_power_before",
    "target_own_lane_power_after",
    "target_lane_advantage_before",
    "target_lane_advantage_after",
    "target_lane_advantage_delta",
    "target_lane_result_before",
    "target_lane_result_after",
    "target_lane_result_delta",
    "winning_lanes_before",
    "winning_lanes_after",
    "winning_lanes_delta",
    "second_weakest_lane_advantage_before",
    "second_weakest_lane_advantage_after",
    "second_weakest_lane_advantage_delta",
    "target_own_power_share_before",
    "target_own_power_share_after",
    "target_own_power_share_delta",
    "target_own_card_count",
    "lane_allocation_uncertain",
    "scheduled_removal_present",
    "scheduled_removal_hits_candidate",
    "scheduled_removal_friendly_count",
    "scheduled_removal_friendly_power",
    "same_lane_deck_pull_expected_power",
    "same_lane_deck_pull_high_power_fraction",
    "same_lane_hand_pull_expected_power",
    "same_lane_hand_pull_best_power",
    "target_opponent_front_row_count",
    "target_opponent_front_row_ability_count",
    "target_opponent_front_row_cost_sum",
    "target_opponent_front_row_power_sum",
    "target_opponent_front_row_best_cost",
    "target_opponent_front_row_best_power",
    "silence_enemy_front_targets",
    "silence_enemy_front_ability_targets",
    "silence_enemy_front_cost_value",
    "silence_enemy_front_power_value",
) + tuple(
    f"location_effect_signature_{index:03d}"
    for index in range(LOCATION_EFFECT_SIGNATURE_BUCKETS)
)
ACTION_PREVIEW_FEATURES = len(_FEATURE_NAMES)
_FEATURE_INDEX = {
    name: index for index, name in enumerate(_FEATURE_NAMES)
}


def action_preview_feature(name: str) -> int:
    """Return the stable column index for a named preview feature."""

    return _FEATURE_INDEX[name]


@dataclass
class _PreviewCard:
    uid: int
    def_id: str
    location: int
    cost: int
    power: int
    revealed: bool
    slot_index: int


@dataclass
class _PreviewState:
    lanes: list[list[_PreviewCard]]
    hand: list[Mapping[str, Any]]
    deck_count: int
    locations: list[Mapping[str, Any]]
    registry: Registry
    turn: int
    total_turns: int
    uncertain: bool = False

    def capacity(self, location: int) -> int:
        if not 0 <= location < len(self.lanes):
            return 0
        row = (
            self.locations[location]
            if location < len(self.locations)
            else {}
        )
        return location_lane_capacity(
            self.registry,
            str(row.get("def_id", "")),
            default=LANE_CAPACITY,
        )

    def free_slots(self, location: int) -> int:
        if not 0 <= location < len(self.lanes):
            return 0
        return max(0, self.capacity(location) - len(self.lanes[location]))

    def find(self, uid: int) -> tuple[int, int] | None:
        for location, lane in enumerate(self.lanes):
            for index, card in enumerate(lane):
                if card.uid == uid:
                    return location, index
        return None

    def reindex(self) -> None:
        for lane in self.lanes:
            for index, card in enumerate(lane):
                card.slot_index = index

    def move_card(self, uid: int, destination: int) -> bool:
        found = self.find(uid)
        if found is None:
            return False
        if not 0 <= destination < len(self.lanes):
            return False
        source, _index = found
        if source == destination:
            return False
        if len(self.lanes[destination]) >= LANE_CAPACITY:
            return False
        card = self.lanes[source].pop(_index)
        card.location = destination
        self.lanes[destination].append(card)
        self.reindex()
        return True

    def remove(self, uid: int, *, to_hand: bool = False) -> bool:
        found = self.find(uid)
        if found is None:
            return False
        location, index = found
        self.lanes[location].pop(index)
        self.reindex()
        if to_hand and len(self.hand) < 7:
            self.hand.append({"uid": uid})
        return True


@dataclass
class _DeploySummary:
    success: int = 0
    empty: int = 0
    other_success: int = 0


@dataclass
class _Simulation:
    state: _PreviewState
    summaries: dict[int, _DeploySummary]
    immediate_power: dict[int, float]
    candidate_uid: int | None

    def total_deploys(
        self,
        *,
        exclude: int | None = None,
    ) -> int:
        return sum(
            summary.success
            for uid, summary in self.summaries.items()
            if exclude is None or uid != exclude
        )


def _uid(card: Mapping[str, Any], fallback: int) -> int:
    value = card.get("eid")
    try:
        return int(value)
    except (TypeError, ValueError):
        return fallback


def _copy_cards(
    observation: Mapping[str, Any],
    *,
    registry: Registry | None = None,
) -> tuple[list[list[_PreviewCard]], list[Mapping[str, Any]]]:
    board = observation.get("board") or [[], []]  # type: ignore[assignment]
    own_lanes = (
        list(board[0])
        if isinstance(board, Sequence)
        and len(board) > 0
        and isinstance(board[0], Sequence)
        else [[], [], []]
    )
    lanes: list[list[_PreviewCard]] = []
    fallback = -1
    for lane in own_lanes[:BOARD_LOCATIONS]:
        copied: list[_PreviewCard] = []
        for index, raw in enumerate(lane[:LANE_CAPACITY]):
            if not isinstance(raw, Mapping):
                continue
            fallback -= 1
            def_id = str(raw.get("def_id", ""))
            raw_cost = raw.get(
                "declared_cost",
                raw.get("cost", raw.get("initial_cost")),
            )
            if raw_cost is None and registry is not None:
                spec = registry.try_card(def_id)
                raw_cost = spec.cost if spec is not None else 0
            copied.append(
                _PreviewCard(
                    uid=_uid(raw, fallback),
                    def_id=def_id,
                    location=len(lanes),
                    cost=int(raw_cost or 0),
                    power=int(raw.get("power", 0) or 0),
                    revealed=bool(raw.get("revealed", True)),
                    slot_index=int(raw.get("slot_index", index) or index),
                )
            )
        lanes.append(copied)
    while len(lanes) < BOARD_LOCATIONS:
        lanes.append([])
    hand = [
        card
        for card in observation.get("hand", ())
        if isinstance(card, Mapping)
    ]
    return lanes, hand


def _location_rows(observation: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [
        row
        for row in observation.get("locations", ())
        if isinstance(row, Mapping)
    ]


def _location_spec(
    state: _PreviewState,
    location: int,
) -> Any | None:
    if not 0 <= location < len(state.locations):
        return None
    row = state.locations[location]
    if not bool(row.get("revealed", True)):
        return None
    return state.registry.try_location(str(row.get("def_id", "")))


def _canonical_effect_items(
    effects: Sequence[Mapping[str, Any]] | None,
) -> list[str]:
    items: list[str] = []
    for effect in effects or ():
        if not isinstance(effect, Mapping):
            continue
        items.append(
            json.dumps(
                effect,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        )
        nested = effect.get("effects")
        if isinstance(nested, Sequence) and not isinstance(
            nested, (str, bytes)
        ):
            items.extend(
                _canonical_effect_items(
                    [item for item in nested if isinstance(item, Mapping)]
                )
            )
    return items


def location_effect_signature(
    registry: Registry,
    def_id: str,
) -> np.ndarray:
    """Hash every compiled location effect into a stable sparse signature."""

    signature = np.zeros(
        LOCATION_EFFECT_SIGNATURE_BUCKETS,
        dtype=np.float32,
    )
    spec = registry.try_location(def_id) if def_id else None
    if spec is None:
        return signature
    for item in _canonical_effect_items(spec.effects):
        digest = blake2b(item.encode("utf-8"), digest_size=8).digest()
        for offset in (0, 4):
            bucket = int.from_bytes(
                digest[offset : offset + 4],
                "big",
            ) % LOCATION_EFFECT_SIGNATURE_BUCKETS
            signature[bucket] = min(1.0, signature[bucket] + 0.25)
    return signature


def _scheduled_removal_preview(
    state: _PreviewState,
    location: int,
    *,
    candidate_uid: int | None,
) -> tuple[float, float, float, float, bool]:
    spec = _location_spec(state, location)
    if spec is None:
        return 0.0, 0.0, 0.0, 0.0, False

    exact_rules: list[str] = []
    uncertain = False
    for effect in spec.effects:
        if str(effect.get("op", "")) != "location_scheduled_effect":
            continue
        try:
            trigger_turn = int(effect.get("turn", 0) or 0)
        except (TypeError, ValueError):
            trigger_turn = 0
        if trigger_turn < state.turn:
            continue
        nested = [
            item
            for item in effect.get("effects", ())
            if isinstance(item, Mapping)
        ]
        ops = [str(item.get("op", "")) for item in nested]
        matched = [
            op
            for op in ops
            if op
            in {
                "destroy_all_but_highest_cost_here",
                "destroy_all_here",
            }
        ]
        if matched:
            exact_rules.extend(matched)
        elif _effect_can_change_capacity(nested):
            uncertain = True

    if not exact_rules:
        return 0.0, 0.0, 0.0, 0.0, uncertain

    lane = list(state.lanes[location])
    if not lane:
        return 1.0, 0.0, 0.0, 0.0, uncertain

    destroyed: list[_PreviewCard] = []
    for rule in exact_rules:
        if rule == "destroy_all_here":
            destroyed = list(lane)
            break
        if rule == "destroy_all_but_highest_cost_here":
            highest = max(card.cost for card in lane)
            destroyed.extend(card for card in lane if card.cost < highest)

    destroyed_by_uid = {card.uid: card for card in destroyed}
    hits_candidate = float(
        candidate_uid is not None and candidate_uid in destroyed_by_uid
    )
    destroyed_count = len(destroyed_by_uid) / LANE_CAPACITY
    destroyed_power = (
        sum(max(0, card.power) for card in destroyed_by_uid.values()) / 20.0
    )
    return 1.0, hits_candidate, destroyed_count, destroyed_power, uncertain


def _op_may_change_board_capacity(op: str) -> bool:
    if op in HAND_OR_DECK_ONLY_EFFECT_OPS:
        return False
    if op in BOARD_PLACEMENT_EFFECT_OPS or op in COPY_CAPACITY_EFFECT_OPS:
        return True
    if op.startswith(
        (
            "add_",
            "conjure_",
            "copy_",
            "create_",
            "deploy_",
            "fill_",
            "generate_",
            "jump_",
            "place_",
            "play_",
            "pull_",
            "put_",
            "recruit_",
            "resurrect_",
            "spawn_",
            "summon_",
        )
    ):
        return True
    return op in {
        "move",
        "destroy",
        "return_to_hand",
        "draw",
        "banish_top_deck",
        "banish_top_deck_reward",
    } or any(
        token in op
        for token in ("move", "destroy", "return", "switch", "banish")
    )


def _effect_can_change_capacity(effects: Sequence[Mapping[str, Any]]) -> bool:
    for effect in effects:
        op = str(effect.get("op", ""))
        if _op_may_change_board_capacity(op):
            return True
        nested = effect.get("effects")
        if isinstance(nested, Sequence) and not isinstance(nested, (str, bytes)):
            if _effect_can_change_capacity(
                [item for item in nested if isinstance(item, Mapping)]
            ):
                return True
    return False


def _unconditional_on_reveal_effects(
    spec: CardSpec | None,
    *,
    here: bool = True,
) -> list[Mapping[str, Any]]:
    if spec is None:
        return []
    effects: list[Mapping[str, Any]] = []
    for trigger in spec.triggers:
        if str(trigger.get("event", "")) != "on_reveal":
            continue
        if trigger.get("condition"):
            continue
        parameters = trigger.get("params") or {}
        if (
            isinstance(parameters, Mapping)
            and parameters.get("here_only")
            and not here
        ):
            continue
        effects.extend(
            effect
            for effect in trigger.get("effects", ())
            if isinstance(effect, Mapping)
        )
    return effects


def _summary(
    summaries: dict[int, _DeploySummary],
    uid: int,
) -> _DeploySummary:
    return summaries.setdefault(uid, _DeploySummary())


def _append_pulled_card(
    state: _PreviewState,
    location: int,
    *,
    def_id: str = "",
    cost: int = 0,
) -> None:
    uid = -(100_000 + sum(len(lane) for lane in state.lanes) + len(state.hand))
    state.lanes[location].append(
        _PreviewCard(
            uid=uid,
            def_id=def_id,
            location=location,
            cost=cost,
            power=0,
            revealed=True,
            slot_index=len(state.lanes[location]),
        )
    )
    state.reindex()


def _self_target(effect: Mapping[str, Any]) -> bool:
    target = str(effect.get("target", "self"))
    return target in {"self", "trigger_card"}


def _destination_for_move(
    card: _PreviewCard,
    effect: Mapping[str, Any],
) -> int | None:
    raw = effect.get("location")
    if raw == "middle":
        return 1
    if isinstance(raw, int):
        return raw
    if "direction" in effect:
        try:
            return card.location + int(effect.get("direction", 0))
        except (TypeError, ValueError):
            return None
    return None


def _mark_uncertain_capacity_effect(
    state: _PreviewState,
    effect: Mapping[str, Any],
) -> None:
    if not _effect_can_change_capacity([effect]):
        return
    op = str(effect.get("op", ""))
    if op in EXACT_BOARD_PLACEMENT_OPS or op == (
        "copy_highest_cost_on_reveal_and_ongoing"
    ):
        return
    if op == "play_random_cost_hand_to_other_locations":
        return

    if op == "draw":
        return
    if op in {"banish_top_deck_reward", "banish_top_deck"}:
        return
    if op == "move" and _self_target(effect):
        return
    if op == "destroy" and _self_target(effect):
        return
    if op == "return_to_hand" and _self_target(effect):
        return
    if op == "banish" and _self_target(effect):
        return
    if op == "banish_to_resurrect_highest_here":
        # The source leaves its slot during resolution, but whether a
        # destroyed card replaces it depends on the private graveyard.
        state.uncertain = True
        return
    state.uncertain = True


def _copied_on_reveal_effects(
    state: _PreviewState,
    *,
    source_uid: int | None,
) -> tuple[list[Mapping[str, Any]], bool]:
    candidates: list[tuple[_PreviewCard, CardSpec]] = []
    for lane in state.lanes:
        for card in lane:
            if card.uid == source_uid or not card.revealed:
                continue
            spec = state.registry.try_card(card.def_id)
            if spec is None or _card_has_no_ability(spec):
                continue
            if not any(
                str(trigger.get("event", "")) == "on_reveal"
                for trigger in spec.triggers
            ):
                continue
            candidates.append((card, spec))
    if not candidates:
        return [], False

    highest = max(spec.cost for _card, spec in candidates)
    highest_candidates = [
        (card, spec)
        for card, spec in candidates
        if spec.cost == highest
    ]
    effect_sets = [
        _unconditional_on_reveal_effects(spec)
        for _card, spec in highest_candidates
    ]
    first = effect_sets[0]
    if any(effects != first for effects in effect_sets[1:]):
        return [], True
    return list(first), False


def _apply_effect(
    state: _PreviewState,
    source: _PreviewCard,
    effect: Mapping[str, Any],
    summaries: dict[int, _DeploySummary],
    immediate_power: dict[int, float],
) -> None:
    op = str(effect.get("op", ""))
    summary = _summary(summaries, source.uid)
    if op == "copy_highest_cost_on_reveal_and_ongoing":
        copied, uncertain = _copied_on_reveal_effects(
            state,
            source_uid=source.uid,
        )
        if uncertain:
            state.uncertain = True
        for copied_effect in copied:
            if str(copied_effect.get("op", "")) == (
                "copy_highest_cost_on_reveal_and_ongoing"
            ):
                state.uncertain = True
                continue
            _apply_effect(
                state,
                source,
                copied_effect,
                summaries,
                immediate_power,
            )
        return

    if op == "play_deck_top_here":
        if state.deck_count <= 0:
            return
        location = source.location
        if state.free_slots(location) <= 0:
            summary.empty += 1
            return
        state.deck_count -= 1
        _append_pulled_card(state, location)
        summary.success += 1
        return

    if op in {"play_random_hand_card_here", "put_random_hand_card_here"}:
        if not state.hand:
            return
        location = source.location
        if state.free_slots(location) <= 0:
            summary.empty += 1
            return
        chosen = state.hand.pop(0)
        _append_pulled_card(
            state,
            location,
            def_id=str(chosen.get("def_id", "")),
            cost=int(chosen.get("cost", 0) or 0),
        )
        summary.success += 1
        return

    if op == "add_to_self_location":
        location = source.location
        if state.free_slots(location) <= 0:
            summary.empty += 1
            return
        _append_pulled_card(
            state,
            location,
            def_id=str(effect.get("card_def_id", "")),
        )
        summary.success += 1
        return

    if op == "create_tokens_here":
        if str(effect.get("owner", "self")) == "opponent":
            return
        location = source.location
        try:
            count = max(0, int(effect.get("count", 1)))
        except (TypeError, ValueError):
            count = 1
        if count == 0:
            return
        created = min(count, state.free_slots(location))
        for _ in range(created):
            _append_pulled_card(
                state,
                location,
                def_id=str(effect.get("card_def_id", "")),
            )
        summary.success += created
        summary.empty += count - created
        return

    if op in {"copy_source_here", "fill_here_with_copies"}:
        location = source.location
        available = state.free_slots(location)
        created = (
            available
            if op == "fill_here_with_copies"
            else min(1, available)
        )
        for _ in range(created):
            _append_pulled_card(
                state,
                location,
                def_id=source.def_id,
                cost=source.cost,
            )
        summary.success += created
        if op == "copy_source_here" and created == 0:
            summary.empty += 1
        return

    if op == "play_random_cost_hand_to_other_locations":
        costs = {int(value) for value in effect.get("costs", ())}
        for location in range(len(state.lanes)):
            if location == source.location:
                continue
            if state.free_slots(location) <= 0:
                continue
            candidates = [
                (index, card)
                for index, card in enumerate(state.hand)
                if int(
                    card.get(
                        "initial_cost",
                        card.get("declared_cost", card.get("cost", 0)),
                    )
                    or 0
                )
                in costs
            ]
            if not candidates:
                break
            index, chosen = candidates[0]
            state.hand.pop(index)
            _append_pulled_card(
                state,
                location,
                def_id=str(chosen.get("def_id", "")),
                cost=int(chosen.get("cost", 0) or 0),
            )
            summary.success += 1
            summary.other_success += 1
        return

    if op == "draw":
        recipient = str(effect.get("recipient", "self"))
        if recipient == "opponent":
            return
        count = max(0, int(effect.get("count", 1) or 1))
        drawn = min(count, state.deck_count)
        state.deck_count -= drawn
        for _ in range(drawn):
            if len(state.hand) < 7:
                state.hand.append({"def_id": "", "cost": 0})
        return

    if op in {"banish_top_deck_reward", "banish_top_deck"}:
        if state.deck_count > 0:
            state.deck_count -= 1
        return

    if op == "move" and _self_target(effect):
        destination = _destination_for_move(source, effect)
        if destination is not None and 0 <= destination < len(state.lanes):
            state.move_card(source.uid, destination)
        return

    if op == "destroy" and _self_target(effect):
        state.remove(source.uid)
        return

    if op == "return_to_hand" and _self_target(effect):
        state.remove(source.uid, to_hand=True)
        return

    if op == "banish" and _self_target(effect):
        state.remove(source.uid)
        return

    if op == "banish_to_resurrect_highest_here":
        # Occupancy is certain until this effect resolves. Afterwards the
        # skill itself is gone; an optional resurrected replacement is
        # uncertain because the destroyed pool is not in the observation.
        state.remove(source.uid)
        state.uncertain = True
        return

    if op == "modify_power" and _self_target(effect):
        immediate_power[source.uid] = (
            immediate_power.get(source.uid, 0.0)
            + float(effect.get("amount", 0) or 0)
        )
        return

    if op == "set_power" and _self_target(effect):
        spec = state.registry.try_card(source.def_id)
        base = float(spec.power if spec else source.power)
        target = float(effect.get("amount", base) or 0.0)
        immediate_power[source.uid] = (
            immediate_power.get(source.uid, 0.0) + target - source.power
        )
        return

    if op == "multiply_power" and _self_target(effect):
        multiplier = float(effect.get("amount", 2) or 2)
        spec = state.registry.try_card(source.def_id)
        current = float(spec.power if spec else source.power) + immediate_power.get(
            source.uid, 0.0
        )
        immediate_power[source.uid] = (
            immediate_power.get(source.uid, 0.0)
            + current * multiplier
            - current
        )
        return

    if op == "buff_random_card_at_each_full_location":
        full_lanes = sum(
            len(lane) >= LANE_CAPACITY for lane in state.lanes
        )
        immediate_power[source.uid] = (
            immediate_power.get(source.uid, 0.0)
            + float(effect.get("amount", 0) or 0) * full_lanes
        )
        return

    if op.startswith("return_") and _self_target(effect):
        state.remove(source.uid, to_hand=True)
        return

    _mark_uncertain_capacity_effect(state, effect)


def _apply_effects(
    state: _PreviewState,
    source: _PreviewCard,
    effects: Sequence[Mapping[str, Any]],
    summaries: dict[int, _DeploySummary],
    immediate_power: dict[int, float],
) -> None:
    for effect in effects:
        if not isinstance(effect, Mapping):
            continue
        nested = effect.get("effects")
        if isinstance(nested, Sequence) and not isinstance(nested, (str, bytes)):
            if effect.get("condition"):
                if _effect_can_change_capacity(
                    [item for item in nested if isinstance(item, Mapping)]
                ):
                    state.uncertain = True
                continue
            _apply_effects(
                state,
                source,
                [item for item in nested if isinstance(item, Mapping)],
                summaries,
                immediate_power,
            )
            continue
        _apply_effect(
            state,
            source,
            effect,
            summaries,
            immediate_power,
        )


def _mark_unmodeled_trigger_uncertainty(
    state: _PreviewState,
    spec: CardSpec | None,
) -> None:
    if spec is None:
        return
    for trigger in spec.triggers:
        effects = [
            effect
            for effect in trigger.get("effects", ())
            if isinstance(effect, Mapping)
        ]
        if trigger.get("condition") and _effect_can_change_capacity(effects):
            state.uncertain = True
        parameters = trigger.get("params") or {}
        if (
            isinstance(parameters, Mapping)
            and parameters.get("here_only")
            and str(trigger.get("event", "")) in {"on_reveal", "after_you_play"}
        ):
            # A here-only trigger is exact later when the card is at the
            # relevant location; this helper only marks unsupported outcomes.
            continue
        for effect in effects:
            _mark_uncertain_capacity_effect(state, effect)


def _apply_immediate_play(
    state: _PreviewState,
    card: _PreviewCard,
    summaries: dict[int, _DeploySummary],
    immediate_power: dict[int, float],
) -> None:
    spec = state.registry.try_card(card.def_id)
    _mark_unmodeled_trigger_uncertainty(state, spec)
    if spec is not None:
        for trigger in spec.triggers:
            if str(trigger.get("event", "")) not in {
                "after_you_play",
                "when_card_played_here",
            }:
                continue
            if trigger.get("condition"):
                effects = [
                    effect
                    for effect in trigger.get("effects", ())
                    if isinstance(effect, Mapping)
                ]
                if _effect_can_change_capacity(effects):
                    state.uncertain = True
                continue
            _apply_effects(
                state,
                card,
                [
                    effect
                    for effect in trigger.get("effects", ())
                    if isinstance(effect, Mapping)
                ],
                summaries,
                immediate_power,
            )

    original_location = card.location
    location_spec = _location_spec(state, original_location)
    if location_spec is not None:
        for effect in location_spec.effects:
            if str(effect.get("op", "")) != "location_when_card_played_here":
                continue
            nested = [
                item
                for item in effect.get("effects", ())
                if isinstance(item, Mapping)
            ]
            _apply_effects(
                state,
                card,
                nested,
                summaries,
                immediate_power,
            )

    # Asteroid M-style pull happens immediately after placement and before the
    # original location's destroy-on-play rule.
    for location in range(len(state.lanes)):
        if location == original_location:
            continue
        target_spec = _location_spec(state, location)
        if target_spec is None:
            continue
        pull = next(
            (
                effect
                for effect in target_spec.effects
                if str(effect.get("op", ""))
                == "location_pull_play_cost_in"
            ),
            None,
        )
        if pull is None:
            continue
        costs = {int(value) for value in pull.get("costs", ())}
        if card.cost in costs and state.free_slots(location) > 0:
            state.move_card(card.uid, location)
            break

    if location_spec is not None:
        for effect in location_spec.effects:
            op = str(effect.get("op", ""))
            if op == "location_destroy_played_here":
                state.remove(card.uid)
            elif op == "location_chance_destroy_played_here":
                state.uncertain = True


def _resolve_card(
    state: _PreviewState,
    card: _PreviewCard,
    summaries: dict[int, _DeploySummary],
    immediate_power: dict[int, float],
) -> None:
    if state.find(card.uid) is None:
        return
    card.revealed = True
    spec = state.registry.try_card(card.def_id)
    if spec is None:
        return
    location_spec = _location_spec(state, card.location)
    repeats = 1
    if location_spec is not None and any(
        str(effect.get("op", "")) == "location_repeat_on_reveal"
        for effect in location_spec.effects
    ):
        repeats += 1
    for _ in range(repeats):
        for trigger in spec.triggers:
            if str(trigger.get("event", "")) != "on_reveal":
                continue
            effects = [
                effect
                for effect in trigger.get("effects", ())
                if isinstance(effect, Mapping)
            ]
            if trigger.get("condition"):
                if _effect_can_change_capacity(effects):
                    state.uncertain = True
                continue
            _apply_effects(
                state,
                card,
                effects,
                summaries,
                immediate_power,
            )
    for trigger in spec.triggers:
        if str(trigger.get("event", "")) != "after_card_resolved":
            continue
        effects = [
            effect
            for effect in trigger.get("effects", ())
            if isinstance(effect, Mapping)
        ]
        if trigger.get("condition"):
            if _effect_can_change_capacity(effects):
                state.uncertain = True
            continue
        _apply_effects(
            state,
            card,
            effects,
            summaries,
            immediate_power,
        )


def _staged_cards(
    observation: Mapping[str, Any],
    lanes: list[list[_PreviewCard]],
) -> tuple[list[_PreviewCard], bool]:
    by_uid = {
        card.uid: card
        for lane in lanes
        for card in lane
        if not card.revealed
    }
    if not by_uid:
        return [], False
    player = int(observation.get("player", 0) or 0)
    turn = int(observation.get("turn", 0) or 0)
    ordered_uids: list[int] = []
    for event in observation.get("history", ()):
        if not isinstance(event, Mapping) or event.get("event") != "play":
            continue
        owner = event.get("player", event.get("owner"))
        if owner is not None and int(owner) != player:
            continue
        if int(event.get("turn", turn) or 0) != turn:
            continue
        try:
            uid = int(event.get("eid"))
        except (TypeError, ValueError):
            continue
        if uid in by_uid and uid not in ordered_uids:
            ordered_uids.append(uid)
    remaining = [
        card.uid
        for lane in lanes
        for card in lane
        if card.uid in by_uid and card.uid not in ordered_uids
    ]
    uncertain = bool(remaining) and len(by_uid) > 1
    return [by_uid[uid] for uid in [*ordered_uids, *remaining]], uncertain


def _run_simulation(
    *,
    observation: Mapping[str, Any],
    registry: Registry,
    candidate: Mapping[str, Any] | None = None,
    candidate_location: int | None = None,
    candidate_uid: int = -900_000,
) -> _Simulation:
    lanes, hand = _copy_cards(observation, registry=registry)
    locations = _location_rows(observation)
    deck_count = int(observation.get("deck_count", 0) or 0)
    if not deck_count and observation.get("deck"):
        deck_count = len(observation.get("deck", ()))
    state = _PreviewState(
        lanes=lanes,
        hand=hand,
        deck_count=deck_count,
        locations=locations,
        registry=registry,
        turn=max(1, int(observation.get("turn", 1) or 1)),
        total_turns=max(
            max(1, int(observation.get("turn", 1) or 1)),
            int(observation.get("total_turns", 6) or 6),
        ),
    )
    staged, uncertain = _staged_cards(observation, lanes)
    state.uncertain = state.uncertain or uncertain
    summaries: dict[int, _DeploySummary] = {}
    immediate_power: dict[int, float] = {}

    candidate_card: _PreviewCard | None = None
    if candidate is not None and candidate_location is not None:
        if 0 <= candidate_location < len(state.lanes):
            candidate_eid = candidate.get("eid")
            hand_index = next(
                (
                    index
                    for index, item in enumerate(state.hand)
                    if item is candidate
                    or (
                        candidate_eid is not None
                        and item.get("eid") is not None
                        and int(item.get("eid")) == int(candidate_eid)
                    )
                ),
                None,
            )
            if hand_index is not None:
                state.hand.pop(hand_index)
            elif state.hand:
                state.hand.pop(0)
            candidate_card = _PreviewCard(
                uid=candidate_uid,
                def_id=str(candidate.get("def_id", "")),
                location=candidate_location,
                cost=int(candidate.get("cost", 0) or 0),
                power=int(candidate.get("power", 0) or 0),
                revealed=False,
                slot_index=len(state.lanes[candidate_location]),
            )
            if state.free_slots(candidate_location) > 0:
                state.lanes[candidate_location].append(candidate_card)
                state.reindex()
                _apply_immediate_play(
                    state,
                    candidate_card,
                    summaries,
                    immediate_power,
                )
            else:
                state.uncertain = True

    for card in staged:
        _resolve_card(state, card, summaries, immediate_power)
    if candidate_card is not None:
        _resolve_card(
            state,
            candidate_card,
            summaries,
            immediate_power,
        )
    return _Simulation(
        state=state,
        summaries=summaries,
        immediate_power=immediate_power,
        candidate_uid=candidate_card.uid if candidate_card is not None else None,
    )


def _effective_on_reveal_effects(
    spec: CardSpec | None,
    *,
    state: _PreviewState | None = None,
    source_uid: int | None = None,
) -> tuple[list[Mapping[str, Any]], bool]:
    effects = list(_unconditional_on_reveal_effects(spec))
    if (
        state is not None
        and any(
            str(effect.get("op", ""))
            == "copy_highest_cost_on_reveal_and_ongoing"
            for effect in effects
        )
    ):
        copied, uncertain = _copied_on_reveal_effects(
            state,
            source_uid=source_uid,
        )
        if uncertain:
            state.uncertain = True
            return effects, True
        effects.extend(copied)
    return effects, False


def _opponent_front_row_details(
    observation: Mapping[str, Any],
    *,
    location: int,
    registry: Registry,
) -> list[dict[str, Any]]:
    board = observation.get("board") or [[], []]
    if (
        not isinstance(board, Sequence)
        or len(board) < 2
        or not isinstance(board[1], Sequence)
        or not 0 <= location < len(board[1])
        or not isinstance(board[1][location], Sequence)
    ):
        return []
    details: list[dict[str, Any]] = []
    for index, raw in enumerate(board[1][location]):
        if not isinstance(raw, Mapping):
            continue
        slot_index = int(raw.get("slot_index", index) or index)
        if slot_index >= 2 or not bool(raw.get("revealed", True)):
            continue
        def_id = str(raw.get("def_id", ""))
        spec = registry.try_card(def_id)
        raw_cost = raw.get(
            "initial_cost",
            raw.get("declared_cost", raw.get("cost")),
        )
        if raw_cost is None:
            raw_cost = spec.cost if spec is not None else 0
        raw_power = raw.get("power")
        if raw_power is None:
            raw_power = spec.power if spec is not None else 0
        ability_removed = bool(raw.get("ability_removed", False))
        has_ability = bool(
            spec is not None
            and not ability_removed
            and (spec.triggers or spec.statics or spec.keywords)
        )
        details.append(
            {
                "slot_index": slot_index,
                "cost": max(0.0, float(raw_cost or 0)),
                "power": max(0.0, float(raw_power or 0)),
                "has_ability": has_ability,
            }
        )
    return sorted(details, key=lambda item: item["slot_index"])


def _deployment_requirements(
    spec: CardSpec | None,
    *,
    state: _PreviewState | None = None,
    source_uid: int | None = None,
) -> list[tuple[str, tuple[int, ...]]]:
    requirements: list[tuple[str, tuple[int, ...]]] = []
    effects, _uncertain = _effective_on_reveal_effects(
        spec,
        state=state,
        source_uid=source_uid,
    )
    for effect in effects:
        op = str(effect.get("op", ""))
        if op == "play_deck_top_here":
            requirements.append(("deck", ()))
        elif op in {"play_random_hand_card_here", "put_random_hand_card_here"}:
            requirements.append(("hand_same", ()))
        elif op == "add_to_self_location":
            requirements.append(("named_here", ()))
        elif (
            op == "create_tokens_here"
            and str(effect.get("owner", "self")) != "opponent"
        ):
            try:
                count = max(0, int(effect.get("count", 1)))
            except (TypeError, ValueError):
                count = 1
            if count:
                requirements.append(("tokens_here", (count,)))
        elif op == "play_random_cost_hand_to_other_locations":
            requirements.append(
                (
                    "hand_costs_other",
                    tuple(int(value) for value in effect.get("costs", ())),
                )
            )
    return requirements


def _hand_cost(card: Mapping[str, Any]) -> int:
    return int(
        card.get(
            "initial_cost",
            card.get("declared_cost", card.get("cost", 0)),
        )
        or 0
    )


def _required_total_slots(
    requirements: Sequence[tuple[str, tuple[int, ...]]],
    *,
    deck_count: int,
    remaining_hand: Sequence[Mapping[str, Any]],
    other_locations: int,
) -> int:
    required = 1
    for kind, costs in requirements:
        if kind == "deck":
            required += int(deck_count > 0)
        elif kind == "named_here":
            required += 1
        elif kind == "tokens_here":
            required += int(costs[0]) if costs else 1
        elif kind == "hand_same":
            required += int(bool(remaining_hand))
        elif kind == "hand_costs_other":
            eligible = sum(
                1
                for card in remaining_hand
                if _hand_cost(card) in set(costs)
            )
            required += min(eligible, other_locations)
    return required


def _card_has_no_ability(spec: CardSpec | None) -> bool:
    if spec is None:
        return False
    return not spec.triggers and not spec.statics


@dataclass(frozen=True)
class _RepeatGain:
    amount: float
    kind: str
    cost: int | None = None
    immediate: bool = False


def _repeat_gains(location_spec: Any | None) -> list[_RepeatGain]:
    if location_spec is None:
        return []
    gains: list[_RepeatGain] = []
    for effect in location_spec.effects:
        op = str(effect.get("op", ""))
        if op in {"location_end_turn_power", "location_power_aura"}:
            gains.append(
                _RepeatGain(
                    amount=float(effect.get("amount", 0) or 0),
                    kind="all",
                    immediate=op == "location_power_aura",
                )
            )
        elif op == "location_end_turn_buff_front_row":
            gains.append(
                _RepeatGain(
                    amount=float(effect.get("amount", 0) or 0),
                    kind="front",
                )
            )
        elif op == "location_power_aura_cost_eq":
            gains.append(
                _RepeatGain(
                    amount=float(effect.get("amount", 0) or 0),
                    kind="cost",
                    cost=int(effect.get("cost", 0) or 0),
                    immediate=True,
                )
            )
        elif op == "location_power_aura_no_ability":
            gains.append(
                _RepeatGain(
                    amount=float(effect.get("amount", 0) or 0),
                    kind="no_ability",
                    immediate=True,
                )
            )
    return gains


_CONDITIONAL_REPEAT_PREFIXES = (
    "location_end_turn_",
    "location_power_aura_",
)
_DETERMINISTIC_REPEAT_OPS = {
    "location_end_turn_power",
    "location_end_turn_buff_front_row",
    "location_power_aura",
    "location_power_aura_cost_eq",
    "location_power_aura_no_ability",
}


def _location_repeat_uncertain(location_spec: Any | None) -> bool:
    if location_spec is None:
        return False
    return any(
        str(effect.get("op", "")).startswith(_CONDITIONAL_REPEAT_PREFIXES)
        and str(effect.get("op", "")) not in _DETERMINISTIC_REPEAT_OPS
        for effect in location_spec.effects
    )


_DETERMINISTIC_ENERGY_TIMING_OPS = {
    "location_energy_if_empty",
    "location_energy_if_side_full",
}


def _location_energy_timing_uncertain(
    location_spec: Any | None,
) -> bool:
    if location_spec is None:
        return False
    return any(
        str(effect.get("op", "")).startswith("location_energy_")
        and str(effect.get("op", ""))
        not in _DETERMINISTIC_ENERGY_TIMING_OPS
        for effect in location_spec.effects
    )


def _candidate_energy_timing(
    baseline: _PreviewState,
    final_state: _PreviewState,
    candidate: _PreviewCard | None,
) -> tuple[float, float, float]:
    """Return per-tick, cumulative and one-turn-delay value of occupying now.

    Empty-lane income is a *negative* timing effect: playing now cuts off
    future energy.  Full-lane income is positive: completing the lane now
    activates future income.  The current turn's start-of-turn energy has
    already been received, so only future turns are counted.
    """

    if candidate is None:
        return 0.0, 0.0, 0.0
    found = final_state.find(candidate.uid)
    if found is None:
        return 0.0, 0.0, 0.0
    final_location = found[0]
    if not 0 <= final_location < len(final_state.lanes):
        return 0.0, 0.0, 0.0
    initial_count = len(baseline.lanes[final_location])
    final_count = len(final_state.lanes[final_location])
    remaining_ticks = max(
        0,
        baseline.total_turns - baseline.turn + 1,
    )
    future_ticks = max(0, remaining_ticks - 1)
    if future_ticks <= 0:
        return 0.0, 0.0, 0.0
    spec = _location_spec(final_state, final_location)
    if spec is None:
        return 0.0, 0.0, 0.0
    per_tick = 0.0
    cumulative = 0.0
    delay = 0.0
    for effect in spec.effects:
        op = str(effect.get("op", ""))
        amount = float(effect.get("amount", 1) or 0)
        if op == "location_energy_if_empty":
            if initial_count == 0 and final_count > 0:
                per_tick -= amount
                cumulative -= amount * future_ticks
                delay -= amount
        elif op == "location_energy_if_side_full":
            if initial_count == LANE_CAPACITY - 1 and final_count >= LANE_CAPACITY:
                per_tick += amount
                cumulative += amount * future_ticks
                delay += amount
    return per_tick, cumulative, delay


_WINNER_POWER_LOCATION_OPS = {
    "location_win_power_others",
    "location_win_power_adjacent",
    "location_lose_power_adjacent",
}


def _power_share_preview(
    state: _PreviewState,
    candidate: _PreviewCard | None,
    candidate_power: float,
) -> tuple[float, float, float, float, bool]:
    """Estimate left-to-right share copies of the candidate's final Power.

    Returns fanout units, total lane delta, other-lane delta, whether the
    destination is a share source, and whether winner-dependent Power rules
    make the exact marginal value uncertain.
    """

    if candidate is None:
        return 0.0, 0.0, 0.0, 0.0, False
    found = state.find(candidate.uid)
    if found is None:
        return 0.0, 0.0, 0.0, 0.0, False
    candidate_location = found[0]
    units = [0.0, 0.0, 0.0]
    units[candidate_location] = 1.0
    source = False
    has_share = False
    uncertain = False
    for location in range(BOARD_LOCATIONS):
        spec = _location_spec(state, location)
        if spec is None:
            continue
        for effect in spec.effects:
            op = str(effect.get("op", ""))
            if op in _WINNER_POWER_LOCATION_OPS or op in {
                "location_double_highest_power",
                "location_double_power_changes_here",
                "location_power_does_not_count",
            }:
                uncertain = True
            if op != "location_power_share":
                continue
            has_share = True
            if location == candidate_location:
                source = True
            grant = units[location]
            for target in range(BOARD_LOCATIONS):
                if target != location:
                    units[target] += grant

    # Iron Man-style lane doubling happens after location transfers.
    for location, lane in enumerate(state.lanes):
        multipliers = 0
        for card in lane:
            spec = state.registry.try_card(card.def_id)
            if spec is not None and any(
                str(static.get("op", "")) == "double_location_power"
                for static in spec.statics
            ):
                multipliers += 1
        units[location] *= 2**multipliers

    fanout = sum(units)
    if not has_share:
        return 0.0, 0.0, 0.0, 0.0, uncertain
    total_delta = candidate_power * fanout
    other_delta = candidate_power * (fanout - units[candidate_location])
    return (
        fanout,
        total_delta,
        other_delta,
        float(source),
        uncertain,
    )


def _terrain_gain(
    state: _PreviewState,
    card: _PreviewCard,
) -> tuple[float, float, bool]:
    location_spec = _location_spec(state, card.location)
    spec = state.registry.try_card(card.def_id)
    total = 0.0
    aura = 0.0
    for gain in _repeat_gains(location_spec):
        applies = (
            gain.kind == "all"
            or (
                gain.kind == "front"
                and card.slot_index < LANE_CAPACITY // 2
            )
            or (gain.kind == "cost" and card.cost == gain.cost)
            or (
                gain.kind == "no_ability"
                and _card_has_no_ability(spec)
            )
        )
        if applies:
            total += gain.amount
            if gain.immediate:
                aura += gain.amount
    return (
        total,
        aura,
        _location_repeat_uncertain(location_spec),
    )


def _clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, float(value)))


def _lane_advantage(
    state: _PreviewState,
    own_power: float,
    enemy_power: float,
    location: int,
) -> tuple[float, float, bool]:
    """Continuous advantage, signed result, and uncertainty for one lane."""

    spec = _location_spec(state, location)
    uncertain = spec is None
    effects = (
        {
            str(effect.get("op", ""))
            for effect in spec.effects
            if isinstance(effect, Mapping)
        }
        if spec is not None
        else set()
    )
    if "location_power_does_not_count" in effects:
        return 0.0, 0.0, uncertain
    difference = float(own_power) - float(enemy_power)
    if "location_least_power_wins" in effects:
        difference = -difference
    result = 1.0 if difference > 0.0 else -1.0 if difference < 0.0 else 0.0
    return difference, result, uncertain


def _lane_allocation_preview(
    observation: Mapping[str, Any],
    *,
    state: _PreviewState,
    candidate_location: int,
    candidate_final: _PreviewCard | None,
    candidate_power: float,
    uncertain: bool,
) -> dict[str, float]:
    """Project visible three-lane allocation before and after a candidate."""

    raw_power = observation.get("lane_power") or [[], []]
    power_rows = list(raw_power) if isinstance(raw_power, Sequence) else []
    own_before = [
        float(power_rows[0][index])
        if len(power_rows) > 0
        and isinstance(power_rows[0], Sequence)
        and index < len(power_rows[0])
        else 0.0
        for index in range(BOARD_LOCATIONS)
    ]
    opponent = [
        float(power_rows[1][index])
        if len(power_rows) > 1
        and isinstance(power_rows[1], Sequence)
        and index < len(power_rows[1])
        else 0.0
        for index in range(BOARD_LOCATIONS)
    ]
    own_after = list(own_before)
    if candidate_final is not None and (
        0 <= candidate_final.location < BOARD_LOCATIONS
    ):
        own_after[candidate_final.location] += float(candidate_power)

    advantages_before: list[float] = []
    advantages_after: list[float] = []
    results_before: list[float] = []
    results_after: list[float] = []
    allocation_uncertain = bool(uncertain)
    for index in range(BOARD_LOCATIONS):
        before, before_result, before_uncertain = _lane_advantage(
            state,
            own_before[index],
            opponent[index],
            index,
        )
        after, after_result, after_uncertain = _lane_advantage(
            state,
            own_after[index],
            opponent[index],
            index,
        )
        advantages_before.append(before)
        advantages_after.append(after)
        results_before.append(before_result)
        results_after.append(after_result)
        allocation_uncertain = (
            allocation_uncertain or before_uncertain or after_uncertain
        )

    board = observation.get("board") or [[], []]

    def _lane_cards(owner: int, index: int) -> int:
        if (
            not isinstance(board, Sequence)
            or owner >= len(board)
            or not isinstance(board[owner], Sequence)
            or index >= len(board[owner])
            or not isinstance(board[owner][index], Sequence)
        ):
            return 0
        return min(LANE_CAPACITY, len(board[owner][index]))

    own_total_before = sum(own_before)
    own_total_after = sum(own_after)
    opponent_total = sum(opponent)
    target_opponent = opponent[candidate_location]
    other_opponent_max = max(
        (
            power
            for index, power in enumerate(opponent)
            if index != candidate_location
        ),
        default=0.0,
    )
    target_before = own_before[candidate_location]
    target_after = own_after[candidate_location]
    target_advantage_before = advantages_before[candidate_location]
    target_advantage_after = advantages_after[candidate_location]
    target_result_before = results_before[candidate_location]
    target_result_after = results_after[candidate_location]
    second_before = sorted(advantages_before)[1]
    second_after = sorted(advantages_after)[1]
    wins_before = sum(value > 0.0 for value in results_before)
    wins_after = sum(value > 0.0 for value in results_after)
    own_share_before = (
        target_before / own_total_before if own_total_before > 0.0 else 0.0
    )
    own_share_after = (
        target_after / own_total_after if own_total_after > 0.0 else 0.0
    )

    return {
        "target_opponent_lane_power": _clamp(
            target_opponent,
            20.0,
        )
        / 20.0,
        "target_opponent_power_share": (
            target_opponent / opponent_total if opponent_total > 0.0 else 0.0
        ),
        "target_opponent_power_vs_other_max": _clamp(
            target_opponent - other_opponent_max,
            20.0,
        )
        / 20.0,
        "target_opponent_card_count": _lane_cards(1, candidate_location)
        / LANE_CAPACITY,
        "target_own_lane_power_before": _clamp(target_before, 20.0) / 20.0,
        "target_own_lane_power_after": _clamp(target_after, 20.0) / 20.0,
        "target_lane_advantage_before": _clamp(
            target_advantage_before,
            20.0,
        )
        / 20.0,
        "target_lane_advantage_after": _clamp(
            target_advantage_after,
            20.0,
        )
        / 20.0,
        "target_lane_advantage_delta": _clamp(
            target_advantage_after - target_advantage_before,
            20.0,
        )
        / 20.0,
        "target_lane_result_before": target_result_before,
        "target_lane_result_after": target_result_after,
        "target_lane_result_delta": (
            target_result_after - target_result_before
        )
        / 2.0,
        "winning_lanes_before": wins_before / BOARD_LOCATIONS,
        "winning_lanes_after": wins_after / BOARD_LOCATIONS,
        "winning_lanes_delta": (wins_after - wins_before) / BOARD_LOCATIONS,
        "second_weakest_lane_advantage_before": _clamp(
            second_before,
            20.0,
        )
        / 20.0,
        "second_weakest_lane_advantage_after": _clamp(
            second_after,
            20.0,
        )
        / 20.0,
        "second_weakest_lane_advantage_delta": _clamp(
            second_after - second_before,
            20.0,
        )
        / 20.0,
        "target_own_power_share_before": _clamp(own_share_before, 1.0),
        "target_own_power_share_after": _clamp(own_share_after, 1.0),
        "target_own_power_share_delta": _clamp(
            own_share_after - own_share_before,
            1.0,
        ),
        "target_own_card_count": _lane_cards(0, candidate_location)
        / LANE_CAPACITY,
        "lane_allocation_uncertain": float(allocation_uncertain),
    }


def _preview_play(
    observation: Mapping[str, Any],
    *,
    card: Mapping[str, Any],
    location: int,
    registry: Registry,
    baseline: _Simulation,
    location_signature: np.ndarray,
) -> np.ndarray:
    board = observation.get("board") or [[], []]  # type: ignore[assignment]
    own_lanes = board[0] if isinstance(board, Sequence) and len(board) > 0 else []
    lane = own_lanes[location] if 0 <= location < len(own_lanes) else []
    current_free = max(0, baseline.state.capacity(location) - len(lane))
    after_candidate = max(0, current_free - 1)
    hand = [
        item
        for item in observation.get("hand", ())
        if isinstance(item, Mapping)
    ]
    candidate_eid = card.get("eid")
    remaining_hand = [
        item
        for item in hand
        if item is not card
        and not (
            candidate_eid is not None
            and item.get("eid") is not None
            and item.get("eid") == candidate_eid
        )
    ]
    other_locations = max(0, len(baseline.state.lanes) - 1)
    other_free = [
        baseline.state.free_slots(index)
        for index in range(len(baseline.state.lanes))
        if index != location
    ]
    spec = registry.try_card(str(card.get("def_id", "")))
    candidate_uid = _uid(card, -900_000)
    card_requirements = _deployment_requirements(
        spec,
        state=baseline.state,
        source_uid=candidate_uid,
    )
    effective_effects, effective_uncertain = _effective_on_reveal_effects(
        spec,
        state=baseline.state,
        source_uid=candidate_uid,
    )
    baseline.state.uncertain = (
        baseline.state.uncertain or effective_uncertain
    )
    opponent_front_row = _opponent_front_row_details(
        observation,
        location=location,
        registry=registry,
    )
    opponent_front_cost = sum(
        item["cost"] for item in opponent_front_row
    )
    opponent_front_power = sum(
        item["power"] for item in opponent_front_row
    )
    opponent_front_abilities = sum(
        bool(item["has_ability"]) for item in opponent_front_row
    )
    silenced_front_row: list[dict[str, Any]] = []
    for effect in effective_effects:
        if str(effect.get("op", "")) != (
            "silence_first_front_enemy_cards_here"
        ):
            continue
        try:
            count = max(0, int(effect.get("count", 2)))
        except (TypeError, ValueError):
            count = 2
        silenced_front_row = opponent_front_row[:count]
        break
    silenced_cost = sum(item["cost"] for item in silenced_front_row)
    silenced_power = sum(item["power"] for item in silenced_front_row)
    silenced_abilities = sum(
        bool(item["has_ability"]) for item in silenced_front_row
    )
    deck_count = baseline.state.deck_count
    required_slots = _required_total_slots(
        card_requirements,
        deck_count=deck_count,
        remaining_hand=remaining_hand,
        other_locations=other_locations,
    )
    eligible_remaining = 0
    for kind, costs in card_requirements:
        if kind == "hand_costs_other":
            eligible_remaining += sum(
                1
                for item in remaining_hand
                if _hand_cost(item) in set(costs)
            )
    deck_pull = any(kind == "deck" for kind, _costs in card_requirements)
    hand_pull = any(
        kind == "hand_same" for kind, _costs in card_requirements
    )
    deck_powers = [
        float(spec.power)
        for def_id in observation.get("deck", ())
        if isinstance(def_id, str)
        and (spec := registry.try_card(def_id)) is not None
    ]
    deck_pull_expected_power = (
        sum(deck_powers) / len(deck_powers)
        if deck_pull and deck_powers
        else 0.0
    )
    deck_pull_high_power_fraction = (
        sum(power >= 6.0 for power in deck_powers) / len(deck_powers)
        if deck_pull and deck_powers
        else 0.0
    )
    hand_powers: list[float] = []
    for item in remaining_hand:
        raw_power = item.get("power")
        if raw_power is None:
            item_spec = registry.try_card(str(item.get("def_id", "")))
            raw_power = item_spec.power if item_spec is not None else 0
        try:
            hand_powers.append(float(raw_power))
        except (TypeError, ValueError):
            hand_powers.append(0.0)
    hand_pull_expected_power = (
        sum(hand_powers) / len(hand_powers)
        if hand_pull and hand_powers
        else 0.0
    )
    hand_pull_best_power = (
        max(hand_powers)
        if hand_pull and hand_powers
        else 0.0
    )

    if candidate_uid in baseline.summaries:
        candidate_uid = -900_000
    with_candidate = _run_simulation(
        observation=observation,
        registry=registry,
        candidate=card,
        candidate_location=location,
        candidate_uid=candidate_uid,
    )
    candidate_summary = _summary(
        with_candidate.summaries,
        with_candidate.candidate_uid
        if with_candidate.candidate_uid is not None
        else -1,
    )
    baseline_pending = baseline.total_deploys()
    with_pending = with_candidate.total_deploys()
    existing_with_candidate = with_candidate.total_deploys(
        exclude=with_candidate.candidate_uid,
    )
    delta = with_pending - baseline_pending
    blocked = float(existing_with_candidate < baseline_pending)

    candidate_final = None
    if with_candidate.candidate_uid is not None:
        found = with_candidate.state.find(with_candidate.candidate_uid)
        if found is not None:
            candidate_final = with_candidate.state.lanes[found[0]][found[1]]
    projected_free = with_candidate.state.free_slots(location)

    remaining_ticks = max(
        0,
        baseline.state.total_turns - baseline.state.turn + 1,
    )
    candidate_power_tick = 0.0
    candidate_aura = 0.0
    terrain_uncertain = False
    if candidate_final is not None:
        candidate_power_tick, candidate_aura, candidate_uncertain = _terrain_gain(
            with_candidate.state,
            candidate_final,
        )
        terrain_uncertain = terrain_uncertain or candidate_uncertain
    existing_tick = 0.0
    for lane_index, own_lane in enumerate(with_candidate.state.lanes):
        for item in own_lane:
            if (
                candidate_final is not None
                and item.uid == candidate_final.uid
            ):
                continue
            gain, _aura, uncertain = _terrain_gain(
                with_candidate.state,
                item,
            )
            existing_tick += gain
            terrain_uncertain = terrain_uncertain or uncertain
    for location_index, raw in enumerate(baseline.state.locations):
        location_spec = registry.try_location(str(raw.get("def_id", "")))
        if _location_repeat_uncertain(location_spec) or (
            _location_energy_timing_uncertain(location_spec)
        ):
            terrain_uncertain = True
        del location_index

    energy_tick, energy_total, energy_delay = _candidate_energy_timing(
        baseline.state,
        with_candidate.state,
        candidate_final,
    )
    candidate_tick = candidate_power_tick + energy_tick
    candidate_total = (
        candidate_power_tick * remaining_ticks + energy_total
    )
    existing_total = existing_tick * remaining_ticks
    delay_loss = (
        candidate_power_tick if remaining_ticks > 1 else 0.0
    ) + energy_delay
    immediate_delta = sum(
        with_candidate.immediate_power.values()
    ) - sum(baseline.immediate_power.values())
    immediate_delta += candidate_aura
    candidate_power = float(card.get("power", 0) or 0)
    if with_candidate.candidate_uid is not None:
        candidate_power += with_candidate.immediate_power.get(
            with_candidate.candidate_uid,
            0.0,
        )
    (
        share_fanout,
        share_total_delta,
        share_other_delta,
        share_source,
        share_uncertain,
    ) = _power_share_preview(
        with_candidate.state,
        candidate_final,
        candidate_power,
    )
    terrain_uncertain = terrain_uncertain or share_uncertain
    (
        scheduled_removal_present,
        scheduled_removal_hits_candidate,
        scheduled_removal_friendly_count,
        scheduled_removal_friendly_power,
        scheduled_removal_uncertain,
    ) = _scheduled_removal_preview(
        with_candidate.state,
        location,
        candidate_uid=with_candidate.candidate_uid,
    )
    terrain_uncertain = terrain_uncertain or scheduled_removal_uncertain
    preview_uncertain = bool(
        baseline.state.uncertain
        or with_candidate.state.uncertain
        or terrain_uncertain
    )
    allocation_values = _lane_allocation_preview(
        observation,
        state=baseline.state,
        candidate_location=location,
        candidate_final=candidate_final,
        candidate_power=candidate_power,
        uncertain=preview_uncertain,
    )

    # Recurring power and recurring energy are both kept on the same signed
    # timing scale. Positive means playing now is favourable (for example
    # Muir Island growth or completing Reed's Lab); negative means waiting has
    # option value (for example keeping Superflow empty for another turn).
    row = np.zeros(ACTION_PREVIEW_FEATURES, dtype=np.float32)
    values = {
        "current_free_slots": current_free / LANE_CAPACITY,
        "free_slots_after_candidate": after_candidate / LANE_CAPACITY,
        "projected_free_slots_end_turn": projected_free / LANE_CAPACITY,
        "deck_available": float(deck_count > 0),
        "hand_after_payment": min(7, len(remaining_hand)) / 7.0,
        "required_total_slots": min(LANE_CAPACITY, required_slots)
        / LANE_CAPACITY,
        "predicted_successful_deploys": candidate_summary.success / 4.0,
        "predicted_empty_deploys": candidate_summary.empty / 4.0,
        "pending_deploys_now": baseline_pending / 4.0,
        "pending_deploys_with_candidate": with_pending / 4.0,
        "pending_deploy_delta": _clamp(delta, 4.0) / 4.0,
        "blocks_pending_deploy": blocked,
        "min_other_free_slots": min(other_free, default=0) / LANE_CAPACITY,
        "other_regions_with_space": sum(
            value > 0 for value in other_free
        )
        / max(1, len(other_free)),
        "eligible_remaining_hand": min(7, eligible_remaining) / 7.0,
        "predicted_other_region_deploys": candidate_summary.other_success
        / 4.0,
        "preview_uncertain": float(preview_uncertain),
        "terrain_per_tick_candidate": _clamp(candidate_tick, 20.0) / 20.0,
        "terrain_per_tick_existing": _clamp(existing_tick, 20.0) / 20.0,
        "remaining_terrain_ticks": remaining_ticks / 7.0,
        "cumulative_terrain_candidate": _clamp(candidate_total, 140.0)
        / 140.0,
        "cumulative_terrain_existing": _clamp(existing_total, 140.0)
        / 140.0,
        "delay_terrain_loss": _clamp(delay_loss, 20.0) / 20.0,
        "immediate_power_delta": _clamp(immediate_delta, 20.0) / 20.0,
        "power_share_fanout": _clamp(share_fanout, 9.0) / 9.0,
        "power_share_total_delta": _clamp(share_total_delta, 180.0)
        / 180.0,
        "power_share_other_lanes_delta": _clamp(
            share_other_delta,
            180.0,
        )
        / 180.0,
        "power_share_source": share_source,
        "scheduled_removal_present": scheduled_removal_present,
        "scheduled_removal_hits_candidate": (
            scheduled_removal_hits_candidate
        ),
        "scheduled_removal_friendly_count": scheduled_removal_friendly_count,
        "scheduled_removal_friendly_power": scheduled_removal_friendly_power,
        "same_lane_deck_pull_expected_power": (
            _clamp(deck_pull_expected_power, 20.0) / 20.0
        ),
        "same_lane_deck_pull_high_power_fraction": (
            deck_pull_high_power_fraction
        ),
        "same_lane_hand_pull_expected_power": (
            _clamp(hand_pull_expected_power, 20.0) / 20.0
        ),
        "same_lane_hand_pull_best_power": (
            _clamp(hand_pull_best_power, 20.0) / 20.0
        ),
        "target_opponent_front_row_count": (
            len(opponent_front_row) / 2.0
        ),
        "target_opponent_front_row_ability_count": (
            opponent_front_abilities / 2.0
        ),
        "target_opponent_front_row_cost_sum": (
            _clamp(opponent_front_cost, 12.0) / 12.0
        ),
        "target_opponent_front_row_power_sum": (
            _clamp(opponent_front_power, 20.0) / 20.0
        ),
        "target_opponent_front_row_best_cost": (
            max(
                (item["cost"] for item in opponent_front_row),
                default=0.0,
            )
            / 6.0
        ),
        "target_opponent_front_row_best_power": (
            _clamp(
                max(
                    (item["power"] for item in opponent_front_row),
                    default=0.0,
                ),
                20.0,
            )
            / 20.0
        ),
        "silence_enemy_front_targets": len(silenced_front_row) / 2.0,
        "silence_enemy_front_ability_targets": silenced_abilities / 2.0,
        "silence_enemy_front_cost_value": _clamp(silenced_cost, 12.0)
        / 12.0,
        "silence_enemy_front_power_value": _clamp(silenced_power, 20.0)
        / 20.0,
        **allocation_values,
    }
    for name, value in values.items():
        row[_FEATURE_INDEX[name]] = np.float32(
            value if np.isfinite(value) else 0.0
        )
    signature_start = _FEATURE_INDEX["location_effect_signature_000"]
    row[
        signature_start : signature_start + LOCATION_EFFECT_SIGNATURE_BUCKETS
    ] = location_signature
    return row


def encode_action_previews(
    observation: Mapping[str, Any],
    *,
    registry: Registry | None = None,
) -> np.ndarray:
    """Encode fixed-width previews aligned to canonical candidates."""

    registry = registry or default_registry()
    pending = observation.get("pending_choice")
    if pending:
        count = len(pending.get("candidates", ()))
        if pending.get("allow_skip"):
            count += 1
        return np.zeros((count, ACTION_PREVIEW_FEATURES), dtype=np.float32)

    hand = [
        card
        for card in observation.get("hand", ())
        if isinstance(card, Mapping)
    ]
    moves = list(observation.get("available_moves", ()))
    activates = list(observation.get("available_activates", ()))
    overflow = hand[HAND_SLOTS:]
    candidate_total = (
        CANDIDATE_COUNT
        + len(moves)
        + len(activates)
        + len(overflow) * LOCATIONS
    )
    rows = np.zeros(
        (candidate_total, ACTION_PREVIEW_FEATURES),
        dtype=np.float32,
    )
    baseline = _run_simulation(
        observation=observation,
        registry=registry,
    )
    location_signatures = np.zeros(
        (LOCATIONS, LOCATION_EFFECT_SIGNATURE_BUCKETS),
        dtype=np.float32,
    )
    for location, raw in enumerate(
        list(observation.get("locations", ()))[:LOCATIONS]
    ):
        if isinstance(raw, Mapping):
            location_signatures[location] = location_effect_signature(
                registry,
                str(raw.get("def_id", "")),
            )
    for slot, card in enumerate(hand[:HAND_SLOTS]):
        for location in range(LOCATIONS):
            rows[slot * LOCATIONS + location] = _preview_play(
                observation,
                card=card,
                location=location,
                registry=registry,
                baseline=baseline,
                location_signature=location_signatures[location],
            )
    overflow_offset = (
        CANDIDATE_COUNT + len(moves) + len(activates)
    )
    for overflow_slot, card in enumerate(overflow):
        for location in range(LOCATIONS):
            rows[
                overflow_offset + overflow_slot * LOCATIONS + location
            ] = _preview_play(
                observation,
                card=card,
                location=location,
                registry=registry,
                baseline=baseline,
                location_signature=location_signatures[location],
            )
    return rows
