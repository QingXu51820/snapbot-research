"""Counterfactual action previews shared by training and live inference.

The preview engine is deliberately rules-light and pure Python.  It does not
choose actions or add rewards.  It exposes observable consequences that are
otherwise difficult for PPO to infer from delayed terminal Cube rewards:

* whether a pull/placement effect has room after the played card;
* whether the current play prevents an already staged friendly effect;
* how many deterministic end-of-turn terrain gains remain this game;
* whether occupying now forfeits an empty-lane income or completes a
  full-lane income, so early and late plays have opposite signed timing value.

Only effects whose spatial outcome is determined by the visible observation
are reported as exact.  Random or conditional outcomes set uncertainty instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from snapbot.cards import CardSpec, Registry, default_registry
from snapbot.engine.state import BOARD_LOCATIONS, LANE_CAPACITY
from snapbot.ml.actions import CANDIDATE_COUNT, HAND_SLOTS, LOCATIONS


ACTION_PREVIEW_FEATURES = 28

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
)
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

    def free_slots(self, location: int) -> int:
        if not 0 <= location < len(self.lanes):
            return 0
        return max(0, LANE_CAPACITY - len(self.lanes[location]))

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
            copied.append(
                _PreviewCard(
                    uid=_uid(raw, fallback),
                    def_id=str(raw.get("def_id", "")),
                    location=len(lanes),
                    cost=int(
                        raw.get(
                            "initial_cost",
                            raw.get("declared_cost", raw.get("cost", 0)),
                        )
                        or 0
                    ),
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


def _effect_can_change_capacity(effects: Sequence[Mapping[str, Any]]) -> bool:
    for effect in effects:
        op = str(effect.get("op", ""))
        if (
            op.startswith("play_")
            or op in {
                "move",
                "destroy",
                "return_to_hand",
                "draw",
                "banish_top_deck",
                "banish_top_deck_reward",
            }
            or "move" in op
            or "destroy" in op
            or "return" in op
            or "switch" in op
            or "resurrect" in op
            or "banish" in op
        ):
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
    if op in {"play_deck_top_here", "play_random_hand_card_here"}:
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


def _apply_effect(
    state: _PreviewState,
    source: _PreviewCard,
    effect: Mapping[str, Any],
    summaries: dict[int, _DeploySummary],
    immediate_power: dict[int, float],
) -> None:
    op = str(effect.get("op", ""))
    summary = _summary(summaries, source.uid)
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

    if op == "play_random_hand_card_here":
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
    lanes, hand = _copy_cards(observation)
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


def _deployment_requirements(
    spec: CardSpec | None,
) -> list[tuple[str, tuple[int, ...]]]:
    requirements: list[tuple[str, tuple[int, ...]]] = []
    for effect in _unconditional_on_reveal_effects(spec):
        op = str(effect.get("op", ""))
        if op == "play_deck_top_here":
            requirements.append(("deck", ()))
        elif op == "play_random_hand_card_here":
            requirements.append(("hand_same", ()))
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


def _preview_play(
    observation: Mapping[str, Any],
    *,
    card: Mapping[str, Any],
    location: int,
    registry: Registry,
    baseline: _Simulation,
) -> np.ndarray:
    board = observation.get("board") or [[], []]  # type: ignore[assignment]
    own_lanes = board[0] if isinstance(board, Sequence) and len(board) > 0 else []
    lane = own_lanes[location] if 0 <= location < len(own_lanes) else []
    current_free = max(0, LANE_CAPACITY - len(lane))
    after_candidate = max(0, current_free - 1)
    hand = [
        item
        for item in observation.get("hand", ())
        if isinstance(item, Mapping)
    ]
    remaining_hand = hand[1:] if hand else []
    other_locations = max(0, len(baseline.state.lanes) - 1)
    other_free = [
        baseline.state.free_slots(index)
        for index in range(len(baseline.state.lanes))
        if index != location
    ]
    spec = registry.try_card(str(card.get("def_id", "")))
    card_requirements = _deployment_requirements(spec)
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

    candidate_uid = _uid(card, -900_000)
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
        "preview_uncertain": float(
            baseline.state.uncertain
            or with_candidate.state.uncertain
            or terrain_uncertain
        ),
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
    }
    for name, value in values.items():
        row[_FEATURE_INDEX[name]] = np.float32(
            value if np.isfinite(value) else 0.0
        )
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
    for slot, card in enumerate(hand[:HAND_SLOTS]):
        for location in range(LOCATIONS):
            rows[slot * LOCATIONS + location] = _preview_play(
                observation,
                card=card,
                location=location,
                registry=registry,
                baseline=baseline,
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
            )
    return rows
