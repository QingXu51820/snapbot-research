"""Universal placement priors derived from the client location catalogue."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from snapbot.cards import LocationSpec, Registry
from snapbot.live.first_fill import FIRST_FILL_EFFECTS, first_fill_available
from snapbot.types import Action

BASE_GAME_STRATEGY_PATH = (
    Path(__file__).resolve().parent
    / "data"
    / "base-game.strategy.json"
)

DEFAULT_WEIGHTS = {
    "blocked": 100000,
    "ability_disabled": 50000,
    "destroy_hazard": 100,
    "move_hazard": 25,
    "discard_hazard": 25,
    "random_hazard": 35,
    "fill_payoff": 80,
    "fill_now": 120,
    "fill_progress": 10,
    "keep_empty": 80,
    "single_card": 50,
    "power_aura": 8,
    "end_turn_power": 12,
    "ongoing_payoff": 35,
    "reveal_payoff": 35,
    "card_advantage": 18,
    "positive_play": 18,
    "high_card_payoff": 16,
    "no_ability_payoff": 20,
    "scalable_power": 8,
    "cost_payoff": 15,
    "least_power_wins": 20,
    "more_cards": 30,
    "power_ignored": 20,
    "win_spread": 20,
    "shared_power": 25,
    "forced": 100,
    "first_play": 50,
}

_FILL_EFFECTS = {
    "location_energy_if_side_full",
    "first_fill_gain_max_energy",
    "first_fill_add_random_card_cost_zero",
    "first_fill_buff_other_locations",
    "return_sanctum_discard_if_full",
    "merge_side_into_symbiote",
}

_FILL_DETAIL_TAGS = {
    "first_fill_gain_max_energy": "fill_max_energy",
    "first_fill_add_random_card_cost_zero": "fill_zero_six",
    "first_fill_buff_other_locations": "fill_buff_others",
    "location_energy_if_side_full": "energy_if_full",
    "return_sanctum_discard_if_full": "return_if_full",
    "merge_side_into_symbiote": "merge_if_full",
}

_POSITIVE_PLAY_EFFECTS = {
    "add_to_hand",
    "add_named_to_hand",
    "add_to_hand_each_player",
    "gain_energy_next_turn",
    "draw",
    "draw_card",
}

_DESTROY_PLAY_EFFECTS = {
    "destroy",
    "switch_sides",
    "banish",
}


@dataclass(frozen=True)
class LocationPlan:
    def_id: str
    tags: frozenset[str]
    effects: tuple[Mapping[str, Any], ...]


@dataclass(frozen=True)
class LaneEvaluation:
    score: float
    tags: frozenset[str]
    ability_safe: bool


def _flatten_effects(
    effects: Sequence[Mapping[str, Any]],
) -> tuple[Mapping[str, Any], ...]:
    flattened: list[Mapping[str, Any]] = []
    for effect in effects:
        flattened.append(effect)
        nested = effect.get("effects")
        if isinstance(nested, Sequence) and not isinstance(
            nested, (str, bytes)
        ):
            flattened.extend(
                _flatten_effects(
                    [
                        item
                        for item in nested
                        if isinstance(item, Mapping)
                    ]
                )
            )
    return tuple(flattened)


def _classify_effects(
    effects: Sequence[Mapping[str, Any]],
) -> frozenset[str]:
    tags: set[str] = set()
    for effect in _flatten_effects(effects):
        op = str(effect.get("op", ""))
        amount = int(effect.get("amount", 0) or 0)
        if op == "location_block_play":
            tags.add("blocked")
        elif op in {
            "location_block_play_on_turn",
            "location_block_play_on_turns",
            "location_block_play_after_turn",
            "location_block_power_ge",
            "location_block_if_played_previous_turn",
            "location_block_first_card",
            "location_morph_to_flooded_after_reveal_turn",
        }:
            tags.add("restricted")
        elif op == "location_block_move":
            tags.update(("restricted", "move_hazard"))
        elif op == "location_one_card_per_turn":
            tags.update(("restricted", "one_per_turn"))
        elif op in {
            "location_force_play_here_on_turn",
            "location_force_play_here_this_turn",
        }:
            tags.add("forced")
        elif op == "location_require_first_play":
            tags.update(("restricted", "first_play"))
        elif op == "location_require_snap_last_turn":
            tags.add("restricted")
        elif op == "location_energy_if_empty":
            tags.add("keep_empty")
        elif op in _FILL_EFFECTS:
            tags.add("fill_payoff")
            if op in FIRST_FILL_EFFECTS:
                tags.add("first_fill_payoff")
            tags.add(_FILL_DETAIL_TAGS.get(op, "fills_location"))
        elif op == "location_power_aura_if_alone":
            tags.add("single_card")
        elif op == "location_end_turn_destroy_all_if_multiple":
            tags.update(("restricted", "max_one_card"))
        elif op == "location_ongoing_disabled":
            tags.add("ability_disabled")
        elif op == "location_block_on_reveal":
            tags.add("reveal_disabled")
        elif op == "location_doubles_ongoing":
            tags.add("ongoing_payoff")
        elif op == "location_repeat_on_reveal":
            tags.add("reveal_payoff")
        elif op == "location_power_aura":
            tags.add("positive_power_aura" if amount > 0 else "negative_power_aura")
        elif op == "location_power_aura_created" and amount > 0:
            tags.add("created_power_aura")
        elif op.startswith("location_cost_delta"):
            if amount < 0:
                tags.add("cost_payoff")
        elif op == "location_power_aura_no_ability":
            tags.add("no_ability_payoff")
        elif op in {
            "location_power_aura_highest_cost",
            "location_power_aura_highest_power",
            "location_double_highest_power",
            "location_power_aura_cost_eq",
            "location_power_aura_cost_in",
            "location_power_aura_min_cost",
            "location_power_aura_per_snap",
            "location_power_aura_per_ongoing_owner",
        }:
            tags.add("scalable_power")
        elif op == "location_power_aura_if_more_cards":
            tags.add("more_cards_wins")
        elif op == "location_least_power_wins":
            tags.add("least_power_wins")
        elif op == "location_power_does_not_count":
            tags.add("power_ignored")
        elif op == "switch_all_cards_here":
            tags.add("switch_hazard")
        elif op == "location_power_share":
            tags.add("shared_power")
        elif op in {
            "location_win_power_others",
            "location_win_power_adjacent",
        }:
            tags.add("win_spread")
        elif op == "location_lose_power_adjacent":
            tags.add("lose_spread")
        elif op == "location_energy_if_winning":
            tags.add("win_energy")
        elif op == "location_energy_if_power_at_least":
            tags.add("power_threshold_energy")
        elif op == "location_energy_if_snapped":
            tags.add("snap_energy")
        elif op == "location_end_turn_power":
            tags.add(
                "positive_end_turn"
                if amount > 0
                else "negative_end_turn"
            )
        elif op.startswith("location_end_turn_") and op.endswith(
            ("_power", "_buff")
        ):
            tags.add("positive_end_turn")
        elif op == "location_destroy_played_here":
            tags.add("destroy_hazard")
        elif op == "location_chance_destroy_played_here":
            tags.update(("destroy_hazard", "random_hazard"))
        elif op == "location_on_move_power":
            tags.add("move_hazard" if amount < 0 else "move_payoff")
        elif op == "location_draw_power":
            tags.add("card_advantage")
        elif op.startswith("location_draw"):
            tags.add("card_advantage")
        elif op == "location_end_turn_fight":
            tags.update(("restricted", "max_one_card"))
        elif op == "location_after_card_resolved":
            nested_ops = {
                str(item.get("op", ""))
                for item in _flatten_effects(
                    [
                        item
                        for item in effect.get("effects", ())
                        if isinstance(item, Mapping)
                    ]
                )
            }
            if nested_ops & _FILL_EFFECTS:
                tags.add("fill_payoff")
                if nested_ops & FIRST_FILL_EFFECTS:
                    tags.add("first_fill_payoff")
                for nested_op in nested_ops & _FILL_EFFECTS:
                    tags.add(
                        _FILL_DETAIL_TAGS.get(
                            nested_op,
                            "fills_location",
                        )
                    )
            if any("steal" in op_name for op_name in nested_ops):
                tags.add("card_advantage")
            if nested_ops & {
                "transform_trigger_card_to_random_cost",
                "transform_trigger_card_to_random_same_cost_character",
                "swap_trigger_card_with_random_owner_deck_card",
            }:
                tags.add("random_hazard")
        elif op == "location_scheduled_effect":
            nested_ops = {
                str(item.get("op", ""))
                for item in _flatten_effects(
                    [
                        item
                        for item in effect.get("effects", ())
                        if isinstance(item, Mapping)
                    ]
                )
            }
            if any(
                nested_op == "destroy"
                or nested_op.startswith("destroy_")
                for nested_op in nested_ops
            ):
                tags.add("scheduled_destroy_hazard")
        elif op == "location_when_card_played_here":
            nested = _flatten_effects(
                [
                    item
                    for item in effect.get("effects", ())
                    if isinstance(item, Mapping)
                ]
            )
            for item in nested:
                nested_op = str(item.get("op", ""))
                nested_amount = int(item.get("amount", 0) or 0)
                if nested_op in _FILL_EFFECTS:
                    tags.add("fill_payoff")
                    if nested_op in FIRST_FILL_EFFECTS:
                        tags.add("first_fill_payoff")
                    tags.add(
                        _FILL_DETAIL_TAGS.get(
                            nested_op,
                            "fills_location",
                        )
                    )
                if nested_op in _POSITIVE_PLAY_EFFECTS:
                    tags.add("card_advantage")
                if (
                    nested_op == "modify_power"
                    and nested_amount > 0
                ):
                    tags.add("positive_play")
                if nested_op in _DESTROY_PLAY_EFFECTS:
                    tags.add("destroy_hazard")
                if nested_op == "discard" or "shuffle" in nested_op:
                    tags.add("discard_hazard")
                if nested_op == "move":
                    tags.add("move_hazard")
    if not tags:
        tags.add("neutral")
    return frozenset(tags)


def _base_location_config() -> Mapping[str, Any]:
    if not BASE_GAME_STRATEGY_PATH.is_file():
        return {}
    data = json.loads(BASE_GAME_STRATEGY_PATH.read_text(encoding="utf-8"))
    value = data.get("location_rules")
    return value if isinstance(value, Mapping) else {}


@dataclass(frozen=True)
class LocationStrategy:
    enabled: bool
    lane_capacity: int
    minimum_score_gain: float
    weights: Mapping[str, float]
    overrides: Mapping[str, Mapping[str, Any]]

    @classmethod
    def disabled_strategy(cls) -> "LocationStrategy":
        return cls(
            enabled=False,
            lane_capacity=4,
            minimum_score_gain=0,
            weights={},
            overrides={},
        )

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any] | None,
    ) -> "LocationStrategy":
        if not config:
            return cls.disabled_strategy()
        weights = dict(DEFAULT_WEIGHTS)
        weights.update(
            {
                str(key): float(value)
                for key, value in (
                    config.get("weights") or {}
                ).items()
            }
        )
        overrides = {
            str(key): dict(value)
            for key, value in (
                config.get("overrides") or {}
            ).items()
            if isinstance(value, Mapping)
        }
        return cls(
            enabled=bool(config.get("enabled", True)),
            lane_capacity=max(1, int(config.get("lane_capacity", 4))),
            minimum_score_gain=float(
                config.get("minimum_score_gain", 1)
            ),
            weights=weights,
            overrides=overrides,
        )

    def plans(self, registry: Registry) -> dict[str, LocationPlan]:
        plans: dict[str, LocationPlan] = {}
        for spec in registry.locations.values():
            tags = set(_classify_effects(spec.effects))
            override = (
                self.overrides.get(spec.def_id)
                or self.overrides.get(spec.name)
                or {}
            )
            tags.difference_update(
                str(tag) for tag in override.get("remove_tags", ())
            )
            tags.update(str(tag) for tag in override.get("tags", ()))
            plans[spec.def_id] = LocationPlan(
                def_id=spec.def_id,
                tags=frozenset(tags),
                effects=tuple(spec.effects),
            )
        return plans

    def evaluate_lane(
        self,
        observation: Mapping[str, Any],
        action: Action,
        *,
        registry: Registry,
    ) -> LaneEvaluation:
        if not self.enabled or action.location is None:
            return LaneEvaluation(0, frozenset(), True)
        lane = int(action.location)
        locations = observation.get("locations") or ()
        if lane >= len(locations):
            return LaneEvaluation(0, frozenset(), True)
        location = registry.try_location(
            str(locations[lane].get("def_id", ""))
        )
        if location is None:
            return LaneEvaluation(0, frozenset(), True)
        plan = self._plan(location)
        card = self._card_state(observation, action, registry)
        board = observation.get("board") or [[], []]
        lane_cards = (
            board[0][lane]
            if board and lane < len(board[0])
            else ()
        )
        enemy_lane_cards = (
            board[1][lane]
            if len(board) > 1 and lane < len(board[1])
            else ()
        )
        final_turn = int(observation.get("turn", 0)) >= int(
            observation.get("total_turns", 6)
        )
        generates_to_other_locations = bool(
            card["generates_to_other_locations"]
        )
        other_rickety = any(
            str(item.get("def_id", "")) == "RicketyBridge"
            for index, item in enumerate(locations)
            if index != lane
        )
        ability_safe = (
            not (
                "ability_disabled" in plan.tags
                and card["has_ability"]
            )
            and not (
                "reveal_disabled" in plan.tags
                and card["on_reveal"]
            )
            and not (
                "max_one_card" in plan.tags
                and len(lane_cards) + len(enemy_lane_cards) >= 1
            )
            and not (
                plan.def_id == "RicketyBridge"
                and not final_turn
            )
            and not (
                generates_to_other_locations
                and plan.def_id != "RicketyBridge"
                and other_rickety
            )
            and not (
                int(card["power"]) > 0
                and self._switch_hazard_pending(
                    plan.effects,
                    int(observation.get("turn", 0)),
                )
            )
            and not self._pollutes_least_power_lane(
                observation,
                lane,
                plan,
                card,
                registry,
            )
        )
        strategy_tags = self._strategy_tags(
            observation,
            lane,
            plan.tags,
            plan.effects,
        )
        score = self._score(
            observation,
            action,
            lane,
            location,
            plan,
            card,
            registry,
            strategy_tags,
        )
        return LaneEvaluation(score, strategy_tags, ability_safe)

    def _pollutes_least_power_lane(
        self,
        observation: Mapping[str, Any],
        lane: int,
        plan: LocationPlan,
        card: Mapping[str, Any],
        registry: Registry,
    ) -> bool:
        if (
            "least_power_wins" in plan.tags
            and int(card["power"]) > 0
            and self._breaks_least_power_lead(
                observation,
                lane,
                int(card["power"]),
            )
        ):
            return True

        adjacent_bonus = int(card.get("adjacent_power", 0) or 0)
        if adjacent_bonus <= 0:
            return False
        locations = observation.get("locations") or ()
        for adjacent in (lane - 1, lane + 1):
            if not 0 <= adjacent < len(locations):
                continue
            location = registry.try_location(
                str(locations[adjacent].get("def_id", ""))
            )
            if location is None:
                continue
            adjacent_plan = self._plan(location)
            if (
                "least_power_wins" in adjacent_plan.tags
                and self._breaks_least_power_lead(
                    observation,
                    adjacent,
                    adjacent_bonus,
                )
            ):
                return True
        return False

    @staticmethod
    def _breaks_least_power_lead(
        observation: Mapping[str, Any],
        lane: int,
        added_power: int,
    ) -> bool:
        if added_power <= 0:
            return False
        locations = observation.get("locations") or ()
        if lane >= len(locations):
            return False
        own = int(locations[lane].get("player1_power", 0))
        enemy = int(locations[lane].get("player2_power", 0))
        return own >= enemy or own + added_power > enemy

    def _plan(self, location: LocationSpec) -> LocationPlan:
        tags = set(_classify_effects(location.effects))
        override = (
            self.overrides.get(location.def_id)
            or self.overrides.get(location.name)
            or {}
        )
        tags.difference_update(
            str(tag) for tag in override.get("remove_tags", ())
        )
        tags.update(str(tag) for tag in override.get("tags", ()))
        return LocationPlan(
            def_id=location.def_id,
            tags=frozenset(tags),
            effects=tuple(location.effects),
        )

    def _score(
        self,
        observation: Mapping[str, Any],
        action: Action,
        lane: int,
        location: LocationSpec,
        plan: LocationPlan,
        card: Mapping[str, Any],
        registry: Registry,
        tags: frozenset[str],
    ) -> float:
        board = observation.get("board") or [[], []]
        own_lane = (
            board[0][lane]
            if board and lane < len(board[0])
            else ()
        )
        enemy_lane = (
            board[1][lane]
            if len(board) > 1 and lane < len(board[1])
            else ()
        )
        own_count = len(own_lane)
        enemy_count = len(enemy_lane)
        own_power = sum(
            int(item.get("power", 0) or 0) for item in own_lane
        )
        enemy_power = sum(
            int(item.get("power", 0) or 0) for item in enemy_lane
        )
        card_power = int(card["power"])
        prospective_power = own_power + card_power
        score = 0.0

        if "ability_disabled" in tags and bool(card["has_ability"]):
            score -= self.weights["ability_disabled"]
        if "reveal_disabled" in tags and bool(card["on_reveal"]):
            score -= self.weights["ability_disabled"]

        score += self._restriction_score(
            observation,
            lane,
            card,
            plan.effects,
        )

        if "fill_payoff" in tags:
            free_slots = max(0, self.lane_capacity - own_count)
            score += self.weights["fill_payoff"]
            if free_slots == 1:
                score += self.weights["fill_now"]
            else:
                score -= (
                    max(0, free_slots - 1)
                    * self.weights["fill_progress"]
                )

        if "keep_empty" in tags:
            score -= (
                self.weights["keep_empty"]
                * (own_count + 1)
            )

        if "single_card" in tags:
            if own_count == 0:
                score += self.weights["single_card"]
            else:
                score -= self.weights["single_card"] * own_count

        if (
            "max_one_card" in tags
            and own_count + enemy_count >= 1
        ):
            score -= self.weights["blocked"]
        if (
            location.def_id == "RicketyBridge"
            and int(observation.get("turn", 0)) < int(
                observation.get("total_turns", 6)
            )
        ):
            score -= self.weights["blocked"]

        if "ongoing_payoff" in tags and bool(card["ongoing"]):
            score += self.weights["ongoing_payoff"]
        if "reveal_payoff" in tags and bool(card["on_reveal"]):
            score += self.weights["reveal_payoff"]
        if "positive_play" in tags:
            score += self.weights["positive_play"]
        if "card_advantage" in tags:
            score += self.weights["card_advantage"]
        if (
            "destroy_hazard" in tags
            or "scheduled_destroy_hazard" in tags
        ):
            score -= self.weights["destroy_hazard"]
        if "move_hazard" in tags:
            score -= self.weights["move_hazard"]
        if "move_payoff" in tags:
            score += self.weights["move_hazard"]
        if "discard_hazard" in tags:
            score -= self.weights["discard_hazard"]
        if "random_hazard" in tags:
            score -= self.weights["random_hazard"]
        if "power_ignored" in tags:
            score -= self.weights["power_ignored"]
        if "shared_power" in tags:
            score += self.weights["shared_power"]

        if "least_power_wins" in tags:
            if prospective_power < enemy_power:
                score += self.weights["least_power_wins"]
            else:
                score -= self.weights["least_power_wins"]
            score -= max(0, card_power) * 2

        if "more_cards_wins" in tags:
            prospective_count = own_count + 1
            if prospective_count > enemy_count:
                score += self.weights["more_cards"]
            elif prospective_count == enemy_count:
                score += self.weights["more_cards"] / 2

        if "win_spread" in tags:
            if prospective_power > enemy_power:
                score += self.weights["win_spread"]
            elif own_power <= enemy_power < prospective_power:
                score += self.weights["win_spread"] / 2

        if "lose_spread" in tags:
            if prospective_power < enemy_power:
                score += self.weights["win_spread"]
            elif prospective_power == enemy_power:
                score += self.weights["win_spread"] / 2

        if "win_energy" in tags:
            if prospective_power > enemy_power:
                score += self.weights["forced"]
            elif own_power <= enemy_power < prospective_power:
                score += self.weights["forced"] / 2

        if "snap_energy" in tags:
            if int(observation.get("stake", 1)) > 1:
                score += self.weights["forced"] / 2

        for effect in _flatten_effects(plan.effects):
            op = str(effect.get("op", ""))
            amount = float(effect.get("amount", 0) or 0)
            if op == "location_power_aura":
                score += amount * self.weights["power_aura"]
            elif op == "location_end_turn_power":
                score += amount * self.weights["end_turn_power"]
            elif op == "location_power_aura_no_ability":
                if not bool(card["has_ability"]):
                    score += (
                        amount * self.weights["no_ability_payoff"]
                    )
            elif op in {
                "location_power_aura_highest_cost",
                "location_double_highest_power",
            }:
                if self._is_lane_high_card(
                    card,
                    own_lane,
                    use_cost=op.endswith("highest_cost"),
                ):
                    score += self.weights["high_card_payoff"]
            elif op == "location_power_aura_highest_power":
                if self._is_lane_high_card(card, own_lane):
                    score += amount * self.weights["power_aura"]
            elif op == "location_power_aura_cost_eq":
                if int(card["cost"]) == int(effect.get("cost", -1)):
                    score += amount * self.weights["power_aura"]
            elif op == "location_power_aura_cost_in":
                if int(card["cost"]) in {
                    int(value) for value in effect.get("costs", ())
                }:
                    score += amount * self.weights["power_aura"]
            elif op == "location_power_aura_min_cost":
                if int(card["cost"]) >= int(effect.get("min_cost", 99)):
                    score += amount * self.weights["power_aura"]
            elif op == "location_power_aura_per_snap":
                snaps = max(0, int(observation.get("stake", 1)) - 1)
                score += amount * snaps * self.weights["scalable_power"]
            elif op == "location_power_aura_per_ongoing_owner":
                score += self.weights["scalable_power"]
            elif op == "location_energy_if_power_at_least":
                minimum = int(effect.get("min_power", 0))
                if prospective_power >= minimum:
                    score += self.weights["forced"]
            elif op == "location_cost_delta_cost_eq":
                if int(card["cost"]) == int(effect.get("cost", -1)):
                    score -= amount * self.weights["cost_payoff"]
            elif op == "location_cost_delta_cost_in":
                if int(card["cost"]) in {
                    int(value) for value in effect.get("costs", ())
                }:
                    score -= amount * self.weights["cost_payoff"]
            elif op == "location_cost_delta_min_cost":
                if int(card["cost"]) >= int(effect.get("min_cost", 99)):
                    score -= amount * self.weights["cost_payoff"]
        score += (
            self._generated_created_power_gain(
                observation,
                lane,
                card,
                registry,
            )
            * self.weights["power_aura"]
        )
        if (
            card_power > 0
            and self._switch_hazard_pending(
                plan.effects,
                int(observation.get("turn", 0)),
            )
        ):
            score -= self.weights["blocked"]
        return score

    def _strategy_tags(
        self,
        observation: Mapping[str, Any],
        lane: int,
        tags: frozenset[str],
        effects: Sequence[Mapping[str, Any]],
    ) -> frozenset[str]:
        if (
            "scheduled_destroy_hazard" in tags
            and not self._scheduled_destroy_pending(
                effects,
                int(observation.get("turn", 0)),
            )
        ):
            tags = tags - {"scheduled_destroy_hazard"}
        if self._fill_reward_available(observation, lane, tags):
            return tags
        return tags - {"fill_payoff", "first_fill_payoff"}

    @staticmethod
    def _scheduled_destroy_pending(
        effects: Sequence[Mapping[str, Any]],
        turn: int,
    ) -> bool:
        for effect in effects:
            if effect.get("op") != "location_scheduled_effect":
                continue
            nested_ops = {
                str(item.get("op", ""))
                for item in _flatten_effects(
                    [
                        item
                        for item in effect.get("effects", ())
                        if isinstance(item, Mapping)
                    ]
                )
            }
            if (
                int(effect.get("turn", -1)) >= turn
                and any(
                    nested_op == "destroy"
                    or nested_op.startswith("destroy_")
                    for nested_op in nested_ops
                )
            ):
                return True
        return False

    def _fill_reward_available(
        self,
        observation: Mapping[str, Any],
        lane: int,
        tags: frozenset[str],
    ) -> bool:
        if "first_fill_payoff" not in tags:
            return True
        return first_fill_available(
            observation.get("turn_start_lane_counts"),
            lane,
            capacity=self.lane_capacity,
        )

    @staticmethod
    def _switch_hazard_pending(
        effects: Sequence[Mapping[str, Any]],
        turn: int,
    ) -> bool:
        for effect in effects:
            if effect.get("op") != "location_scheduled_effect":
                continue
            try:
                scheduled_turn = int(effect.get("turn", 0))
            except (TypeError, ValueError):
                continue
            if scheduled_turn < turn:
                continue
            if any(
                isinstance(item, Mapping)
                and item.get("op") == "switch_all_cards_here"
                for item in effect.get("effects", ())
            ):
                return True
        return any(
            isinstance(effect, Mapping)
            and effect.get("op") == "switch_all_cards_here"
            for effect in effects
        )

    def _generated_created_power_gain(
        self,
        observation: Mapping[str, Any],
        source_lane: int,
        card: Mapping[str, Any],
        registry: Registry,
    ) -> int:
        per_location = int(
            card.get("on_reveal_cards_per_other_location", 0)
        )
        if per_location <= 0:
            return 0
        board = observation.get("board") or [[], []]
        own_board = board[0] if board else ()
        locations = observation.get("locations") or ()
        gain = 0
        for lane, item in enumerate(locations):
            if lane == source_lane:
                continue
            if item.get("revealed") is False:
                continue
            location = registry.try_location(
                str(item.get("def_id", ""))
            )
            if location is None or "blocked" in self._plan(location).tags:
                continue
            occupied = (
                len(own_board[lane])
                if lane < len(own_board)
                else 0
            )
            free_slots = max(0, self.lane_capacity - occupied)
            if free_slots == 0:
                continue
            for effect in _flatten_effects(location.effects):
                if effect.get("op") == "location_power_aura_created":
                    gain += (
                        int(effect.get("amount", 0) or 0)
                        * min(per_location, free_slots)
                    )
        return gain

    def _restriction_score(
        self,
        observation: Mapping[str, Any],
        lane: int,
        card: Mapping[str, Any],
        effects: Sequence[Mapping[str, Any]],
    ) -> float:
        turn = int(observation.get("turn", 0))
        play_count, first_lane = self._turn_plays(observation)
        score = 0.0
        for effect in effects:
            op = str(effect.get("op", ""))
            if op == "location_block_play":
                score -= self.weights["blocked"]
            elif op == "location_block_play_on_turn":
                if turn == int(effect.get("turn", -1)):
                    score -= self.weights["blocked"]
            elif op == "location_block_play_on_turns":
                if turn in {
                    int(value) for value in effect.get("turns", ())
                }:
                    score -= self.weights["blocked"]
            elif op == "location_block_play_after_turn":
                if turn > int(effect.get("turn", 99)):
                    score -= self.weights["blocked"]
            elif op == "location_block_power_ge":
                if int(card["power"]) >= int(effect.get("amount", 99)):
                    score -= self.weights["blocked"]
            elif op == "location_one_card_per_turn":
                if self._plays_at_lane(observation, lane) >= 1:
                    score -= self.weights["blocked"]
            elif op == "location_block_first_card":
                if play_count == 0:
                    score -= self.weights["blocked"]
            elif op == "location_block_if_played_previous_turn":
                if self._played_at_lane_on_turn(
                    observation,
                    lane,
                    turn - 1,
                ):
                    score -= self.weights["blocked"]
            elif op == "location_require_first_play":
                if play_count == 0:
                    score += self.weights["first_play"]
                elif first_lane != lane:
                    score -= self.weights["blocked"]
            elif op == "location_require_snap_last_turn":
                if not self._snapped_on_turn(observation, turn - 1):
                    score -= self.weights["blocked"]
            elif op == "location_force_play_here_on_turn":
                if turn == int(effect.get("turn", -1)):
                    score += self.weights["forced"]
            elif op == "location_force_play_here_this_turn":
                score += self.weights["forced"]
            elif op == "location_cost_delta_on_turn":
                amount = float(effect.get("amount", 0) or 0)
                effect_turn = effect.get("turn")
                if effect_turn is None or int(effect_turn) == turn:
                    score -= amount * self.weights["cost_payoff"]
        return score

    @staticmethod
    def _card_state(
        observation: Mapping[str, Any],
        action: Action,
        registry: Registry,
    ) -> dict[str, Any]:
        hand_card = next(
            (
                item
                for item in observation.get("hand", ())
                if item.get("eid") == action.card_eid
            ),
            {},
        )
        spec = registry.try_card(str(action.card_def_id or ""))
        text = str(spec.text).strip().casefold() if spec else ""
        has_ability = bool(
            spec
            and (
                spec.keywords
                or spec.triggers
                or spec.statics
                or text not in {"", "no ability.", "vanilla."}
            )
        )
        return {
            "power": int(
                hand_card.get(
                    "power",
                    spec.power if spec else 0,
                )
            ),
            "cost": int(
                hand_card.get(
                    "cost",
                    spec.cost if spec else 0,
                )
            ),
            "has_ability": has_ability,
            "ongoing": bool(
                spec
                and (
                    "ongoing" in spec.keywords
                    or spec.statics
                )
            ),
            "on_reveal": bool(
                spec
                and (
                    "on_reveal" in spec.keywords
                    or spec.triggers
                )
            ),
            "generates_to_other_locations": bool(
                spec
                and any(
                    str(effect.get("op", ""))
                    in {
                        "add_to_other_locations",
                        "add_copy_to_other_locations",
                    }
                    for trigger in spec.triggers
                    for effect in trigger.get("effects", ())
                )
            ),
            "on_reveal_cards_per_other_location": max(
                (
                    int(effect.get("count", 1) or 1)
                    for trigger in (spec.triggers if spec else ())
                    if trigger.get("event") == "on_reveal"
                    for effect in trigger.get("effects", ())
                    if effect.get("op")
                    in {
                        "add_to_other_locations",
                        "add_copy_to_other_locations",
                    }
                ),
                default=0,
            ),
            "adjacent_power": sum(
                int(effect.get("amount", 0) or 0)
                for effect in (spec.statics if spec else ())
                if effect.get("op") == "aura_adjacent_locations"
            ),
        }

    @staticmethod
    def _is_lane_high_card(
        card: Mapping[str, Any],
        lane: Sequence[Mapping[str, Any]],
        *,
        use_cost: bool = False,
    ) -> bool:
        key = "cost" if use_cost else "power"
        current = int(card[key])
        return all(
            current >= int(item.get(key, 0) or 0)
            for item in lane
        )

    @staticmethod
    def _turn_plays(
        observation: Mapping[str, Any],
    ) -> tuple[int, int | None]:
        turn = int(observation.get("turn", 0))
        player = int(observation.get("player", 0))
        events = [
            event
            for event in observation.get("history", ())
            if isinstance(event, Mapping)
            and event.get("event") == "play"
            and int(event.get("turn", -1)) == turn
            and int(event.get("player", event.get("owner", -1))) == player
        ]
        first_lane = (
            int(events[0]["location"])
            if events and events[0].get("location") is not None
            else None
        )
        return len(events), first_lane

    @staticmethod
    def _plays_at_lane(
        observation: Mapping[str, Any],
        lane: int,
    ) -> int:
        turn = int(observation.get("turn", 0))
        player = int(observation.get("player", 0))
        return sum(
            1
            for event in observation.get("history", ())
            if isinstance(event, Mapping)
            and event.get("event") == "play"
            and int(event.get("turn", -1)) == turn
            and int(event.get("player", event.get("owner", -1))) == player
            and int(event.get("location", -1)) == lane
        )

    @staticmethod
    def _played_at_lane_on_turn(
        observation: Mapping[str, Any],
        lane: int,
        turn: int,
    ) -> bool:
        player = int(observation.get("player", 0))
        return any(
            isinstance(event, Mapping)
            and event.get("event") == "play"
            and int(event.get("turn", -1)) == turn
            and int(event.get("player", event.get("owner", -1))) == player
            and int(event.get("location", -1)) == lane
            for event in observation.get("history", ())
        )

    @staticmethod
    def _snapped_on_turn(
        observation: Mapping[str, Any],
        turn: int,
    ) -> bool:
        player = int(observation.get("player", 0))
        return any(
            isinstance(event, Mapping)
            and event.get("event") == "snap"
            and int(event.get("turn", -1)) == turn
            and int(event.get("player", event.get("owner", -1))) == player
            for event in observation.get("history", ())
        )


def build_location_plans(
    registry: Registry,
    config: Mapping[str, Any] | None = None,
) -> dict[str, LocationPlan]:
    strategy = LocationStrategy.from_config(
        config if config is not None else _base_location_config()
    )
    return strategy.plans(registry)
