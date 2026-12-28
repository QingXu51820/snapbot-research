"""Small, inspectable deck priors layered over the learned policy."""

from __future__ import annotations

import json
import itertools
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from snapbot.cards import Registry
from snapbot.knowledge.strategy_profiles import default_profiles
from snapbot.live.location_strategy import LocationStrategy
from snapbot.types import Action, ActionType

BASE_GAME_STRATEGY_PATH = (
    Path(__file__).resolve().parent
    / "data"
    / "base-game.strategy.json"
)


def _deep_merge(
    base: Mapping[str, Any],
    override: Mapping[str, Any],
) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        current = merged.get(key)
        if isinstance(current, Mapping) and isinstance(value, Mapping):
            merged[key] = _deep_merge(current, value)
        else:
            merged[key] = value
    return merged


@dataclass(frozen=True)
class DeckStrategy:
    ordering_pairs: tuple[tuple[str, str], ...] = ()
    activation_requirements: Mapping[str, tuple[str, ...]] | None = None
    discard_rules: Mapping[str, Mapping[str, Any]] | None = None
    placement_rules: Mapping[str, Any] | None = None
    play_by_turn: Mapping[str, int] | None = None
    conditional_play: Mapping[str, Mapping[str, Any]] | None = None
    combo_requirements: Mapping[str, Mapping[str, Any]] | None = None
    priority_cards: tuple[str, ...] = ()
    nico_spell_priorities: Mapping[str, Mapping[str, Any]] | None = None
    thanos_lane_rules: Mapping[str, Any] | None = None
    combo_notes: tuple[str, ...] = ()
    priority_on_turns: Mapping[int, tuple[str, ...]] | None = None
    activation_rules: Mapping[str, Mapping[str, Any]] | None = None
    max_plays_when_in_play: Mapping[str, Mapping[str, Any]] | None = None
    card_combo_rules: Mapping[str, Mapping[str, Any]] | None = None
    retreat_rules: Mapping[str, Any] | None = None
    snap_rules: Mapping[str, Any] | None = None
    play_selection: Mapping[str, Any] | None = None
    lane_occupancy_rules: Mapping[str, Any] | None = None
    allocation_rules: Mapping[str, Any] | None = None
    game_rules: Mapping[str, Any] | None = None
    deck_id: str | None = None
    location_strategy: LocationStrategy | None = None

    @classmethod
    def load(
        cls,
        path: Path,
        *,
        base_game_path: Path | None = None,
    ) -> "DeckStrategy":
        base_path = base_game_path or BASE_GAME_STRATEGY_PATH
        base_data = (
            json.loads(Path(base_path).read_text(encoding="utf-8"))
            if base_path.is_file()
            else {}
        )
        deck_data = json.loads(Path(path).read_text(encoding="utf-8"))
        data = _deep_merge(base_data, deck_data)
        return cls(
            ordering_pairs=tuple(
                (str(item["before"]), str(item["after"]))
                for item in data.get("ordering_pairs", ())
            ),
            activation_requirements={
                str(card): tuple(str(event) for event in events)
                for card, events in (
                    data.get("activation_requirements") or {}
                ).items()
            },
            discard_rules=dict(data.get("discard_rules") or {}),
            placement_rules=dict(data.get("placement_rules") or {}),
            play_by_turn={
                str(card): int(turn)
                for card, turn in (data.get("play_by_turn") or {}).items()
            },
            conditional_play=dict(data.get("conditional_play") or {}),
            combo_requirements={
                str(card): dict(rule)
                for card, rule in (
                    data.get("combo_requirements") or {}
                ).items()
            },
            priority_cards=tuple(
                str(card) for card in data.get("priority_cards", ())
            ),
            nico_spell_priorities={
                str(spell): dict(rule)
                for spell, rule in (
                    data.get("nico_spell_priorities") or {}
                ).items()
            },
            thanos_lane_rules=dict(data.get("thanos_lane_rules") or {}),
            combo_notes=tuple(str(note) for note in data.get("combo_notes", ())),
            priority_on_turns={
                int(turn): tuple(str(card) for card in cards)
                for turn, cards in (
                    data.get("priority_on_turns") or {}
                ).items()
            },
            activation_rules={
                str(card): dict(rule)
                for card, rule in (
                    data.get("activation_rules") or {}
                ).items()
            },
            max_plays_when_in_play={
                str(card): dict(rule)
                for card, rule in (
                    data.get("max_plays_when_in_play") or {}
                ).items()
            },
            card_combo_rules={
                str(card): dict(rule)
                for card, rule in (
                    data.get("card_combo_rules") or {}
                ).items()
            },
            retreat_rules=dict(data.get("retreat_rules") or {}),
            snap_rules=dict(data.get("snap_rules") or {}),
            play_selection=dict(data.get("play_selection") or {}),
            lane_occupancy_rules=dict(
                data.get("lane_occupancy_rules") or {}
            ),
            allocation_rules=dict(
                data.get("allocation_rules") or {}
            ),
            game_rules=dict(data.get("game_rules") or {}),
            deck_id=data.get("deck_id"),
            location_strategy=LocationStrategy.from_config(
                data.get("location_rules") or {}
            ),
        )

    def _hard_filtered_actions(
        self,
        observation: Mapping[str, Any],
        legal_actions: Sequence[Action],
        registry: Registry,
    ) -> tuple[list[Action], list[Action]]:
        legal = list(legal_actions)
        safe_plays = self._plays_with_safe_lane(
            observation,
            legal,
            registry,
        )
        if safe_plays:
            legal = [
                action
                for action in legal
                if action.type is not ActionType.PLAY
                or action in safe_plays
            ]
        play_actions = [
            action
            for action in legal
            if action.type is ActionType.PLAY
        ]
        non_filling_plays = [
            action
            for action in play_actions
            if not self._would_fill_protected_lane(
                observation,
                action,
                registry,
            )
        ]
        if play_actions and len(non_filling_plays) < len(play_actions):
            legal = [
                action
                for action in legal
                if action.type is not ActionType.PLAY
                or action in non_filling_plays
            ]
        plays = {
            action.card_def_id: action
            for action in legal
            if action.type is ActionType.PLAY and action.card_def_id
        }
        timed_discards = {
            card
            for card in (self.discard_rules or {})
            if card in plays
        }
        blocked_discards = {
            action.card_def_id
            for action in legal
            if action.type is ActionType.PLAY
            and action.card_def_id in timed_discards
            and not self._discard_rule_allows(observation, action)
        }
        if blocked_discards:
            legal = [
                action
                for action in legal
                if not (
                    action.type is ActionType.PLAY
                    and action.card_def_id in blocked_discards
                )
            ]
        hard_rules = {
            str(card): rule
            for card, rule in (self.conditional_play or {}).items()
            if bool(rule.get("hard", False))
        }
        if hard_rules:
            legal = [
                action
                for action in legal
                if action.type is not ActionType.PLAY
                or action.card_def_id not in hard_rules
                or self._condition_met(
                    observation,
                    action,
                    hard_rules[str(action.card_def_id)],
                    registry=registry,
                )
            ]
        return legal, safe_plays

    def admissible_actions(
        self,
        observation: Mapping[str, Any],
        legal_actions: Sequence[Action],
        *,
        registry: Registry,
    ) -> list[Action]:
        legal, _safe_plays = self._hard_filtered_actions(
            observation,
            legal_actions,
            registry,
        )
        return legal

    def adjust(
        self,
        observation: Mapping[str, Any],
        legal_actions: Sequence[Action],
        default: Action,
        *,
        registry: Registry,
    ) -> Action:
        legal = list(legal_actions)
        if not legal:
            return default
        legal, safe_plays = self._hard_filtered_actions(
            observation,
            legal_actions,
            registry,
        )
        plays = {
            action.card_def_id: action
            for action in legal
            if action.type is ActionType.PLAY and action.card_def_id
        }
        if default not in legal:
            default = (
                self._best_play(
                    plays,
                    legal,
                    exclude=set(),
                )
                or next(
                    (
                        action
                        for action in legal
                        if action.type is ActionType.END_TURN
                    ),
                    Action.end_turn(),
                )
            )
        if (
            default.type is ActionType.PLAY
            and default not in safe_plays
            and safe_plays
        ):
            replacement = self._best_play(
                plays,
                legal,
                exclude={default.card_def_id or ""},
                default=default,
            )
            if replacement is not None:
                default = replacement
        if default.type is ActionType.SNAP:
            if self._snap_allowed(observation):
                return default
            replacement = self._best_play(
                plays,
                legal,
                exclude=set(),
            )
            default = (
                replacement
                if replacement is not None
                else next(
                    (
                        action
                        for action in legal
                        if action.type is ActionType.END_TURN
                    ),
                    Action.end_turn(),
                )
            )
        if default.type is ActionType.RETREAT:
            return default
        forced_snap = self._forced_snap(observation, legal)
        if forced_snap is not None:
            return forced_snap
        risk_retreat = self._risk_retreat(observation, legal)
        if risk_retreat is not None:
            return risk_retreat

        capped = self._exact_play_cap(observation, legal, default)
        if capped is not None:
            return self._place_play(
                observation,
                capped,
                legal,
                registry,
            )

        activation = self._preferred_activation(observation, legal)
        if activation is not None:
            return activation

        allocation_final_play = self._final_turn_allocation_play(
            observation,
            legal,
            default=default,
            registry=registry,
        )
        if allocation_final_play is not None:
            return allocation_final_play

        if int(observation.get("turn", 0)) >= int(
            observation.get("total_turns", 6)
        ):
            sequence_play = self._stat_bundle_play(
                observation,
                legal,
                default,
                registry=registry,
            )
            if sequence_play is not None:
                return self._place_play(
                    observation,
                    sequence_play,
                    legal,
                    registry,
                )

        final_power_play = self._final_turn_power_play(
            observation,
            legal,
            default,
            registry=registry,
        )
        if final_power_play is not None:
            return self._place_play(
                observation,
                final_power_play,
                legal,
                registry,
            )

        slot_power_play = self._final_turn_slot_power_play(
            observation,
            legal,
            registry=registry,
        )
        if slot_power_play is not None:
            return self._place_play(
                observation,
                slot_power_play,
                legal,
                registry,
                adjust_lane=False,
            )

        final_growth_play = self._final_turn_growth_play(
            observation,
            legal,
            registry=registry,
        )
        if final_growth_play is not None:
            return self._place_play(
                observation,
                final_growth_play,
                legal,
                registry,
                adjust_lane=False,
            )

        turn = int(observation.get("turn", 0))
        total_turns = int(observation.get("total_turns", 6))
        turn_priority = (self.priority_on_turns or {}).get(turn, ())
        final_priority_source = (self.play_selection or {}).get(
            "final_turn_priority_source"
        )
        uses_final_priority = False
        if (
            final_priority_source is not None
            and turn >= total_turns
            and turn < int(final_priority_source)
        ):
            source_priority = (self.priority_on_turns or {}).get(
                int(final_priority_source),
                turn_priority,
            )
            if source_priority:
                turn_priority = source_priority
                uses_final_priority = True
        current_energy = int(observation.get("energy", 0))
        priority_uses_full_energy = any(
            action.type is ActionType.PLAY
            and action.card_def_id in turn_priority
            and int(
                next(
                    (
                        card.get("cost", 0)
                        for card in observation.get("hand", ())
                        if card.get("eid") == action.card_eid
                    ),
                    0,
                )
            )
            == current_energy
            for action in legal
        ) and turn < total_turns
        if not priority_uses_full_energy:
            if not uses_final_priority:
                for entry in (self.play_selection or {}).get(
                    "priority_before_bundle",
                    (),
                ):
                    if isinstance(entry, Mapping):
                        card_def_id = str(entry.get("card", ""))
                        through_turn = entry.get("through_turn")
                        if (
                            through_turn is not None
                            and turn > int(through_turn)
                        ):
                            continue
                    else:
                        card_def_id = str(entry)
                    selected = self._play_for_card(
                        card_def_id,
                        legal,
                        default,
                    )
                    if selected is not None:
                        return self._place_play(
                            observation,
                            selected,
                            legal,
                            registry,
                        )
            if uses_final_priority or turn in {
                int(priority_turn)
                for priority_turn in (self.play_selection or {}).get(
                    "priority_turns_before_bundle",
                    (),
                )
            }:
                for card_def_id in turn_priority:
                    selected = self._play_for_card(
                        card_def_id,
                        legal,
                        default,
                    )
                    if selected is not None:
                        return self._place_play(
                            observation,
                            selected,
                            legal,
                            registry,
                        )
            energy_bundle = self._stat_bundle_play(
                observation,
                legal,
                default,
                registry=registry,
            )
            if energy_bundle is not None:
                return self._place_play(
                    observation,
                    energy_bundle,
                    legal,
                    registry,
                )
        for card_def_id in turn_priority:
            selected = self._play_for_card(
                card_def_id,
                legal,
                default,
            )
            if selected is not None:
                return self._place_play(
                    observation,
                    selected,
                    legal,
                    registry,
                )

        for before, after in self.ordering_pairs:
            if before in plays and after in plays:
                selected = self._play_for_card(before, legal, default)
                if selected is not None:
                    return self._place_play(
                        observation,
                        selected,
                        legal,
                        registry,
                    )

        for card_def_id in self.priority_cards:
            selected = self._play_for_card(card_def_id, legal, default)
            if selected is not None:
                return self._place_play(
                    observation,
                    selected,
                    legal,
                    registry,
                )

        special_play = self._special_play(observation, legal, registry)
        if special_play is not None:
            return self._place_play(
                observation,
                self._with_default_lane(
                    special_play,
                    default,
                    legal,
                ),
                legal,
                registry,
            )

        preferred_discard = self._preferred_discard_play(
            observation,
            legal,
            default,
        )
        if preferred_discard is not None:
            default = preferred_discard
        elif (
            default.type is ActionType.PLAY
            and default.card_def_id in (self.discard_rules or {})
            and not self._discard_rule_allows(observation, default)
        ):
            alternative = self._best_play(
                plays,
                legal,
                exclude={default.card_def_id or ""},
                    default=default,
            )
            if alternative is not None:
                return self._place_play(
                    observation,
                    alternative,
                    legal,
                    registry,
                )
            return Action.end_turn()

        if default.type is ActionType.PLAY and default.card_def_id:
            lane_adjusted = self._adjust_lane(
                observation,
                default,
                legal,
                registry,
            )
            if lane_adjusted is not None:
                default = lane_adjusted

        if default.type is ActionType.PLAY and default.card_def_id:
            combo_rule = (self.combo_requirements or {}).get(
                default.card_def_id
            )
            if combo_rule is not None and not self._combo_requirement_met(
                observation,
                combo_rule,
            ):
                alternative = self._best_play(
                    plays,
                    legal,
                    exclude={default.card_def_id},
                    default=default,
                )
                if alternative is not None:
                    return self._place_play(
                        observation,
                        alternative,
                        legal,
                        registry,
                    )

            latest_turn = (self.play_by_turn or {}).get(default.card_def_id)
            if (
                latest_turn is not None
                and int(observation.get("turn", 0)) > latest_turn
                and not self._on_board(observation, default.card_def_id)
            ):
                alternative = self._best_play(
                    plays,
                    legal,
                    exclude={default.card_def_id},
                    default=default,
                )
                if alternative is not None:
                    return self._place_play(
                        observation,
                        alternative,
                        legal,
                        registry,
                    )

        if default.type is ActionType.PLAY and default.card_def_id:
            rule = (self.conditional_play or {}).get(default.card_def_id)
            if rule is not None and not self._condition_met(
                observation,
                default,
                rule,
                registry=registry,
            ):
                alternative = self._best_play(
                    plays,
                    legal,
                    exclude={default.card_def_id},
                    default=default,
                )
                if alternative is not None:
                    return self._place_play(
                        observation,
                        alternative,
                        legal,
                        registry,
                    )

        if default.type is ActionType.PLAY:
            stat_play = self._stat_bundle_play(
                observation,
                legal,
                default,
                registry=registry,
            )
            if stat_play is not None:
                default = stat_play
                lane_adjusted = self._adjust_lane(
                    observation,
                    default,
                    legal,
                    registry,
                )
                if lane_adjusted is not None:
                    default = lane_adjusted

        if default.type is ActionType.PLAY and default.card_def_id:
            safe_lane = self._avoid_filling_lane(
                observation,
                default,
                legal,
                registry,
            )
            if safe_lane is not None:
                default = safe_lane
            elif self._would_fill_protected_lane(
                observation,
                default,
                registry,
            ):
                return next(
                    (
                        action
                        for action in legal
                        if action.type is ActionType.END_TURN
                    ),
                    Action.end_turn(),
                )

        if default.type is ActionType.PLAY and default.card_def_id:
            lane_adjusted = self._special_lane(
                observation,
                default,
                legal,
                registry,
            )
            if lane_adjusted is not None:
                default = lane_adjusted

        if default.type is ActionType.ACTIVATE and default.card_def_id:
            if not self._activation_ready(
                observation,
                default.card_def_id,
            ):
                alternative = self._best_play(
                    plays,
                    legal,
                    exclude=set(),
                )
                if alternative is not None:
                    return self._place_play(
                        observation,
                        alternative,
                        legal,
                        registry,
                    )
                end_turn = next(
                    (
                        action
                        for action in legal
                        if action.type is ActionType.END_TURN
                    ),
                    None,
                )
                return end_turn or Action.end_turn()

        return default

    def _plays_with_safe_lane(
        self,
        observation: Mapping[str, Any],
        legal: Sequence[Action],
        registry: Registry,
    ) -> list[Action]:
        strategy = self.location_strategy
        if strategy is None or not strategy.enabled:
            return [
                action
                for action in legal
                if action.type is ActionType.PLAY
            ]
        safe: list[Action] = []
        for action in legal:
            if action.type is not ActionType.PLAY:
                continue
            candidates = [
                candidate
                for candidate in legal
                if candidate.type is ActionType.PLAY
                and candidate.card_eid == action.card_eid
                and candidate.card_def_id == action.card_def_id
            ]
            if any(
                strategy.evaluate_lane(
                    observation,
                    candidate,
                    registry=registry,
                ).ability_safe
                for candidate in candidates
            ):
                safe.append(action)
        return safe

    def _place_play(
        self,
        observation: Mapping[str, Any],
        action: Action,
        legal: Sequence[Action],
        registry: Registry,
        *,
        adjust_lane: bool = True,
    ) -> Action:
        if action.type is not ActionType.PLAY or not action.card_def_id:
            return action
        adjusted = (
            self._adjust_lane(
                observation,
                action,
                legal,
                registry,
            )
            if adjust_lane
            else None
        )
        placed = adjusted or action
        safe_lane = self._avoid_filling_lane(
            observation,
            placed,
            legal,
            registry,
        )
        if safe_lane is not None:
            return safe_lane
        if self._would_fill_protected_lane(
            observation,
            placed,
            registry,
        ):
            return next(
                (
                    candidate
                    for candidate in legal
                    if candidate.type is ActionType.END_TURN
                ),
                Action.end_turn(),
            )
        return placed

    def _exact_play_cap(
        self,
        observation: Mapping[str, Any],
        legal: Sequence[Action],
        default: Action,
    ) -> Action | None:
        if default.type is not ActionType.PLAY:
            return None
        turn = int(observation.get("turn", 0))
        player = int(observation.get("player", 0))
        plays_this_turn = sum(
            1
            for event in observation.get("history", ())
            if isinstance(event, Mapping)
            and event.get("event") == "play"
            and int(event.get("turn", -1)) == turn
            and int(
                event.get("player", event.get("owner", -1))
            )
            == player
        )
        for card_def_id, rule in (
            self.max_plays_when_in_play or {}
        ).items():
            through_turn = int(rule.get("through_turn", 99))
            if (
                turn <= through_turn
                and self._on_board(observation, card_def_id)
                and plays_this_turn >= int(rule.get("max_plays", 1))
            ):
                return next(
                    (
                        action
                        for action in legal
                        if action.type is ActionType.END_TURN
                    ),
                    None,
                )
        return None

    def _risk_retreat(
        self,
        observation: Mapping[str, Any],
        legal: Sequence[Action],
    ) -> Action | None:
        rule = self.retreat_rules or {}
        if not rule or int(observation.get("turn", 0)) < int(
            rule.get("min_turn", 5)
        ):
            return None
        if (
            rule.get("require_opponent_snap", True)
            and int(observation.get("opponent_snaps", 0)) <= 0
        ):
            return None
        lane_power = observation.get("lane_power") or [[], []]
        if len(lane_power) < 2:
            return None
        diffs = [
            int(lane_power[0][index]) - int(lane_power[1][index])
            for index in range(min(len(lane_power[0]), len(lane_power[1])))
        ]
        losing = sum(diff < 0 for diff in diffs)
        deficit = -sum(min(0, diff) for diff in diffs)
        should_retreat = losing >= int(rule.get("losing_lanes", 2)) and (
            deficit >= int(rule.get("deficit", 6))
            or losing >= 3
        )
        if not should_retreat:
            return None
        return next(
            (
                action
                for action in legal
                if action.type is ActionType.RETREAT
            ),
            None,
        )

    def _snap_allowed(self, observation: Mapping[str, Any]) -> bool:
        rule = self.snap_rules or {}
        if not rule:
            return True
        if int(observation.get("turn", 0)) < int(
            rule.get("min_turn", 4)
        ):
            return False
        lane_power = observation.get("lane_power") or [[], []]
        if len(lane_power) < 2:
            return False
        diffs = [
            int(lane_power[0][index]) - int(lane_power[1][index])
            for index in range(min(len(lane_power[0]), len(lane_power[1])))
        ]
        winning_lanes = sum(diff > 0 for diff in diffs)
        return (
            winning_lanes >= int(rule.get("min_winning_lanes", 2))
            and sum(diffs) >= int(rule.get("min_total_advantage", 0))
        )

    def _forced_snap(
        self,
        observation: Mapping[str, Any],
        legal: Sequence[Action],
    ) -> Action | None:
        rule = self.snap_rules or {}
        if int(observation.get("turn", 0)) < int(
            rule.get("force_min_turn", 5)
        ):
            return None
        lane_power = observation.get("lane_power") or [[], []]
        if len(lane_power) < 2:
            return None
        diffs = [
            int(lane_power[0][index]) - int(lane_power[1][index])
            for index in range(min(len(lane_power[0]), len(lane_power[1])))
        ]
        winning_lanes = sum(diff > 0 for diff in diffs)
        if winning_lanes < int(
            rule.get("force_min_winning_lanes", len(diffs))
        ):
            return None
        if sum(diffs) < int(rule.get("force_min_total_advantage", 6)):
            return None
        return next(
            (
                action
                for action in legal
                if action.type is ActionType.SNAP
            ),
            None,
        )

    def _stat_bundle_play(
        self,
        observation: Mapping[str, Any],
        legal: Sequence[Action],
        default: Action,
        *,
        registry: Registry,
    ) -> Action | None:
        rule = self.play_selection or {}
        if not rule.get("maximize_energy", False):
            return None
        hand = {
            int(card["eid"]): card
            for card in observation.get("hand", ())
            if card.get("eid") is not None
        }
        candidates: dict[int, list[Action]] = {}
        for action in legal:
            if action.type is not ActionType.PLAY or action.card_eid is None:
                continue
            card_def_id = action.card_def_id or ""
            if not self._strategy_allows_play(
                observation,
                action,
                registry=registry,
            ):
                continue
            candidates.setdefault(int(action.card_eid), []).append(action)
        if len(candidates) <= 1:
            return None
        energy = int(observation.get("energy", 0))
        specs = {
            eid: spec
            for eid, card in hand.items()
            if (
                spec := registry.try_card(str(card.get("def_id", "")))
            )
            is not None
        }
        board_cards = [
            card
            for lane in (observation.get("board") or [[], []])[0][:3]
            for card in lane
        ]

        def growth_weight(eid: int) -> int:
            spec = specs.get(eid)
            if spec is None:
                return 0
            total = 0
            for trigger in spec.triggers:
                if trigger.get("event") != "after_you_play":
                    continue
                for effect in trigger.get("effects", ()):
                    if effect.get("op") == "modify_power":
                        total += int(effect.get("amount", 0))
            return total

        def card_power(eid: int) -> int:
            card = hand.get(eid, {})
            value = card.get("power")
            if value is not None:
                return int(value)
            spec = specs.get(eid)
            return int(spec.power) if spec is not None else 0

        def card_cost(eid: int) -> int:
            card = hand.get(eid, {})
            value = card.get("cost")
            if value is not None:
                return int(value)
            spec = specs.get(eid)
            return int(spec.cost) if spec is not None else 0

        def ordered_value(
            chosen: Sequence[int],
            first_eid: int,
        ) -> int:
            def value(order: Sequence[int]) -> int:
                total = sum(card_power(eid) for eid in order)
                for index, eid in enumerate(order):
                    later = len(order) - index - 1
                    spec = specs.get(eid)
                    if spec is None:
                        continue
                    for trigger in spec.triggers:
                        if trigger.get("event") != "after_you_play":
                            continue
                        for effect in trigger.get("effects", ()):
                            if effect.get("op") == "modify_power":
                                total += int(effect.get("amount", 0)) * later

                for board_card in board_cards:
                    board_spec = registry.try_card(
                        str(board_card.get("def_id", ""))
                    )
                    if board_spec is None:
                        continue
                    for trigger in board_spec.triggers:
                        if trigger.get("event") != "after_you_play":
                            continue
                        params = trigger.get("params") or {}
                        later = len(order)
                        if params.get("here_only"):
                            lane = int(board_card.get("location", 0))
                            free = max(
                                0,
                                self._lane_capacity()
                                - len(
                                    (observation.get("board") or [[], []])[
                                        0
                                    ][lane]
                                ),
                            )
                            later = min(later, free)
                        for effect in trigger.get("effects", ()):
                            if effect.get("op") == "modify_power":
                                total += int(effect.get("amount", 0)) * later

                final_hand = max(0, len(hand) - len(order))
                for eid in order:
                    spec = specs.get(eid)
                    if spec is None:
                        continue
                    total += self._hand_size_power_bonus(
                        spec.statics,
                        hand_count=final_hand,
                    )
                if final_hand <= 1 and len(hand) > 1:
                    total += sum(
                        self._hand_size_power_bonus(
                            board_spec.statics,
                            hand_count=final_hand,
                        )
                        for board_card in board_cards
                        if (
                            board_spec := registry.try_card(
                                str(board_card.get("def_id", ""))
                            )
                        )
                        is not None
                    )
                return total

            rest = [eid for eid in chosen if eid != first_eid]
            if len(rest) > 6:
                rest = sorted(
                    rest,
                    key=lambda eid: (
                        growth_weight(eid),
                        card_power(eid),
                        -card_cost(eid),
                    ),
                    reverse=True,
                )[:6]
            return max(
                value((first_eid, *permutation))
                for permutation in itertools.permutations(rest)
            )

        best: tuple[tuple[int, int, int, int], Action] | None = None
        eids = list(candidates)
        for first_eid, actions in candidates.items():
            first = hand.get(first_eid, {})
            first_cost = card_cost(first_eid)
            if first_cost > energy:
                continue
            others = [eid for eid in eids if eid != first_eid]
            for mask in range(1 << len(others)):
                chosen = [first_eid]
                used = first_cost
                for index, eid in enumerate(others):
                    if mask & (1 << index):
                        used += card_cost(eid)
                        chosen.append(eid)
                if used > energy:
                    continue
                projected_power = ordered_value(chosen, first_eid)
                final_hand = max(0, len(hand) - len(chosen))
                first_spec = specs.get(first_eid)
                first_hand_bonus = (
                    self._hand_size_power_bonus(
                        first_spec.statics,
                        hand_count=final_hand,
                    )
                    if first_spec is not None
                    else 0
                )
                score = (
                    projected_power,
                    used,
                    first_hand_bonus,
                    card_power(first_eid),
                )
                if best is None or score > best[0]:
                    best_action = actions[0]
                    best = (score, best_action)
        return best[1] if best is not None else None

    def _final_turn_allocation_play(
        self,
        observation: Mapping[str, Any],
        legal: Sequence[Action],
        *,
        default: Action,
        registry: Registry,
    ) -> Action | None:
        if (self.allocation_rules or {}).get("mode") != "win_two_lanes":
            return None
        if int(observation.get("turn", 0)) < int(
            observation.get("total_turns", 6)
        ):
            return None
        plays = [
            action
            for action in legal
            if (
                action.type is ActionType.PLAY
                and action.card_eid is not None
                and action.location is not None
            )
        ]
        if not plays:
            return None
        lane_power = observation.get("lane_power") or [[], []]
        if len(lane_power) < 2 or len(lane_power[0]) < 3:
            return None
        current = [
            int(lane_power[0][lane]) - int(lane_power[1][lane])
            for lane in range(3)
        ]
        current_has_two_lanes = sorted(current)[1] > 0
        if current_has_two_lanes:
            return None

        def score(action: Action) -> tuple[bool, float, int, int]:
            gains = self._projected_play_power_by_lane(
                observation,
                action,
                registry=registry,
                capacity=self._lane_capacity(),
            )
            projected = [
                current[lane] + gains[lane]
                for lane in range(3)
            ]
            ranked = sorted(projected)
            second = float(ranked[1])
            overkill = max(0.0, float(ranked[2] - max(second, 0.0)))
            allocation = (
                math.tanh(second / 3.0)
                - 0.35 * math.tanh(overkill / 10.0)
            )
            card = next(
                (
                    item
                    for item in observation.get("hand", ())
                    if int(item.get("eid", -1)) == int(action.card_eid)
                ),
                {},
            )
            return (
                second > 0.0,
                allocation,
                sum(gains),
                -int(card.get("cost", 0)),
            )

        ordered = sorted(
            plays,
            key=lambda action: (
                score(action),
                -int(action.location or 0),
            ),
            reverse=True,
        )
        best = ordered[0]
        best_score = score(best)
        if not best_score[0]:
            return None
        default_play = next(
            (
                action
                for action in plays
                if action.type is default.type
                and action.card_eid == default.card_eid
                and action.location == default.location
            ),
            None,
        )
        if default_play is None:
            default_play = next(
                (
                    action
                    for action in plays
                    if action.card_eid == default.card_eid
                ),
                None,
            )
        if default_play is not None:
            default_score = score(default_play)
            if (
                not best_score[0] > default_score[0]
                and best_score[1] < default_score[1] + 0.12
            ):
                return None
        return best

    @staticmethod
    def _projected_play_power_by_lane(
        observation: Mapping[str, Any],
        action: Action,
        *,
        registry: Registry,
        capacity: int,
    ) -> list[int]:
        gains = [0, 0, 0]
        location = int(action.location or 0)
        hand = [
            item
            for item in observation.get("hand", ())
            if isinstance(item, Mapping)
        ]
        card = next(
            (
                item
                for item in hand
                if int(item.get("eid", -1)) == int(action.card_eid)
            ),
            {},
        )
        spec = registry.try_card(str(action.card_def_id or ""))
        if spec is None:
            return gains
        base_power = int(card.get("power", spec.power))
        gains[location] += base_power
        board = observation.get("board") or [[], []]
        after_count = len(board[0][location]) + 1
        after_hand = max(0, len(hand) - 1)
        for static in spec.statics:
            op = str(static.get("op"))
            amount = int(static.get("amount", 0))
            if op == "conditional_power":
                condition = static.get("condition")
                if not isinstance(condition, Mapping):
                    continue
                condition_op = str(condition.get("op"))
                if (
                    condition_op == "hand_size_at_most"
                    and after_hand <= int(condition.get("n", 0))
                ) or (
                    condition_op == "side_full_here"
                    and after_count >= capacity
                ):
                    gains[location] += amount
            elif op == "aura_filtered_cards":
                cost_eq = int(static.get("cost_eq", -1))
                for lane, cards in enumerate(board[0][:3]):
                    for item in cards:
                        item_spec = registry.try_card(
                            str(item.get("def_id", ""))
                        )
                        if item_spec is not None and item_spec.cost == cost_eq:
                            gains[lane] += amount
            elif op == "aura_other_cards":
                for lane, cards in enumerate(board[0][:3]):
                    gains[lane] += amount * len(cards)

        for lane, cards in enumerate(board[0][:3]):
            for item in cards:
                item_spec = registry.try_card(str(item.get("def_id", "")))
                if item_spec is None:
                    continue
                for trigger in item_spec.triggers:
                    if trigger.get("event") != "after_you_play":
                        continue
                    params = trigger.get("params") or {}
                    if params.get("here_only") and lane != location:
                        continue
                    for effect in trigger.get("effects", ()):
                        if effect.get("op") == "modify_power":
                            gains[lane] += int(effect.get("amount", 0))

        for trigger in spec.triggers:
            if trigger.get("event") != "on_reveal":
                continue
            for effect in trigger.get("effects", ()):
                op = str(effect.get("op", ""))
                if op != "add_to_other_locations":
                    continue
                token = registry.try_card(
                    str(effect.get("card_def_id", ""))
                )
                if token is None:
                    continue
                for lane in range(3):
                    if lane != location:
                        gains[lane] += token.power * int(
                            effect.get("count", 1)
                        )
        return gains

    def _final_turn_power_play(
        self,
        observation: Mapping[str, Any],
        legal: Sequence[Action],
        default: Action,
        *,
        registry: Registry,
    ) -> Action | None:
        if int(observation.get("turn", 0)) < int(
            observation.get("total_turns", 6)
        ):
            return None
        hand = {
            int(card["eid"]): card
            for card in observation.get("hand", ())
            if card.get("eid") is not None
        }
        specs = {
            eid: spec
            for eid, card in hand.items()
            if (
                spec := registry.try_card(str(card.get("def_id", "")))
            )
            is not None
        }
        payoff_eids = {
            eid
            for eid, spec in specs.items()
            if self._hand_size_power_bonus(spec.statics, hand_count=0)
        }
        if not payoff_eids:
            return None
        representatives: dict[int, Action] = {}
        for action in legal:
            if (
                action.type is ActionType.PLAY
                and action.card_eid is not None
                and int(action.card_eid) in specs
            ):
                representatives.setdefault(int(action.card_eid), action)
        if len(representatives) <= 1:
            return None
        energy = int(observation.get("energy", 0))
        eids = list(representatives)
        best_score: tuple[int, int, int, int, int] | None = None
        best_action: Action | None = None
        for first_eid in eids:
            first = hand[first_eid]
            first_cost = int(first.get("cost", 0))
            if first_cost > energy:
                continue
            others = [eid for eid in eids if eid != first_eid]
            for mask in range(1 << len(others)):
                chosen = [first_eid]
                used = first_cost
                for index, eid in enumerate(others):
                    if mask & (1 << index):
                        used += int(hand[eid].get("cost", 0))
                        chosen.append(eid)
                if used > energy:
                    continue
                remaining = len(hand) - len(chosen)
                power = sum(
                    int(
                        hand[eid].get(
                            "power",
                            specs[eid].power,
                        )
                    )
                    for eid in chosen
                )
                power += sum(
                    self._hand_size_power_bonus(
                        specs[eid].statics,
                        hand_count=remaining,
                    )
                    for eid in chosen
                )
                first_power = int(
                    first.get("power", specs[first_eid].power)
                )
                score = (
                    power,
                    -remaining,
                    int(first_eid in payoff_eids),
                    used,
                    first_power,
                )
                if best_score is None or score > best_score:
                    best_score = score
                    best_action = self._with_default_lane(
                        representatives[first_eid],
                        default,
                        legal,
                    )
        return best_action

    @staticmethod
    def _hand_size_power_bonus(
        statics: Sequence[Mapping[str, Any]],
        *,
        hand_count: int,
    ) -> int:
        bonus = 0
        for static in statics:
            if static.get("op") != "conditional_power":
                continue
            condition = static.get("condition")
            if (
                not isinstance(condition, Mapping)
                or condition.get("op") != "hand_size_at_most"
            ):
                continue
            try:
                maximum = int(condition["n"])
                amount = int(static.get("amount", 0))
            except (KeyError, TypeError, ValueError):
                continue
            if hand_count <= maximum:
                bonus += amount
        return bonus

    def _final_turn_slot_power_play(
        self,
        observation: Mapping[str, Any],
        legal: Sequence[Action],
        *,
        registry: Registry,
    ) -> Action | None:
        if int(observation.get("turn", 0)) < int(
            observation.get("total_turns", 6)
        ):
            return None
        board = observation.get("board") or [[], []]
        if not board or len(board[0]) < 3:
            return None
        hand = {
            int(card["eid"]): card
            for card in observation.get("hand", ())
            if card.get("eid") is not None
        }
        locations = observation.get("locations") or []
        lane_power = observation.get("lane_power") or [[], []]
        capacity = self._lane_capacity()
        best_score: tuple[int, int, int, int] | None = None
        best_action: Action | None = None
        for action in legal:
            if (
                action.type is not ActionType.PLAY
                or action.card_eid is None
                or action.location is None
            ):
                continue
            lane = int(action.location)
            if lane >= len(board[0]):
                continue
            card = hand.get(int(action.card_eid))
            spec = registry.try_card(str(action.card_def_id or ""))
            if card is None or spec is None:
                continue
            current_count = len(board[0][lane])
            fills = (
                current_count < capacity
                and current_count + 1 >= capacity
            )
            if not fills:
                continue
            slot_bonus = self._side_full_power_bonus(spec.statics)
            for board_card in board[0][lane]:
                board_spec = registry.try_card(
                    str(board_card.get("def_id", ""))
                )
                if board_spec is not None:
                    slot_bonus += self._side_full_power_bonus(
                        board_spec.statics
                    )
            if slot_bonus <= 0:
                continue
            base_power = int(card.get("power", spec.power))
            own_power = int(
                locations[lane].get(
                    "player1_power",
                    (
                        lane_power[0][lane]
                        if lane_power and lane < len(lane_power[0])
                        else 0
                    ),
                )
                if lane < len(locations)
                else 0
            )
            enemy_power = int(
                locations[lane].get(
                    "player2_power",
                    (
                        lane_power[1][lane]
                        if len(lane_power) > 1
                        and lane < len(lane_power[1])
                        else 0
                    ),
                )
                if lane < len(locations)
                else 0
            )
            if (
                own_power > enemy_power
                or own_power + base_power + slot_bonus <= enemy_power
            ):
                continue
            score = (
                base_power + slot_bonus,
                slot_bonus,
                -int(card.get("cost", spec.cost)),
                -lane,
            )
            if best_score is None or score > best_score:
                best_score = score
                best_action = action
        return best_action

    @staticmethod
    def _side_full_power_bonus(
        statics: Sequence[Mapping[str, Any]],
    ) -> int:
        bonus = 0
        for static in statics:
            if static.get("op") != "conditional_power":
                continue
            condition = static.get("condition")
            if (
                not isinstance(condition, Mapping)
                or condition.get("op") != "side_full_here"
            ):
                continue
            try:
                bonus += int(static.get("amount", 0))
            except (TypeError, ValueError):
                continue
        return bonus

    def _final_turn_growth_play(
        self,
        observation: Mapping[str, Any],
        legal: Sequence[Action],
        *,
        registry: Registry,
    ) -> Action | None:
        if int(observation.get("turn", 0)) < int(
            observation.get("total_turns", 6)
        ):
            return None
        growth_cards = tuple(
            str(card)
            for card in (self.play_selection or {}).get(
                "final_turn_growth_cards",
                (),
            )
        )
        if not growth_cards:
            return None
        board = observation.get("board") or [[], []]
        counts = [
            len(lane)
            for lane in (board[0] if board else ())
        ]
        plays = [
            action
            for action in legal
            if action.type is ActionType.PLAY and action.card_eid is not None
        ]
        for card_def_id in growth_cards:
            candidates = [
                action
                for action in plays
                if action.card_def_id == card_def_id
            ]
            if not candidates:
                continue
            growth_eids = {int(action.card_eid) for action in candidates}
            followups = [
                action
                for action in plays
                if int(action.card_eid) not in growth_eids
            ]
            if not followups:
                continue
            available = [
                action
                for action in candidates
                if any(
                    followup.location == action.location
                    for followup in followups
                )
            ]
            if available:
                return max(
                    available,
                    key=lambda action: self._final_growth_lane_key(
                        observation,
                        action,
                        followups,
                        counts,
                    ),
                )
        return None

    @staticmethod
    def _final_growth_lane_key(
        observation: Mapping[str, Any],
        action: Action,
        followups: Sequence[Action],
        counts: Sequence[int],
    ) -> tuple[int, float, float, int, int]:
        lane = int(action.location or 0)
        hand = {
            int(card["eid"]): card
            for card in observation.get("hand", ())
            if card.get("eid") is not None
        }
        remaining_energy = max(
            0,
            int(observation.get("energy", 0))
            - int(hand.get(int(action.card_eid or -1), {}).get("cost", 0)),
        )
        followup_cards = {
            int(candidate.card_eid): hand[int(candidate.card_eid)]
            for candidate in followups
            if candidate.card_eid is not None
            and int(candidate.card_eid) in hand
        }
        selected_followups: list[Mapping[str, Any]] = []
        for card in sorted(
            followup_cards.values(),
            key=lambda item: (
                -int(item.get("power", 0) or 0),
                int(item.get("cost", 0) or 0),
            ),
        ):
            cost = int(card.get("cost", 0) or 0)
            if cost <= remaining_energy:
                selected_followups.append(card)
                remaining_energy -= cost
        gain = int(
            hand.get(int(action.card_eid or -1), {}).get("power", 0) or 0
        )
        gain += sum(
            int(card.get("power", 0) or 0)
            for card in selected_followups
        )
        lane_power = observation.get("lane_power") or [[], []]
        own = float(
            lane_power[0][lane] if lane < len(lane_power[0]) else 0
        )
        differences = []
        for index in range(3):
            ours = float(
                lane_power[0][index]
                if index < len(lane_power[0])
                else 0
            )
            enemy = float(
                lane_power[1][index]
                if len(lane_power) > 1 and index < len(lane_power[1])
                else 0
            )
            differences.append(
                ours + gain - enemy if index == lane else ours - enemy
            )
        differences.sort()
        wins = sum(difference > 0 for difference in differences)
        second = differences[1]
        overkill = max(
            0.0,
            differences[2] - max(second, 0.0),
        )
        return (
            wins,
            second,
            -overkill,
            -int(counts[lane] if lane < len(counts) else 0),
            -lane,
        )

    def _final_turn_growth_lane(
        self,
        observation: Mapping[str, Any],
        action: Action,
        alternatives: Sequence[Action],
    ) -> Action | None:
        if int(observation.get("turn", 0)) < int(
            observation.get("total_turns", 6)
        ):
            return None
        growth_cards = {
            str(card)
            for card in (self.play_selection or {}).get(
                "final_turn_growth_cards",
                (),
            )
        }
        if not growth_cards or action.card_def_id in growth_cards:
            return None
        board = observation.get("board") or [[], []]
        if not board:
            return None
        lanes = [
            lane
            for lane in range(len(board[0]))
            if any(
                str(card.get("def_id")) in growth_cards
                for card in board[0][lane]
            )
        ]
        candidates = [
            candidate
            for candidate in alternatives
            if int(candidate.location or 0) in lanes
        ]
        if not candidates:
            return None
        return max(
            candidates,
            key=lambda candidate: (
                -len(board[0][int(candidate.location or 0)]),
                -int(candidate.location or 0),
            ),
        )

    def _avoid_filling_lane(
        self,
        observation: Mapping[str, Any],
        action: Action,
        legal: Sequence[Action],
        registry: Registry,
    ) -> Action | None:
        if not self._would_fill_protected_lane(
            observation,
            action,
            registry,
        ):
            return None
        board = observation.get("board") or [[], []]
        if not board or len(board[0]) < 3:
            return None
        alternatives = [
            candidate
            for candidate in legal
            if candidate.type is ActionType.PLAY
            and candidate.card_eid == action.card_eid
            and candidate.card_def_id == action.card_def_id
            and candidate.location is not None
            and int(candidate.location) < len(board[0])
            and not self._would_fill_protected_lane(
                observation,
                candidate,
                registry,
            )
        ]
        if not alternatives:
            return None
        return min(
            alternatives,
            key=lambda candidate: (
                sum(self._projected_lane_counts(
                    observation,
                    candidate,
                    registry,
                )),
                int(candidate.location or 0),
            ),
        )

    def _would_fill_protected_lane(
        self,
        observation: Mapping[str, Any],
        action: Action,
        registry: Registry,
    ) -> bool:
        rule = self.lane_occupancy_rules or {}
        before_turn = self._fill_protection_cutoff(observation)
        if before_turn is None or int(observation.get("turn", 0)) >= int(
            before_turn
        ):
            return False
        board = observation.get("board") or [[], []]
        lane = int(action.location or 0)
        capacity = self._lane_capacity()
        if not board or lane >= len(board[0]):
            return False
        current_counts = [len(cards) for cards in board[0]]
        generated = self._generated_other_lane_cards(
            action,
            registry,
        )
        for projected_lane, count in enumerate(
            self._projected_lane_counts(
                observation,
                action,
                registry,
            )
        ):
            if count < capacity:
                continue
            if current_counts[projected_lane] >= capacity:
                if projected_lane == lane:
                    return True
                continue
            if projected_lane == lane:
                if self._lane_is_fill_payoff(
                    observation,
                    action,
                    registry,
                ):
                    continue
            else:
                generated_def_id, _generated_count = generated.get(
                    projected_lane,
                    ("", 0),
                )
                generated_action = Action.play(
                    int(action.card_eid or 0),
                    projected_lane,
                    generated_def_id or None,
                )
                if self._lane_is_fill_payoff(
                    observation,
                    generated_action,
                    registry,
                ):
                    continue
            return True
        return False

    def _generated_other_lane_cards(
        self,
        action: Action,
        registry: Registry,
    ) -> dict[int, tuple[str, int]]:
        if (
            action.type is not ActionType.PLAY
            or action.location is None
            or not action.card_def_id
        ):
            return {}
        spec = registry.try_card(action.card_def_id)
        if spec is None:
            return {}
        counts: dict[int, tuple[str, int]] = {}
        for trigger in spec.triggers:
            if trigger.get("event") != "on_reveal":
                continue
            for effect in trigger.get("effects", ()):
                operator = effect.get("op")
                if operator not in {
                    "add_to_other_locations",
                    "add_copy_to_other_locations",
                }:
                    continue
                count = max(0, int(effect.get("count", 1) or 1))
                generated_def_id = str(
                    effect.get("card_def_id")
                    or (
                        action.card_def_id
                        if operator == "add_copy_to_other_locations"
                        else ""
                    )
                )
                for lane in range(3):
                    if lane == int(action.location):
                        continue
                    previous_def_id, previous_count = counts.get(
                        lane,
                        (generated_def_id, 0),
                    )
                    counts[lane] = (
                        previous_def_id or generated_def_id,
                        previous_count + count,
                    )
        return counts

    def _projected_lane_counts(
        self,
        observation: Mapping[str, Any],
        action: Action,
        registry: Registry,
    ) -> list[int]:
        board = observation.get("board") or [[], []]
        counts = [
            len(lane)
            for lane in (board[0] if board else ())
        ]
        if action.type is not ActionType.PLAY or action.location is None:
            return counts
        lane = int(action.location)
        if 0 <= lane < len(counts):
            counts[lane] += 1
        for generated_lane, (_def_id, count) in (
            self._generated_other_lane_cards(action, registry).items()
        ):
            if 0 <= generated_lane < len(counts):
                counts[generated_lane] += count
        return counts

    def _fill_protection_cutoff(
        self,
        observation: Mapping[str, Any],
    ) -> int | None:
        rule = self.lane_occupancy_rules or {}
        configured = rule.get("avoid_filling_before_turn")
        if configured is None:
            return None
        cutoff = int(configured)
        if bool(rule.get("avoid_filling_until_final_turn", False)):
            cutoff = max(
                cutoff,
                int(observation.get("total_turns", cutoff)),
            )
        return cutoff

    def _lane_is_fill_payoff(
        self,
        observation: Mapping[str, Any],
        action: Action,
        registry: Registry,
    ) -> bool:
        strategy = self.location_strategy
        if strategy is None or not strategy.enabled:
            return False
        return "fill_payoff" in strategy.evaluate_lane(
            observation,
            action,
            registry=registry,
        ).tags

    def _lane_capacity(self) -> int:
        rule = self.lane_occupancy_rules or {}
        configured = rule.get("lane_capacity")
        if configured is not None:
            return max(1, int(configured))
        if self.location_strategy is not None:
            return self.location_strategy.lane_capacity
        return 4

    def _strategy_allows_play(
        self,
        observation: Mapping[str, Any],
        action: Action,
        *,
        registry: Registry,
    ) -> bool:
        card_def_id = action.card_def_id or ""
        combo_rule = (self.combo_requirements or {}).get(card_def_id)
        if combo_rule is not None and not self._combo_requirement_met(
            observation,
            combo_rule,
        ):
            return False
        latest_turn = (self.play_by_turn or {}).get(card_def_id)
        if (
            latest_turn is not None
            and int(observation.get("turn", 0)) > latest_turn
            and not self._on_board(observation, card_def_id)
        ):
            return False
        conditional = (self.conditional_play or {}).get(card_def_id)
        if conditional is not None and not self._condition_met(
            observation,
            action,
            conditional,
            registry=registry,
        ):
            return False
        if (
            card_def_id in (self.discard_rules or {})
            and not self._discard_rule_allows(observation, action)
        ):
            return False
        return True

    def _preferred_activation(
        self,
        observation: Mapping[str, Any],
        legal: Sequence[Action],
    ) -> Action | None:
        if not self.activation_rules:
            return None
        activates = [
            action
            for action in legal
            if action.type is ActionType.ACTIVATE
            and action.card_def_id in self.activation_rules
        ]
        for action in activates:
            rule = self.activation_rules[action.card_def_id or ""]
            if int(observation.get("energy", 0)) < int(
                rule.get("min_unspent_energy", 0)
            ):
                continue
            if len(observation.get("hand", ())) < int(
                rule.get("min_hand", 0)
            ):
                continue
            partner = rule.get("same_lane_in_play")
            if partner:
                location = action.location
                if location is None and action.card_eid is not None:
                    location = self._board_location(
                        observation, action.card_eid
                    )
                if location is None or not self._card_at(
                    observation,
                    str(partner),
                    int(location),
                ):
                    continue
            return action
        return None

    @staticmethod
    def _board_location(
        observation: Mapping[str, Any],
        eid: int,
    ) -> int | None:
        board = observation.get("board") or [[], []]
        if not board:
            return None
        for location, cards in enumerate(board[0]):
            if any(card.get("eid") == eid for card in cards):
                return location
        return None

    def _discard_rule_allows(
        self,
        observation: Mapping[str, Any],
        action: Action,
    ) -> bool:
        rule = (self.discard_rules or {}).get(action.card_def_id or "")
        if rule is None:
            return True
        turn = int(observation.get("turn", 0))
        if turn < int(rule.get("min_turn", 0)):
            return False
        if (
            bool(rule.get("only_on_final_turn", False))
            and turn < int(observation.get("total_turns", 6))
        ):
            return False
        hand = list(observation.get("hand", ()))
        source_eid = action.card_eid
        remaining = [
            card for card in hand
            if source_eid is None or card.get("eid") != source_eid
        ]
        if not remaining:
            return True
        position = str(rule.get("position", "rightmost"))
        target = remaining[0] if position == "leftmost" else remaining[-1]
        target_id = str(target.get("def_id"))
        if rule.get("allow_for_body", False):
            return True
        triggers_in_play = rule.get("trigger_cards_in_play")
        if triggers_in_play:
            return any(
                self._on_board(observation, str(card))
                for card in triggers_in_play
            )
        if target_id in {
            str(card) for card in rule.get("preferred_targets", ())
        }:
            return True
        return any(
            self._has_card(observation, str(card))
            for card in rule.get("trigger_cards", ())
        )

    def _combo_requirement_met(
        self,
        observation: Mapping[str, Any],
        rule: Mapping[str, Any],
    ) -> bool:
        required_on_board = [
            str(card)
            for card in rule.get("requires_any_in_play", ())
        ]
        if required_on_board and not any(
            self._on_board(observation, card)
            for card in required_on_board
        ):
            return False
        required_in_hand = [
            str(card)
            for card in rule.get("requires_any_in_hand", ())
        ]
        if required_in_hand and not any(
            str(card.get("def_id")) in required_in_hand
            for card in observation.get("hand", ())
        ):
            return False
        return True

    def _special_play(
        self,
        observation: Mapping[str, Any],
        legal: Sequence[Action],
        registry: Registry,
    ) -> Action | None:
        special = observation.get("special_state") or {}
        nico = special.get("nico") if isinstance(special, Mapping) else None
        if not isinstance(nico, Mapping):
            return None
        rule = (self.nico_spell_priorities or {}).get(
            str(nico.get("spell"))
        )
        if rule is None:
            return None
        candidates = [
            action
            for action in legal
            if action.type is ActionType.PLAY and action.card_def_id
        ]
        if not candidates:
            return None
        preferred = {
            str(card) for card in rule.get("prefer_def_ids", ())
        }
        keywords = {
            str(keyword) for keyword in rule.get("prefer_keywords", ())
        }
        preferred_locations = {
            str(location).casefold()
            for location in rule.get("prefer_locations", ())
        }
        preferred_turn = rule.get("prefer_turn")
        prefer_losing_locations = bool(
            rule.get("prefer_losing_locations", False)
        )
        maximum = rule.get("max_base_power")
        maximum_exclusive = rule.get("max_base_power_exclusive")
        minimum = rule.get("min_base_power")
        locations = observation.get("locations") or ()
        lane_power = observation.get("lane_power") or [[], []]

        def score(action: Action) -> tuple[float, ...]:
            spec = registry.try_card(str(action.card_def_id))
            base_power = float(spec.power if spec else 0)
            card_keywords = set(spec.keywords if spec else ())
            lane = int(action.location or 0)
            location_id = (
                str(locations[lane].get("def_id", "")).casefold()
                if lane < len(locations)
                else ""
            )
            location_match = location_id in preferred_locations
            turn_match = (
                preferred_turn is not None
                and int(observation.get("turn", 0)) == int(preferred_turn)
            )
            losing_location = False
            if (
                prefer_losing_locations
                and len(lane_power) >= 2
                and lane < len(lane_power[0])
                and lane < len(lane_power[1])
            ):
                losing_location = (
                    float(lane_power[0][lane])
                    < float(lane_power[1][lane])
                )
            return (
                1.0 if str(action.card_def_id) in preferred else 0.0,
                1.0 if keywords & card_keywords else 0.0,
                1.0
                if maximum is None or base_power <= float(maximum)
                else -1.0,
                1.0
                if maximum_exclusive is None
                or base_power < float(maximum_exclusive)
                else -1.0,
                1.0
                if minimum is None or base_power >= float(minimum)
                else -1.0,
                base_power
                if rule.get("prefer_high_power")
                else -base_power,
                -float(spec.cost if spec else 0)
                if rule.get("prefer_low_cost")
                else float(spec.cost if spec else 0),
                1.0 if location_match else 0.0,
                1.0 if turn_match else 0.0,
                1.0 if losing_location else 0.0,
            )

        best = max(candidates, key=score)
        best_score = score(best)
        if not any(
            value > 0
            for value in (
                best_score[0],
                best_score[1],
                best_score[6],
                best_score[7],
                best_score[9],
            )
        ):
            return None
        return best

    def _special_lane(
        self,
        observation: Mapping[str, Any],
        action: Action,
        legal: Sequence[Action],
        registry: Registry,
    ) -> Action | None:
        if action.card_def_id != "ThanosFracturedFrontier":
            return None
        special = observation.get("special_state") or {}
        thanos = special.get("thanos") if isinstance(special, Mapping) else None
        if not isinstance(thanos, Mapping):
            return None
        shots = {
            str(shot) for shot in thanos.get("loaded_shots", ())
        }
        if not shots:
            return None
        rules = self.thanos_lane_rules or {}
        high_value = {
            str(card)
            for card in rules.get("high_value_copy_targets", ())
        }
        alternatives = [
            candidate
            for candidate in legal
            if candidate.type is ActionType.PLAY
            and candidate.card_eid == action.card_eid
            and candidate.card_def_id == action.card_def_id
        ]
        if len(alternatives) <= 1:
            return None
        board = observation.get("board") or [[], []]
        if len(board) < 2:
            return None

        def score(candidate: Action) -> tuple[float, ...]:
            lane = int(candidate.location or 0)
            enemy = [
                int(card.get("power") or 0)
                for card in (
                    board[1][lane] if lane < len(board[1]) else []
                )
            ]
            friendly = (
                board[0][lane] if lane < len(board[0]) else []
            )
            soul_score = 0.0
            if "SoulShot" in shots:
                if enemy and min(enemy) < 0:
                    soul_score -= 100.0
                elif enemy:
                    soul_score += min(enemy)
                    if len(enemy) == 1:
                        soul_score += 10.0
            reality_score = 0.0
            if "RealityShot" in shots and friendly:
                costs = [
                    float(
                        spec.cost
                        if (spec := registry.try_card(
                            str(card.get("def_id", ""))
                        ))
                        else 99
                    )
                    for card in friendly
                ]
                lowest_cost = min(costs)
                copy_targets = [
                    card
                    for card, cost in zip(friendly, costs)
                    if cost == lowest_cost
                ]
                if any(
                    str(card.get("def_id")) in high_value
                    for card in copy_targets
                ):
                    reality_score += 100.0
                reality_score += max(
                    float(card.get("power") or 0)
                    for card in copy_targets
                )
            return (
                soul_score,
                reality_score,
                -float(lane),
            )

        best = max(alternatives, key=score)
        return (
            best
            if int(best.location or 0) != int(action.location or 0)
            else None
        )

    def _preferred_discard_play(
        self,
        observation: Mapping[str, Any],
        legal: Sequence[Action],
        default: Action,
    ) -> Action | None:
        hand = list(observation.get("hand", ()))
        for card_def_id, rule in (self.discard_rules or {}).items():
            actions = [
                action
                for action in legal
                if action.type is ActionType.PLAY
                and action.card_def_id == card_def_id
            ]
            if not actions:
                continue
            source_eid = actions[0].card_eid
            remaining = [
                card for card in hand
                if source_eid is None or card.get("eid") != source_eid
            ]
            if not remaining:
                continue
            position = str(rule.get("position", "rightmost"))
            target = remaining[0] if position == "leftmost" else remaining[-1]
            if (
                str(target.get("def_id"))
                in {
                    str(card)
                    for card in rule.get("preferred_targets", ())
                }
                and self._discard_rule_allows(
                    observation,
                    actions[0],
                )
            ):
                return self._with_default_lane(
                    actions[0],
                    default,
                    legal,
                )
        return None

    @staticmethod
    def _has_card(observation: Mapping[str, Any], def_id: str) -> bool:
        hand = observation.get("hand") or []
        board = observation.get("board") or [[], []]
        return any(card.get("def_id") == def_id for card in hand) or any(
            card.get("def_id") == def_id
            for lane in (board[0] if board else [])
            for card in lane
        )

    def _adjust_lane(
        self,
        observation: Mapping[str, Any],
        action: Action,
        legal: Sequence[Action],
        registry: Registry,
    ) -> Action | None:
        rule = self.placement_rules or {}
        if action.card_def_id in {
            str(card) for card in rule.get("location_sensitive_cards", ())
        }:
            return None
        board = observation.get("board") or [[], []]
        if len(board) < 2:
            return None
        counts = [len(lane) for lane in board[0]]
        current_lane = int(action.location or 0)
        if not 0 <= current_lane < len(counts):
            return None
        alternatives = [
            candidate
            for candidate in legal
            if candidate.type is ActionType.PLAY
            and candidate.card_eid == action.card_eid
            and candidate.card_def_id == action.card_def_id
        ]
        if len(alternatives) <= 1:
            return None
        profiles = default_profiles(registry)
        profile_evaluations = {
            candidate: profiles.evaluate_play(
                candidate.card_def_id,
                (
                    str(
                        observation.get("locations", ())[
                            int(candidate.location or 0)
                        ].get("def_id", "")
                    )
                    if int(candidate.location or 0)
                    < len(observation.get("locations", ()))
                    else ""
                ),
                observation,
                location_index=int(candidate.location or 0),
            )
            for candidate in alternatives
        }
        location_strategy = self.location_strategy
        original_current_eval = None
        if location_strategy is not None and location_strategy.enabled:
            original_current_eval = location_strategy.evaluate_lane(
                observation,
                action,
                registry=registry,
            )
            safe = [
                candidate
                for candidate in alternatives
                if location_strategy.evaluate_lane(
                    observation,
                    candidate,
                    registry=registry,
                ).ability_safe
            ]
            if safe:
                alternatives = safe
        growth_lane = self._final_turn_growth_lane(
            observation,
            action,
            alternatives,
        )
        if growth_lane is not None:
            return growth_lane
        preferences = (rule.get("card_location_preferences") or {}).get(
            action.card_def_id or "",
            (),
        )
        if preferences:
            preferred = self._preferred_lane(
                observation,
                alternatives,
                preferences=preferences,
                registry=registry,
            )
            if (
                preferred is not None
                and int(preferred.location or 0) != current_lane
            ):
                return preferred
        allocation_rule = self.allocation_rules or {}
        if allocation_rule.get("mode") == "win_two_lanes":
            allocation_choice = self._allocation_lane(
                observation,
                alternatives,
                current_lane=current_lane,
                minimum_gain=float(
                    allocation_rule.get("minimum_score_gain", 0.01)
                ),
                margin_scale=float(
                    allocation_rule.get("margin_scale", 3.0)
                ),
                overkill_coefficient=float(
                    allocation_rule.get("overkill_coefficient", 0.35)
                ),
                location_bonus={
                    candidate: 0.6
                    * profile_evaluations[candidate].compatibility
                    for candidate in alternatives
                },
            )
            if allocation_choice is not None:
                return allocation_choice
        if location_strategy is not None and location_strategy.enabled:
            current = next(
                (
                    candidate
                    for candidate in alternatives
                    if int(candidate.location or 0) == current_lane
                ),
                action,
            )
            evaluated = {
                candidate: location_strategy.evaluate_lane(
                    observation,
                    candidate,
                    registry=registry,
                )
                for candidate in alternatives
            }
            best = max(
                alternatives,
                key=lambda candidate: (
                    evaluated[candidate].ability_safe,
                    evaluated[candidate].score
                    + 20.0
                    * profile_evaluations[candidate].compatibility,
                    -counts[int(candidate.location or 0)],
                    -int(candidate.location or 0),
                ),
            )
            current_eval = evaluated.get(current)
            best_eval = evaluated[best]
            should_move = (
                current_eval is None
                and original_current_eval is not None
                and best_eval.ability_safe
                and not original_current_eval.ability_safe
            ) or (
                current_eval is not None
                and (
                    (
                        best_eval.ability_safe
                        and not current_eval.ability_safe
                    )
                    or best_eval.score
                    >= current_eval.score
                    + location_strategy.minimum_score_gain
                )
            )
            profile_current = profile_evaluations.get(current)
            profile_best = profile_evaluations.get(best)
            if (
                profile_current is not None
                and profile_best is not None
                and (
                    profile_best.compatibility
                    >= profile_current.compatibility + 0.1
                )
            ):
                should_move = True
            if (
                should_move
                and int(best.location or 0) != current_lane
            ):
                return best
            return None
        if not bool(rule.get("auto_spread", False)):
            return None
        minimum = min(counts)
        if counts[current_lane] < minimum + int(rule.get("max_stack_advantage", 1)):
            return None

        locations = observation.get("locations") or []
        def score(candidate: Action) -> tuple[int, int, int]:
            lane = int(candidate.location or 0)
            gap = 0
            if lane < len(locations):
                gap = int(locations[lane].get("player1_power", 0)) - int(
                    locations[lane].get("player2_power", 0)
                )
            losing_bonus = 1 if rule.get("prefer_losing") and gap < 0 else 0
            return (-counts[lane], losing_bonus, -gap)

        best = max(alternatives, key=score)
        return best if int(best.location or 0) != current_lane else None

    @staticmethod
    def _allocation_lane(
        observation: Mapping[str, Any],
        alternatives: Sequence[Action],
        *,
        current_lane: int,
        minimum_gain: float,
        margin_scale: float = 3.0,
        overkill_coefficient: float = 0.35,
        location_bonus: Mapping[Action, float] | None = None,
    ) -> Action | None:
        locations = observation.get("locations") or []
        if len(alternatives) <= 1 or len(locations) < 3:
            return None
        hand = {
            int(card["eid"]): card
            for card in observation.get("hand", ())
            if card.get("eid") is not None
        }

        def value(target_lane: int, card_eid: int | None) -> float:
            card_power = float(
                hand.get(int(card_eid or -1), {}).get("power", 0)
            )
            diffs = []
            for lane in range(3):
                own = int(locations[lane].get("player1_power", 0))
                enemy = int(locations[lane].get("player2_power", 0))
                if lane == target_lane:
                    own += card_power
                diffs.append(own - enemy)
            diffs.sort()
            second = diffs[1]
            overkill = max(0.0, diffs[2] - max(second, 0))
            return (
                math.tanh(second / max(margin_scale, 0.001))
                - overkill_coefficient * math.tanh(overkill / 10.0)
            )

        def score(action: Action) -> float:
            return value(
                int(action.location or 0),
                action.card_eid,
            ) + float((location_bonus or {}).get(action, 0.0))

        current = next(
            (
                action
                for action in alternatives
                if int(action.location or 0) == current_lane
            ),
            None,
        )
        if current is None:
            return None
        best = max(
            alternatives,
            key=score,
        )
        if (
            int(best.location or 0) == current_lane
            or score(best) < score(current) + minimum_gain
        ):
            return None
        return best

    def _preferred_lane(
        self,
        observation: Mapping[str, Any],
        alternatives: Sequence[Action],
        *,
        preferences: Sequence[str],
        registry: Registry,
    ) -> Action | None:
        board = observation.get("board") or [[], []]
        if not board:
            return None
        counts = [len(lane) for lane in board[0]]
        capacity = self._lane_capacity()
        locations = observation.get("locations") or []
        card_def_id = next(
            (
                candidate.card_def_id
                for candidate in alternatives
                if candidate.card_def_id
            ),
            None,
        )
        card_spec = (
            registry.try_card(card_def_id)
            if card_def_id
            else None
        )
        needs_ability = bool(
            card_spec
            and (
                card_spec.keywords
                or card_spec.triggers
                or card_spec.statics
            )
        )
        if (
            needs_ability
            and bool(
                (self.game_rules or {}).get(
                    "avoid_disabled_card_text",
                    True,
                )
            )
        ):
            enabled = [
                candidate
                for candidate in alternatives
                if not DeckStrategy._location_disables_card(
                    locations,
                    candidate,
                    registry,
                )
            ]
            if enabled:
                alternatives = enabled

        def score(action: Action) -> tuple[int, ...]:
            lane = int(action.location or 0)
            own = int(
                locations[lane].get("player1_power", 0)
                if lane < len(locations)
                else 0
            )
            enemy = int(
                locations[lane].get("player2_power", 0)
                if lane < len(locations)
                else 0
            )
            values: list[int] = []
            for preference in preferences:
                if preference.startswith("same_lane_as:"):
                    partner = preference.partition(":")[2]
                    values.append(
                        int(DeckStrategy._card_at(observation, partner, lane))
                    )
                elif preference == "fewest_front_row_cards":
                    values.append(
                        -DeckStrategy._front_row_count(board[0], lane)
                    )
                elif preference == "enemy_front_cards":
                    values.append(
                        DeckStrategy._front_row_count(board[1], lane)
                    )
                elif preference == "enemy_front_text":
                    values.append(
                        DeckStrategy._front_row_text_count(
                            board[1], lane, registry
                        )
                    )
                if preference == "negative_power":
                    values.append(int(own < 0))
                elif preference == "center":
                    values.append(int(lane == 1))
                elif preference == "losing":
                    values.append(int(own < enemy))
                elif preference == "winning":
                    values.append(int(own > enemy))
                elif preference == "fills":
                    values.append(
                        int(
                            lane < len(counts)
                            and counts[lane] == capacity
                        )
                    )
                elif preference == "most_cards":
                    values.append(counts[lane] if lane < len(counts) else 0)
                elif preference == "fewest_cards":
                    values.append(
                        -counts[lane] if lane < len(counts) else 0
                    )
                elif preference == "empty":
                    values.append(int(lane < len(counts) and counts[lane] == 0))
                elif preference == "nonempty":
                    values.append(int(lane < len(counts) and counts[lane] > 0))
                elif preference == "front_row_space":
                    values.append(int(lane < len(counts) and counts[lane] < 2))
                elif preference == "most_free_slots":
                    values.append(
                        capacity - counts[lane] if lane < len(counts) else 0
                    )
                elif preference == "most_other_free_slots":
                    values.append(
                        sum(
                            max(0, capacity - candidate_count)
                            for other_lane, candidate_count in enumerate(counts)
                            if other_lane != lane
                            and not (
                                other_lane < len(locations)
                                and bool(locations[other_lane].get("blocked"))
                            )
                        )
                    )
                else:
                    values.append(0)
            return tuple(values)

        return max(alternatives, key=score)

    @staticmethod
    def _location_disables_card(
        locations: Sequence[Mapping[str, Any]],
        action: Action,
        registry: Registry,
    ) -> bool:
        lane = int(action.location or 0)
        if lane >= len(locations):
            return False
        location = registry.try_location(
            str(locations[lane].get("def_id", ""))
        )
        return bool(
            location
            and any(
                effect.get("op")
                in {
                    "location_card_text_disabled",
                    "location_ongoing_disabled",
                }
                for effect in location.effects
            )
        )

    @staticmethod
    def _front_row_count(lanes: Sequence[Sequence[Mapping[str, Any]]], lane: int) -> int:
        if lane >= len(lanes):
            return 0
        count = 0
        for index, card in enumerate(lanes[lane]):
            slot = card.get("slot_index")
            count += int((index if slot is None else slot) < 2)
        return count

    @staticmethod
    def _front_row_text_count(
        lanes: Sequence[Sequence[Mapping[str, Any]]],
        lane: int,
        registry: Registry,
    ) -> int:
        if lane >= len(lanes):
            return 0
        count = 0
        for index, card in enumerate(lanes[lane]):
            slot = card.get("slot_index")
            if int(index if slot is None else slot) >= 2:
                continue
            spec = registry.try_card(str(card.get("def_id", "")))
            if spec is not None and (
                spec.triggers or spec.statics or spec.keywords
            ):
                count += 1
        return count

    @staticmethod
    def _card_at(
        observation: Mapping[str, Any],
        def_id: str,
        location: int,
    ) -> bool:
        board = observation.get("board") or [[], []]
        return (
            len(board) > 0
            and location < len(board[0])
            and any(
                card.get("def_id") == def_id for card in board[0][location]
            )
        )

    def _activation_ready(
        self,
        observation: Mapping[str, Any],
        card: str,
    ) -> bool:
        required = (self.activation_requirements or {}).get(card, ())
        if not required:
            return True
        seen = {
            str(event.get("event"))
            for event in observation.get("history", ())
            if isinstance(event, Mapping)
        }
        return all(event in seen for event in required)

    @staticmethod
    def _on_board(observation: Mapping[str, Any], def_id: str) -> bool:
        board = observation.get("board") or [[], []]
        return any(
            card.get("def_id") == def_id
            for lane in (board[0] if board else [])
            for card in lane
        )

    @staticmethod
    def _best_play(
        plays: Mapping[str, Action],
        legal: Sequence[Action],
        *,
        exclude: set[str],
        default: Action | None = None,
    ) -> Action | None:
        candidates = [
            action
            for action in legal
            if action.type is ActionType.PLAY
            and action.card_def_id not in exclude
        ]
        if not candidates:
            return None
        if default is not None and default.location is not None:
            same_lane = [
                action
                for action in candidates
                if action.location == default.location
            ]
            if same_lane:
                candidates = same_lane
        return max(
            candidates,
            key=lambda action: (
                int((plays.get(action.card_def_id or "") or action).card_eid or 0),
                -int(action.location or 0),
            ),
        )

    @staticmethod
    def _play_for_card(
        card_def_id: str,
        legal: Sequence[Action],
        default: Action,
    ) -> Action | None:
        candidates = [
            action
            for action in legal
            if action.type is ActionType.PLAY
            and action.card_def_id == card_def_id
        ]
        if not candidates:
            return None
        if default.type is ActionType.PLAY:
            if default.card_def_id == card_def_id and default.card_eid is not None:
                same_card = [
                    action
                    for action in candidates
                    if action.card_eid == default.card_eid
                ]
                if same_card:
                    candidates = same_card
            if default.location is not None:
                same_lane = [
                    action
                    for action in candidates
                    if action.location == default.location
                ]
                if same_lane:
                    return same_lane[0]
        return candidates[0]

    @staticmethod
    def _with_default_lane(
        action: Action,
        default: Action,
        legal: Sequence[Action],
    ) -> Action:
        if default.type is not ActionType.PLAY or default.location is None:
            return action
        preferred = next(
            (
                candidate
                for candidate in legal
                if candidate.type is ActionType.PLAY
                and candidate.card_eid == action.card_eid
                and candidate.card_def_id == action.card_def_id
                and candidate.location == default.location
            ),
            None,
        )
        return preferred or action

    def _condition_met(
        self,
        observation: Mapping[str, Any],
        action: Action,
        rule: Mapping[str, Any],
        *,
        registry: Registry,
    ) -> bool:
        lane = int(action.location or 0)
        board = observation.get("board") or [[], []]
        if len(board) < 2 or lane >= len(board[0]) or lane >= len(board[1]):
            return False
        enemy_buff = 0
        for card in board[1][lane]:
            spec = registry.try_card(str(card.get("def_id", "")))
            if spec is not None:
                enemy_buff += max(
                    0,
                    int(card.get("power", spec.power)) - spec.power,
                )
        allied_loss = 0
        for card in board[0][lane]:
            spec = registry.try_card(str(card.get("def_id", "")))
            if spec is not None:
                allied_loss += max(
                    0,
                    spec.power - int(card.get("power", spec.power)),
                )
        checks: list[bool] = []
        if "min_reset_benefit" in rule:
            checks.append(
                enemy_buff + allied_loss
                >= int(rule.get("min_reset_benefit", 2))
            )
        capacity = self._lane_capacity()
        locations = observation.get("locations") or []
        lane_blocked = (
            lane < len(locations)
            and bool(locations[lane].get("blocked"))
        )
        lane_free_slots = (
            0
            if lane_blocked or lane >= len(board[0])
            else max(0, capacity - len(board[0][lane]))
        )
        if "min_lane_free_slots" in rule:
            checks.append(
                lane_free_slots >= int(rule["min_lane_free_slots"])
            )
        hand = [
            card
            for card in observation.get("hand", ())
            if isinstance(card, Mapping)
        ]
        hand_contains = {
            str(card.get("def_id", ""))
            for card in hand
        }
        for trigger, required in (
            rule.get("min_lane_free_slots_if_hand_contains") or {}
        ).items():
            if str(trigger) in hand_contains:
                checks.append(lane_free_slots >= int(required))
        declared_costs = rule.get("hand_declared_costs_in")
        if declared_costs:
            allowed_costs = {int(value) for value in declared_costs}
            matching = [
                card
                for card in hand
                if (
                    action.card_eid is None
                    or card.get("eid") != action.card_eid
                )
                and self._card_declared_cost(card, registry)
                in allowed_costs
            ]
            checks.append(
                len(matching)
                >= int(rule.get("min_matching_hand_cards", 1))
            )
        if "min_other_lanes_with_free_slots" in rule:
            other_free_lanes = 0
            for other_lane in range(len(board[0])):
                if other_lane == lane:
                    continue
                if (
                    other_lane < len(locations)
                    and bool(locations[other_lane].get("blocked"))
                ):
                    continue
                if len(board[0][other_lane]) < capacity:
                    other_free_lanes += 1
            checks.append(
                other_free_lanes
                >= int(rule["min_other_lanes_with_free_slots"])
            )
        return all(checks) if checks else True

    @staticmethod
    def _card_declared_cost(
        card: Mapping[str, Any],
        registry: Registry,
    ) -> int:
        for key in ("initial_cost", "declared_cost", "base_cost"):
            value = card.get(key)
            if value is not None and not isinstance(value, bool):
                try:
                    return int(value)
                except (TypeError, ValueError):
                    pass
        spec = registry.try_card(str(card.get("def_id", "")))
        if spec is not None:
            return int(spec.cost)
        try:
            return int(card.get("cost", 0) or 0)
        except (TypeError, ValueError):
            return 0
