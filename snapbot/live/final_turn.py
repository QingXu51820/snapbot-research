"""Conservative final-turn Power assessment shared by every live model."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from snapbot.cards import Registry
from snapbot.live.first_fill import FIRST_FILL_EFFECTS
from snapbot.types import Action, ActionType


UNCERTAIN_LOCATION_PREFIXES = (
    "location_end_turn_",
    "location_power_share",
    "location_win_power",
    "location_lose_power",
    "location_power_does_not_count",
    "location_power_aura_if_more_cards",
    "location_least_power_wins",
    "location_delay_reveal_until_game_end",
)


@dataclass(frozen=True)
class FinalTurnAssessment:
    can_win: bool
    current_outcome: int | None
    current_own_power: tuple[int, int, int]
    current_enemy_power: tuple[int, int, int]
    required_power: int
    maximum_extra_power: int
    power_estimate_margin: int = 0
    uncertain_reason: str | None = None

    @property
    def should_retreat(self) -> bool:
        return (
            self.current_outcome == 1
            and not self.can_win
            and self.uncertain_reason is None
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "can_win": self.can_win,
            "should_retreat": self.should_retreat,
            "current_outcome": self.current_outcome,
            "current_own_power": list(self.current_own_power),
            "current_enemy_power": list(self.current_enemy_power),
            "required_power": self.required_power,
            "maximum_extra_power": self.maximum_extra_power,
            "power_estimate_margin": self.power_estimate_margin,
            "uncertain_reason": self.uncertain_reason,
        }


def assess_final_turn(
    observation: Mapping[str, Any],
    legal_actions: Sequence[Action],
    *,
    registry: Registry,
    power_estimate_margin: int = 0,
) -> FinalTurnAssessment:
    own, enemy = _lane_power(observation)
    uncertain = _uncertain_location_reason(observation, registry)
    maximum_extra = _maximum_extra_power(
        observation,
        legal_actions,
        registry=registry,
    )
    current = _match_outcome(own, enemy)
    required = _minimum_power_needed(own, enemy)
    has_play = any(
        action.type is ActionType.PLAY for action in legal_actions
    )
    can_win = _can_win_with_extra(
        own,
        enemy,
        maximum_extra
        + (max(0, power_estimate_margin) if has_play else 0),
    )
    return FinalTurnAssessment(
        can_win=can_win,
        current_outcome=current,
        current_own_power=own,
        current_enemy_power=enemy,
        required_power=required,
        maximum_extra_power=maximum_extra,
        power_estimate_margin=max(0, power_estimate_margin),
        uncertain_reason=uncertain,
    )


def _lane_power(
    observation: Mapping[str, Any],
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    lane_power = observation.get("lane_power") or [[], []]
    if (
        len(lane_power) >= 2
        and len(lane_power[0]) >= 3
        and len(lane_power[1]) >= 3
    ):
        return (
            tuple(int(value) for value in lane_power[0][:3]),
            tuple(int(value) for value in lane_power[1][:3]),
        )
    own = [0, 0, 0]
    enemy = [0, 0, 0]
    for lane, payload in enumerate(observation.get("locations", ())):
        if lane >= 3:
            break
        own[lane] = int(payload.get("player1_power", 0))
        enemy[lane] = int(payload.get("player2_power", 0))
    return tuple(own), tuple(enemy)


def _uncertain_location_reason(
    observation: Mapping[str, Any],
    registry: Registry,
) -> str | None:
    turn = int(observation.get("turn", 0))
    for payload in observation.get("locations", ()):
        spec = registry.try_location(str(payload.get("def_id", "")))
        if spec is None:
            continue
        for effect in spec.effects:
            op = str(effect.get("op", ""))
            if any(op.startswith(prefix) for prefix in UNCERTAIN_LOCATION_PREFIXES):
                return f"{payload.get('def_id')}:{op}"
            if op == "location_scheduled_effect":
                scheduled = int(effect.get("turn", 0))
                if scheduled >= turn:
                    return f"{payload.get('def_id')}:{op}@{scheduled}"
            if op == "location_when_card_played_here":
                nested_ops = {
                    str(item.get("op", ""))
                    for item in effect.get("effects", ())
                    if isinstance(item, Mapping)
                }
                if (
                    nested_ops
                    and nested_ops <= FIRST_FILL_EFFECTS
                    and payload.get("first_fill_available") is False
                ):
                    continue
                return f"{payload.get('def_id')}:{op}"
    return None


def _match_outcome(
    own: Sequence[int],
    enemy: Sequence[int],
) -> int | None:
    lane_wins = [
        0 if own[index] > enemy[index] else 1 if enemy[index] > own[index] else None
        for index in range(3)
    ]
    own_wins = sum(winner == 0 for winner in lane_wins)
    enemy_wins = sum(winner == 1 for winner in lane_wins)
    if own_wins > enemy_wins:
        return 0
    if enemy_wins > own_wins:
        return 1
    if sum(own) > sum(enemy):
        return 0
    if sum(enemy) > sum(own):
        return 1
    return None


def _minimum_power_needed(
    own: Sequence[int],
    enemy: Sequence[int],
) -> int:
    if _match_outcome(own, enemy) == 0:
        return 0
    required = 10**9
    for added in range(0, 129):
        if _can_win_with_extra(own, enemy, added):
            required = added
            break
    return required


def _can_win_with_extra(
    own: Sequence[int],
    enemy: Sequence[int],
    extra: int,
) -> bool:
    if _match_outcome(own, enemy) == 0:
        return True
    for first in range(extra + 1):
        for second in range(extra - first + 1):
            projected = [
                int(own[0]) + first,
                int(own[1]) + second,
                int(own[2]) + extra - first - second,
            ]
            if _match_outcome(projected, enemy) == 0:
                return True
    return False


def _maximum_extra_power(
    observation: Mapping[str, Any],
    legal_actions: Sequence[Action],
    *,
    registry: Registry,
) -> int:
    hand = {
        int(card["eid"]): card
        for card in observation.get("hand", ())
        if card.get("eid") is not None
    }
    action_eids = sorted(
        {
            int(action.card_eid)
            for action in legal_actions
            if action.type is ActionType.PLAY
            and action.card_eid is not None
            and int(action.card_eid) in hand
        }
    )
    if not hand:
        return _static_board_gain(observation, registry)
    energy = max(0, int(observation.get("energy", 0)))
    board_cards = [
        card
        for lane in (observation.get("board") or [[], []])[0][:3]
        for card in lane
    ]
    board_ids = [str(card.get("def_id", "")) for card in board_cards]
    best = _static_board_gain(observation, registry)
    for count in range(len(action_eids) + 1):
        for chosen_eids in itertools.combinations(action_eids, count):
            chosen = [hand[eid] for eid in chosen_eids]
            cost = sum(int(card.get("cost", 0)) for card in chosen)
            if cost > energy:
                continue
            best = max(
                best,
                _subset_gain(
                    observation,
                    hand,
                    chosen,
                    board_cards,
                    board_ids,
                    energy - cost,
                    registry,
                ),
            )
    return best


def _subset_gain(
    observation: Mapping[str, Any],
    hand: Mapping[int, Mapping[str, Any]],
    chosen: Sequence[Mapping[str, Any]],
    board_cards: Sequence[Mapping[str, Any]],
    board_ids: Sequence[str],
    remaining_energy: int,
    registry: Registry,
) -> int:
    gain = sum(int(card.get("power", 0)) for card in chosen)
    discard_count = sum(
        1
        for card in chosen
        if str(card.get("def_id")) in {"Blade", "SwordMaster"}
    )
    final_hand = max(0, len(hand) - len(chosen) - discard_count)
    chosen_ids = [str(card.get("def_id", "")) for card in chosen]

    strong_guys = (
        sum(card_id == "StrongGuy" for card_id in board_ids)
        + sum(card_id == "StrongGuy" for card_id in chosen_ids)
    )
    if final_hand <= 1:
        gain += 6 * strong_guys

    sunspots = (
        sum(card_id == "Sunspot" for card_id in board_ids)
        + sum(card_id == "Sunspot" for card_id in chosen_ids)
    )
    gain += max(0, remaining_energy) * sunspots

    existing_kazar = sum(card_id == "KaZar" for card_id in board_ids)
    existing_blue_marvel = sum(
        card_id == "BlueMarvel" for card_id in board_ids
    )
    chosen_1_cost = sum(
        _card_cost(card, registry) == 1 for card in chosen
    )
    existing_1_cost = sum(
        _card_cost(card, registry) == 1 for card in board_cards
    )
    gain += existing_kazar * chosen_1_cost
    gain += existing_blue_marvel * len(chosen)

    chosen_kazar = sum(card_id == "KaZar" for card_id in chosen_ids)
    chosen_blue_marvel = sum(
        card_id == "BlueMarvel" for card_id in chosen_ids
    )
    gain += chosen_kazar * (existing_1_cost + chosen_1_cost)
    gain += chosen_blue_marvel * max(
        0,
        len(board_cards) + len(chosen) - chosen_blue_marvel,
    )

    gain += sum(
        1
        for card_id in board_ids
        if card_id in {"Angela", "Bishop"}
    ) * len(chosen)

    for card in chosen:
        spec = registry.try_card(str(card.get("def_id", "")))
        if spec is None:
            continue
        for static in spec.statics:
            if static.get("op") != "conditional_power":
                continue
            condition = static.get("condition")
            if not isinstance(condition, Mapping):
                continue
            op = str(condition.get("op", ""))
            if op == "hand_size_at_most" and final_hand <= int(
                condition.get("n", 0)
            ):
                gain += int(static.get("amount", 0))
            elif op == "side_full_here":
                max_cards = max(
                    (len(lane) for lane in observation.get("board", [[[]]])[0]),
                    default=0,
                )
                if max_cards + len(chosen) >= 4:
                    gain += int(static.get("amount", 0))
        for trigger in spec.triggers:
            if trigger.get("event") != "on_reveal":
                continue
            for effect in trigger.get("effects", ()):
                if effect.get("op") != "add_to_other_locations":
                    continue
                token = registry.try_card(
                    str(effect.get("card_def_id", ""))
                )
                if token is not None:
                    gain += token.power * int(
                        effect.get("count", 1)
                    ) * 2

    for payload in observation.get("locations", ()):
        spec = registry.try_location(str(payload.get("def_id", "")))
        if spec is None:
            continue
        for effect in spec.effects:
            if effect.get("op") == "location_power_aura":
                gain += int(effect.get("amount", 0)) * len(chosen)
    return max(0, gain)


def _static_board_gain(
    observation: Mapping[str, Any],
    registry: Registry,
) -> int:
    gain = 0
    board_ids = [
        str(card.get("def_id", ""))
        for lane in (observation.get("board") or [[], []])[0][:3]
        for card in lane
    ]
    if "Sunspot" in board_ids:
        gain += max(0, int(observation.get("energy", 0)))
    return gain


def _card_cost(card: Mapping[str, Any], registry: Registry) -> int:
    try:
        return int(card.get("cost"))
    except (TypeError, ValueError):
        spec = registry.try_card(str(card.get("def_id", "")))
        return int(spec.cost) if spec is not None else 99
