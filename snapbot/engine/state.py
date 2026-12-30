"""Mutable match state plus the power/legality maths.

The engine models one card play per decision. Both players keep acting until
they end the turn; then all face-down cards reveal in priority order and
triggers resolve. Drafted from observed client behaviour; anything that can
only be settled with real data is exposed on :class:`RuleSpec` so the recorder
can calibrate it.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Iterator, Mapping, Sequence

from snapbot.cards import CardSpec, Registry, default_registry

BOARD_LOCATIONS = 3
LANE_CAPACITY = 4
HAND_LIMIT = 7


@dataclass
class CardInstance:
    eid: int
    def_id: str
    owner: int
    zone: str = "deck"
    location: int | None = None
    slot_index: int | None = None
    power_delta: int = 0
    cost_delta: int = 0
    revealed: bool = False
    turn_resolved: int | None = None
    played_turn: int | None = None
    moved_this_turn: bool = False
    moves_this_turn: int = 0
    played_this_turn: bool = False
    no_ability: bool = False
    created_turn: int | None = None
    created_in_hand: bool = False
    started_in_deck: bool = False
    previous_location: int | None = None
    previous_revealed: bool = False
    destroyed_turn: int | None = None
    discarded_turn: int | None = None
    previous_zone: str | None = None
    copied_def_id: str | None = None
    drawn_turn: int | None = None
    drawn_post_staging: bool = False
    latest_resolution_order: int = 0
    flags: dict[str, Any] = field(default_factory=dict)

    def clone(self, eid: int, owner: int | None = None) -> "CardInstance":
        return CardInstance(
            eid=eid,
            def_id=self.def_id,
            owner=self.owner if owner is None else owner,
            zone="deck",
            power_delta=self.power_delta,
            cost_delta=self.cost_delta,
            no_ability=self.no_ability,
        )


@dataclass
class PlayerState:
    index: int
    deck: list[int] = field(default_factory=list)
    hand: list[int] = field(default_factory=list)
    lanes: list[list[int]] = field(default_factory=lambda: [[] for _ in range(BOARD_LOCATIONS)])
    discard: list[int] = field(default_factory=list)
    destroyed: list[int] = field(default_factory=list)
    energy: int = 0
    max_energy: int = 0
    snaps: int = 0
    snapped_turns: list[int] = field(default_factory=list)
    retreated: bool = False
    done: bool = False
    priority: bool = False
    move_count: int = 0
    discard_count: int = 0
    moved_last_turn: bool = False
    played_last_turn: int = 0
    unspent_energy_last_turn: int = 0
    ended_unspent_energy: list[int] = field(default_factory=list)
    cards_played_this_turn: int = 0
    plays_by_location: list[list[int]] = field(default_factory=lambda: [[] for _ in range(BOARD_LOCATIONS)])
    plays_in_order: list[int] = field(default_factory=list)
    flags: dict[str, Any] = field(default_factory=dict)

    def reset_turn(self) -> None:
        self.done = False
        self.cards_played_this_turn = 0
        self.plays_by_location = [[] for _ in range(BOARD_LOCATIONS)]
        self.plays_in_order = []


@dataclass
class LocationInPlay:
    def_id: str
    revealed: bool = False
    replaced_turn: int | None = None
    revealed_turn: int | None = None
    flags: dict[str, Any] = field(default_factory=dict)


@dataclass
class ChoicePrompt:
    player: int
    op: str
    candidates: tuple[int, ...]
    prompt: str
    allow_skip: bool = False
    location: int | None = None
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class MatchState:
    seed: int = 0
    registry: Registry = field(default_factory=default_registry)
    rng: random.Random = field(init=False)
    players: list[PlayerState] = field(default_factory=list)
    cards: dict[int, CardInstance] = field(default_factory=dict)
    locations: list[LocationInPlay] = field(default_factory=list)
    location_deck: list[str] = field(default_factory=list)
    discarded_location_deck: list[str] = field(default_factory=list)
    turn: int = 0
    total_turns: int = 6
    stake_snaps: int = 0
    finished: bool = False
    winner: int | None = None
    cubes: int = 0
    retreat_player: int | None = None
    log: list[dict[str, Any]] = field(default_factory=list)
    flags: dict[str, Any] = field(default_factory=dict)
    pending_choices: list[ChoicePrompt] = field(default_factory=list)
    _next_eid: int = 1
    _next_resolution_order: int = 0
    _effect_depth: int = 0
    _power_cache: dict[int, int] = field(default_factory=dict)
    _lane_power_cache: dict[tuple[int, int], int] = field(
        default_factory=dict
    )
    _lane_without_tribunal_cache: dict[tuple[int, int], int] = field(
        default_factory=dict
    )
    _location_power_transfer_cache: tuple[
        tuple[int, int, int],
        tuple[int, int, int],
    ] | None = None
    _lane_base_power_cache: dict[tuple[int, int], int] = field(
        default_factory=dict
    )
    _lane_power_signature: tuple[Any, ...] = ()
    _card_spec_cache: dict[tuple[str, str | None], CardSpec] = field(
        default_factory=dict
    )
    _card_dynamic_modes_cache: dict[
        tuple[str, str | None], frozenset[str]
    ] = field(default_factory=dict)
    _location_spec_cache: dict[str, Any] = field(
        default_factory=dict
    )
    _location_effect_cache: dict[
        str, dict[str, Mapping[str, Any]]
    ] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed)
        if not self.players:
            self.players = [PlayerState(index=0), PlayerState(index=1)]

    # ------------------------------------------------------------------
    # Card helpers
    # ------------------------------------------------------------------
    def spec(self, def_id_or_eid: str | int) -> CardSpec:
        if isinstance(def_id_or_eid, int):
            return self.registry.card(self.cards[def_id_or_eid].def_id)
        return self.registry.card(def_id_or_eid)

    def new_card(
        self,
        def_id: str,
        owner: int,
        zone: str,
        location: int | None = None,
        *,
        created: bool = False,
    ) -> int:
        self.registry.card(def_id)  # validate early
        eid = self._next_eid
        self._next_eid += 1
        self.cards[eid] = CardInstance(
            eid=eid,
            def_id=def_id,
            owner=owner,
            zone=zone,
            location=location,
            created_turn=self.turn if created else None,
            created_in_hand=created and zone == "hand",
        )
        if zone == "board":
            self.assign_reveal_order(eid)
        return eid

    def invalidate_power(self) -> None:
        self._power_cache.clear()
        self._lane_power_cache.clear()
        self._lane_without_tribunal_cache.clear()
        self._location_power_transfer_cache = None
        self._lane_base_power_cache.clear()
        self._lane_power_signature = ()

    def mark_card_resolved(self, eid: int) -> None:
        card = self.cards[eid]
        card.revealed = True
        card.turn_resolved = self.turn
        self.assign_reveal_order(eid)

    def assign_reveal_order(self, eid: int) -> None:
        """Advance the game-wide reveal sequence without changing turn state."""

        self._next_resolution_order += 1
        self.cards[eid].latest_resolution_order = self._next_resolution_order

    def is_on_board(self, eid: int) -> bool:
        return self.cards[eid].zone == "board"

    def lane(self, player: int, location: int) -> list[int]:
        return self.players[player].lanes[location]

    def _next_slot_index(self, player: int, location: int) -> int:
        used = [
            self.slot_index_of(eid)
            for eid in self.players[player].lanes[location]
        ]
        return max(used, default=-1) + 1

    def slot_index_of(self, eid: int) -> int:
        card = self.cards[eid]
        if card.slot_index is not None:
            return card.slot_index
        if card.location is not None:
            lane = self.players[card.owner].lanes[card.location]
            if eid in lane:
                return lane.index(eid)
        return 0

    def row_of_card(self, eid: int) -> str:
        return "front" if self.slot_index_of(eid) < 2 else "back"

    def card_in_front_of(self, eid: int) -> int | None:
        card = self.cards[eid]
        if card.location is None or self.row_of_card(eid) != "back":
            return None
        target_slot = self.slot_index_of(eid) - 2
        return next(
            (
                other
                for other in self.players[card.owner].lanes[card.location]
                if self.slot_index_of(other) == target_slot
            ),
            None,
        )

    def all_board_cards(self) -> Iterator[int]:
        for player in self.players:
            for lane in player.lanes:
                yield from lane

    def request_choice(
        self,
        *,
        player: int,
        op: str,
        candidates: Iterable[int],
        prompt: str,
        allow_skip: bool = False,
        location: int | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> ChoicePrompt:
        choice = ChoicePrompt(
            player=player,
            op=op,
            candidates=tuple(dict.fromkeys(int(eid) for eid in candidates)),
            prompt=prompt,
            allow_skip=allow_skip,
            location=location,
            params=dict(params or {}),
        )
        if not choice.candidates and not allow_skip:
            raise ValueError(f"choice {prompt!r} has no candidates")
        self.pending_choices.append(choice)
        return choice

    def resolve_choice(
        self,
        *,
        player: int,
        target_eid: int | None,
    ) -> str:
        if not self.pending_choices:
            raise ValueError("no pending choice")
        choice = self.pending_choices[0]
        if choice.player != player:
            raise ValueError("choice belongs to another player")
        if target_eid is None:
            if not choice.allow_skip:
                raise ValueError("choice cannot be skipped")
            self.pending_choices.pop(0)
            return "skip"
        if target_eid not in choice.candidates:
            raise ValueError("choice target is not a legal candidate")
        self.pending_choices.pop(0)
        if choice.op == "discard":
            self.discard(target_eid, cause="choice")
        elif choice.op == "destroy":
            self.destroy(target_eid, cause="choice")
        elif choice.op == "move":
            if choice.location is None:
                raise ValueError("move choice requires a destination")
            self.move_card(target_eid, choice.location)
        elif choice.op == "buff":
            self.cards[target_eid].power_delta += int(choice.params.get("amount", 0))
            self.invalidate_power()
        elif choice.op == "moveable":
            card = self.cards[target_eid]
            card.flags["moveable_turn"] = int(
                choice.params.get("turn", self.turn)
            )
            move_bonus = int(choice.params.get("move_bonus", 0))
            if move_bonus:
                card.flags["move_bonus_for_turn"] = move_bonus
        else:
            raise ValueError(f"unsupported choice operation: {choice.op}")
        return choice.op

    def lane_capacity_reached(self, player: int, location: int) -> bool:
        capacity = LANE_CAPACITY
        effect = self.location_effect(location, "location_capacity")
        if effect:
            capacity = min(capacity, int(effect.get("amount", capacity)))
        return len(self.lane(player, location)) >= capacity

    def claim_first_fill(self, location: int, player: int) -> bool:
        """Claim a first-fill reward once per player in the first filled turn."""

        key = f"first_fill_claim:{location}"
        claim = self.flags.get(key)
        if isinstance(claim, Mapping):
            if int(claim.get("turn", -1)) != self.turn:
                return False
        else:
            claim = {"turn": self.turn, "owners": set()}
            self.flags[key] = claim
        owners = claim["owners"]
        if player in owners:
            return False
        owners.add(player)
        return True

    def find_in_zone(self, owner: int, zone: str) -> list[int]:
        player = self.players[owner]
        if zone == "deck":
            return list(player.deck)
        if zone == "hand":
            return list(player.hand)
        if zone == "discard":
            return list(player.discard)
        if zone == "destroyed":
            return list(player.destroyed)
        raise ValueError(f"unsupported zone lookup: {zone}")

    # ------------------------------------------------------------------
    # Static/ongoing effects
    # ------------------------------------------------------------------
    def _raw_spec_of(self, eid: int) -> CardSpec:
        card = self.cards[eid]
        cache_key = (card.def_id, card.copied_def_id)
        cached = self._card_spec_cache.get(cache_key)
        if cached is not None:
            return cached
        base = self.registry.card(card.def_id)
        if card.copied_def_id is None or card.copied_def_id == card.def_id:
            self._card_spec_cache[cache_key] = base
            return base
        copied = self.registry.card(card.copied_def_id)
        spec = replace(
            base,
            text=copied.text,
            keywords=copied.keywords,
            triggers=copied.triggers,
            statics=copied.statics,
        )
        self._card_spec_cache[cache_key] = spec
        return spec

    def _location_spec(self, def_id: str):
        cached = self._location_spec_cache.get(def_id)
        if cached is None:
            cached = self.registry.location(def_id)
            self._location_spec_cache[def_id] = cached
        return cached

    def _card_dynamic_modes(
        self,
        card: CardInstance,
        base: CardSpec,
    ) -> frozenset[str]:
        key = (card.def_id, card.copied_def_id)
        cached = self._card_dynamic_modes_cache.get(key)
        if cached is None:
            cached = frozenset(
                str(static.get("op"))
                for static in base.statics
                if static.get("op")
                in {
                    "herbie_dynamic_activate",
                    "copy_all_enemy_ongoing",
                    "copy_own_low_cost_ongoing_here",
                    "random_ongoing_copies",
                }
            )
            self._card_dynamic_modes_cache[key] = cached
        return cached

    def _spec_of(self, eid: int) -> CardSpec:
        card = self.cards[eid]
        base = self._raw_spec_of(eid)
        dynamic_modes = self._card_dynamic_modes(card, base)
        if not dynamic_modes:
            return base
        if (
            self.location_effect(
                card.location, "location_card_text_disabled"
            )
            or (
                "ongoing" in base.keywords
                and self.location_effect(
                    card.location, "location_ongoing_disabled"
                )
            )
        ):
            return base
        dynamic_triggers: list[Mapping[str, Any]] = []
        if (
            card.zone == "board"
            and card.revealed
            and "herbie_dynamic_activate" in dynamic_modes
        ):
            dynamic_triggers.append(
                {
                    "event": "activate",
                    "effects": [{"op": "herbie_activate"}],
                }
            )
        copy_modes = dynamic_modes & {
            "copy_all_enemy_ongoing",
            "copy_own_low_cost_ongoing_here",
            "random_ongoing_copies",
        }
        if (
            not copy_modes
            or card.zone != "board"
            or not card.revealed
            or card.no_ability
        ):
            if dynamic_triggers:
                return replace(
                    base,
                    triggers=[*base.triggers, *dynamic_triggers],
                )
            return base
        copied_statics: list[dict[str, Any]] = []
        if "copy_all_enemy_ongoing" in copy_modes:
            for other in self.all_board_cards():
                other_card = self.cards[other]
                if (
                    other == eid
                    or other_card.owner == card.owner
                    or not other_card.revealed
                    or other_card.no_ability
                    or "ongoing" not in self._raw_spec_of(other).keywords
                ):
                    continue
                copied_statics.extend(
                    dict(static)
                    for static in self._raw_spec_of(other).statics
                    if static.get("op")
                    not in {
                        "copy_all_enemy_ongoing",
                        "copy_own_low_cost_ongoing_here",
                        "random_ongoing_copies",
                    }
                )
        if "copy_own_low_cost_ongoing_here" in copy_modes:
            marker = next(
                static
                for static in base.statics
                if static.get("op")
                == "copy_own_low_cost_ongoing_here"
            )
            max_cost = int(marker.get("max_cost", 3))
            for other in self.players[card.owner].lanes[card.location]:
                other_card = self.cards[other]
                if (
                    other == eid
                    or not other_card.revealed
                    or other_card.no_ability
                    or "ongoing" not in self._raw_spec_of(other).keywords
                    or self._raw_spec_of(other).cost > max_cost
                ):
                    continue
                copied_statics.extend(
                    dict(static)
                    for static in self._raw_spec_of(other).statics
                    if static.get("op")
                    not in {
                        "copy_all_enemy_ongoing",
                        "copy_own_low_cost_ongoing_here",
                        "random_ongoing_copies",
                    }
                )
        if "random_ongoing_copies" in copy_modes:
            for def_id in card.flags.get(
                "random_ongoing_card_def_ids", ()
            ):
                copied = self.registry.try_card(str(def_id))
                if copied is None:
                    continue
                copied_statics.extend(
                    dict(static)
                    for static in copied.statics
                    if static.get("op")
                    not in {
                        "copy_all_enemy_ongoing",
                        "copy_own_low_cost_ongoing_here",
                        "random_ongoing_copies",
                    }
                )
        return replace(
            base,
            triggers=[*base.triggers, *dynamic_triggers],
            statics=[*base.statics, *copied_statics],
        )

    def is_card_text_active(self, eid: int) -> bool:
        card = self.cards[eid]
        if card.no_ability:
            return False
        if card.zone != "board":
            return False
        if not card.revealed:
            return False
        if self.location_effect(
            card.location, "location_card_text_disabled"
        ):
            return False
        return True

    def is_ability_active(self, eid: int) -> bool:
        if not self.is_card_text_active(eid):
            return False
        card = self.cards[eid]
        if (
            self.location_effect(
                card.location, "location_ongoing_disabled"
            )
            and "ongoing" in self._spec_of(eid).keywords
        ):
            return False
        return True

    def can_reduce_power(self, eid: int) -> bool:
        card = self.cards[eid]
        if self.is_immovable(eid):
            return False
        if card.zone != "board" or self.row_of_card(eid) != "front":
            return True
        return not any(
            self.cards[source].owner == card.owner
            and self.is_ability_active(source)
            and any(
                static.get("op")
                == "protect_front_row_power_reductions"
                for static in self._spec_of(source).statics
            )
            for source in self.all_board_cards()
        )

    def additions_blocked(self, location: int) -> bool:
        return any(
            self.is_ability_active(eid)
            and any(
                static.get("op") == "block_location_additions"
                for static in self._spec_of(eid).statics
            )
            for eid in self.all_board_cards()
        )

    def change_power(self, eid: int, amount: int) -> bool:
        if amount < 0 and not self.can_reduce_power(eid):
            return False
        self.cards[eid].power_delta += amount
        return True

    def location_effect(self, location: int | None, op: str) -> Mapping[str, Any] | None:
        if location is None or not (0 <= location < len(self.locations)):
            return None
        if self.turn <= int(
            self.flags.get("locations_silenced_until_turn", -1)
        ):
            return None
        loc = self.locations[location]
        if not loc.revealed:
            return None
        effects = self._location_effect_cache.get(loc.def_id)
        if effects is None:
            effects = {
                str(effect.get("op")): effect
                for effect in self._location_spec(loc.def_id).effects
            }
            self._location_effect_cache[loc.def_id] = effects
        return effects.get(op)

    def location_effect_amount(self, location: int | None, op: str, default: int = 0) -> int:
        effect = self.location_effect(location, op)
        return int(effect.get("amount", default)) if effect else default

    def ongoing_multiplier(self, eid: int) -> int:
        """Onslaught-style doubling applied to *other* ongoing cards here."""

        if not self.is_ability_active(eid):
            return 1
        if "ongoing" not in self._spec_of(eid).keywords:
            return 1
        card = self.cards[eid]
        multiplier = 1
        for other in self.players[card.owner].lanes[card.location]:
            if other == eid:
                continue
            other_card = self.cards[other]
            if not other_card.revealed or other_card.no_ability:
                continue
            spec = self._spec_of(other)
            if any(static.get("op") == "doubles_ongoing_here" for static in spec.statics):
                multiplier *= 2
        if self.location_effect(card.location, "location_doubles_ongoing"):
            multiplier *= 2
        return multiplier

    def _condition(self, condition: Mapping[str, Any] | None, eid: int) -> bool:
        if not condition:
            return True
        op = condition.get("op")
        card = self.cards[eid]
        player = self.players[card.owner]
        location = card.location
        if op == "always":
            return True
        if op == "side_full_here":
            return location is not None and len(player.lanes[location]) >= LANE_CAPACITY
        if op == "both_sides_full_here":
            if location is None:
                return False
            return (
                len(player.lanes[location]) >= LANE_CAPACITY
                and len(self.players[1 - card.owner].lanes[location]) >= LANE_CAPACITY
            )
        if op == "only_card_here":
            return location is not None and len(player.lanes[location]) == 1
        if op == "enemy_cards_here_at_least":
            opponent = self.players[1 - card.owner]
            return location is not None and len(opponent.lanes[location]) >= int(condition.get("n", 4))
        if op == "hand_size_at_most":
            return len(player.hand) <= int(condition.get("n", 1))
        if op == "hand_full":
            return len(player.hand) >= 7
        if op == "is_middle_location":
            return location == 1
        if op == "opponent_played_here_this_turn":
            opponent = self.players[1 - card.owner]
            return location is not None and bool(opponent.plays_by_location[location])
        if op == "played_here_this_turn":
            return location is not None and bool(player.plays_by_location[location])
        if op == "any_own_location_empty":
            return any(not lane for lane in player.lanes)
        if op == "has_discarded":
            return player.discard_count > 0
        if op == "has_destroyed":
            return bool(player.destroyed)
        if op == "played_exactly_with_no_energy":
            return (
                player.cards_played_this_turn == int(condition.get("n", 1))
                and player.energy == 0
            )
        if op == "winning_here":
            return location is not None and self.lane_winner(location) == card.owner
        if op == "losing_here":
            return location is not None and self.lane_winner(location) == 1 - card.owner
        if op == "opponent_unspent_energy":
            return self.players[1 - card.owner].energy > 0
        if op == "energy_at_least":
            return player.energy >= int(condition.get("n", 0))
        if op == "played_one_cost_this_turn":
            return any(
                self.declared_cost(eid) == int(condition.get("cost", 1))
                for eid in self.players[card.owner].plays_in_order
            )
        if op == "next_turn_played_here":
            watch = card.flags.get("watch")
            return bool(watch and watch.get("turn") == self.turn and watch.get("location") == location)
        raise KeyError(f"unknown condition op: {op}")

    def _static_target_matches(
        self,
        target_eid: int,
        source_eid: int,
        static: Mapping[str, Any],
    ) -> bool:
        target = self.cards[target_eid]
        source = self.cards[source_eid]
        spec = self._spec_of(target_eid)
        if static.get("exclude_self") and target_eid == source_eid:
            return False
        relation = static.get("owner", "any")
        if relation == "your" and target.owner != source.owner:
            return False
        if relation == "enemy" and target.owner == source.owner:
            return False
        location_mode = static.get("location")
        if location_mode == "here":
            if target.location is None or target.location != source.location:
                return False
        if static.get("zone") and target.zone != str(static["zone"]):
            return False
        if (
            "cost_eq" in static
            and self.declared_cost(target_eid) != int(static["cost_eq"])
        ):
            return False
        if (
            "cost_min" in static
            and self.declared_cost(target_eid) < int(static["cost_min"])
        ):
            return False
        if (
            "cost_max" in static
            and self.declared_cost(target_eid) > int(static["cost_max"])
        ):
            return False
        effective_power = spec.power + target.power_delta
        if "power_min" in static and effective_power < int(static["power_min"]):
            return False
        if "power_max" in static and effective_power > int(static["power_max"]):
            return False
        if static.get("negative_power") and target.power_delta >= 0:
            return False
        if static.get("increased_power") and target.power_delta <= 0:
            return False
        if static.get("no_ability") and (
            spec.triggers or spec.statics or spec.keywords
        ):
            return False
        keyword = static.get("keyword")
        if keyword == "ongoing" and not (
            "ongoing" in spec.keywords
        ):
            return False
        if keyword == "on_reveal" and not (
            "on_reveal" in spec.keywords
        ):
            return False
        if keyword not in (None, "ongoing", "on_reveal") and keyword not in spec.keywords:
            return False
        if static.get("created") and target.created_turn is None:
            return False
        if static.get("created_in_hand") and not target.created_in_hand:
            return False
        return True

    def card_power(
        self,
        eid: int,
        *,
        _skip_back_row_static: bool = False,
        _base_only: bool = False,
    ) -> int:
        """Current power, including auras, conditions and Onslaught doubling."""

        card = self.cards[eid]
        if card.zone != "board":
            return 0
        if not card.revealed:
            return 0
        if not _base_only and not _skip_back_row_static and eid in self._power_cache:
            return self._power_cache[eid]

        spec = self._spec_of(eid)
        base_power = card.flags.get("base_power_override")
        power = (
            int(base_power) if base_power is not None else spec.power
        ) + card.power_delta
        if _base_only:
            return power
        played_def_ids = {
            str(entry.get("def_id"))
            for entry in self.log
            if entry.get("event") == "play"
            and entry.get("player") == card.owner
        }
        for source_eid in self.all_board_cards():
            if (
                self.cards[source_eid].owner != card.owner
                or not self.is_ability_active(source_eid)
            ):
                continue
            for static in self._spec_of(source_eid).statics:
                if (
                    static.get("op")
                    != "buff_named_card_if_stones_played"
                ):
                    continue
                required = {
                    str(value)
                    for value in static.get(
                        "required_card_def_ids", ()
                    )
                }
                if (
                    spec.card_def_id == static.get("card_def_id")
                    and required <= played_def_ids
                ):
                    power += int(static.get("amount", 0))
        for source_eid in self.all_board_cards():
            source = self.cards[source_eid]
            if (
                source.owner != card.owner
                or not self.is_ability_active(source_eid)
            ):
                continue
            for static in self._spec_of(source_eid).statics:
                if (
                    static.get("op") == "power_per_played_named_card"
                    and source_eid == eid
                ):
                    power += int(static.get("amount", 0)) * sum(
                        entry.get("def_id") == static.get("card_def_id")
                        for entry in self.log
                        if entry.get("event") == "play"
                        and entry.get("player") == card.owner
                    )
                if (
                    static.get("op")
                    == "buff_other_here_per_discard_turn"
                    and source_eid != eid
                    and source.location == card.location
                ):
                    power += int(static.get("amount", 0)) * len(
                        set(
                            self.players[card.owner].flags.get(
                                "discard_turns", ()
                            )
                        )
                    )
        for source_eid in (
            () if _skip_back_row_static else self.all_board_cards()
        ):
            source = self.cards[source_eid]
            if (
                source.owner != card.owner
                or source.location != card.location
                or source_eid == eid
                or not self.is_ability_active(source_eid)
                or self.row_of_card(eid) != "back"
            ):
                continue
            for static in self._spec_of(source_eid).statics:
                if static.get("op") == "add_power_to_back_row_here":
                    power += self.card_power(
                        source_eid,
                        _skip_back_row_static=True,
                    )

        location = card.location
        if location is not None:
            if (
                (effect := self.location_effect(location, "location_power_aura_if_alone"))
                and len(self.players[card.owner].lanes[location]) == 1
            ):
                power += int(effect.get("amount", 0))
            if (
                (effect := self.location_effect(location, "location_power_aura_cost_eq"))
                and spec.cost == int(effect.get("cost", -1))
            ):
                power += int(effect.get("amount", 0))
            if (
                (effect := self.location_effect(location, "location_power_aura_no_ability"))
                and not spec.triggers
                and not spec.statics
                and not spec.keywords
            ):
                power += int(effect.get("amount", 0))
            if (
                effect := self.location_effect(
                    location, "location_power_aura_created"
                )
            ) and card.created_turn is not None:
                power += int(effect.get("amount", 0))
            if effect := self.location_effect(
                location, "location_power_aura_per_snap"
            ):
                power += int(effect.get("amount", 0)) * self.stake_snaps
            if effect := self.location_effect(
                location, "location_power_aura_per_ongoing_owner"
            ):
                count = sum(
                    "ongoing" in self._spec_of(other).keywords
                    for other in self.players[card.owner].lanes[location]
                )
                power += int(effect.get("amount", 0)) * count
            if effect := self.location_effect(
                location, "location_power_aura_if_more_cards"
            ):
                if len(self.players[card.owner].lanes[location]) > len(
                    self.players[1 - card.owner].lanes[location]
                ):
                    power += int(effect.get("amount", 0))
            cards_here = (
                self.players[0].lanes[location]
                + self.players[1].lanes[location]
            )
            if cards_here:
                if effect := self.location_effect(
                    location, "location_power_aura_highest_cost"
                ):
                    highest_cost = max(
                        self.declared_cost(other) for other in cards_here
                    )
                    if self.declared_cost(eid) == highest_cost:
                        power += int(effect.get("amount", 0))
                if effect := self.location_effect(
                    location, "location_power_aura_highest_power"
                ):
                    highest_power = max(
                        self._spec_of(other).power
                        + self.cards[other].power_delta
                        for other in cards_here
                    )
                    if spec.power + card.power_delta == highest_power:
                        power += int(effect.get("amount", 0))

        if card.power_delta < 0 and not self.can_reduce_power(eid):
            power -= card.power_delta

        if card.no_ability:
            if not _skip_back_row_static:
                self._power_cache[eid] = power
            return power

        # Auras coming from other cards (both sides).
        for source_eid in self.all_board_cards():
            source = self.cards[source_eid]
            if source_eid == eid or not self.is_ability_active(source_eid):
                continue
            source_spec = self._spec_of(source_eid)
            multiplier = self.ongoing_multiplier(source_eid)
            for static in source_spec.statics:
                op = static.get("op")
                if op == "aura_other_cards" and source.owner == card.owner:
                    power += int(static.get("amount", 0)) * multiplier
                elif (
                    op == "aura_other_cards_here"
                    and source.owner == card.owner
                    and source.location == card.location
                ):
                    power += int(static.get("amount", 0)) * multiplier
                elif (
                    op == "aura_named_owner_cards"
                    and source.owner == card.owner
                    and (
                        static.get("location") != "here"
                        or source.location == card.location
                    )
                    and any(
                        re.sub(r"[^a-z0-9]+", "", spec.card_def_id.casefold())
                        == re.sub(r"[^a-z0-9]+", "", str(wanted).casefold())
                        for wanted in (
                            static.get("card_def_ids")
                            or (static.get("card_def_id"),)
                        )
                        if wanted
                    )
                ):
                    power += int(static.get("amount", 0)) * multiplier
                elif (
                    op == "aura_highest_power_cards"
                    and source.owner == card.owner
                    and self._is_highest_power_card(eid, card.owner)
                ):
                    power += int(static.get("amount", 0)) * multiplier
                elif (
                    op == "aura_filtered_cards"
                    and self._static_target_matches(eid, source_eid, static)
                ):
                    power += int(static.get("amount", 0)) * multiplier
                elif (
                    op == "aura_adjacent_locations"
                    and source.owner == card.owner
                    and source.location is not None
                    and card.location is not None
                    and abs(source.location - card.location) == 1
                ):
                    power += int(static.get("amount", 0)) * multiplier
                elif (
                    op == "aura_ongoing_cards_here"
                    and source.owner == card.owner
                    and source.location == card.location
                    and "ongoing" in spec.keywords
                ):
                    power += int(static.get("amount", 0)) * multiplier

        # Location aura (cards here have +/-N Power).
        power += self.location_effect_amount(card.location, "location_power_aura")

        # Self statics driven by a condition.
        for static in spec.statics:
            op = static.get("op")
            if (
                static.get("row") is not None
                and self.row_of_card(eid) != static.get("row")
            ):
                continue
            if op == "conditional_power" and self._condition(static.get("condition"), eid):
                power += int(static.get("amount", 0)) * self.ongoing_multiplier(eid)
            elif op == "per_hand_card":
                power += int(static.get("amount", 0)) * len(self.players[card.owner].hand) * self.ongoing_multiplier(eid)
            elif op == "per_created_ally":
                count = sum(
                    1
                    for other in self.all_board_cards()
                    if self.cards[other].owner == card.owner
                    and self.cards[other].created_turn is not None
                )
                power += (
                    int(static.get("amount", 0))
                    * count
                    * self.ongoing_multiplier(eid)
                )
            elif op == "per_enemy_card_here":
                if card.location is not None:
                    enemy = self.players[1 - card.owner]
                    power += int(static.get("amount", 0)) * len(enemy.lanes[card.location]) * self.ongoing_multiplier(eid)
            elif op == "per_other_card_here":
                if card.location is not None:
                    count = max(
                        0,
                        len(self.players[card.owner].lanes[card.location]) - 1,
                    )
                    power += (
                        int(static.get("amount", 0))
                        * count
                        * self.ongoing_multiplier(eid)
                    )
            elif op == "per_higher_cost_card_here":
                if card.location is not None:
                    count = sum(
                        self.declared_cost(other) > self.declared_cost(eid)
                        for other in (
                            self.players[0].lanes[card.location]
                            + self.players[1].lanes[card.location]
                        )
                        if other != eid
                    )
                    power += (
                        int(static.get("amount", 0))
                        * count
                        * self.ongoing_multiplier(eid)
                    )
            elif op == "per_location_owned_highest_cost":
                count = 0
                for location in range(BOARD_LOCATIONS):
                    own_costs = [
                        self.declared_cost(other)
                        for other in self.players[card.owner].lanes[location]
                    ]
                    enemy_costs = [
                        self.declared_cost(other)
                        for other in self.players[
                            1 - card.owner
                        ].lanes[location]
                    ]
                    if own_costs and max(own_costs) > max(
                        enemy_costs,
                        default=-1,
                    ):
                        count += 1
                power += (
                    int(static.get("amount", 0))
                    * count
                    * self.ongoing_multiplier(eid)
                )
            elif op == "per_card_move":
                power += (
                    int(static.get("amount", 0))
                    * self.players[card.owner].move_count
                    * self.ongoing_multiplier(eid)
                )
            elif op == "per_negative_power_card":
                count = sum(
                    1
                    for other in self.all_board_cards()
                    if self._spec_of(other).power + self.cards[other].power_delta < 0
                )
                power += (
                    int(static.get("amount", 0))
                    * count
                    * self.ongoing_multiplier(eid)
                )
            elif op == "per_opponent_deck_card":
                power += (
                    int(static.get("amount", 0))
                    * len(self.players[1 - card.owner].deck)
                    * self.ongoing_multiplier(eid)
                )
            elif op == "per_opponent_hand_card":
                power += (
                    int(static.get("amount", 0))
                    * len(self.players[1 - card.owner].hand)
                    * self.ongoing_multiplier(eid)
                )
            elif op == "per_discard_count":
                power += (
                    int(static.get("amount", 0))
                    * self.players[card.owner].discard_count
                    * self.ongoing_multiplier(eid)
                )
            elif op == "per_full_location":
                count = sum(
                    1
                    for location in range(BOARD_LOCATIONS)
                    if self.lane_capacity_reached(card.owner, location)
                )
                power += (
                    int(static.get("amount", 0))
                    * count
                    * self.ongoing_multiplier(eid)
                )
            elif op == "per_destroyed_power":
                total = sum(
                    self._spec_of(other).power + self.cards[other].power_delta
                    for other in self.players[card.owner].destroyed
                )
                power += int(static.get("amount", 0)) * total * self.ongoing_multiplier(eid)
            elif op == "per_destroyed_location":
                locations = {
                    entry.get("location")
                    for entry in self.log
                    if entry.get("event") == "destroy"
                    and entry.get("owner") == card.owner
                    and entry.get("location") is not None
                }
                power += (
                    int(static.get("amount", 0))
                    * len(locations)
                    * self.ongoing_multiplier(eid)
                )
            elif op == "per_filtered_cards":
                count = sum(
                    1
                    for other in self.all_board_cards()
                    if self._static_target_matches(other, eid, static)
                )
                power += (
                    int(static.get("amount", 0))
                    * count
                    * self.ongoing_multiplier(eid)
                )
            elif op == "per_turn_spent_all_energy":
                count = sum(
                    value == 0
                    for value in self.players[card.owner].ended_unspent_energy
                )
                power += (
                    int(static.get("amount", 0))
                    * count
                    * self.ongoing_multiplier(eid)
                )

        if card.power_delta < 0 and any(
            self.cards[source_eid].owner != card.owner
            and self.is_ability_active(source_eid)
            and any(
                static.get("op") == "double_enemy_power_reduction"
                for static in self._spec_of(source_eid).statics
            )
            for source_eid in self.all_board_cards()
        ):
            power += card.power_delta

        if (
            location is not None
            and self.location_effect(location, "location_double_highest_power")
        ):
            cards_here = (
                self.players[0].lanes[location]
                + self.players[1].lanes[location]
            )
            highest_power = max(
                self._spec_of(other).power + self.cards[other].power_delta
                for other in cards_here
            )
            if spec.power + card.power_delta == highest_power:
                power *= 2

        if any(
            static.get("op") == "double_self_power_increases"
            for static in spec.statics
        ):
            base_power = int(
                card.flags.get("base_power_override", spec.power)
            )
            if power > base_power:
                power = base_power + 2 * (power - base_power)

        if (
            location is not None
            and self.location_effect(
                location, "location_double_power_changes_here"
            )
        ):
            base_power = int(
                card.flags.get("base_power_override", spec.power)
            )
            power = base_power + 2 * (power - base_power)

        if card.power_delta < 0 and not self.can_reduce_power(eid):
            power -= card.power_delta
        if not _skip_back_row_static:
            self._power_cache[eid] = power
        return power

    def _is_highest_power_card(self, eid: int, owner: int) -> bool:
        cards = (
            self.players[owner].lanes[0]
            + self.players[owner].lanes[1]
            + self.players[owner].lanes[2]
        )
        if not cards:
            return False
        values = {
            other: self._spec_of(other).power + self.cards[other].power_delta
            for other in cards
        }
        return values[eid] == max(values.values())

    def lane_power(self, player: int, location: int) -> int:
        self._refresh_lane_power_cache()
        key = (player, location)
        if key in self._lane_power_cache:
            return self._lane_power_cache[key]
        if not self.locations[location].revealed:
            return 0
        if any(
            self.is_ability_active(eid)
            and any(
                static.get("op") == "split_total_power_evenly"
                for static in self._spec_of(eid).statics
            )
            for eid in self.players[player].lanes[0]
            + self.players[player].lanes[1]
            + self.players[player].lanes[2]
        ):
            total = sum(
                self._lane_power_without_tribunal(player, index)
                for index in range(BOARD_LOCATIONS)
            )
            value = round(total / BOARD_LOCATIONS)
            self._lane_power_cache[key] = value
            return value
        value = self._lane_power_without_tribunal(player, location)
        self._lane_power_cache[key] = value
        return value

    def _lane_power_without_tribunal(self, player: int, location: int) -> int:
        self._refresh_lane_power_cache()
        key = (player, location)
        if key in self._lane_without_tribunal_cache:
            return self._lane_without_tribunal_cache[key]
        if not self.locations[location].revealed:
            return 0
        transferred = self._location_transferred_lane_powers(player)
        total = transferred[location]
        total += self._lane_power_ongoing_after_location_transfers(
            player,
            location,
            transferred,
        )
        # Iron Man-style doubling of your total here.
        for eid in self.players[player].lanes[location]:
            if not self.is_ability_active(eid):
                continue
            spec = self._spec_of(eid)
            if any(static.get("op") == "double_location_power" for static in spec.statics):
                total *= 2
        self._lane_without_tribunal_cache[key] = total
        return total

    def _lane_power_before_location_effects(
        self,
        player: int,
        target_location: int,
    ) -> int:
        """Raw local card Power before location and ongoing modifiers."""

        return sum(
            self.card_power(eid, _base_only=True)
            for eid in self.players[player].lanes[target_location]
        )

    def _lane_power_ongoing_after_location_transfers(
        self,
        player: int,
        target_location: int,
        transferred: tuple[int, int, int],
    ) -> int:
        """Ongoing/continuous Power applied after location transfer effects."""

        total = sum(
            self.card_power(eid)
            - self.card_power(eid, _base_only=True)
            for eid in self.players[player].lanes[target_location]
        )
        if target_location - 1 >= 0:
            for eid in self.players[player].lanes[target_location - 1]:
                if not self.is_ability_active(eid):
                    continue
                for static in self._spec_of(eid).statics:
                    if static.get("op") == "aura_location_right":
                        total += int(
                            static.get("amount", 0)
                        ) * self.ongoing_multiplier(eid)
        for source_location in range(BOARD_LOCATIONS):
            if source_location == target_location:
                continue
            for eid in self.players[player].lanes[source_location]:
                if not self.is_ability_active(eid):
                    continue
                spec = self._spec_of(eid)
                for static in spec.statics:
                    if (
                        static.get("op")
                        != "aura_other_locations_if_winning_here"
                    ):
                        continue
                    left = self._location_transferred_lane_powers(
                        0
                    )[source_location]
                    right = self._location_transferred_lane_powers(
                        1
                    )[source_location]
                    if self.location_effect(
                        source_location,
                        "location_power_does_not_count",
                    ):
                        continue
                    winning = (
                        left < right
                        if self.location_effect(
                            source_location,
                            "location_least_power_wins",
                        )
                        else left > right
                    )
                    if winning:
                        total += int(
                            static.get("amount", 0)
                        ) * self.ongoing_multiplier(eid)
        for source_location in range(BOARD_LOCATIONS):
            if abs(source_location - target_location) != 1:
                continue
            for eid in self.players[player].lanes[source_location]:
                if not self.is_ability_active(eid):
                    continue
                for static in self._spec_of(eid).statics:
                    if (
                        static.get("op")
                        != "aura_adjacent_locations_no_repeated_costs"
                    ):
                        continue
                    cards = self.players[player].lanes[target_location]
                    if len(cards) < int(static.get("min_cards", 2)):
                        continue
                    costs = [self.declared_cost(other) for other in cards]
                    if len(costs) == len(set(costs)):
                        total += int(
                            static.get("amount", 0)
                        ) * self.ongoing_multiplier(eid)
        for eid in (
            self.players[1 - player].lanes[0]
            + self.players[1 - player].lanes[1]
            + self.players[1 - player].lanes[2]
        ):
            if not self.is_ability_active(eid):
                continue
            source = self.cards[eid]
            if source.location == target_location:
                continue
            for static in self._spec_of(eid).statics:
                if static.get("op") == "aura_opponent_other_locations":
                    total += int(
                        static.get("amount", 0)
                    ) * self.ongoing_multiplier(eid)
        return total

    def _location_transferred_lane_powers(
        self,
        player: int,
    ) -> tuple[int, int, int]:
        """Apply cross-location effects left to right, including Nexus chains."""

        self._refresh_lane_power_cache()
        if self._location_power_transfer_cache is None:
            totals: list[list[int]] = [[0, 0, 0], [0, 0, 0]]
            for owner in range(2):
                for target in range(BOARD_LOCATIONS):
                    if self.locations[target].revealed:
                        totals[owner][target] = (
                            self._lane_power_before_location_effects(
                                owner,
                                target,
                            )
                        )

            # Location effects at the same timing point resolve from left to
            # right. Each result is visible to later locations. In particular,
            # a chain of Nexuses grants its current total, not just its
            # original local Power.
            for source in range(BOARD_LOCATIONS):
                if not self.locations[source].revealed:
                    continue
                spec = self.registry.location(
                    self.locations[source].def_id
                )
                for effect in spec.effects:
                    op = str(effect.get("op", ""))
                    amount = int(effect.get("amount", 0) or 0)
                    if op == "location_power_share":
                        for owner in range(2):
                            grant = totals[owner][source]
                            for target in range(BOARD_LOCATIONS):
                                if target != source:
                                    totals[owner][target] += grant
                        continue
                    if op in {
                        "location_win_power_others",
                        "location_win_power_adjacent",
                        "location_lose_power_adjacent",
                    }:
                        left = totals[0][source]
                        right = totals[1][source]
                        if left == right:
                            continue
                        least = bool(
                            self.location_effect(
                                source,
                                "location_least_power_wins",
                            )
                        )
                        winner = (
                            0
                            if (left < right if least else left > right)
                            else 1
                        )
                        loser = 1 - winner
                        for target in range(BOARD_LOCATIONS):
                            if target == source:
                                continue
                            adjacent = abs(source - target) == 1
                            if op == "location_win_power_others":
                                if target != source:
                                    totals[winner][target] += amount
                            elif (
                                op == "location_win_power_adjacent"
                                and adjacent
                            ):
                                totals[winner][target] += amount
                            elif (
                                op == "location_lose_power_adjacent"
                                and adjacent
                            ):
                                totals[loser][target] += amount
            self._location_power_transfer_cache = (
                tuple(totals[0]),
                tuple(totals[1]),
            )
        return self._location_power_transfer_cache[player]

    def _refresh_lane_power_cache(self) -> None:
        signature = (
            tuple(
                (
                    eid,
                    card.def_id,
                    card.copied_def_id,
                    card.zone,
                    card.location,
                    card.revealed,
                    card.power_delta,
                    card.cost_delta,
                    card.no_ability,
                )
                for eid, card in sorted(self.cards.items())
                if card.zone == "board"
            ),
            tuple(
                (location.def_id, location.revealed)
                for location in self.locations
            ),
        )
        if signature != self._lane_power_signature:
            self._lane_power_cache.clear()
            self._lane_without_tribunal_cache.clear()
            self._location_power_transfer_cache = None
            self._lane_base_power_cache.clear()
            self._lane_power_signature = signature

    def _lane_power_before_dynamic_auras(self, player: int, location: int) -> int:
        self._refresh_lane_power_cache()
        key = (player, location)
        if key in self._lane_base_power_cache:
            return self._lane_base_power_cache[key]
        total = sum(self.card_power(eid) for eid in self.players[player].lanes[location])
        # Klaw-style: a card adds Power to the location to its right.
        if location - 1 >= 0:
            for eid in self.players[player].lanes[location - 1]:
                if not self.is_ability_active(eid):
                    continue
                spec = self._spec_of(eid)
                for static in spec.statics:
                    if static.get("op") == "aura_location_right":
                        total += int(static.get("amount", 0)) * self.ongoing_multiplier(eid)
        self._lane_base_power_cache[key] = total
        return total

    def _lane_winner_before_dynamic_auras(self, location: int) -> int | None:
        if self.location_effect(location, "location_power_does_not_count"):
            return None
        left = self._lane_power_before_dynamic_auras(0, location)
        right = self._lane_power_before_dynamic_auras(1, location)
        if left == right:
            return None
        if self.location_effect(location, "location_least_power_wins"):
            return 0 if left < right else 1
        return 0 if left > right else 1

    def total_power(self, player: int) -> int:
        return sum(self.lane_power(player, loc) for loc in range(BOARD_LOCATIONS))

    def lane_winner(self, location: int) -> int | None:
        if self.location_effect(location, "location_power_does_not_count"):
            return None
        left, right = self.lane_power(0, location), self.lane_power(1, location)
        if left == right:
            return None
        if self.location_effect(location, "location_least_power_wins"):
            return 0 if left < right else 1
        return 0 if left > right else 1

    def locations_won(self, player: int) -> int:
        return sum(1 for loc in range(BOARD_LOCATIONS) if self.lane_winner(loc) == player)

    def current_stake(self) -> int:
        return min(8, 2 ** self.stake_snaps)

    # ------------------------------------------------------------------
    # Mutations
    # ------------------------------------------------------------------
    def draw(
        self,
        player: int,
        count: int = 1,
        *,
        forced_def_id: str | None = None,
        post_staging: bool | None = None,
    ) -> list[int]:
        drawn: list[int] = []
        state = self.players[player]
        if post_staging is None:
            post_staging = bool(self.flags.get("post_staging", False))
        if any(
            any(
                static.get("op") == "block_draw_while_in_hand"
                for static in self._spec_of(eid).statics
            )
            for eid in state.hand
        ):
            return drawn
        for _ in range(count):
            if len(state.hand) >= HAND_LIMIT:
                break
            if state.flags.pop("time_theater_pending_copy_draw", False):
                previous_eid = state.flags.get("last_drawn_eid")
                previous = self.cards.get(int(previous_eid)) if previous_eid else None
                if previous is not None:
                    copied_eid = self.new_card(
                        previous.def_id,
                        player,
                        "hand",
                        created=True,
                    )
                    copied = self.cards[copied_eid]
                    copied.power_delta = previous.power_delta
                    copied.cost_delta = previous.cost_delta
                    copied.drawn_turn = self.turn
                    copied.drawn_post_staging = post_staging
                    state.hand.append(copied_eid)
                    state.flags["last_drawn_eid"] = copied_eid
                    if (
                        state.flags.get("thanos_infinity_quickdraw")
                        and self.is_quickdraw_active(copied_eid)
                    ):
                        self.load_infinity_shot(player)
                    self.fire_trigger(
                        "on_self_drawn", card=copied_eid, player=player
                    )
                    self.fire_trigger(
                        "on_any_card_drawn", card=copied_eid, player=player
                    )
                    drawn.append(copied_eid)
                    continue
                state.flags["time_theater_pending_copy_draw"] = True
            eid: int | None = None
            if forced_def_id is not None:
                for candidate in list(state.deck):
                    if self.cards[candidate].def_id == forced_def_id:
                        eid = candidate
                        break
            if eid is None and state.deck:
                eid = state.deck.pop(0)
            elif eid is not None:
                state.deck.remove(eid)
            if eid is None:
                break
            self.cards[eid].zone = "hand"
            self.cards[eid].drawn_turn = self.turn
            self.cards[eid].drawn_post_staging = post_staging
            state.hand.append(eid)
            state.flags["last_drawn_eid"] = eid
            if (
                state.flags.get("thanos_infinity_quickdraw")
                and self.is_quickdraw_active(eid)
            ):
                self.load_infinity_shot(player)
            self._mark_sinister_six_evil(player, eid)
            for location in range(BOARD_LOCATIONS):
                if not self.locations[location].revealed:
                    continue
                power_effect = self.location_effect(
                    location, "location_draw_power"
                )
                if power_effect:
                    self.cards[eid].power_delta += int(
                        power_effect.get("amount", 0)
                    )
            self.fire_trigger("on_self_drawn", card=eid, player=player)
            self.fire_trigger("on_any_card_drawn", card=eid, player=player)
            drawn.append(eid)
        return drawn

    def is_quickdraw_active(self, eid: int) -> bool:
        card = self.cards[eid]
        if "quickdraw_observed" in card.flags:
            return bool(card.flags["quickdraw_observed"])
        if card.drawn_turn is None or card.drawn_turn <= 0:
            return False
        return card.drawn_turn == self.turn or (
            card.drawn_turn == self.turn - 1
            and card.drawn_post_staging
        )

    def refresh_nico_spells(self, player: int) -> None:
        owner = self.players[player]
        nico_hand = [
            eid
            for eid in owner.hand
            if self.cards[eid].def_id == "NicoMinoru"
        ]
        stored_turn = int(owner.flags.get("nico_spell_turn", -1))
        spells = dict(owner.flags.get("nico_hand_spells", {}))
        if stored_turn != self.turn:
            spells = {
                eid: self.rng.randrange(1, 8)
                for eid in nico_hand
            }
            owner.flags["nico_spell_turn"] = self.turn
        else:
            for eid in nico_hand:
                if eid not in spells:
                    spells[eid] = self.rng.randrange(1, 8)
        owner.flags["nico_hand_spells"] = {
            eid: spells[eid]
            for eid in nico_hand
            if eid in spells
        }

    def load_infinity_shot(self, player: int) -> str | None:
        owner = self.players[player]
        loaded = owner.flags.setdefault("loaded_infinity_shots", [])
        available = [
            def_id
            for def_id in (
                "MindShot",
                "PowerShot",
                "RealityShot",
                "SoulShot",
                "SpaceShot",
                "TimeShot",
            )
            if def_id not in loaded
        ]
        if not available:
            return None
        shot = self.rng.choice(available)
        loaded.append(shot)
        return shot

    def _mark_sinister_six_evil(self, player: int, eid: int) -> None:
        owner = self.players[player]
        source_eid = owner.flags.get("sinister_six_source_eid")
        evil = owner.flags.setdefault("sinister_evil_eids", [])
        if (
            source_eid is None
            or len(evil) >= 6
            or not self._spec_of(eid).is_character
        ):
            return
        evil.append(eid)
        self.cards[source_eid].flags["sinister_progress"] = len(evil)

    def _record_sinister_six_play(self, player: int, eid: int) -> None:
        owner = self.players[player]
        evil = owner.flags.get("sinister_evil_eids", ())
        if eid not in evil:
            return
        self.cards[eid].flags["sinister_played"] = True
        if not all(
            self.cards[target].flags.get("sinister_played")
            for target in evil
        ):
            return
        source_eid = owner.flags.get("sinister_six_source_eid")
        location = self.cards[eid].location
        if (
            source_eid not in self.cards
            or location is None
            or self.lane_capacity_reached(player, location)
        ):
            return
        source = self.cards[int(source_eid)]
        source.zone = "board"
        source.location = location
        source.revealed = True
        self.mark_card_resolved(int(source_eid))
        self.players[player].lanes[location].append(int(source_eid))
        from snapbot.engine.effects import _merge_into

        for target in evil:
            if self.cards[target].zone == "board":
                _merge_into(self, target, int(source_eid))
        owner.flags.pop("sinister_six_source_eid", None)
        owner.flags.pop("sinister_evil_eids", None)
        self.invalidate_power()

    def draw_placeholder(self, player: int, def_id: str = "Rock") -> int:
        """Create a card directly into hand (used by draft/tutorial-free tests)."""

        eid = self.new_card(def_id, player, "hand", created=True)
        self.players[player].hand.append(eid)
        return eid

    def move_card(self, eid: int, location: int) -> bool:
        card = self.cards[eid]
        if card.zone != "board" or card.location is None:
            return False
        if location == card.location or not (0 <= location < BOARD_LOCATIONS):
            return False
        if self.is_immovable(eid):
            return False
        source = card.location
        ignores_move_restrictions = any(
            static.get("op") == "ignore_move_restrictions"
            for static in self._spec_of(eid).statics
        )
        if (
            not ignores_move_restrictions
            and self.location_effect(source, "location_block_move")
        ):
            return False
        if not ignores_move_restrictions and any(
            self.cards[other].owner != card.owner
            and self.cards[other].location == source
            and self.is_ability_active(other)
            and any(
                static.get("op") == "block_enemy_move_here"
                for static in self._spec_of(other).statics
            )
            for other in self.all_board_cards()
        ):
            return False
        if self.lane_capacity_reached(card.owner, location) and not self.is_merging(eid):
            return False
        self.players[card.owner].lanes[source].remove(eid)
        card.slot_index = self._next_slot_index(card.owner, location)
        self.players[card.owner].lanes[location].append(eid)
        card.location = location
        card.previous_location = source
        move_power = self.location_effect_amount(
            location, "location_on_move_power"
        )
        if move_power and not (move_power < 0 and self.is_immovable(eid)):
            card.power_delta += move_power
        card.moved_this_turn = True
        card.moves_this_turn += 1
        move_bonus = int(card.flags.pop("move_bonus_for_turn", 0))
        if move_bonus:
            card.power_delta += move_bonus
        self.players[card.owner].move_count += 1
        self.players[card.owner].flags["last_moved_eid"] = eid
        self.players[card.owner].flags["last_move_from"] = source
        self.invalidate_power()
        self.log.append({"event": "move", "eid": eid, "from": source, "to": location, "turn": self.turn})
        self.fire_trigger("when_card_moved_here", location=location, moved=eid)
        self.fire_trigger("on_self_moved", card=eid, old_location=source)
        self.fire_trigger(
            "when_any_card_moved",
            card=eid,
            location=location,
            moved=eid,
            old_location=source,
        )
        return True

    def _cost_protection_active(self, eid: int) -> bool:
        card = self.cards[eid]
        if self.declared_cost(eid) not in (1, 6):
            return False
        return any(
            self.cards[other].owner == card.owner
            and self.is_ability_active(other)
            and any(
                static.get("op") == "protect_cost_1_6"
                for static in self._spec_of(other).statics
            )
            for other in self.all_board_cards()
        )

    def movable_limit(self, eid: int) -> int:
        card = self.cards[eid]
        if card.zone != "board" or not card.revealed or not self.is_ability_active(eid):
            return 0
        limit = sum(
            int(static.get("amount", 1))
            for static in self._spec_of(eid).statics
            if static.get("op") == "moveable"
        )
        if card.flags.get("permanent_moveable"):
            limit += 1
        for grant in self.players[card.owner].flags.get("moveable_grants", []):
            if (
                int(grant.get("starts_turn", -1)) <= self.turn
                and int(grant.get("expires_turn", -1)) >= self.turn
            ):
                limit += int(grant.get("amount", 1))
        if int(card.flags.get("moveable_turn", -1)) == self.turn:
            limit += 1
        return max(0, limit)

    def move_destinations(self, eid: int) -> list[int]:
        card = self.cards[eid]
        if card.location is None:
            return []
        if int(card.flags.get("moveable_turn", -1)) == self.turn:
            return [
                destination
                for destination in range(BOARD_LOCATIONS)
                if destination != card.location
                and not self.lane_capacity_reached(card.owner, destination)
            ]
        granted = [
            grant
            for grant in self.players[card.owner].flags.get("moveable_grants", [])
            if (
                int(grant.get("starts_turn", -1)) <= self.turn
                and int(grant.get("expires_turn", -1)) >= self.turn
            )
        ]
        allowed = {
            int(grant["destination"])
            for grant in granted
            if grant.get("destination") is not None
        }
        destinations = []
        for destination in range(BOARD_LOCATIONS):
            if destination == card.location:
                continue
            if allowed and destination not in allowed:
                continue
            if self.lane_capacity_reached(card.owner, destination):
                continue
            destinations.append(destination)
        return destinations

    def is_immovable(self, eid: int) -> bool:
        for static in self._spec_of(eid).statics:
            if static.get("op") == "immovable":
                return True
        return False

    def _named_card_protected(self, owner: int, def_id: str) -> bool:
        return any(
            self.cards[source_eid].owner == owner
            and self.is_ability_active(source_eid)
            and any(
                static.get("op")
                == "protect_named_card_from_discard_and_destroy"
                and static.get("card_def_id") == def_id
                for static in self._spec_of(source_eid).statics
            )
            for source_eid in self.all_board_cards()
        )

    def is_merging(self, eid: int) -> bool:
        return bool(self.cards[eid].flags.get("merge_target"))

    def destroy(self, eid: int, *, cause: str = "effect") -> bool:
        card = self.cards[eid]
        if card.zone != "board":
            return False
        if self._named_card_protected(card.owner, card.def_id):
            return False
        if self.is_immovable(eid):
            return False
        if self._cost_protection_active(eid):
            return False
        if any(
            static.get("op") == "self_cannot_be_destroyed"
            for static in self._spec_of(eid).statics
        ):
            return False
        if self.location_effect(card.location, "location_protect_destroy"):
            return False
        for other in self.all_board_cards():
            if self.cards[other].owner != card.owner or self.cards[other].location != card.location:
                continue
            if other == eid:
                continue
            if any(static.get("op") == "protect_destroy_here" for static in self._spec_of(other).statics) and self.is_ability_active(other):
                return False
        old_location = card.location
        was_revealed = card.revealed
        card.previous_zone = card.zone
        if old_location is not None:
            self.players[card.owner].lanes[old_location].remove(eid)
        card.zone = "destroyed"
        card.location = None
        card.previous_location = old_location
        card.previous_revealed = was_revealed
        card.destroyed_turn = self.turn
        self.players[card.owner].destroyed.append(eid)
        self.invalidate_power()
        self.log.append(
            {
                "event": "destroy",
                "eid": eid,
                "owner": card.owner,
                "location": old_location,
                "cause": cause,
                "turn": self.turn,
            }
        )
        self.fire_trigger(
            "on_destroyed",
            card=eid,
            location=old_location,
            old_location=old_location,
        )
        self.fire_trigger(
            "after_any_card_destroyed",
            card=eid,
            location=old_location,
            old_location=old_location,
        )
        self._copy_zone_departure_to_tahiti(card)
        return True

    def discard(self, eid: int, *, cause: str = "effect") -> bool:
        card = self.cards[eid]
        if card.zone != "hand":
            return False
        if self._named_card_protected(card.owner, card.def_id):
            return False
        if any(
            self.location_effect(location, "location_disable_discard")
            for location in range(BOARD_LOCATIONS)
        ):
            return False
        self.players[card.owner].hand.remove(eid)
        card.previous_zone = card.zone
        card.zone = "discard"
        card.location = None
        card.discarded_turn = self.turn
        self.players[card.owner].discard.append(eid)
        self.players[card.owner].discard_count += 1
        discard_turns = self.players[card.owner].flags.setdefault(
            "discard_turns", []
        )
        if self.turn not in discard_turns:
            discard_turns.append(self.turn)
        self.log.append(
            {
                "event": "discard",
                "eid": eid,
                "owner": card.owner,
                "cause": cause,
                "turn": self.turn,
            }
        )
        self.fire_trigger("on_discarded", card=eid)
        self.fire_trigger("after_you_discard", card=eid)
        self._copy_zone_departure_to_tahiti(card)
        return True

    def _copy_zone_departure_to_tahiti(self, card: CardInstance) -> None:
        for location in range(BOARD_LOCATIONS):
            if not self.location_effect(
                location, "location_copy_zone_departures_here"
            ):
                continue
            if self.lane_capacity_reached(card.owner, location):
                continue
            eid = self.new_card(
                card.def_id,
                card.owner,
                "board",
                location=location,
                created=True,
            )
            copied = self.cards[eid]
            copied.power_delta = card.power_delta
            copied.cost_delta = card.cost_delta
            copied.revealed = True
            copied.turn_resolved = self.turn
            self.players[card.owner].lanes[location].append(eid)
        self.invalidate_power()

    def resurrect(
        self,
        eid: int,
        location: int,
        *,
        power_multiplier: int = 1,
    ) -> bool:
        card = self.cards[eid]
        if card.zone not in {"destroyed", "discard"}:
            return False
        if not (0 <= location < BOARD_LOCATIONS):
            return False
        if self.lane_capacity_reached(card.owner, location):
            return False
        source = (
            self.players[card.owner].destroyed
            if card.zone == "destroyed"
            else self.players[card.owner].discard
        )
        if eid in source:
            source.remove(eid)
        spec = self._spec_of(eid)
        if power_multiplier != 1:
            current = spec.power + card.power_delta
            card.power_delta = current * power_multiplier - spec.power
        card.zone = "board"
        card.location = location
        self.mark_card_resolved(eid)
        card.moved_this_turn = False
        card.moves_this_turn = 0
        self.players[card.owner].lanes[location].append(eid)
        self.invalidate_power()
        self.log.append(
            {
                "event": "resurrect",
                "eid": eid,
                "owner": card.owner,
                "location": location,
                "turn": self.turn,
            }
        )
        return True

    def play_card(self, player: int, eid: int, location: int) -> bool:
        if not self.can_play(player, eid, location):
            return False
        card = self.cards[eid]
        player_state = self.players[player]
        cost = self.cost_of(eid)
        player_state.hand.remove(eid)
        card.slot_index = self._next_slot_index(player, location)
        player_state.lanes[location].append(eid)
        player_state.plays_by_location[location].append(eid)
        player_state.plays_in_order.append(eid)
        player_state.cards_played_this_turn += 1
        card.zone = "board"
        card.location = location
        card.played_turn = self.turn
        card.played_this_turn = True
        card.revealed = False
        if self._spec_of(eid).is_character:
            player_state.flags["last_character_played_this_turn"] = eid
        delayed = (
            self.location_effect(
                location, "location_delay_reveal_until_game_end"
            )
            is not None
            or int(self.flags.get("delay_all_reveals_turn", -1))
            == self.turn
            or any(
                self.is_ability_active(other)
                and any(
                    static.get("op")
                    == "delay_own_plays_here_until_game_end"
                    for static in self._spec_of(other).statics
                )
                for other in self.players[player].lanes[location]
            )
        )
        if delayed:
            card.flags["reveal_at_game_end"] = True
            self.flags.setdefault("game_end_reveal_queue", []).append(eid)
        for source_eid in self.all_board_cards():
            source = self.cards[source_eid]
            if (
                source.owner != player
                or source.location == location
                or not self.is_ability_active(source_eid)
            ):
                continue
            for static in self._spec_of(source_eid).statics:
                if static.get("op") != "galacta_buff_first_other_location":
                    continue
                if source.flags.get("galacta_buff_turn") == self.turn:
                    continue
                card.power_delta += int(static.get("amount", 0))
                source.flags["galacta_buff_turn"] = self.turn
                break
        if player_state.flags.pop("next_card_no_ability", False):
            card.no_ability = True
        power_source = player_state.flags.pop("next_card_power_source", None)
        if power_source is not None:
            card.flags["bonus_on_reveal_from"] = int(power_source)
        arana_source = player_state.flags.pop("next_card_arana_source", None)
        if arana_source is not None:
            card.flags["post_resolve_arana_source"] = int(arana_source)
        kid_omega_source = player_state.flags.pop(
            "next_card_destroy_for_source", None
        )
        if kid_omega_source is not None:
            card.flags["post_resolve_destroy_for_source"] = int(
                kid_omega_source
            )
        if (
            player_state.flags.pop("next_card_lockjaw_swap", False)
            and self._spec_of(eid).is_character
        ):
            card.flags["post_resolve_lockjaw_swap"] = True
        double_location = player_state.flags.get(
            "next_card_double_location"
        )
        if double_location is not None:
            player_state.flags.pop("next_card_double_location", None)
            if int(double_location) == location:
                card.flags["post_resolve_double_power"] = True
        player_state.energy -= cost
        self._resolve_nico_spell(player, eid, location)
        self._record_sinister_six_play(player, eid)
        # "After you play a card here" triggers immediately (Angela, Bishop).
        self.fire_trigger("after_you_play", card=eid, location=location, player=player)
        self.fire_trigger("when_card_played_here", card=eid, location=location, player=player)
        from snapbot.engine.effects import run_effects_list

        for effect in self.registry.location(self.locations[location].def_id).effects:
            if effect.get("op") == "location_when_card_played_here":
                run_effects_list(
                    self,
                    eid,
                    effect.get("effects", ()),
                    event="location_when_card_played_here",
                    location=location,
                    player=player,
                    trigger_card=eid,
                )
        if (
            self.location_effect(
                location, "location_pull_enemy_card_on_next_play_here"
            )
            and not self.locations[location].flags.get(
                "pulled_enemy_card"
            )
        ):
            opponent = 1 - player
            candidates = [
                candidate
                for candidate in self.players[opponent].hand
                if self._spec_of(candidate).is_character
            ]
            if candidates and not self.lane_capacity_reached(
                opponent, location
            ):
                target = self.rng.choice(candidates)
                self.players[opponent].hand.remove(target)
                target_card = self.cards[target]
                target_card.zone = "board"
                target_card.location = location
                target_card.revealed = False
                self.players[opponent].lanes[location].append(target)
                self.assign_reveal_order(target)
                self.locations[location].flags["pulled_enemy_card"] = True
        if (
            self.location_effect(
                location, "location_first_fill_copy_opening_hand"
            )
            and len(self.players[player].lanes[location]) >= LANE_CAPACITY
            and self.claim_first_fill(location, player)
        ):
            for def_id in self.players[player].flags.get(
                "opening_hand_def_ids", ()
            ):
                if len(self.players[player].hand) >= 7:
                    break
                copied = self.new_card(
                    str(def_id), player, "hand", created=True
                )
                self.players[player].hand.append(copied)
        for target in range(BOARD_LOCATIONS):
            if target == location:
                continue
            effect = self.location_effect(target, "location_pull_play_cost_in")
            if (
                effect
                and self.cost_of(eid) in effect.get("costs", ())
                and not self.lane_capacity_reached(player, target)
            ):
                self.move_card(eid, target)
                break
        self.invalidate_power()
        self.log.append(
            {"event": "play", "player": player, "eid": eid, "def_id": card.def_id, "location": location, "turn": self.turn}
        )
        if self.location_effect(location, "location_destroy_played_here"):
            self.destroy(eid, cause="location")
        chance_destroy = self.location_effect(
            location, "location_chance_destroy_played_here"
        )
        if chance_destroy and self.rng.random() < float(
            chance_destroy.get("chance", 0.25)
        ):
            self.destroy(eid, cause="location_chance")
        return True

    def _resolve_nico_spell(
        self, player: int, played_eid: int, location: int
    ) -> None:
        pending = self.players[player].flags.pop(
            "nico_spell_pending", None
        )
        if not pending:
            return
        spell = int(pending.get("spell", 1))
        source_eid = int(pending["source_eid"])
        played = self.cards[played_eid]
        if spell == 1:
            played.def_id = "Demon"
            played.copied_def_id = None
            played.power_delta = 0
            played.cost_delta = 0
        elif spell == 2:
            if self.destroy(played_eid, cause="nico_spell"):
                self.draw(player, 2)
        elif spell == 3:
            if location + 1 < BOARD_LOCATIONS:
                self.move_card(played_eid, location + 1)
        elif spell == 4:
            played.power_delta += 2
        elif spell == 5:
            from snapbot.engine.rules import (
                apply_location_reveal,
                choose_replacement_location,
            )

            replacement = choose_replacement_location(self)
            if replacement is not None:
                self.locations[location] = LocationInPlay(
                    replacement,
                    revealed=True,
                    replaced_turn=self.turn,
                )
                apply_location_reveal(self, location)
        elif spell == 6:
            if len(self.players[player].hand) < 7:
                copied = self.new_card(
                    played.def_id, player, "hand", created=True
                )
                self.cards[copied].power_delta = played.power_delta
                self.cards[copied].cost_delta = played.cost_delta
                self.players[player].hand.append(copied)
        elif spell == 7 and source_eid in self.cards:
            source = self.cards[source_eid]
            if source.zone == "board":
                source.power_delta += self.card_power(source_eid)
        self.invalidate_power()

    def declared_cost(self, eid: int) -> int:
        """Card-defined cost before current discounts, surcharges and overrides."""

        card = self.cards[eid]
        base_cost = card.flags.get("base_cost_override")
        return (
            int(base_cost)
            if base_cost is not None
            else self._spec_of(eid).cost
        )

    def cost_of(self, eid: int) -> int:
        """Current cost used for playability and current-cost card effects."""

        card = self.cards[eid]
        cost = self.declared_cost(eid) + card.cost_delta
        for adjustment in card.flags.get("temporary_cost_deltas", ()):
            if (
                int(adjustment.get("starts_turn", -1))
                <= self.turn
                <= int(adjustment.get("expires_turn", -1))
            ):
                cost += int(adjustment.get("amount", 0))
        override = card.flags.get("cost_override")
        if override and self.turn <= int(override.get("until_turn", -1)):
            cost = int(override["cost"])
        spec = self._spec_of(eid)
        for static in spec.statics:
            op = static.get("op")
            amount = int(static.get("amount", 0))
            if op == "cost_reduction_per_destroyed":
                destroyed = sum(len(player.destroyed) for player in self.players)
                cost -= amount * destroyed
            elif op == "cost_set_if_moved_last_turn" and self.players[card.owner].moved_last_turn:
                cost = min(cost, amount)
            elif (
                op == "cost_set_if_opponent_discarded"
                and self.players[1 - card.owner].discard_count > 0
            ):
                cost = min(cost, amount)
            elif op == "cost_reduction_per_played_last_turn":
                cost -= amount * self.players[card.owner].played_last_turn
            elif op == "cost_reduction_per_unspent_energy":
                cost -= amount * self.players[card.owner].unspent_energy_last_turn
            elif op == "cost_reduction_per_other_high_cost_hand_card":
                minimum = int(static.get("min_cost", 0))
                count = sum(
                    1
                    for other in self.players[card.owner].hand
                    if other != eid
                    and self.declared_cost(other) >= minimum
                )
                cost -= amount * count
            elif op == "cost_reduction_per_increased_power_ally":
                increased = sum(
                    1
                    for other in self.all_board_cards()
                    if self.cards[other].owner == card.owner
                    and self.cards[other].power_delta > 0
                )
                cost -= amount * increased
            elif op == "cost_reduction_per_filtered_in_play":
                count = sum(
                    1
                    for other in self.all_board_cards()
                    if self._static_target_matches(other, eid, static)
                )
                cost -= amount * count
            elif op == "cost_reduction_per_played_created":
                count = sum(
                    1
                    for entry in self.log
                    if entry.get("event") == "play"
                    and entry.get("player") == card.owner
                    and entry.get("eid") in self.cards
                    and self.cards[entry["eid"]].created_turn is not None
                )
                cost -= amount * count
            elif op == "cost_set_if_highest_power_in_play":
                board_cards = list(self.all_board_cards())
                highest = max(
                    (
                        self._spec_of(other).power
                        + self.cards[other].power_delta
                    )
                    for other in board_cards
                ) if board_cards else 0
                if board_cards and any(
                    self.cards[other].owner == card.owner
                    and self._spec_of(other).power
                    + self.cards[other].power_delta
                    == highest
                    for other in board_cards
                ):
                    cost = min(cost, amount)
            elif op == "cost_reduction_by_own_deck_top":
                deck = self.players[card.owner].deck
                if deck and deck[0] != eid:
                    cost -= self.cost_of(deck[0])
            elif op == "cost_reduction_per_moveable_played":
                played_moveable = sum(
                    1
                    for entry in self.log
                    if entry.get("event") == "play"
                    and entry.get("player") == card.owner
                    and int(entry.get("eid", -1)) in self.cards
                    and (
                        "moveable" in self._spec_of(entry["eid"]).keywords
                        or any(
                            static.get("op") == "moveable"
                            for static in self._spec_of(entry["eid"]).statics
                        )
                    )
                )
                cost -= amount * played_moveable
            elif op == "cost_reduction_per_negative_enemy_card":
                negative_enemies = sum(
                    1
                    for other in self.all_board_cards()
                    if self.cards[other].owner != card.owner
                    and self.card_power(other) < 0
                )
                cost -= amount * negative_enemies
        minimum_cost = 0
        for source_eid in self.all_board_cards():
            if not self.is_ability_active(source_eid):
                continue
            for static in self._spec_of(source_eid).statics:
                if static.get("op") != "cost_aura_filtered":
                    continue
                if self._static_target_matches(eid, source_eid, static):
                    cost += int(static.get("amount", 0))
                    minimum_cost = max(
                        minimum_cost, int(static.get("minimum", 0))
                    )
        cost = max(cost, minimum_cost)
        for location in range(min(len(self.locations), BOARD_LOCATIONS)):
            if not self.locations[location].revealed:
                continue
            for effect in self.registry.location(
                self.locations[location].def_id
            ).effects:
                op = effect.get("op")
                if op == "location_cost_delta":
                    cost += int(effect.get("amount", 0))
                elif (
                    op == "location_cost_delta_cost_eq"
                    and spec.cost == int(effect.get("cost", -1))
                ):
                    cost += int(effect.get("amount", 0))
                elif (
                    op == "location_cost_delta_cost_in"
                    and spec.cost in effect.get("costs", ())
                ):
                    cost += int(effect.get("amount", 0))
                elif (
                    op == "location_cost_delta_min_cost"
                    and spec.cost >= int(effect.get("min_cost", 0))
                ):
                    cost += int(effect.get("amount", 0))
                elif (
                    op == "location_cost_delta_on_turn"
                    and self.turn == int(effect.get("turn", -1))
                ):
                    cost += int(effect.get("amount", 0))
                elif (
                    op == "location_created_card_cost"
                    and card.zone == "hand"
                    and card.created_turn is not None
                ):
                    cost = min(
                        int(effect.get("max_cost", 6)),
                        cost + int(effect.get("amount", 0)),
                    )
                elif (
                    op == "location_rightmost_hand_cost"
                    and card.zone == "hand"
                    and self.players[card.owner].hand
                    and self.players[card.owner].hand[-1] == eid
                    and (
                        not effect.get("this_turn")
                        or self.locations[location].revealed_turn == self.turn
                    )
                ):
                    cost += int(effect.get("amount", 0))
                elif (
                    op == "location_draw_cost_delta"
                    and self.is_quickdraw_active(eid)
                ):
                    cost += int(effect.get("amount", 0))
        if int(self.flags.get("cost_increase_turn", -1)) == self.turn:
            cost = min(
                int(self.flags.get("cost_increase_maximum", 6)),
                cost + int(self.flags.get("cost_increase_amount", 1)),
            )
        if any(
            self.cards[other].owner == card.owner
            and self.is_ability_active(other)
            and any(
                static.get("op") == "prevent_cost_increase"
                for static in self._spec_of(other).statics
            )
            for other in self.all_board_cards()
        ):
            cost = min(cost, self.declared_cost(eid))
        if any(
            self.cards[other].owner != card.owner
            and self.is_ability_active(other)
            and any(
                static.get("op") == "prevent_cost_reduction"
                for static in self._spec_of(other).statics
            )
            for other in self.all_board_cards()
        ):
            cost = max(cost, self.declared_cost(eid))
        if (
            card.zone == "hand"
            and cost == 1
            and self.turn
            <= int(
                self.players[card.owner].flags.get(
                    "one_cost_zero_until_turn", -1
                )
            )
        ):
            cost = 0
        if card.zone == "hand" and card.created_turn is not None:
            for source_eid in self.all_board_cards():
                if (
                    self.cards[source_eid].owner != card.owner
                    and self.is_ability_active(source_eid)
                    and any(
                        static.get("op") == "increase_enemy_created_cost"
                        for static in self._spec_of(source_eid).statics
                    )
                ):
                    cost = min(6, cost + 1)
        max_cost = self.flags.get("max_card_cost")
        if max_cost and self.turn <= int(
            self.flags.get("max_card_cost_until_turn", -1)
        ):
            cost = min(cost, int(max_cost))
        if any(
            static.get("op") == "double_self_cost_reductions"
            for static in spec.statics
        ) and cost < spec.cost:
            cost = spec.cost - 2 * (spec.cost - cost)
        return max(0, cost)

    def location_play_blocked(self, location: int) -> bool:
        loc = self.locations[location]
        if not loc.revealed:
            return False
        spec = self.registry.location(loc.def_id)
        for effect in spec.effects:
            op = effect.get("op")
            if op == "location_block_play":
                return True
            if op == "location_block_play_on_turn" and self.turn == int(effect.get("turn", -1)):
                return True
            if (
                op == "location_block_play_on_turns"
                and self.turn in effect.get("turns", ())
            ):
                return True
            if op == "location_block_play_after_turn" and self.turn > int(effect.get("turn", 99)):
                return True
        return False

    def location_locked(self, location: int) -> bool:
        """Professor X style lock: no new cards may be played here."""

        for player in self.players:
            for eid in player.lanes[location]:
                if not self.is_ability_active(eid):
                    continue
                if any(static.get("op") == "lock_location_here" for static in self._spec_of(eid).statics):
                    return True
        return False

    def can_play(
        self,
        player: int,
        eid: int,
        location: int,
        *,
        _ignore_first_play_requirement: bool = False,
    ) -> bool:
        card = self.cards[eid]
        spec = self._spec_of(eid)
        if self.finished or card.zone != "hand" or card.owner != player:
            return False
        if self.players[player].flags.get("skip_turn"):
            return False
        if int(card.flags.get("cannot_play_turn", -1)) == self.turn:
            return False
        if not (0 <= location < BOARD_LOCATIONS):
            return False
        ignores_location_restrictions = any(
            self.cards[other].owner == player
            and self.is_ability_active(other)
            and any(
                static.get("op") == "ignore_location_play_restrictions"
                for static in self._spec_of(other).statics
            )
            for other in self.all_board_cards()
        )
        ignores_location_restrictions = ignores_location_restrictions or any(
            self.cards[other].owner == player
            and self.is_ability_active(other)
            and any(
                static.get("op")
                == "ignore_play_restrictions_for_named_card"
                and static.get("card_def_id") == spec.card_def_id
                for static in self._spec_of(other).statics
            )
            for other in self.all_board_cards()
        )
        if not ignores_location_restrictions and (
            self.location_play_blocked(location) or self.location_locked(location)
        ):
            return False
        if (
            not ignores_location_restrictions
            and not _ignore_first_play_requirement
            and self.players[player].cards_played_this_turn == 0
        ):
            required_locations = {
                candidate
                for candidate in range(BOARD_LOCATIONS)
                if self.location_effect(
                    candidate, "location_require_first_play"
                )
                or any(
                    self.is_ability_active(other)
                    and any(
                        static.get("op") == "require_first_play_here"
                        for static in self._spec_of(other).statics
                    )
                    for other in self.players[player].lanes[candidate]
                    + self.players[1 - player].lanes[candidate]
                )
            }
            if required_locations and location not in required_locations:
                if any(
                    self.can_play(
                        player,
                        card_eid,
                        required,
                        _ignore_first_play_requirement=True,
                    )
                    for card_eid in self.players[player].hand
                    for required in required_locations
                ):
                    return False
        opponent_play_limit = None
        for source_eid in self.players[1 - player].lanes[0] + self.players[
            1 - player
        ].lanes[1] + self.players[1 - player].lanes[2]:
            if not self.is_ability_active(source_eid):
                continue
            for static in self._spec_of(source_eid).statics:
                if static.get("op") != "limit_opponent_cards_per_turn":
                    continue
                if (
                    static.get("row") is not None
                    and self.row_of_card(source_eid)
                    != static.get("row")
                ):
                    continue
                opponent_play_limit = max(
                    opponent_play_limit or 0,
                    int(static.get("amount", 1)),
                )
        if (
            opponent_play_limit is not None
            and self.players[player].cards_played_this_turn
            >= opponent_play_limit
        ):
            return False
        play_limit_turn = int(
            self.players[player].flags.get("play_limit_turn", -1)
        )
        if (
            play_limit_turn == self.turn
            and self.players[player].cards_played_this_turn
            >= int(self.players[player].flags.get("play_limit_count", 1))
        ):
            return False
        if (
            not ignores_location_restrictions
            and int(self.flags.get("forced_play_turn", -1)) == self.turn
            and location != int(self.flags.get("forced_play_location", -1))
        ):
            return False
        if (
            not ignores_location_restrictions
            and self.location_effect(
                location, "location_require_snap_last_turn"
            )
            and self.turn - 1 not in self.players[player].snapped_turns
        ):
            return False
        if (
            self.location_effect(
                location, "location_block_if_played_previous_turn"
            )
            and location
            in self.players[player].flags.get("previous_play_locations", ())
        ):
            return False
        if (
            self.location_effect(location, "location_block_first_card")
            and self.players[player].cards_played_this_turn == 0
        ):
            return False
        for static in spec.statics:
            op = static.get("op")
            if (
                op == "play_only_before_turn"
                and self.turn > int(static.get("turn", 99))
            ):
                return False
            if op == "play_only_if_winning" and self.lane_winner(location) != player:
                return False
            if op == "play_only_if_own_cost_card":
                required_cost = int(static.get("cost", -1))
                if not any(
                    self.declared_cost(other) == required_cost
                    for other in self.players[player].lanes[location]
                    if self.is_ability_active(other)
                ):
                    return False
            if (
                op == "play_only_if_enemy_negative"
                and not any(
                    other_card.power_delta < 0
                    for other_card in self.cards.values()
                    if other_card.owner != player
                    and other_card.location == location
                )
            ):
                return False
            if op == "play_only_location" and location != int(
                static.get("location", -1)
            ):
                return False
            if op == "play_cannot_location" and location == int(
                static.get("location", -1)
            ):
                return False
            if (
                op == "play_only_if_no_play_last_turn"
                and self.players[player].played_last_turn > 0
            ):
                return False
        if any(
            self.is_ability_active(other)
            and self.cards[other].location == location
            and any(
                static.get("op") == "block_play_cost_ge_here"
                and spec.cost >= int(static.get("amount", 999))
                for static in self._spec_of(other).statics
            )
            for other in self.all_board_cards()
        ):
            return False
        if any(
            self.cards[other].owner == player
            and self.is_ability_active(other)
            and any(
                static.get("op") == "lock_owner_play_here"
                for static in self._spec_of(other).statics
            )
            for other in self.players[player].lanes[location]
        ):
            return False
        if (
            self.players[player].cards_played_this_turn >= 1
            and any(
                self.cards[other].owner == player
                and self.is_ability_active(other)
                and any(
                    static.get("op") == "limit_one_card_per_turn"
                    for static in self._spec_of(other).statics
                )
                for other in self.all_board_cards()
            )
        ):
            return False
        cost = self.cost_of(eid)
        if (
            (effect := self.location_effect(location, "location_block_cost_le"))
            and cost <= int(effect.get("amount", 0))
        ):
            return False
        if (
            (effect := self.location_effect(location, "location_block_cost_ge"))
            and cost >= int(effect.get("amount", 0))
        ):
            return False
        if (
            (effect := self.location_effect(location, "location_block_cost_eq"))
            and cost == int(effect.get("amount", 0))
        ):
            return False
        if (
            (effect := self.location_effect(location, "location_only_cost_eq"))
            and cost != int(effect.get("amount", 0))
        ):
            return False
        if (
            self.location_effect(location, "location_block_if_winning")
            and self.lane_winner(location) == player
        ):
            return False
        if (
            (
                effect := self.location_effect(
                    location, "location_block_power_ge"
                )
            )
            and self._spec_of(eid).power + card.power_delta
            >= int(effect.get("amount", 999))
        ):
            return False
        if (
            self.location_effect(location, "location_one_card_per_turn")
            and self.players[player].plays_by_location[location]
        ):
            return False
        for other_location in range(BOARD_LOCATIONS):
            effect = self.location_effect(
                other_location, "location_force_play_here_on_turn"
            )
            if (
                effect
                and self.turn == int(effect.get("turn", -1))
                and location != other_location
            ):
                return False
            global_cost = self.location_effect(
                other_location, "location_global_block_cost_eq"
            )
            if (
                global_cost
                and self._spec_of(eid).cost
                == int(global_cost.get("cost", -1))
            ):
                return False
        if self.lane_capacity_reached(player, location):
            return False
        return self.players[player].energy >= cost

    def can_activate(self, player: int, eid: int) -> bool:
        card = self.cards[eid]
        if self.finished or card.zone != "board" or card.owner != player:
            return False
        if not card.revealed or card.flags.get("used_activate"):
            return False
        if not self.is_card_text_active(eid):
            return False
        return any(
            trigger.get("event") == "activate"
            for trigger in self._spec_of(eid).triggers
        )

    def activate_card(self, player: int, eid: int) -> bool:
        if not self.can_activate(player, eid):
            return False
        card = self.cards[eid]
        card.flags["used_activate"] = True
        self.log.append(
            {
                "event": "activate",
                "player": player,
                "eid": eid,
                "def_id": card.def_id,
                "location": card.location,
                "turn": self.turn,
            }
        )
        from snapbot.engine.effects import run_effects

        run_effects(state=self, source_eid=eid, event="activate", player=player)
        return True

    # ------------------------------------------------------------------
    # Triggers
    # ------------------------------------------------------------------
    def fire_trigger(
        self,
        event: str,
        *,
        card: int | None = None,
        location: int | None = None,
        player: int | None = None,
        moved: int | None = None,
        old_location: int | None = None,
    ) -> None:
        from snapbot.engine.effects import run_effects, triggered_sources

        for source_eid in triggered_sources(self, event, card=card, location=location, player=player, moved=moved):
            run_effects(
                self,
                source_eid,
                event,
                location=location if location is not None else self.cards[source_eid].location,
                player=player,
                old_location=old_location,
                moved=moved,
                trigger_card=card,
            )
        if event != "objective":
            self.resolve_objectives()

    def resolve_objectives(self) -> None:
        if self.flags.get("_resolving_objectives"):
            return
        self.flags["_resolving_objectives"] = True
        try:
            self.fire_trigger("objective")
        finally:
            self.flags.pop("_resolving_objectives", None)

    # ------------------------------------------------------------------
    # Result
    # ------------------------------------------------------------------
    def compute_result(self) -> tuple[int | None, int]:
        """Return ``(winner, cube_delta)`` where positive means player 0 wins."""

        if self.retreat_player is not None:
            loser = self.retreat_player
            cubes = max(1, math.ceil(self.current_stake() / 2))
            return 1 - loser, cubes
        wins = [self.locations_won(0), self.locations_won(1)]
        if wins[0] != wins[1]:
            winner = 0 if wins[0] > wins[1] else 1
            return winner, max(1, self.current_stake())
        power = [self.total_power(0), self.total_power(1)]
        if power[0] != power[1]:
            winner = 0 if power[0] > power[1] else 1
            return winner, max(1, self.current_stake())
        return None, 0

    def finish(self, *, resolve_end_effects: bool = True) -> None:
        if self.finished:
            return
        self.flags.pop("locations_silenced_until_turn", None)
        self.invalidate_power()
        if resolve_end_effects:
            self._resolve_game_end_reveals()
            from snapbot.engine.effects import run_effects, triggered_sources

            for eid in list(triggered_sources(self, "game_end")):
                card = self.cards[eid]
                run_effects(
                    self,
                    eid,
                    "game_end",
                    location=card.location,
                    player=card.owner,
                )
            for location_index, location in enumerate(self.locations):
                if not location.revealed:
                    continue
                if not any(
                    effect.get("op")
                    == "location_end_of_game_destroy_latest_resolution"
                    for effect in self.registry.location(
                        location.def_id
                    ).effects
                ):
                    continue
                revealed = [
                    eid
                    for owner in range(2)
                    for eid in self.players[owner].lanes[location_index]
                    if self.cards[eid].revealed
                ]
                if revealed:
                    latest = max(
                        revealed,
                        key=lambda eid: self.cards[
                            eid
                        ].latest_resolution_order,
                    )
                    self.destroy(latest, cause="yashida_base")
        self.finished = True
        self.winner, self.cubes = self.compute_result()
        self.log.append({"event": "finish", "winner": self.winner, "cubes": self.cubes, "turn": self.turn})

    def _resolve_game_end_reveals(self) -> None:
        from snapbot.engine.effects import run_effects
        from snapbot.engine.rules import _resolve_location_after_card_resolved

        queued = list(self.flags.get("game_end_reveal_queue", ()))
        self.flags["game_end_reveal_queue"] = []
        for eid in queued:
            card = self.cards.get(eid)
            if (
                card is None
                or card.zone != "board"
                or not card.flags.get("reveal_at_game_end")
            ):
                continue
            card.flags.pop("reveal_at_game_end", None)
            self.mark_card_resolved(eid)
            run_effects(
                self,
                eid,
                "on_reveal",
                location=card.location,
                player=card.owner,
            )
            self.fire_trigger(
                "after_card_resolved",
                card=eid,
                location=card.location,
                player=card.owner,
            )
            _resolve_location_after_card_resolved(
                self,
                card=eid,
                location=card.location,
                player=card.owner,
            )
        self.invalidate_power()


def iter_hand_cards(state: MatchState, player: int) -> Iterable[int]:
    return list(state.players[player].hand)
