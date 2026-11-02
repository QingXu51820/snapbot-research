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
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator, Mapping, Sequence

from snapbot.cards import CardSpec, Registry, default_registry

BOARD_LOCATIONS = 3
LANE_CAPACITY = 4


@dataclass
class CardInstance:
    eid: int
    def_id: str
    owner: int
    zone: str = "deck"
    location: int | None = None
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
    _power_cache: dict[int, int] = field(default_factory=dict)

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
        )
        return eid

    def invalidate_power(self) -> None:
        self._power_cache.clear()

    def is_on_board(self, eid: int) -> bool:
        return self.cards[eid].zone == "board"

    def lane(self, player: int, location: int) -> list[int]:
        return self.players[player].lanes[location]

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
        else:
            raise ValueError(f"unsupported choice operation: {choice.op}")
        return choice.op

    def lane_capacity_reached(self, player: int, location: int) -> bool:
        capacity = LANE_CAPACITY
        effect = self.location_effect(location, "location_capacity")
        if effect:
            capacity = min(capacity, int(effect.get("amount", capacity)))
        return len(self.lane(player, location)) >= capacity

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
    def _spec_of(self, eid: int) -> CardSpec:
        return self.registry.card(self.cards[eid].def_id)

    def is_ability_active(self, eid: int) -> bool:
        card = self.cards[eid]
        if card.no_ability:
            return False
        if card.zone != "board":
            return False
        if not card.revealed:
            return False
        if self.location_effect(card.location, "location_ongoing_disabled"):
            return False
        return True

    def location_effect(self, location: int | None, op: str) -> Mapping[str, Any] | None:
        if location is None or not (0 <= location < len(self.locations)):
            return None
        loc = self.locations[location]
        if not loc.revealed:
            return None
        for effect in self.registry.location(loc.def_id).effects:
            if effect.get("op") == op:
                return effect
        return None

    def location_effect_amount(self, location: int | None, op: str, default: int = 0) -> int:
        effect = self.location_effect(location, op)
        return int(effect.get("amount", default)) if effect else default

    def ongoing_multiplier(self, eid: int) -> int:
        """Onslaught-style doubling applied to *other* ongoing cards here."""

        card = self.cards[eid]
        if card.zone != "board" or card.location is None or not card.revealed or card.no_ability:
            return 1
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
        if op == "only_card_here":
            return location is not None and len(player.lanes[location]) == 1
        if op == "enemy_cards_here_at_least":
            opponent = self.players[1 - card.owner]
            return location is not None and len(opponent.lanes[location]) >= int(condition.get("n", 4))
        if op == "hand_size_at_most":
            return len(player.hand) <= int(condition.get("n", 1))
        if op == "is_middle_location":
            return location == 1
        if op == "opponent_played_here_this_turn":
            opponent = self.players[1 - card.owner]
            return location is not None and bool(opponent.plays_by_location[location])
        if op == "played_here_this_turn":
            return location is not None and bool(player.plays_by_location[location])
        if op == "next_turn_played_here":
            watch = card.flags.get("watch")
            return bool(watch and watch.get("turn") == self.turn and watch.get("location") == location)
        raise KeyError(f"unknown condition op: {op}")

    def card_power(self, eid: int) -> int:
        """Current power, including auras, conditions and Onslaught doubling."""

        card = self.cards[eid]
        if card.zone != "board":
            return 0
        if not card.revealed:
            return 0
        if eid in self._power_cache:
            return self._power_cache[eid]

        spec = self._spec_of(eid)
        power = spec.power + card.power_delta
        if card.no_ability:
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
                    and any(
                        re.sub(r"[^a-z0-9]+", "", source_spec.card_def_id.casefold())
                        == re.sub(r"[^a-z0-9]+", "", str(wanted).casefold())
                        for wanted in static.get("card_def_ids", ())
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
            if op == "conditional_power" and self._condition(static.get("condition"), eid):
                power += int(static.get("amount", 0)) * self.ongoing_multiplier(eid)
            elif op == "per_hand_card":
                power += int(static.get("amount", 0)) * len(self.players[card.owner].hand) * self.ongoing_multiplier(eid)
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
        if not self.locations[location].revealed:
            return 0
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
        # Iron Man-style doubling of your total here.
        for eid in self.players[player].lanes[location]:
            if not self.is_ability_active(eid):
                continue
            spec = self._spec_of(eid)
            if any(static.get("op") == "double_location_power" for static in spec.statics):
                total *= 2
        return total

    def total_power(self, player: int) -> int:
        return sum(self.lane_power(player, loc) for loc in range(BOARD_LOCATIONS))

    def lane_winner(self, location: int) -> int | None:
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
    def draw(self, player: int, count: int = 1, *, forced_def_id: str | None = None) -> list[int]:
        drawn: list[int] = []
        state = self.players[player]
        for _ in range(count):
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
            state.hand.append(eid)
            drawn.append(eid)
        return drawn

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
        if self.lane_capacity_reached(card.owner, location) and not self.is_merging(eid):
            return False
        self.players[card.owner].lanes[source].remove(eid)
        self.players[card.owner].lanes[location].append(eid)
        card.location = location
        card.moved_this_turn = True
        card.moves_this_turn += 1
        self.players[card.owner].move_count += 1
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
        if self._spec_of(eid).cost not in (1, 6):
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
        for grant in self.players[card.owner].flags.get("moveable_grants", []):
            if (
                int(grant.get("starts_turn", -1)) <= self.turn
                and int(grant.get("expires_turn", -1)) >= self.turn
            ):
                limit += int(grant.get("amount", 1))
        return max(0, limit)

    def move_destinations(self, eid: int) -> list[int]:
        card = self.cards[eid]
        if card.location is None:
            return []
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

    def is_merging(self, eid: int) -> bool:
        return bool(self.cards[eid].flags.get("merge_target"))

    def destroy(self, eid: int, *, cause: str = "effect") -> bool:
        card = self.cards[eid]
        if card.zone != "board":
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
        if old_location is not None:
            self.players[card.owner].lanes[old_location].remove(eid)
        card.zone = "destroyed"
        card.location = None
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
        return True

    def discard(self, eid: int, *, cause: str = "effect") -> bool:
        card = self.cards[eid]
        if card.zone != "hand":
            return False
        if any(
            self.location_effect(location, "location_disable_discard")
            for location in range(BOARD_LOCATIONS)
        ):
            return False
        self.players[card.owner].hand.remove(eid)
        card.zone = "discard"
        card.location = None
        self.players[card.owner].discard.append(eid)
        self.players[card.owner].discard_count += 1
        self.log.append({"event": "discard", "eid": eid, "cause": cause, "turn": self.turn})
        self.fire_trigger("on_discarded", card=eid)
        return True

    def play_card(self, player: int, eid: int, location: int) -> bool:
        if not self.can_play(player, eid, location):
            return False
        card = self.cards[eid]
        player_state = self.players[player]
        cost = self.cost_of(eid)
        player_state.hand.remove(eid)
        player_state.lanes[location].append(eid)
        player_state.plays_by_location[location].append(eid)
        player_state.plays_in_order.append(eid)
        player_state.cards_played_this_turn += 1
        card.zone = "board"
        card.location = location
        card.played_turn = self.turn
        card.played_this_turn = True
        card.revealed = False
        player_state.energy -= cost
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
                )
        self.invalidate_power()
        self.log.append(
            {"event": "play", "player": player, "eid": eid, "def_id": card.def_id, "location": location, "turn": self.turn}
        )
        if self.location_effect(location, "location_destroy_played_here"):
            self.destroy(eid, cause="location")
        return True

    def cost_of(self, eid: int) -> int:
        card = self.cards[eid]
        cost = self._spec_of(eid).cost + card.cost_delta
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
        if any(
            self.cards[other].owner == card.owner
            and self.is_ability_active(other)
            and any(
                static.get("op") == "prevent_cost_increase"
                for static in self._spec_of(other).statics
            )
            for other in self.all_board_cards()
        ):
            cost = min(cost, spec.cost)
        if any(
            self.cards[other].owner != card.owner
            and self.is_ability_active(other)
            and any(
                static.get("op") == "prevent_cost_reduction"
                for static in self._spec_of(other).statics
            )
            for other in self.all_board_cards()
        ):
            cost = max(cost, spec.cost)
        if card.zone == "board":
            cost += self.location_effect_amount(card.location, "location_cost_delta")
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

    def can_play(self, player: int, eid: int, location: int) -> bool:
        card = self.cards[eid]
        if self.finished or card.zone != "hand" or card.owner != player:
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
        if not ignores_location_restrictions and (
            self.location_play_blocked(location) or self.location_locked(location)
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
        if self.lane_capacity_reached(player, location):
            return False
        return self.players[player].energy >= cost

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
            )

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

    def finish(self) -> None:
        if self.finished:
            return
        self.finished = True
        self.winner, self.cubes = self.compute_result()
        self.log.append({"event": "finish", "winner": self.winner, "cubes": self.cubes, "turn": self.turn})


def iter_hand_cards(state: MatchState, player: int) -> Iterable[int]:
    return list(state.players[player].hand)
