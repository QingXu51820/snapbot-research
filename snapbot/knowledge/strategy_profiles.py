"""Composable strategic profiles for every ranked card and location."""

from __future__ import annotations

import json
import math
from hashlib import sha256
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from snapbot.cards import CardSpec, LocationSpec, Registry, default_registry
from snapbot.cards.registry import normalise_id
from snapbot.knowledge.active_locations import active_location_ids

OVERRIDES_PATH = Path(__file__).with_name("data") / "strategy_overrides.json"
PROFILE_FEATURES = 24
PLAY_CONTEXT_FEATURES = 20


@dataclass(frozen=True)
class CardStrategicProfile:
    def_id: str
    roles: frozenset[str]
    tags: frozenset[str]
    timing: frozenset[str]
    base_power: int
    cost: int
    growth: str
    energy_hunger: float
    preferred_lane: str
    setup_required: bool
    finisher: bool
    hazards: frozenset[str]
    location_tags: frozenset[str]
    combos: tuple[str, ...]
    payoff: Mapping[str, float]
    features: tuple[float, ...]


@dataclass(frozen=True)
class LocationStrategicProfile:
    def_id: str
    timing: frozenset[str]
    benefits: frozenset[str]
    hazards: frozenset[str]
    urgency: str
    favored_tags: frozenset[str]
    avoided_tags: frozenset[str]
    fill_payoff: bool
    single_card: bool
    keep_empty: bool
    destruction_risk: bool
    movement_risk: bool
    semantics: Mapping[str, float]
    features: tuple[float, ...]


@dataclass(frozen=True)
class CardLocationRule:
    card_def_id: str
    location_def_id: str
    relation: str
    weight: float
    timing: str
    reason: str


@dataclass(frozen=True)
class PlayEvaluation:
    """A card/location judgment shared by training, inference and the teacher."""

    compatibility: float
    risk: float
    context: tuple[float, ...]


@dataclass(frozen=True)
class ProfileManifest:
    rule_version: int
    cards: int
    ranked_cards: int
    client_generated_cards: int
    locations: int
    rules: int
    tested_entities: int
    catalogue_sha256: str
    profile_sha256: str
    missing_card_ids: tuple[str, ...]
    missing_location_ids: tuple[str, ...]
    invalid_rules: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "cards": self.cards,
            "ranked_cards": self.ranked_cards,
            "client_generated_cards": self.client_generated_cards,
            "locations": self.locations,
            "rules": self.rules,
            "tested_entities": self.tested_entities,
            "catalogue_sha256": self.catalogue_sha256,
            "profile_sha256": self.profile_sha256,
            "missing_card_ids": list(self.missing_card_ids),
            "missing_location_ids": list(self.missing_location_ids),
            "invalid_rules": list(self.invalid_rules),
        }


@dataclass
class StrategyProfiles:
    registry: Registry
    cards: dict[str, CardStrategicProfile] = field(default_factory=dict)
    locations: dict[str, LocationStrategicProfile] = field(default_factory=dict)
    rules: dict[tuple[str, str], CardLocationRule] = field(default_factory=dict)
    active_locations: frozenset[str] = field(default_factory=frozenset)

    @classmethod
    def build(
        cls,
        registry: Registry | None = None,
        *,
        overrides_path: Path | None = None,
    ) -> "StrategyProfiles":
        registry = registry or default_registry()
        data = _load_overrides(overrides_path or OVERRIDES_PATH)
        profiles = cls(
            registry=registry,
            active_locations=frozenset(
                normalise_id(def_id)
                for def_id in active_location_ids(registry)
            ),
        )
        for key, card in registry.cards.items():
            profiles.cards[key] = _card_profile(
                card,
                data.get("cards", {}).get(card.card_def_id, {}),
            )
        for key, location in registry.locations.items():
            profiles.locations[key] = _location_profile(
                location,
                data.get("locations", {}).get(location.def_id, {}),
            )
        for raw in data.get("rules", ()):
            rule = CardLocationRule(
                card_def_id=str(raw["card_def_id"]),
                location_def_id=str(raw["location_def_id"]),
                relation=str(raw.get("relation", "positive")),
                weight=float(raw.get("weight", 0.5)),
                timing=str(raw.get("timing", "any")),
                reason=str(raw.get("reason", "")),
            )
            profiles.rules[
                (
                    normalise_id(rule.card_def_id),
                    normalise_id(rule.location_def_id),
                )
            ] = rule
        return profiles

    def card_features(self, def_id: str) -> tuple[float, ...]:
        profile = self.cards.get(normalise_id(def_id))
        return profile.features if profile else (0.0,) * PROFILE_FEATURES

    def location_features(self, def_id: str) -> tuple[float, ...]:
        profile = self.locations.get(normalise_id(def_id))
        return profile.features if profile else (0.0,) * PROFILE_FEATURES

    def interaction(
        self,
        card_def_id: str | None,
        location_def_id: str | None,
    ) -> tuple[float, float]:
        if not card_def_id or not location_def_id:
            return 0.0, 0.0
        card_key = normalise_id(card_def_id)
        location_key = normalise_id(location_def_id)
        card = self.cards.get(card_key)
        location = self.locations.get(location_key)
        if card is None or location is None:
            return 0.0, 0.0
        score = 0.0
        if card.tags & location.favored_tags:
            score += 0.35
        if card.tags & location.avoided_tags:
            score -= 0.7
        explicit = self.rules.get((card_key, location_key))
        if explicit is not None:
            score += (
                explicit.weight
                if explicit.relation == "positive"
                else -explicit.weight
            )
        return max(-1.0, min(1.0, score)), abs(score)

    def evaluate_play(
        self,
        card_def_id: str | None,
        location_def_id: str | None,
        observation: Mapping[str, Any],
        *,
        location_index: int | None = None,
    ) -> PlayEvaluation:
        """Score a card placement using location semantics and visible state."""

        card = self.cards.get(normalise_id(card_def_id or ""))
        location = self.locations.get(normalise_id(location_def_id or ""))
        if card is None or location is None:
            return PlayEvaluation(0.0, 0.0, (0.0,) * PLAY_CONTEXT_FEATURES)

        locations = list(observation.get("locations", ()))
        if location_index is None:
            for index, raw in enumerate(locations):
                if normalise_id(str(raw.get("def_id", ""))) == normalise_id(
                    location.def_id
                ):
                    location_index = index
                    break
        index = int(location_index or 0)
        raw_location = (
            locations[index]
            if 0 <= index < len(locations)
            and isinstance(locations[index], Mapping)
            else {}
        )
        turn = max(1, int(observation.get("turn", 1) or 1))
        total_turns = max(turn, int(observation.get("total_turns", 6) or 6))
        remaining = max(0, total_turns - turn)
        board = observation.get("board") or [[[], [], []], [[], [], []]]
        own_lane = (
            list(board[0][index])
            if len(board) > 0
            and index < len(board[0])
            else []
        )
        enemy_lane = (
            list(board[1][index])
            if len(board) > 1
            and index < len(board[1])
            else []
        )
        own_occupancy = len(own_lane)
        enemy_occupancy = len(enemy_lane)
        after_occupancy = min(4, own_occupancy + 1)
        fill_room = max(0.0, (4.0 - after_occupancy) / 4.0)
        hand = [
            dict(item)
            for item in observation.get("hand", ())
            if isinstance(item, Mapping)
        ]
        other_hand = [
            item
            for item in hand
            if normalise_id(str(item.get("def_id", "")))
            != normalise_id(card.def_id)
        ]
        other_profiles = [
            self.cards.get(normalise_id(str(item.get("def_id", ""))))
            for item in other_hand
        ]
        critical_hand = sum(
            1
            for profile in other_profiles
            if profile is not None
            and (
                profile.payoff.get("high_power_core", 0.0) > 0.5
                or profile.payoff.get("ongoing_persistence", 0.0) > 0.5
                or profile.finisher
            )
        )
        hand_quality = float(
            observation.get("hand_quality", 0.0)
            or sum(
                max(0.0, float(item.get("power", 0)))
                for item in hand
            )
            / max(1.0, len(hand) * 10.0)
        )
        semantics = location.semantics
        payoff = card.payoff
        interaction, risk = self.interaction(
            card.def_id,
            location.def_id,
        )
        hot = bool(
            raw_location.get("hot")
            or raw_location.get("is_hot")
            or raw_location.get("location_up")
        )
        unknown = (
            normalise_id(location.def_id) == "unknown"
            or (
                index < len(locations)
                and not bool(raw_location.get("revealed", True))
            )
        )
        revealed_turn = raw_location.get("revealed_turn")
        if revealed_turn is None and index < len(locations):
            revealed_turn = index + 1
        revealed_this_turn = int(revealed_turn or -1) == turn

        destroyed_affinity = (
            semantics.get("destroy_payoff", 0.0)
            * payoff.get("destroyed_payoff", 0.0)
            + semantics.get("fodder_value", 0.0)
            * payoff.get("fodder", 0.0)
        )
        ongoing_risk = max(
            semantics.get("ongoing_rewrite_risk", 0.0),
            semantics.get("core_card_risk", 0.0),
        ) * payoff.get("ongoing_persistence", 0.0)
        high_power_affinity = semantics.get(
            "high_power_value", 0.0
        ) * payoff.get("high_power_core", 0.0)
        low_cost_affinity = semantics.get("low_cost_value", 0.0) * (
            payoff.get("low_value", 0.0)
        )
        repeat_reveal_affinity = semantics.get(
            "repeat_on_reveal_value", 0.0
        ) * payoff.get("repeat_reveal", 0.0)
        enemy_condition = float(
            semantics.get("enemy_presence_required", 0.0) <= 0.0
            or enemy_occupancy > 0
        )
        positive_reveal_condition = float(
            semantics.get("positive_reveal_only", 0.0) <= 0.0
            or payoff.get("positive_on_reveal", 0.0) > 0.5
        )
        window_value = self._location_window_value(
            location,
            turn=turn,
            total_turns=total_turns,
            revealed_this_turn=revealed_this_turn,
            own_occupancy=own_occupancy,
            enemy_occupancy=enemy_occupancy,
            critical_hand=critical_hand,
            hand_quality=hand_quality,
        )
        adjacency = self._adjacent_location_semantics(
            locations,
            index,
        )
        destination_value = self._movement_destination_value(
            location,
            locations,
            index,
            payoff,
        )
        fill_penalty = 0.0
        if turn < total_turns and own_occupancy >= 3:
            fill_penalty += semantics.get("fill_hazard", 0.0)
        if (
            semantics.get("preserve_board_slot_until_turn", 0.0) >= turn
            and after_occupancy >= 4
        ):
            fill_penalty += 0.8
        hand_pressure = semantics.get("hand_pressure", 0.0) * max(
            0.0,
            0.65 - hand_quality,
        )
        core_risk = payoff.get("high_power_core", 0.0) * (
            semantics.get("core_card_risk", 0.0)
            + semantics.get("movement_randomness", 0.0)
        )
        if (
            semantics.get("movement_randomness", 0.0) > 0
            and fill_room > 0
        ):
            core_risk += payoff.get("high_power_core", 0.0) * 0.35

        compatibility = (
            interaction
            + 0.55 * semantics.get("priority", 0.0)
            + semantics.get("repeat_play_value", 0.0)
            * payoff.get("repeat_reveal", 0.0)
            + 0.55 * destroyed_affinity
            + 0.5 * high_power_affinity
            + 0.4 * low_cost_affinity
            + 0.45 * repeat_reveal_affinity
            + 0.5 * adjacency
            + 0.55 * destination_value
            + 0.35 * window_value
            - 0.55 * ongoing_risk
            - 0.45 * fill_penalty
            - 0.45 * hand_pressure
            - 0.4 * core_risk
        )
        if enemy_condition <= 0:
            compatibility -= 0.7
        if positive_reveal_condition <= 0:
            compatibility -= 0.45
        total_risk = (
            risk
            + semantics.get("future_instability", 0.0)
            * (remaining / 6.0)
            + ongoing_risk
            + max(0.0, fill_penalty)
            + max(0.0, hand_pressure)
            + max(0.0, core_risk)
            + semantics.get("uncertainty", 0.0) * 0.25
        )
        context = (
            semantics.get("priority", 0.0),
            semantics.get("early_fill_value", 0.0),
            semantics.get("repeat_play_value", 0.0),
            semantics.get("one_shot_generation", 0.0),
            semantics.get("hand_resource", 0.0),
            semantics.get("board_generation", 0.0),
            semantics.get("hand_pressure", 0.0),
            destroyed_affinity,
            payoff.get("fodder", 0.0),
            ongoing_risk,
            high_power_affinity,
            low_cost_affinity,
            repeat_reveal_affinity,
            enemy_condition,
            positive_reveal_condition,
            window_value,
            semantics.get("future_instability", 0.0),
            adjacency,
            destination_value,
            semantics.get("uncertainty", 0.0),
        )
        return PlayEvaluation(
            compatibility=max(-2.5, min(2.5, compatibility)),
            risk=max(0.0, min(2.5, total_risk)),
            context=tuple(float(value) for value in context),
        )

    def _location_window_value(
        self,
        location: LocationStrategicProfile,
        *,
        turn: int,
        total_turns: int,
        revealed_this_turn: bool,
        own_occupancy: int,
        enemy_occupancy: int,
        critical_hand: int,
        hand_quality: float,
    ) -> float:
        semantics = location.semantics
        value = 0.0
        early_penalty = semantics.get("early_penalty_per_remaining", 0.0)
        if early_penalty > 0:
            value -= early_penalty * max(0, total_turns - turn) / 6.0
        avoid_turn = int(semantics.get("avoid_turn", 0) or 0)
        if (
            avoid_turn > 0
            and turn == avoid_turn
            and total_turns <= avoid_turn + 1
            and semantics.get("ends_after_turn", 99) > turn
        ):
            value -= semantics.get("avoid_turn_penalty", 0.8)
        minimum_turn = int(semantics.get("earliest_turn", 0) or 0)
        if minimum_turn > turn:
            value -= min(
                1.0,
                0.35 * (minimum_turn - turn),
            )
        reveal_only = semantics.get("reveal_turn_only", 0.0)
        if reveal_only > 0:
            value += 0.8 if revealed_this_turn else -0.1
        pull_turn = int(semantics.get("hand_pull_turn", 0) or 0)
        if pull_turn > 0 and turn <= pull_turn and own_occupancy < 4:
            fill_slots = max(1, 4 - own_occupancy)
            pull_risk = min(1.0, critical_hand / fill_slots)
            value += (
                0.2 * own_occupancy / 4.0
                - 0.65 * pull_risk
            )
        if semantics.get("enemy_presence_required", 0.0) > 0:
            value += 0.35 if enemy_occupancy else -0.4
        if semantics.get("poor_hand_only", 0.0) > 0:
            value += max(0.0, 0.55 - hand_quality)
        return max(-1.2, min(1.2, value))

    def _adjacent_location_semantics(
        self,
        locations: list[Any],
        index: int,
    ) -> float:
        value = 0.0
        for neighbor in (index - 1, index + 1):
            if not 0 <= neighbor < len(locations):
                continue
            raw = locations[neighbor]
            if not isinstance(raw, Mapping):
                continue
            profile = self.locations.get(
                normalise_id(str(raw.get("def_id", "")))
            )
            if profile is None:
                continue
            semantics = profile.semantics
            value += 0.25 * semantics.get("priority", 0.0)
            value += 0.35 * semantics.get("move_reward", 0.0)
            value -= 0.35 * semantics.get("move_penalty", 0.0)
            value -= 0.2 * semantics.get("future_instability", 0.0)
        return max(-1.0, min(1.0, value))

    def _movement_destination_value(
        self,
        location: LocationStrategicProfile,
        locations: list[Any],
        index: int,
        payoff: Mapping[str, float],
    ) -> float:
        semantics = location.semantics
        destinations: list[int] = []
        if semantics.get("shift_right_after_turn", 0.0) > 0:
            destinations = [index + 1]
        elif semantics.get("random_move_after_turn", 0.0) > 0:
            destinations = [
                candidate
                for candidate in (0, 1, 2)
                if candidate != index
            ]
        if not destinations:
            return 0.0
        values: list[float] = []
        for destination in destinations:
            if not 0 <= destination < len(locations):
                values.append(-0.35)
                continue
            raw = locations[destination]
            profile = (
                self.locations.get(
                    normalise_id(str(raw.get("def_id", "")))
                )
                if isinstance(raw, Mapping)
                else None
            )
            if profile is None:
                values.append(0.0)
                continue
            destination_semantics = profile.semantics
            values.append(
                destination_semantics.get("move_reward", 0.0)
                * (
                    0.5
                    + 0.5 * payoff.get("high_power_core", 0.0)
                )
                - destination_semantics.get("move_penalty", 0.0)
                * (
                    0.5
                    + 0.5 * payoff.get("high_power_core", 0.0)
                )
            )
        return sum(values) / max(1, len(values))

    def rule(
        self,
        card_def_id: str,
        location_def_id: str,
    ) -> CardLocationRule | None:
        return self.rules.get(
            (
                normalise_id(card_def_id),
                normalise_id(location_def_id),
            )
        )

    def validate(self) -> tuple[str, ...]:
        errors: list[str] = []
        for key, spec in self.registry.cards.items():
            profile = self.cards.get(key)
            if profile is None:
                errors.append(f"missing card profile: {spec.card_def_id}")
            elif profile.def_id != spec.card_def_id:
                errors.append(
                    f"card profile id mismatch: {spec.card_def_id}"
                )
            elif len(profile.features) != PROFILE_FEATURES:
                errors.append(
                    f"card feature count mismatch: {spec.card_def_id}"
                )
        for key, spec in self.registry.locations.items():
            profile = self.locations.get(key)
            if profile is None:
                errors.append(f"missing location profile: {spec.def_id}")
            elif profile.def_id != spec.def_id:
                errors.append(
                    f"location profile id mismatch: {spec.def_id}"
                )
            elif len(profile.features) != PROFILE_FEATURES:
                errors.append(
                    f"location feature count mismatch: {spec.def_id}"
                )
        for rule in self.rules.values():
            if self.registry.try_card(rule.card_def_id) is None:
                errors.append(f"rule has invalid card: {rule.card_def_id}")
            if self.registry.try_location(rule.location_def_id) is None:
                errors.append(
                    f"rule has invalid location: {rule.location_def_id}"
                )
            if rule.relation not in {"positive", "negative"}:
                errors.append(f"rule has invalid relation: {rule.relation}")
            if not 0.0 < rule.weight <= 1.0:
                errors.append(f"rule has invalid weight: {rule.weight}")
            if not rule.timing.strip():
                errors.append(
                    f"rule has no timing: {rule.card_def_id}/{rule.location_def_id}"
                )
            if not rule.reason.strip():
                errors.append(
                    f"rule has no reason: {rule.card_def_id}/{rule.location_def_id}"
                )
        return tuple(errors)

    def manifest_model(self) -> ProfileManifest:
        cards = [
            {
                "def_id": spec.card_def_id,
                "source_hash": spec.source_hash,
            }
            for spec in self.registry.cards.values()
        ]
        locations = [
            {
                "def_id": spec.def_id,
                "source_hash": spec.source_hash,
            }
            for spec in self.registry.locations.values()
        ]
        catalogue_sha = _digest(
            {
                "cards": sorted(cards, key=lambda item: item["def_id"]),
                "locations": sorted(
                    locations,
                    key=lambda item: item["def_id"],
                ),
            }
        )
        profile_sha = _digest(
            {
                "cards": {
                    key: {
                        "roles": sorted(profile.roles),
                        "tags": sorted(profile.tags),
                        "timing": sorted(profile.timing),
                        "base_power": profile.base_power,
                        "cost": profile.cost,
                        "growth": profile.growth,
                        "energy_hunger": profile.energy_hunger,
                        "preferred_lane": profile.preferred_lane,
                        "setup_required": profile.setup_required,
                        "finisher": profile.finisher,
                        "hazards": sorted(profile.hazards),
                        "location_tags": sorted(profile.location_tags),
                        "combos": profile.combos,
                    "payoff": dict(profile.payoff),
                        "features": profile.features,
                    }
                    for key, profile in sorted(self.cards.items())
                },
                "locations": {
                    key: {
                        "timing": sorted(profile.timing),
                        "benefits": sorted(profile.benefits),
                        "hazards": sorted(profile.hazards),
                        "urgency": profile.urgency,
                        "favored_tags": sorted(profile.favored_tags),
                        "avoided_tags": sorted(profile.avoided_tags),
                        "fill_payoff": profile.fill_payoff,
                        "single_card": profile.single_card,
                        "keep_empty": profile.keep_empty,
                        "destruction_risk": profile.destruction_risk,
                        "movement_risk": profile.movement_risk,
                        "semantics": dict(profile.semantics),
                        "features": profile.features,
                    }
                    for key, profile in sorted(self.locations.items())
                },
                "rules": [
                    {
                        "card_def_id": rule.card_def_id,
                        "location_def_id": rule.location_def_id,
                        "relation": rule.relation,
                        "weight": rule.weight,
                        "timing": rule.timing,
                        "reason": rule.reason,
                    }
                    for _, rule in sorted(self.rules.items())
                ],
            }
        )
        invalid_rules = [
            error
            for error in self.validate()
            if error.startswith("rule ")
        ]
        return ProfileManifest(
            rule_version=1,
            cards=len(self.cards),
            ranked_cards=sum(
                bool(spec.test_refs)
                for spec in self.registry.cards.values()
            ),
            client_generated_cards=sum(
                not spec.test_refs
                for spec in self.registry.cards.values()
            ),
            locations=len(self.locations),
            rules=len(self.rules),
            tested_entities=sum(
                bool(spec.test_refs)
                for spec in (
                    list(self.registry.cards.values())
                    + list(self.registry.locations.values())
                )
            ),
            catalogue_sha256=catalogue_sha,
            profile_sha256=profile_sha,
            missing_card_ids=tuple(
                sorted(set(self.registry.cards) - set(self.cards))
            ),
            missing_location_ids=tuple(
                sorted(
                    set(self.registry.locations) - set(self.locations)
                )
            ),
            invalid_rules=tuple(invalid_rules),
        )

    def manifest(self) -> dict[str, Any]:
        return self.manifest_model().to_dict()

    def save_manifest(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.manifest(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return path

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "manifest": self.manifest(),
            "cards": {
                key: {
                    "def_id": profile.def_id,
                    "roles": sorted(profile.roles),
                    "tags": sorted(profile.tags),
                    "timing": sorted(profile.timing),
                    "base_power": profile.base_power,
                    "cost": profile.cost,
                    "growth": profile.growth,
                    "energy_hunger": profile.energy_hunger,
                    "preferred_lane": profile.preferred_lane,
                    "setup_required": profile.setup_required,
                    "finisher": profile.finisher,
                    "hazards": sorted(profile.hazards),
                    "location_tags": sorted(profile.location_tags),
                    "combos": list(profile.combos),
                    "payoff": dict(profile.payoff),
                    "features": list(profile.features),
                }
                for key, profile in sorted(self.cards.items())
            },
            "locations": {
                key: {
                    "def_id": profile.def_id,
                    "timing": sorted(profile.timing),
                    "benefits": sorted(profile.benefits),
                    "hazards": sorted(profile.hazards),
                    "urgency": profile.urgency,
                    "favored_tags": sorted(profile.favored_tags),
                    "avoided_tags": sorted(profile.avoided_tags),
                    "fill_payoff": profile.fill_payoff,
                    "single_card": profile.single_card,
                    "keep_empty": profile.keep_empty,
                    "destruction_risk": profile.destruction_risk,
                    "movement_risk": profile.movement_risk,
                    "semantics": dict(profile.semantics),
                    "features": list(profile.features),
                }
                for key, profile in sorted(self.locations.items())
            },
            "rules": [
                {
                    "card_def_id": rule.card_def_id,
                    "location_def_id": rule.location_def_id,
                    "relation": rule.relation,
                    "weight": rule.weight,
                    "timing": rule.timing,
                    "reason": rule.reason,
                }
                for _, rule in sorted(self.rules.items())
            ],
        }

    def save(self, path: Path) -> tuple[Path, Path]:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        manifest_path = path.with_suffix(".manifest.json")
        self.save_manifest(manifest_path)
        return path, manifest_path


def _digest(value: Any) -> str:
    return sha256(
        json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _load_overrides(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("strategy overrides must be an object")
    return data


def _effect_text(value: Any) -> str:
    parts: list[str] = []
    active_containers: set[int] = set()
    stack: list[tuple[bool, Any]] = [(False, value)]
    while stack:
        leaving, item = stack.pop()
        if leaving:
            active_containers.discard(int(item))
            continue
        if isinstance(item, Mapping):
            container_id = id(item)
            if container_id in active_containers:
                continue
            active_containers.add(container_id)
            stack.append((True, container_id))
            parts.append(str(item.get("op", "")))
            values = list(item.values())
            stack.extend((False, child) for child in reversed(values))
            continue
        if isinstance(item, (list, tuple)):
            container_id = id(item)
            if container_id in active_containers:
                continue
            active_containers.add(container_id)
            stack.append((True, container_id))
            stack.extend((False, child) for child in reversed(item))
            continue
        parts.append(str(item))
    return " ".join(parts).casefold()


def _effect_ops(value: Any) -> tuple[str, ...]:
    operations: set[str] = set()
    stack: list[Any] = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, Mapping):
            operation = item.get("op")
            if operation:
                operations.add(str(operation).casefold())
            stack.extend(item.values())
        elif isinstance(item, (list, tuple)):
            stack.extend(item)
    return tuple(sorted(operations))


def _card_profile(card: CardSpec, override: Mapping[str, Any]) -> CardStrategicProfile:
    text = _effect_text(
        {
            "triggers": list(card.triggers),
            "statics": list(card.statics),
            "keywords": list(card.keywords),
            "description": card.text,
        }
    )
    tags = set(str(tag) for tag in override.get("tags", ()))
    if "ongoing" in card.keywords or "aura" in text:
        tags.add("ongoing")
    if "on_reveal" in card.keywords or "on_reveal" in text:
        tags.add("on_reveal")
    if "activate" in text:
        tags.add("activate")
    if "end_of_turn" in text:
        tags.add("end_of_turn")
    if any(word in text for word in ("buff", "modify_power", "power_delta")):
        tags.add("power_growth")
    if any(word in text for word in ("per_", "permanent_power", "doubles_", "double_")):
        tags.add("scaling")
    if any(word in text for word in ("destroy", "discard", "banish", "silence")):
        tags.add("disruption")
    if any(word in text for word in ("protect", "can_reduce_power", "immovable")):
        tags.add("protection")
    if any(word in text for word in ("move", "moveable")):
        tags.add("movement")
    if any(word in text for word in ("add_to_hand", "add_to_deck", "draw", "copy_")):
        tags.add("card_advantage")
    if any(word in text for word in ("fill", "full", "horde")):
        tags.add("wide")
    if "cost_reduction" in text:
        tags.add("cost_reduction")
    if any(
        token in text
        for token in (
            "on_destroyed",
            "destroyed",
            "regenerate",
            "when_destroyed",
        )
    ):
        tags.add("destroyed_payoff")
    if any(
        token in text
        for token in (
            "add_to_hand",
            "add_random",
            "draw",
            "copy_",
        )
    ):
        tags.add("resource_generation")
    if any(
        token in text
        for token in (
            "add_to_location",
            "add_to_other_locations",
            "add_to_each",
            "fill",
        )
    ):
        tags.add("board_generation")
    roles = set(str(role) for role in override.get("roles", ()))
    if not roles:
        if "scaling" in tags or "power_growth" in tags:
            roles.add("power")
        if "wide" in tags:
            roles.add("wide")
        if "disruption" in tags:
            roles.add("disruption")
        if not roles:
            roles.add("body")
    preferred_lane = str(override.get("preferred_lane", "balanced"))
    setup_required = bool(
        override.get(
            "setup_required",
            "scaling" in tags or "combo" in tags,
        )
    )
    finisher = bool(
        override.get(
            "finisher",
            ("on_reveal" in tags and "power_growth" in tags)
            or "combo" in tags,
        )
    )
    positive_on_reveal = float(
        "on_reveal" in tags
        and not (
            "board_generation" in tags
            and card.power <= 2
        )
    )
    low_value = float(
        override.get(
            "low_value",
            card.cost <= 2
            and (
                card.power <= 2
                or "board_generation" in tags
            ),
        )
    )
    high_power_core = float(
        override.get(
            "core_value",
            card.cost >= 4
            or "ongoing" in tags
            or "scaling" in tags
            or finisher,
        )
    )
    payoff = {
        "on_reveal": float("on_reveal" in tags),
        "destroyed_payoff": float("destroyed_payoff" in tags),
        "fodder": float(
            "on_reveal" in tags
            or "destroyed_payoff" in tags
            or low_value
        ),
        "ongoing_persistence": float("ongoing" in tags),
        "repeat_reveal": float(
            "on_reveal" in tags
            and "ongoing" not in tags
            and "activate" not in tags
        ),
        "low_value": low_value,
        "high_power_core": high_power_core,
        "resource_generation": float(
            "resource_generation" in tags
        ),
        "one_shot_generation": float(
            "resource_generation" in tags
            or "board_generation" in tags
        ),
        "positive_on_reveal": positive_on_reveal,
    }
    payoff.update(
        {
            str(key): float(value)
            for key, value in (override.get("payoff") or {}).items()
        }
    )
    features = (
        min(max(card.power / 20.0, -1.0), 1.0),
        min(max((6.0 - card.cost) / 6.0, 0.0), 1.0),
        1.0 if "power_growth" in tags else 0.0,
        1.0 if "scaling" in tags else 0.0,
        1.0 if "wide" in tags else 0.0,
        1.0 if "protection" in tags else 0.0,
        1.0 if "disruption" in tags else 0.0,
        1.0 if finisher else 0.0,
        payoff["on_reveal"],
        payoff["destroyed_payoff"],
        payoff["fodder"],
        payoff["ongoing_persistence"],
        payoff["repeat_reveal"],
        payoff["low_value"],
        payoff["high_power_core"],
        payoff["resource_generation"],
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )
    timing = frozenset(
        str(trigger.get("event"))
        for trigger in card.triggers
        if trigger.get("event")
    ) | ({"ongoing"} if "ongoing" in card.keywords else set())
    if "scaling" in tags:
        growth = "scaling"
    elif "power_growth" in tags:
        growth = "buff"
    else:
        growth = "static"
    return CardStrategicProfile(
        def_id=card.card_def_id,
        roles=frozenset(roles),
        tags=frozenset(tags),
        timing=timing,
        base_power=card.power,
        cost=card.cost,
        growth=growth,
        energy_hunger=min(max(card.cost / 6.0, 0.0), 1.0),
        preferred_lane=preferred_lane,
        setup_required=setup_required,
        finisher=finisher,
        hazards=frozenset(
            str(item) for item in override.get("hazards", ())
        ),
        location_tags=frozenset(
            str(item)
            for item in override.get(
                "location_tags",
                sorted(tags & {"ongoing", "on_reveal", "wide"}),
            )
        ),
        combos=tuple(
            str(item) for item in override.get("combos", ())
        ),
        payoff=payoff,
        features=features,
    )


def _location_profile(
    location: LocationSpec,
    override: Mapping[str, Any],
) -> LocationStrategicProfile:
    effects = location.effects or ()
    operations = _effect_ops(list(effects))
    text = " ".join(operations)
    timing = set(str(item) for item in override.get("timing", ()))
    if "after_card_resolved" in text:
        timing.add("after_play")
    if "when_card_played" in text:
        timing.add("on_play")
    if "end_of_game" in text:
        timing.add("game_end")
    if "end_turn" in text:
        timing.add("end_turn")
    if "scheduled_effect" in text or "after_turn" in text:
        timing.add("scheduled")
    benefits = set(str(item) for item in override.get("benefits", ()))
    hazards = set(str(item) for item in override.get("hazards", ()))
    if any(word in text for word in ("fill", "full", "symbiote")):
        benefits.add("wide")
    if "ongoing" in text:
        benefits.update(("ongoing", "power"))
    if "on_reveal" in text or "repeat" in text:
        benefits.add("on_reveal")
    if "power_aura" in text or "buff" in text:
        benefits.add("power")
    if "move" in text:
        hazards.add("movement")
    if "destroy" in text:
        hazards.add("destroy")
    if "discard" in text:
        hazards.add("discard")
    if "ability_disabled" in text or "silence" in text:
        hazards.add("ability_disabled")
    if any(word in text for word in ("block_play", "first_play", "one_card_per_turn")):
        hazards.add("restricted")
    urgency = str(
        override.get(
            "urgency",
            "immediate" if "on_play" in timing or "wide" in benefits else "normal",
        )
    )
    favored = benefits | set(str(tag) for tag in override.get("favored_tags", ()))
    avoided = hazards | set(str(tag) for tag in override.get("avoided_tags", ()))
    semantics = {
        key: float(value)
        for key, value in (override.get("semantics") or {}).items()
        if isinstance(value, (int, float))
    }
    semantics.setdefault("priority", 0.0)
    semantics.setdefault("early_fill_value", 0.0)
    semantics.setdefault("fill_hazard", 0.0)
    semantics.setdefault("repeat_play_value", 0.0)
    semantics.setdefault("one_shot_generation", 0.0)
    semantics.setdefault("hand_resource", 0.0)
    semantics.setdefault("board_generation", 0.0)
    semantics.setdefault("hand_pressure", 0.0)
    semantics.setdefault("future_instability", 0.0)
    semantics.setdefault("uncertainty", 0.0)
    semantics.setdefault("move_reward", 0.0)
    semantics.setdefault("move_penalty", 0.0)
    def category_share(tokens: tuple[str, ...]) -> float:
        return min(
            1.0,
            sum(
                1
                for operation in operations
                if any(token in operation for token in tokens)
            )
            / 4.0,
        )

    rule_features = [
        1.0 if "least_power_wins" in text else 0.0,
        1.0 if "power_does_not_count" in text else 0.0,
        1.0
        if any(
            token in text
            for token in (
                "block_play",
                "block_power",
                "one_card_per_turn",
                "require_first_play",
                "require_snap",
                "block_first_card",
                "force_play_here",
                "autoplay",
            )
        )
        else 0.0,
        category_share(("cost", "energy")),
        category_share(
            (
                "move",
                "destroy",
                "shuffle",
                "switch",
                "return",
                "transform",
                "replace",
                "fight",
                "double",
                "invert",
                "reset",
                "steal",
                "win_power",
                "lose_power",
                "retreat_win",
            )
        ),
        category_share(
            (
                "draw",
                "copy_",
                "add_",
                "discard",
                "_hand",
                "_deck",
            )
        ),
        category_share(
            (
                "random",
                "morph",
                "replace",
                "transform",
                "swap",
                "shuffle",
                "hidden",
                "delay",
            )
        ),
        category_share(
            (
                "end_turn",
                "start_turn",
                "after_turn",
                "scheduled",
                "per_",
                "each_turn",
                "_next_",
                "reveal_turn",
                "skip_turn",
            )
        ),
    ]
    if operations and not any(rule_features):
        rule_features[-1] = min(1.0, len(operations) / 4.0)

    features = (
        1.0 if "wide" in benefits else 0.0,
        1.0 if "ongoing" in benefits else 0.0,
        1.0 if "on_reveal" in benefits else 0.0,
        1.0 if "power" in benefits else 0.0,
        1.0 if "destroy" in hazards else 0.0,
        1.0 if "movement" in hazards else 0.0,
        1.0 if urgency == "immediate" else 0.0,
        1.0 if "ability_disabled" in hazards else 0.0,
        *rule_features,
        semantics["repeat_play_value"],
        semantics["one_shot_generation"],
        semantics["hand_resource"],
        semantics["board_generation"],
        semantics["hand_pressure"],
        semantics["priority"],
        semantics["early_fill_value"],
        semantics["future_instability"],
    )
    combined = benefits | hazards
    return LocationStrategicProfile(
        def_id=location.def_id,
        timing=frozenset(timing),
        benefits=frozenset(benefits),
        hazards=frozenset(hazards),
        urgency=urgency,
        favored_tags=frozenset(favored),
        avoided_tags=frozenset(avoided),
        fill_payoff=bool(
            combined
            & {"wide", "fill", "full", "fills"}
        ),
        single_card="single_card" in combined,
        keep_empty="keep_empty" in combined,
        destruction_risk="destroy" in hazards,
        movement_risk="movement" in hazards,
        semantics=semantics,
        features=features,
    )


_DEFAULT_PROFILES: StrategyProfiles | None = None


def default_profiles(registry: Registry | None = None) -> StrategyProfiles:
    global _DEFAULT_PROFILES
    if registry is not None and registry is not default_registry():
        return StrategyProfiles.build(registry)
    if _DEFAULT_PROFILES is None:
        _DEFAULT_PROFILES = StrategyProfiles.build()
    return _DEFAULT_PROFILES
