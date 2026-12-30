"""Turn an observation dict into fixed-size numpy arrays.

Pure numpy on purpose: the same code runs in the recorder (no torch), in the
engine workers, and in the live client process.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from snapbot.cards import Registry, default_registry
from snapbot.cards.registry import normalise_id
from snapbot.knowledge.strategy_profiles import (
    PLAY_CONTEXT_FEATURES,
    PROFILE_FEATURES,
    StrategyProfiles,
    default_profiles,
)
from snapbot.ml.action_preview import encode_action_previews
from snapbot.ml.actions import CANDIDATE_COUNT, HAND_SLOTS, LOCATIONS, legal_mask
from snapbot.ml.full_simulation_preview import (
    encode_full_simulation_previews,
)

LOCATION_CONTEXT_FEATURES = 16
COST_PAIR_FEATURES = 2
TOKEN_FEATURES = (
    18
    + PROFILE_FEATURES
    + LOCATION_CONTEXT_FEATURES
    + COST_PAIR_FEATURES
)
GLOBAL_FEATURES = 42
CANDIDATE_FEATURES = 12 + PLAY_CONTEXT_FEATURES + COST_PAIR_FEATURES
MAX_TOKENS = 64


class CardVocab:
    """Stable card -> index mapping derived from the registry."""

    def __init__(self, registry: Registry | None = None):
        registry = registry or default_registry()
        keys = sorted(registry.cards)
        self.index = {key: i + 1 for i, key in enumerate(keys)}  # 0 = padding/unknown
        location_offset = len(self.index)
        location_keys = sorted(registry.locations)
        self.location_index = {
            key: location_offset + i + 1
            for i, key in enumerate(location_keys)
        }
        self.registry = registry

    def __len__(self) -> int:
        return len(self.index) + len(self.location_index) + 1

    def to_metadata(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "cards": [
                key
                for key, _index in sorted(
                    self.index.items(),
                    key=lambda item: item[1],
                )
            ],
            "locations": [
                key
                for key, _index in sorted(
                    self.location_index.items(),
                    key=lambda item: item[1],
                )
            ],
        }

    @classmethod
    def from_metadata(cls, payload: Mapping[str, Any]) -> "CardVocab":
        if int(payload.get("schema_version", 0)) != 1:
            raise ValueError("unsupported checkpoint vocabulary schema")
        cards = [str(key) for key in payload.get("cards", ())]
        locations = [str(key) for key in payload.get("locations", ())]
        if len(cards) != len(set(cards)):
            raise ValueError("checkpoint vocabulary has duplicate cards")
        if len(locations) != len(set(locations)):
            raise ValueError("checkpoint vocabulary has duplicate locations")
        if set(cards) & set(locations):
            raise ValueError(
                "checkpoint vocabulary has ambiguous card/location keys"
            )
        vocab = cls.__new__(cls)
        vocab.index = {
            key: index + 1
            for index, key in enumerate(cards)
        }
        location_offset = len(vocab.index)
        vocab.location_index = {
            key: location_offset + index + 1
            for index, key in enumerate(locations)
        }
        vocab.registry = None
        return vocab

    @classmethod
    def from_file(
        cls,
        path: Path,
        *,
        registry: Registry | None = None,
    ) -> "CardVocab":
        """Load the frozen card/location indices used by a checkpoint."""

        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        card_index = payload.get("card_index")
        location_index = payload.get("location_index")
        if not isinstance(card_index, Mapping) or not isinstance(
            location_index,
            Mapping,
        ):
            raise ValueError(f"invalid vocabulary file: {path}")
        vocab = cls(registry)
        vocab.index = {
            str(key): int(value)
            for key, value in card_index.items()
        }
        vocab.location_index = {
            str(key): int(value)
            for key, value in location_index.items()
        }
        return vocab

    @classmethod
    def for_model(
        cls,
        model,
        registry: Registry | None = None,
    ) -> "CardVocab":
        saved = getattr(model, "vocabulary", None)
        if isinstance(saved, cls):
            return saved
        vocabulary = cls(registry)
        embedding = getattr(model, "card_embed", None)
        capacity = int(
            getattr(
                embedding,
                "num_embeddings",
                getattr(getattr(model, "config", None), "vocab_size", 0),
            )
        )
        max_index = max(
            [
                *vocabulary.index.values(),
                *vocabulary.location_index.values(),
            ],
            default=0,
        )
        if capacity and max_index >= capacity:
            raise ValueError(
                "current catalogue vocabulary index "
                f"{max_index} exceeds checkpoint embedding rows {capacity}; "
                "checkpoint training vocabulary metadata is unavailable"
            )
        return vocabulary

    def get(self, def_id: str | None) -> int:
        if not def_id:
            return 0
        if str(def_id) in self.index:
            return self.index[str(def_id)]
        key = normalise_id(def_id)
        return self.index.get(key, 0)

    def get_location(self, def_id: str | None) -> int:
        if not def_id:
            return 0
        if str(def_id) in self.location_index:
            return self.location_index[str(def_id)]
        return self.location_index.get(normalise_id(def_id), 0)


def _optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _cost_feature_pair(
    card: Mapping[str, Any],
    spec: Any,
    *,
    fallback_initial_cost: float = 0.0,
) -> tuple[float, float]:
    initial = None
    for key in ("initial_cost", "declared_cost", "base_cost"):
        initial = _optional_float(card.get(key))
        if initial is not None:
            break
    if initial is None and spec is not None:
        initial = float(spec.cost)
    if initial is None:
        initial = float(fallback_initial_cost)
    current = _optional_float(card.get("cost"))
    if current is None:
        current = initial
    return (
        max(0.0, min(initial, 6.0)) / 6.0,
        max(-6.0, min(current - initial, 6.0)) / 6.0,
    )


def _card_row(
    card: Mapping[str, Any],
    *,
    is_mine: bool,
    zone: str,
    turn: int,
    vocab: CardVocab,
    registry: Registry,
    profiles: StrategyProfiles,
) -> tuple[int, list[float]]:
    spec = registry.try_card(str(card.get("def_id", "")))
    cost = float(card.get("cost", spec.cost if spec else 0))
    power = float(card.get("power", spec.power if spec else 0))
    keywords = spec.keywords if spec else ()
    numeric = [
        1.0 if is_mine else 0.0,
        1.0 if zone == "hand" else 0.0,
        1.0 if zone == "board" else 0.0,
        1.0 if card.get("revealed", zone != "board") else 0.0,
        1.0 if "ongoing" in keywords else 0.0,
        1.0 if "on_reveal" in keywords else 0.0,
        min(cost, 6) / 6.0,
        max(-10.0, min(power, 20.0)) / 20.0,
        (float(card.get("turn_resolved") or 0)) / 6.0,
        float(card.get("location", 0)) / 2.0,
        min(turn, 7) / 7.0,
        float(card.get("eid", 0)) % 97 / 97.0,
        min(float(card.get("slot_index") or 0), 3.0) / 3.0
        if zone == "board"
        else 0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        min(float(card.get("resolution_order") or 0), 50.0) / 50.0,
    ]
    if profiles is not None:
        numeric.extend(profiles.card_features(str(card.get("def_id", ""))))
    else:
        numeric.extend([0.0] * PROFILE_FEATURES)
    numeric.extend([0.0] * (TOKEN_FEATURES - len(numeric)))
    initial_cost, cost_delta = _cost_feature_pair(
        card,
        spec,
        fallback_initial_cost=cost,
    )
    numeric[-2] = initial_cost
    numeric[-1] = cost_delta
    return vocab.get(str(card.get("def_id", ""))), numeric


def _hand_signal_summary(
    observation: Mapping[str, Any],
    profiles: StrategyProfiles | None,
) -> dict[str, float]:
    hand = [
        card
        for card in observation.get("hand", ())
        if isinstance(card, Mapping)
    ]
    card_profiles = [
        profiles.cards.get(normalise_id(str(card.get("def_id", ""))))
        for card in hand
    ] if profiles is not None else []
    costs = [float(card.get("cost", 0) or 0) for card in hand]
    initial_costs = [
        float(
            card.get(
                "initial_cost",
                card.get("declared_cost", card.get("cost", 0)),
            )
            or 0
        )
        for card in hand
    ]
    powers = [float(card.get("power", 0) or 0) for card in hand]
    return {
        "power": sum(max(0.0, value) for value in powers),
        "best_power": max([0.0, *powers]),
        "avg_cost": sum(costs) / max(1, len(costs)),
        "initial_high_cost": float(
            sum(1 for value in initial_costs if value >= 4.0)
        ),
        "discounted": float(
            sum(
                1
                for initial, current in zip(initial_costs, costs)
                if current + 1e-9 < initial
            )
        ),
        "core": float(
            sum(
                1
                for profile in card_profiles
                if profile is not None
                and (
                    profile.payoff.get("high_power_core", 0.0) > 0.5
                    or profile.finisher
                )
            )
        ),
        "cheap": float(
            sum(
                1
                for profile in card_profiles
                if profile is not None
                and profile.payoff.get("low_value", 0.0) > 0.5
            )
        ),
        "on_reveal": float(
            sum(
                1
                for profile in card_profiles
                if profile is not None
                and profile.payoff.get("on_reveal", 0.0) > 0.5
            )
        ),
        "destroyed": float(
            sum(
                1
                for profile in card_profiles
                if profile is not None
                and profile.payoff.get("destroyed_payoff", 0.0) > 0.5
            )
        ),
        "ongoing": float(
            sum(
                1
                for profile in card_profiles
                if profile is not None
                and profile.payoff.get("ongoing_persistence", 0.0) > 0.5
            )
        ),
        "resource": float(
            sum(
                1
                for profile in card_profiles
                if profile is not None
                and profile.payoff.get("resource_generation", 0.0) > 0.5
            )
        ),
        "quality": (
            sum(max(0.0, value) for value in powers)
            / max(1.0, len(powers) * 10.0)
        ),
    }


def _location_context(
    observation: Mapping[str, Any],
    location_index: int,
    profiles: StrategyProfiles | None,
) -> tuple[float, ...]:
    locations = list(observation.get("locations", ()))
    raw = (
        locations[location_index]
        if 0 <= location_index < len(locations)
        and isinstance(locations[location_index], Mapping)
        else {}
    )
    profile = (
        profiles.locations.get(normalise_id(str(raw.get("def_id", ""))))
        if profiles is not None
        else None
    )
    semantics = profile.semantics if profile else {}
    turn = max(1, int(observation.get("turn", 1) or 1))
    total_turns = max(turn, int(observation.get("total_turns", 6) or 6))
    remaining = max(0, total_turns - turn)
    board = observation.get("board") or [[], []]
    own_lane = (
        board[0][location_index]
        if len(board) > 0 and location_index < len(board[0])
        else []
    )
    enemy_lane = (
        board[1][location_index]
        if len(board) > 1 and location_index < len(board[1])
        else []
    )
    hand_signals = _hand_signal_summary(observation, profiles)
    revealed_turn = raw.get("revealed_turn")
    if revealed_turn is None:
        revealed_turn = location_index + 1
    window = 0.0
    early_penalty = semantics.get("early_penalty_per_remaining", 0.0)
    window -= early_penalty * remaining / 6.0
    avoid_turn = int(semantics.get("avoid_turn", 0) or 0)
    if (
        avoid_turn
        and turn == avoid_turn
        and total_turns <= avoid_turn + 1
        and semantics.get("ends_after_turn", 99) > turn
    ):
        window -= semantics.get("avoid_turn_penalty", 0.8)
    if semantics.get("reveal_turn_only", 0.0) > 0:
        window += 0.8 if int(revealed_turn or -1) == turn else -0.1
    pull_turn = int(semantics.get("hand_pull_turn", 0) or 0)
    if pull_turn and turn <= pull_turn and len(own_lane) < 4:
        window -= min(
            0.8,
            hand_signals["core"] / max(1, 4 - len(own_lane)),
        )

    neighbor_profiles = []
    destinations = []
    if semantics.get("shift_right_after_turn", 0.0) > 0:
        destinations = [location_index + 1]
    elif semantics.get("random_move_after_turn", 0.0) > 0:
        destinations = [
            index for index in (0, 1, 2) if index != location_index
        ]
    for index in (location_index - 1, location_index + 1):
        if not 0 <= index < len(locations):
            continue
        item = locations[index]
        if not isinstance(item, Mapping):
            continue
        candidate = (
            profiles.locations.get(
                normalise_id(str(item.get("def_id", "")))
            )
            if profiles is not None
            else None
        )
        if candidate is not None:
            neighbor_profiles.append(candidate)
    destination_profiles = []
    for index in destinations:
        if not 0 <= index < len(locations):
            continue
        item = locations[index]
        if not isinstance(item, Mapping):
            continue
        candidate = (
            profiles.locations.get(
                normalise_id(str(item.get("def_id", "")))
            )
            if profiles is not None
            else None
        )
        if candidate is not None:
            destination_profiles.append(candidate)
    unknown = (
        normalise_id(str(raw.get("def_id", ""))) == "unknown"
        or not bool(raw.get("revealed", True))
    )
    active = not unknown and (
        profiles is None
        or normalise_id(str(raw.get("def_id", "")))
        in profiles.active_locations
    )
    hot = bool(
        raw.get("hot")
        or raw.get("is_hot")
        or raw.get("location_up")
    )
    return (
        1.0 if raw.get("revealed") else 0.0,
        1.0 if active else 0.0,
        1.0 if hot else 0.0,
        1.0 if unknown else 0.0,
        min(len(own_lane), 4) / 4.0,
        min(len(enemy_lane), 4) / 4.0,
        remaining / 6.0,
        max(-1.0, min(1.0, window)),
        max(
            [
                0.0,
                *(
                    neighbor.semantics.get("priority", 0.0)
                    for neighbor in neighbor_profiles
                ),
            ]
        ),
        max(
            [
                0.0,
                *(
                    neighbor.semantics.get("move_reward", 0.0)
                    for neighbor in neighbor_profiles
                ),
            ]
        ),
        max(
            [
                0.0,
                *(
                    neighbor.semantics.get("move_penalty", 0.0)
                    for neighbor in neighbor_profiles
                ),
            ]
        ),
        max(
            [
                0.0,
                *(
                    neighbor.semantics.get(
                        "future_instability", 0.0
                    )
                    for neighbor in neighbor_profiles
                ),
            ]
        ),
        (
            sum(
                destination.semantics.get("move_reward", 0.0)
                for destination in destination_profiles
            )
            / max(1, len(destination_profiles))
        ),
        (
            sum(
                destination.semantics.get("move_penalty", 0.0)
                for destination in destination_profiles
            )
            / max(1, len(destination_profiles))
        ),
        semantics.get("fill_hazard", 0.0)
        if turn < total_turns and len(own_lane) >= 3
        else 0.0,
        semantics.get("uncertainty", 0.0),
    )


def encode_observation(
    observation: Mapping[str, Any],
    *,
    vocab: CardVocab | None = None,
    registry: Registry | None = None,
    profiles: StrategyProfiles | None = None,
    preview_mode: str = "legacy",
    simulation_scenarios: int = 1,
    simulation_seed: int = 0,
    feature_mode: str = "auto",
) -> dict[str, np.ndarray]:
    registry = registry or default_registry()
    vocab = vocab or CardVocab(registry)
    resolved_feature_mode = (
        ("legacy" if preview_mode == "legacy" else "pure")
        if feature_mode == "auto"
        else feature_mode
    )
    if resolved_feature_mode not in {"pure", "legacy"}:
        raise ValueError(f"unknown feature mode: {feature_mode!r}")
    if resolved_feature_mode == "pure":
        profiles = None
    else:
        profiles = profiles or default_profiles(registry)
    turn = int(observation.get("turn", 0))
    hand_signals = _hand_signal_summary(observation, profiles)

    token_ids: list[int] = []
    token_rows: list[list[float]] = []

    hand = list(observation.get("hand", []))
    board = observation.get("board") or [[], []]

    def previews() -> np.ndarray:
        if preview_mode == "full_simulation":
            return encode_full_simulation_previews(
                observation,
                registry=registry,
                scenarios=simulation_scenarios,
                seed=simulation_seed,
            )
        if preview_mode == "legacy":
            return encode_action_previews(
                observation,
                registry=registry,
            )
        raise ValueError(f"unknown preview mode: {preview_mode!r}")
    visible_by_eid = {
        int(card["eid"]): card
        for card in hand
        if card.get("eid") is not None
    }
    for lanes in board:
        for lane in lanes:
            for card in lane:
                if card.get("eid") is not None:
                    visible_by_eid[int(card["eid"])] = card

    history = list(observation.get("history", ()))[-12:]
    event_codes = {
        "play": 1.0 / 10.0,
        "move": 2.0 / 10.0,
        "activate": 3.0 / 10.0,
        "discard": 4.0 / 10.0,
        "destroy": 5.0 / 10.0,
        "merge": 6.0 / 10.0,
        "power_change": 7.0 / 10.0,
        "return_to_hand": 8.0 / 10.0,
        "draw": 9.0 / 10.0,
        "banish": 1.0,
    }
    player = int(observation.get("player", 0))
    for index, event in enumerate(history):
        eid = event.get("eid")
        visible_card = (
            visible_by_eid.get(int(eid)) if eid is not None else None
        )
        def_id = event.get("def_id") or (
            visible_card.get("def_id") if visible_card else None
        )
        owner = event.get("owner", event.get("player"))
        row = [0.0] * TOKEN_FEATURES
        row[0] = 1.0 if owner == player else 0.0
        row[3] = 1.0
        row[9] = (
            float(event.get("location", event.get("to")) or 0) / 2.0
        )
        row[10] = min(float(event.get("turn", turn)), 7.0) / 7.0
        row[12] = 1.0
        row[14] = event_codes.get(str(event.get("event")), 0.0)
        row[15] = (index + 1) / max(1, len(history))
        if profiles is not None:
            row[18 : 18 + PROFILE_FEATURES] = list(
                profiles.card_features(str(def_id or ""))
            )
        token_ids.append(vocab.get(str(def_id)) if def_id else 0)
        token_rows.append(row)

    lane_power = observation.get("lane_power") or [
        [0, 0, 0],
        [0, 0, 0],
    ]
    for location, location_state in enumerate(
        observation.get("locations", ())
    ):
        row = [0.0] * TOKEN_FEATURES
        row[3] = 1.0 if location_state.get("revealed") else 0.0
        row[9] = location / 2.0
        row[10] = min(turn, 7) / 7.0
        row[13] = 1.0
        if (
            len(lane_power) >= 2
            and location < len(lane_power[0])
            and location < len(lane_power[1])
        ):
            own_power = float(lane_power[0][location])
            enemy_power = float(lane_power[1][location])
            row[14] = max(
                -1.0,
                min((own_power - enemy_power) / 20.0, 1.0),
            )
            row[16] = max(-1.0, min(own_power / 20.0, 1.0))
            row[17] = max(-1.0, min(enemy_power / 20.0, 1.0))
        if profiles is not None:
            row[18 : 18 + PROFILE_FEATURES] = list(
                profiles.location_features(
                    str(location_state.get("def_id", ""))
                )
            )
        context_start = 18 + PROFILE_FEATURES
        row[
            context_start : context_start + LOCATION_CONTEXT_FEATURES
        ] = list(
            _location_context(observation, location, profiles)
        )
        token_ids.append(
            vocab.get_location(str(location_state.get("def_id", "")))
        )
        token_rows.append(row)

    special = observation.get("special_state")
    if isinstance(special, Mapping):
        nico = special.get("nico")
        if isinstance(nico, Mapping):
            row = [0.0] * TOKEN_FEATURES
            row[3] = 1.0
            row[9] = -1.0
            row[10] = min(turn, 7) / 7.0
            row[11] = 1.0 / 8.0
            row[13] = 2.0
            row[14] = min(max(float(nico.get("spell", 0)), 0.0), 7.0) / 7.0
            token_ids.append(vocab.get("NicoMinoru"))
            token_rows.append(row)

        thanos = special.get("thanos")
        if isinstance(thanos, Mapping):
            shots = [
                str(shot)
                for shot in thanos.get("loaded_shots", ())
            ]
            if thanos.get("quickdraw") or shots:
                row = [0.0] * TOKEN_FEATURES
                row[3] = 1.0
                row[9] = -1.0
                row[10] = min(turn, 7) / 7.0
                row[11] = 2.0 / 8.0
                row[13] = 2.0
                row[15] = min(len(shots), 6) / 6.0
                token_ids.append(vocab.get("ThanosFracturedFrontier"))
                token_rows.append(row)

            for shot_index, shot in enumerate(shots[:6]):
                row = [0.0] * TOKEN_FEATURES
                row[3] = 1.0
                row[9] = -1.0
                row[10] = min(turn, 7) / 7.0
                row[11] = 3.0 / 8.0
                row[13] = 2.0
                row[14] = (shot_index + 1) / 6.0
                token_ids.append(vocab.get(shot))
                token_rows.append(row)

    for hand_index, card in enumerate(hand):
        token_ids.append(0)
        token_rows.append([0.0] * TOKEN_FEATURES)
        card_id, row = _card_row(
            card,
            is_mine=True,
            zone="hand",
            turn=turn,
            vocab=vocab,
            registry=registry,
            profiles=profiles,
        )
        row[16] = hand_index / max(1, HAND_SLOTS)
        token_ids[-1] = card_id
        token_rows[-1] = row

    for owner in (0, 1):
        lanes = board[owner] if owner < len(board) else []
        for location, lane in enumerate(lanes):
            for card in lane:
                card = dict(card)
                card.setdefault("location", location)
                card_id, row = _card_row(
                    card,
                    is_mine=owner == 0,
                    zone="board",
                    turn=turn,
                    vocab=vocab,
                    registry=registry,
                    profiles=profiles,
                )
                token_ids.append(card_id)
                token_rows.append(row)

    # One token for each hidden opponent hand card keeps the count observable.
    hidden = int(observation.get("opponent_hand_count", 0))
    for _ in range(hidden):
        token_ids.append(0)
        row = [0.0] * TOKEN_FEATURES
        row[0] = 0.0
        row[2] = 0.0
        token_rows.append(row)

    if len(token_ids) > MAX_TOKENS:
        token_ids = token_ids[:MAX_TOKENS]
        token_rows = token_rows[:MAX_TOKENS]
    token_mask = [1.0] * len(token_ids) + [0.0] * (MAX_TOKENS - len(token_ids))
    token_mask = token_mask[:MAX_TOKENS]
    token_ids += [0] * (MAX_TOKENS - len(token_ids))
    token_rows += [[0.0] * TOKEN_FEATURES for _ in range(MAX_TOKENS - len(token_rows))]

    diff = float(lane_power[0][0] - lane_power[1][0]) if len(lane_power) == 2 else 0.0
    occupied = [0, 0]
    for owner in (0, 1):
        lanes = board[owner] if owner < len(board) else []
        occupied[owner] = sum(
            min(len(lane), 4) for lane in lanes[:LOCATIONS]
        )
    lane_wins = sum(
        1
        for location in range(min(LOCATIONS, len(lane_power[0]), len(lane_power[1])))
        if float(lane_power[0][location]) > float(lane_power[1][location])
    )
    lane_losses = sum(
        1
        for location in range(min(LOCATIONS, len(lane_power[0]), len(lane_power[1])))
        if float(lane_power[0][location]) < float(lane_power[1][location])
    )
    location_rows = list(observation.get("locations", ()))
    active_count = sum(
        1
        for row in location_rows
        if (
            profiles is None
            and normalise_id(str(row.get("def_id", "")))
            not in {"", "unknown"}
            and bool(row.get("revealed", True))
        )
        or (
            profiles is not None
            and normalise_id(str(row.get("def_id", "")))
            in profiles.active_locations
        )
    )
    hot_count = sum(
        1
        for row in location_rows
        if row.get("hot")
        or row.get("is_hot")
        or row.get("location_up")
    )
    unknown_count = sum(
        1
        for row in location_rows
        if normalise_id(str(row.get("def_id", ""))) == "unknown"
        or not bool(row.get("revealed", True))
    )
    collapse_count = (
        sum(
            1
            for row in location_rows
            if (
                (
                    profile := profiles.locations.get(
                        normalise_id(str(row.get("def_id", "")))
                    )
                )
                is not None
                and profile.semantics.get("future_instability", 0.0) >= 0.8
            )
        )
        if profiles is not None
        else 0
    )
    total_turns = max(
        int(observation.get("turn", 0) or 0),
        int(observation.get("total_turns", 6) or 6),
    )
    global_row = [
        min(int(observation.get("turn", 0)), 7) / 7.0,
        int(observation.get("energy", 0)) / 6.0,
        int(observation.get("max_energy", 0)) / 6.0,
        int(observation.get("stake", 1)) / 8.0,
        1.0 if observation.get("priority") else 0.0,
        int(observation.get("snaps_left", 0)) / 1.0,
        int(observation.get("hand_count", 0)) / 12.0,
        int(observation.get("deck_count", 0)) / 12.0,
        int(observation.get("opponent_hand_count", 0)) / 12.0,
        int(observation.get("opponent_deck_count", 0)) / 12.0,
        int(observation.get("opponent_snaps", 0)) / 2.0,
        max(-20.0, min(diff, 20.0)) / 20.0,
        len(observation.get("locations", [])) / 3.0,
        sum(1 for loc in observation.get("locations", []) if loc.get("revealed")) / 3.0,
        1.0 if observation.get("finished") else 0.0,
        (1.0 if observation.get("winner") == 0 else 0.0) if observation.get("finished") else 0.0,
        (1.0 if observation.get("winner") == 1 else 0.0) if observation.get("finished") else 0.0,
        len(observation.get("discard", [])) / 12.0,
        len(observation.get("opponent_revealed", [])) / 12.0,
        float(observation.get("turn", 0)) / 7.0,
        min(hand_signals["power"], 80.0) / 80.0,
        min(hand_signals["avg_cost"], 6.0) / 6.0,
        min(hand_signals["core"], 7.0) / 7.0,
        min(hand_signals["cheap"], 7.0) / 7.0,
        min(hand_signals["on_reveal"], 7.0) / 7.0,
        min(hand_signals["destroyed"], 7.0) / 7.0,
        min(hand_signals["ongoing"], 7.0) / 7.0,
        min(hand_signals["resource"], 7.0) / 7.0,
        max(0, total_turns - int(observation.get("turn", 0))) / 7.0,
        occupied[0] / 12.0,
        occupied[1] / 12.0,
        lane_wins / 3.0,
        lane_losses / 3.0,
        active_count / 3.0,
        collapse_count / 3.0,
        hot_count / 3.0,
        unknown_count / 3.0,
        max(0, 7 - len(observation.get("hand", ()))) / 7.0,
        min(hand_signals["best_power"], 20.0) / 20.0,
        1.0 if hot_count else 0.0,
        min(hand_signals["initial_high_cost"], 7.0) / 7.0,
        min(hand_signals["discounted"], 7.0) / 7.0,
    ]
    global_row = (global_row + [0.0] * GLOBAL_FEATURES)[:GLOBAL_FEATURES]

    pending = observation.get("pending_choice")
    hand = list(observation.get("hand", []))
    if pending:
        candidate_eids = [int(eid) for eid in pending.get("candidates", ())]
        if pending.get("allow_skip"):
            candidate_eids.append(-1)
        candidate_ids = np.zeros(len(candidate_eids), dtype=np.int64)
        candidate_rows = np.zeros(
            (len(candidate_eids), CANDIDATE_FEATURES), dtype=np.float32
        )
        hand_by_eid = {int(card["eid"]): card for card in hand if "eid" in card}
        for index, eid in enumerate(candidate_eids):
            card = hand_by_eid.get(eid)
            if card is None:
                candidate_rows[index, 1 if eid == -1 else 2] = 1.0
                continue
            spec = registry.try_card(str(card.get("def_id", "")))
            initial_cost, cost_delta = _cost_feature_pair(card, spec)
            candidate_ids[index] = vocab.get(str(card.get("def_id")))
            candidate_rows[index] = [
                1.0,
                0.0,
                0.0,
                0.0,
                index / max(1, len(candidate_eids)),
                0.0,
                min(float(card.get("cost", 0)), 6) / 6.0,
                max(-10.0, min(float(card.get("power", 0)), 20.0)) / 20.0,
                0.0,
                0.0,
                1.0
                if spec is not None and "ongoing" in spec.keywords
                else 0.0,
                1.0
                if spec is not None and "on_reveal" in spec.keywords
                else 0.0,
                *([0.0] * PLAY_CONTEXT_FEATURES),
                initial_cost,
                cost_delta,
            ]
        legal = np.asarray(legal_mask(observation, registry), dtype=np.bool_)
        return {
            "token_ids": np.asarray(token_ids, dtype=np.int64),
            "token_features": np.asarray(token_rows, dtype=np.float32),
            "token_mask": np.asarray(token_mask, dtype=np.bool_),
            "global_features": np.asarray(global_row, dtype=np.float32),
            "candidate_ids": candidate_ids,
            "candidate_features": candidate_rows,
            "legal_mask": legal,
            "preview_features": previews(),
        }

    move_actions = list(observation.get("available_moves", ()))
    activate_actions = list(observation.get("available_activates", ()))
    overflow_hand = hand[HAND_SLOTS:]
    candidate_total = (
        CANDIDATE_COUNT
        + len(move_actions)
        + len(activate_actions)
        + len(overflow_hand) * LOCATIONS
    )
    candidate_ids = np.zeros(candidate_total, dtype=np.int64)
    candidate_rows = np.zeros((candidate_total, CANDIDATE_FEATURES), dtype=np.float32)
    for slot, card in enumerate(hand[:HAND_SLOTS]):
        spec = registry.try_card(str(card.get("def_id", "")))
        keywords = spec.keywords if spec else ()
        for location in range(LOCATIONS):
            index = slot * LOCATIONS + location
            location_def_id = (
                str(observation.get("locations", ())[location].get("def_id", ""))
                if location < len(observation.get("locations", ()))
                else ""
            )
            if profiles is None:
                synergy, risk = 0.0, 0.0
                evaluation_context = (0.0,) * PLAY_CONTEXT_FEATURES
            else:
                synergy, risk = profiles.interaction(
                    str(card.get("def_id", "")),
                    location_def_id,
                )
                evaluation_context = profiles.evaluate_play(
                    str(card.get("def_id", "")),
                    location_def_id,
                    observation,
                    location_index=location,
                ).context
            initial_cost, cost_delta = _cost_feature_pair(card, spec)
            candidate_ids[index] = vocab.get(str(card.get("def_id", "")))
            candidate_rows[index] = [
                1.0,
                0.0,
                0.0,
                0.0,
                slot / HAND_SLOTS,
                location / 2.0,
                min(float(card.get("cost", 0)), 6) / 6.0,
                max(-10.0, min(float(card.get("power", 0)), 20.0)) / 20.0,
                1.0 if "ongoing" in keywords else 0.0,
                1.0 if "on_reveal" in keywords else 0.0,
                synergy,
                risk,
                *evaluation_context,
                initial_cost,
                cost_delta,
            ]
    candidate_ids[-3] = 0
    candidate_rows[-3, 1] = 1.0
    candidate_ids[-2] = 0
    candidate_rows[-2, 2] = 1.0
    candidate_ids[-1] = 0
    candidate_rows[-1, 3] = 1.0

    board_by_eid = {
        int(card.get("eid")): card
        for owner in observation.get("board", ())
        for lane in owner
        for card in lane
        if card.get("eid") is not None
    }
    for offset, move in enumerate(move_actions):
        index = CANDIDATE_COUNT + offset
        card = board_by_eid.get(int(move["eid"]), {})
        spec = registry.try_card(str(card.get("def_id", "")))
        initial_cost, cost_delta = _cost_feature_pair(card, spec)
        candidate_ids[index] = vocab.get(str(card.get("def_id", "")))
        candidate_rows[index, :12] = [
            0.0,
            0.0,
            0.0,
            0.0,
            float(move["eid"]) % 97 / 97.0,
            float(move["location"]) / 2.0,
            0.0,
            max(-10.0, min(float(card.get("power", 0)), 20.0)) / 20.0,
            1.0,
            0.0,
            0.0,
            0.0,
        ]
        candidate_rows[index, -2:] = [initial_cost, cost_delta]
    for offset, activate in enumerate(activate_actions):
        index = CANDIDATE_COUNT + len(move_actions) + offset
        card = board_by_eid.get(int(activate["eid"]), {})
        spec = registry.try_card(str(card.get("def_id", "")))
        initial_cost, cost_delta = _cost_feature_pair(card, spec)
        candidate_ids[index] = vocab.get(str(card.get("def_id", "")))
        candidate_rows[index, :12] = [
            0.0,
            0.0,
            0.0,
            0.0,
            float(activate["eid"]) % 97 / 97.0,
            float(card.get("location", 0)) / 2.0,
            0.0,
            max(-10.0, min(float(card.get("power", 0)), 20.0)) / 20.0,
            0.0,
            1.0,
            0.0,
            0.0,
        ]
        candidate_rows[index, -2:] = [initial_cost, cost_delta]

    overflow_offset = CANDIDATE_COUNT + len(move_actions) + len(activate_actions)
    for overflow_slot, card in enumerate(overflow_hand):
        spec = registry.try_card(str(card.get("def_id", "")))
        keywords = spec.keywords if spec else ()
        for location in range(LOCATIONS):
            index = overflow_offset + overflow_slot * LOCATIONS + location
            location_def_id = (
                str(observation.get("locations", ())[location].get("def_id", ""))
                if location < len(observation.get("locations", ()))
                else ""
            )
            if profiles is None:
                synergy, risk = 0.0, 0.0
                evaluation_context = (0.0,) * PLAY_CONTEXT_FEATURES
            else:
                synergy, risk = profiles.interaction(
                    str(card.get("def_id", "")),
                    location_def_id,
                )
                evaluation_context = profiles.evaluate_play(
                    str(card.get("def_id", "")),
                    location_def_id,
                    observation,
                    location_index=location,
                ).context
            initial_cost, cost_delta = _cost_feature_pair(card, spec)
            candidate_ids[index] = vocab.get(str(card.get("def_id", "")))
            candidate_rows[index] = [
                1.0,
                0.0,
                0.0,
                0.0,
                overflow_slot / HAND_SLOTS,
                location / 2.0,
                min(float(card.get("cost", 0)), 6) / 6.0,
                max(-10.0, min(float(card.get("power", 0)), 20.0)) / 20.0,
                1.0 if "ongoing" in keywords else 0.0,
                1.0 if "on_reveal" in keywords else 0.0,
                synergy,
                risk,
                *evaluation_context,
                initial_cost,
                cost_delta,
            ]

    legal = np.asarray(legal_mask(observation, registry), dtype=np.bool_)
    return {
        "token_ids": np.asarray(token_ids, dtype=np.int64),
        "token_features": np.asarray(token_rows, dtype=np.float32),
        "token_mask": np.asarray(token_mask, dtype=np.bool_),
        "global_features": np.asarray(global_row, dtype=np.float32),
        "candidate_ids": candidate_ids,
        "candidate_features": candidate_rows,
        "legal_mask": legal,
        "preview_features": previews(),
    }


def stack_batch(samples: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    keys = samples[0].keys()
    return {key: np.stack([sample[key] for sample in samples]) for key in keys}
