from __future__ import annotations

import random
from pathlib import Path

import numpy as np

from snapbot.agents import GreedyAgent
from snapbot.cards import Registry
from snapbot.catalog import CatalogStore
from snapbot.engine.rules import build_locations
from snapbot.engine.env import MatchConfig, SnapEnv, default_deck
from snapbot.knowledge.active_locations import (
    SnapCompleteLocationClient,
    active_location_ids,
    build_active_location_snapshot,
)
from snapbot.knowledge.strategy_profiles import (
    PLAY_CONTEXT_FEATURES,
    PROFILE_FEATURES,
    StrategyProfiles,
)
from snapbot.ml.tensorizer import (
    CANDIDATE_FEATURES,
    LOCATION_CONTEXT_FEATURES,
    encode_observation,
)
from snapbot.types import Action


ROOT = Path(__file__).resolve().parents[1]


def _registry() -> tuple[Registry, StrategyProfiles]:
    snapshot = CatalogStore(ROOT / "data" / "catalog").load_current()
    assert snapshot is not None
    registry = Registry.from_snapshot(snapshot)
    return registry, StrategyProfiles.build(registry)


def _observation(
    *,
    turn: int,
    locations: list[str],
    hand: list[dict] | None = None,
    total_turns: int = 6,
    board: list | None = None,
) -> dict:
    return {
        "turn": turn,
        "total_turns": total_turns,
        "player": 0,
        "energy": 6,
        "max_energy": 6,
        "hand": hand or [],
        "hand_count": len(hand or []),
        "locations": [
            {"def_id": def_id, "revealed": index < turn}
            for index, def_id in enumerate(locations)
        ],
        "lane_power": [[0, 0, 0], [0, 0, 0]],
        "board": board or [[[], [], []], [[], [], []]],
        "snaps_left": 1,
    }


def test_active_location_snapshot_uses_lifecycle_and_executable_ids() -> None:
    registry, profiles = _registry()
    ids = active_location_ids(registry)

    assert len(ids) == 190
    assert "YashidaBase" not in ids
    assert "RevealOn1" not in ids
    assert "Vormir" in ids
    assert "TheNexus" in ids
    assert set(ids) == {
        registry.location(def_id).def_id for def_id in ids
    }
    assert len(profiles.active_locations) == len(ids)
    assert "yashidabase" not in profiles.active_locations


def test_snapcomplete_client_handles_fallback_and_synthetic_records() -> None:
    calls: list[str] = []

    def post(method: str, _payload: dict):
        calls.append(method)
        if method == "get_location_lifecycle_viewer_v1":
            raise OSError("primary unavailable")
        return {
            "Vormir": {"status": "active", "category": "Released"},
            "RevealOn1": {"status": "active", "category": "Released"},
            "YashidaBase": {"status": "inactive", "category": "Removed"},
        }

    full_snapshot = CatalogStore(
        ROOT / "data" / "catalog"
    ).load_version("26f7c21cf40a283f")
    assert full_snapshot is not None
    registry = Registry.from_snapshot(full_snapshot)
    snapshot = SnapCompleteLocationClient(post).fetch_executable(registry)

    assert calls == [
        "get_location_lifecycle_viewer_v1",
        "get_location_lifecycle",
    ]
    assert "Vormir" in snapshot.executable_ids
    assert "RevealOn1" not in snapshot.executable_ids
    assert "YashidaBase" in snapshot.inactive_engine_ids


def test_active_pool_excludes_inactive_locations_from_initial_draws() -> None:
    registry, _ = _registry()
    pool = active_location_ids(registry)
    rng = random.Random(20261130)
    seen: set[str] = set()

    for _ in range(200):
        locations, remaining = build_locations(
            registry,
            rng,
            location_pool=pool,
        )
        seen.update(location.def_id for location in locations)
        assert all(location.def_id in pool for location in locations)
        assert all(def_id in pool for def_id in remaining)

    assert "YashidaBase" not in seen
    assert "RevealOn1" not in seen
    assert len(seen) > 150


def test_environment_preserves_initial_locations_before_effects() -> None:
    registry, _ = _registry()
    pool = active_location_ids(registry)
    deck = default_deck(registry)
    env = SnapEnv(
        MatchConfig(
            deck0=tuple(deck),
            deck1=tuple(deck),
            registry=registry,
            location_pool=pool,
            seed=20261130,
        )
    )
    env.reset()

    initial = env.state.flags["initial_location_def_ids"]
    assert len(initial) == 3
    assert all(def_id in pool for def_id in initial)


def test_tensorizer_exposes_vormir_card_payoff_compatibility() -> None:
    registry, profiles = _registry()
    observation = _observation(
        turn=2,
        locations=["Vormir", "Ruins", "Ruins"],
        hand=[
            {"eid": 1, "def_id": "Nova", "cost": 1, "power": 1},
            {"eid": 2, "def_id": "IronMan", "cost": 5, "power": 0},
        ],
    )
    encoded = encode_observation(
        observation,
        registry=registry,
        profiles=profiles,
    )
    nova = profiles.evaluate_play(
        "Nova",
        "Vormir",
        observation,
        location_index=0,
    )
    iron_man = profiles.evaluate_play(
        "IronMan",
        "Vormir",
        observation,
        location_index=0,
    )

    assert nova.compatibility > iron_man.compatibility
    assert nova.context[7] > 0  # destroyed-payoff affinity
    assert iron_man.context[9] > 0  # Ongoing/card-identity risk
    assert len(nova.context) == PLAY_CONTEXT_FEATURES
    assert encoded["candidate_features"].shape[1] == CANDIDATE_FEATURES


def test_brooklyn_window_respects_limbo_and_turn_six() -> None:
    registry, profiles = _registry()
    ordinary = _observation(
        turn=5,
        locations=["BrooklynBridge", "Ruins", "Ruins"],
    )
    limbo = _observation(
        turn=5,
        total_turns=7,
        locations=["BrooklynBridge", "Limbo", "Ruins"],
    )
    turn_six = _observation(
        turn=6,
        locations=["BrooklynBridge", "Ruins", "Ruins"],
    )

    ordinary_eval = profiles.evaluate_play(
        "Hulk", "BrooklynBridge", ordinary, location_index=0
    )
    limbo_eval = profiles.evaluate_play(
        "Hulk", "BrooklynBridge", limbo, location_index=0
    )
    turn_six_eval = profiles.evaluate_play(
        "Hulk", "BrooklynBridge", turn_six, location_index=0
    )

    assert ordinary_eval.context[15] < -0.5
    assert limbo_eval.context[15] > ordinary_eval.context[15]
    assert turn_six_eval.context[15] > ordinary_eval.context[15]


def test_greedy_real_decision_path_avoids_brooklyn_on_turn_five() -> None:
    registry, profiles = _registry()
    observation = _observation(
        turn=5,
        locations=["BrooklynBridge", "Ruins", "Ruins"],
        hand=[{"eid": 1, "def_id": "Hulk", "cost": 6, "power": 12}],
    )
    legal = [
        Action.play(1, location, "Hulk")
        for location in range(3)
    ]

    action = GreedyAgent(
        registry=registry,
        profiles=profiles,
    ).act(observation, legal)

    assert action.location != 0


def test_bifrost_features_use_neighbor_destination_semantics() -> None:
    registry, profiles = _registry()
    toward_kun_lun = _observation(
        turn=3,
        locations=["Bifrost", "KunLun", "Ruins"],
    )
    toward_fisk = _observation(
        turn=3,
        locations=["Bifrost", "FiskTower", "Ruins"],
    )

    good = profiles.evaluate_play(
        "Hulk", "Bifrost", toward_kun_lun, location_index=0
    )
    bad = profiles.evaluate_play(
        "Hulk", "Bifrost", toward_fisk, location_index=0
    )

    assert good.context[18] > 0.5
    assert bad.context[18] < -0.5
    assert good.compatibility > bad.compatibility


def test_generation_semantics_distinguish_repeat_from_one_shot() -> None:
    _, profiles = _registry()

    noor = profiles.locations["noordimension"].semantics
    pizza = profiles.locations["pizzaplace"].semantics

    assert noor["repeat_play_value"] > 0.8
    assert noor["one_shot_generation"] == 0.0
    assert pizza["one_shot_generation"] == 1.0
    assert pizza["repeat_play_value"] == 0.0


def test_location_token_contains_semantic_and_adjacent_context() -> None:
    registry, profiles = _registry()
    observation = _observation(
        turn=5,
        locations=["KunLun", "BrooklynBridge", "FiskTower"],
        board=[[[], [], []], [[], [], []]],
    )

    encoded = encode_observation(
        observation,
        registry=registry,
        profiles=profiles,
    )
    location_row = encoded["token_features"][1]
    profile = location_row[18 : 18 + PROFILE_FEATURES]
    context = location_row[
        18 + PROFILE_FEATURES :
        18 + PROFILE_FEATURES + LOCATION_CONTEXT_FEATURES
    ]

    assert np.any(profile)
    assert context[1] == 1.0  # listed in SnapComplete active pool
    assert context[7] < 0.0  # Brooklyn turn-window penalty
    assert context[9] == 1.0  # adjacent K'un-Lun movement reward
    assert context[10] == 1.0  # adjacent Fisk Tower movement penalty


def test_compiled_location_rules_reach_pure_model_features() -> None:
    registry, profiles = _registry()

    bar = profiles.location_features("BarWithNoName")
    cancun = profiles.location_features("Cancun")
    flooded = profiles.location_features("Flooded")

    assert bar[8] == 1.0  # least Power wins
    assert bar[9] == 0.0
    assert cancun[8] == 0.0
    assert cancun[9] == 1.0  # Power does not count here
    assert flooded[10] == 1.0  # restricted play rule
    assert np.any(bar)
    assert np.any(cancun)


def test_every_active_location_effect_has_model_visible_features() -> None:
    registry, profiles = _registry()

    missing = []
    for key, location in registry.locations.items():
        if not getattr(location, "effects", None):
            continue
        profile = profiles.locations.get(key)
        if profile is None or not any(profile.features):
            missing.append(location.def_id)

    assert missing == []
