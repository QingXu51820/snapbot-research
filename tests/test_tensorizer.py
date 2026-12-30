import json
from pathlib import Path

import numpy as np

from snapbot.catalog import CatalogStore
from snapbot.cards import default_registry
from snapbot.cards.registry import Registry
from snapbot.engine.env import MatchConfig, SnapEnv, default_deck
from snapbot.ml.actions import (
    CANDIDATE_COUNT,
    END_TURN_INDEX,
    action_index,
    index_to_action,
    legal_mask,
)
from snapbot.ml.model import batch_from_samples
from snapbot.ml.tensorizer import (
    CANDIDATE_FEATURES,
    GLOBAL_FEATURES,
    MAX_TOKENS,
    TOKEN_FEATURES,
    CardVocab,
    encode_observation,
    stack_batch,
)
from snapbot.types import Action

REGISTRY = default_registry()
DECK = default_deck(REGISTRY)


def make_env(seed: int = 1) -> SnapEnv:
    env = SnapEnv(MatchConfig(deck0=tuple(DECK), deck1=tuple(DECK), seed=seed, registry=REGISTRY))
    env.reset()
    return env


def test_encode_shapes():
    env = make_env()
    encoded = encode_observation(env.observation(), registry=REGISTRY)
    assert encoded["token_ids"].shape == (MAX_TOKENS,)
    assert encoded["token_features"].shape == (MAX_TOKENS, TOKEN_FEATURES)
    assert encoded["global_features"].shape == (GLOBAL_FEATURES,)
    assert encoded["candidate_features"].shape == (
        CANDIDATE_COUNT,
        CANDIDATE_FEATURES,
    )
    assert encoded["legal_mask"].shape == (CANDIDATE_COUNT,)
    assert encoded["legal_mask"].any()


def test_observation_exports_current_and_initial_cost() -> None:
    env = make_env(seed=11)
    eid = env.state.players[0].hand[0]
    initial = env.state.declared_cost(eid)
    env.state.cards[eid].cost_delta = -2

    observation = env.observation()
    exposed = next(
        card for card in observation["hand"] if card["eid"] == eid
    )

    assert exposed["initial_cost"] == initial
    assert exposed["cost"] == initial - 2


def test_tensorizer_encodes_initial_cost_and_discount_for_hand_and_play() -> None:
    observation = {
        "turn": 3,
        "energy": 4,
        "hand": [
            {
                "eid": 1,
                "def_id": "Hulk",
                "cost": 2,
                "initial_cost": 6,
                "power": 12,
            }
        ],
        "board": [[[], [], []], [[], [], []]],
        "lane_power": [[0, 0, 0], [0, 0, 0]],
        "locations": [
            {"def_id": "Ruins", "revealed": True},
            {"def_id": "Wakanda", "revealed": True},
            {"def_id": "Nexus", "revealed": True},
        ],
    }

    encoded = encode_observation(observation, registry=REGISTRY)

    hand_token = encoded["token_features"][3]
    play_candidate = encoded["candidate_features"][0]
    assert hand_token[-2] == np.float32(1.0)
    assert hand_token[-1] == np.float32(-4.0 / 6.0)
    assert play_candidate[-2] == np.float32(1.0)
    assert play_candidate[-1] == np.float32(-4.0 / 6.0)
    assert encoded["global_features"][-2] == np.float32(1.0 / 7.0)
    assert encoded["global_features"][-1] == np.float32(1.0 / 7.0)


def test_tensorizer_uses_card_keywords_for_candidate_on_reveal_feature() -> None:
    snapshot = CatalogStore(
        Path(__file__).resolve().parents[1] / "data" / "catalog"
    ).load_current()
    assert snapshot is not None
    registry = Registry.from_snapshot(snapshot)
    observation = {
        "turn": 3,
        "energy": 4,
        "hand": [
            {
                "eid": 1,
                "def_id": "RedOnslaught",
                "cost": 6,
                "power": 9,
            },
            {
                "eid": 2,
                "def_id": "ZombieNova",
                "cost": 2,
                "power": 0,
            },
            {
                "eid": 3,
                "def_id": "PowerShot",
                "cost": 0,
                "power": 0,
            },
        ],
        "pending_choice": {
            "candidates": [1, 2, 3],
            "allow_skip": False,
        },
        "board": [[[], [], []], [[], [], []]],
        "lane_power": [[0, 0, 0], [0, 0, 0]],
        "locations": [
            {"def_id": "Ruins", "revealed": True},
            {"def_id": "Ruins", "revealed": True},
            {"def_id": "Ruins", "revealed": True},
        ],
    }

    encoded = encode_observation(observation, registry=registry)

    assert encoded["candidate_features"][0, 11] == 0.0
    assert encoded["candidate_features"][1, 11] == 1.0
    assert encoded["candidate_features"][2, 11] == 0.0


def test_legal_mask_matches_engine_actions():
    env = make_env(seed=4)
    observation = env.observation()
    mask = legal_mask(observation, REGISTRY)
    engine_actions = env.legal_actions()
    engine_indices = {action_index(observation, action) for action in engine_actions}
    expected_action_count = len(engine_actions)
    mask_indices = {index for index, allowed in enumerate(mask) if allowed}
    if any(action.type.value == "play" for action in engine_actions):
        engine_indices.discard(END_TURN_INDEX)
        expected_action_count -= 1
        assert END_TURN_INDEX not in mask_indices
    assert engine_indices <= mask_indices
    assert len(engine_indices) == expected_action_count


def test_legal_mask_respects_location_capacity_effect():
    registry = Registry.from_json(
        [{"card_def_id": "Hulk", "name": "Hulk", "cost": 6, "power": 12}],
        [
            {
                "def_id": "SpaceThrone",
                "name": "Space Throne",
                "effects": [{"op": "location_capacity", "amount": 1}],
            },
            {"def_id": "Ruins", "name": "Ruins"},
        ],
    )
    observation = {
        "energy": 6,
        "hand": [{"eid": 10, "def_id": "Hulk", "cost": 1, "power": 12}],
        "board": [
            [
                [{"eid": 1, "def_id": "Hulk", "power": 12}],
                [],
                [],
            ],
            [[], [], []],
        ],
        "locations": [
            {"def_id": "SpaceThrone"},
            {"def_id": "Ruins"},
            {"def_id": "Ruins"},
        ],
        "available_moves": [],
        "available_activates": [],
    }

    mask = legal_mask(observation, registry)

    assert mask[0] is False
    assert mask[1] is True
    assert mask[2] is True


def test_index_roundtrip():
    env = make_env(seed=6)
    observation = env.observation()
    for index, allowed in enumerate(legal_mask(observation, REGISTRY)):
        if not allowed:
            continue
        action = index_to_action(observation, index)
        assert action is not None
        assert action_index(observation, action) == index


def test_hand_actions_beyond_the_fixed_slots_use_dynamic_candidates():
    hand = [
        {"eid": index + 1, "def_id": "Hulk", "cost": 1, "power": 12}
        for index in range(14)
    ]
    observation = {
        "turn": 3,
        "energy": 6,
        "hand": hand,
        "board": [[[], [], []], [[], [], []]],
        "lane_power": [[0, 0, 0], [0, 0, 0]],
        "locations": [
            {"def_id": "Ruins", "revealed": True},
            {"def_id": "Wakanda", "revealed": True},
            {"def_id": "Nexus", "revealed": True},
        ],
        "available_moves": [],
        "available_activates": [],
    }
    action = Action.play(14, 2, "Hulk")

    encoded = encode_observation(observation, registry=REGISTRY)
    index = action_index(observation, action)

    assert index is not None
    assert encoded["candidate_ids"].shape == (CANDIDATE_COUNT + 6,)
    assert encoded["legal_mask"].shape == encoded["candidate_ids"].shape
    assert encoded["legal_mask"][index]
    assert index_to_action(observation, index) == action
    assert action_index(observation, index_to_action(observation, index)) == index


def test_location_tokens_include_per_lane_power_context():
    observation = {
        "turn": 3,
        "energy": 3,
        "hand": [],
        "board": [[[], [], []], [[], [], []]],
        "lane_power": [[5, 12, 4], [8, 3, 9]],
        "locations": [
            {"def_id": "Ruins", "revealed": True},
            {"def_id": "Wakanda", "revealed": True},
            {"def_id": "Nexus", "revealed": True},
        ],
    }

    encoded = encode_observation(observation, registry=REGISTRY)

    assert encoded["token_features"][1, 16] == np.float32(12 / 20)
    assert encoded["token_features"][1, 17] == np.float32(3 / 20)
    assert encoded["token_features"][1, 14] > 0
    assert encoded["token_features"][2, 14] < 0


def test_stack_batch():
    env = make_env(seed=7)
    encoded = encode_observation(env.observation(), registry=REGISTRY)
    batch = stack_batch([encoded, encoded])
    assert batch["token_ids"].shape == (2, MAX_TOKENS)
    assert batch["legal_mask"].dtype == np.bool_


def test_batch_builder_restores_compact_rollout_dtypes():
    env = make_env(seed=7)
    encoded = encode_observation(env.observation(), registry=REGISTRY)
    compact = {
        "token_ids": encoded["token_ids"].astype(np.int32),
        "token_features": encoded["token_features"].astype(np.float16),
        "token_mask": encoded["token_mask"].astype(np.bool_),
        "global_features": encoded["global_features"].astype(np.float16),
        "candidate_ids": encoded["candidate_ids"].astype(np.int32),
        "candidate_features": encoded["candidate_features"].astype(np.float16),
        "legal_mask": encoded["legal_mask"].astype(np.bool_),
    }

    batch = batch_from_samples([compact], device="cpu")

    assert str(batch["token_ids"].dtype) == "torch.int64"
    assert str(batch["candidate_ids"].dtype) == "torch.int64"
    assert str(batch["token_features"].dtype) == "torch.float32"
    assert str(batch["global_features"].dtype) == "torch.float32"
    assert str(batch["candidate_features"].dtype) == "torch.float32"
    assert str(batch["token_mask"].dtype) == "torch.bool"
    assert str(batch["legal_mask"].dtype) == "torch.bool"


def test_vocab_handles_aliases():
    vocab = CardVocab(REGISTRY)
    assert vocab.get("Hulk") == vocab.get("hulk") != 0
    assert vocab.get("Ant Man") == vocab.get("AntMan")
    assert vocab.get("NotACard") == 0
    assert vocab.get_location("Wakanda") != 0


def test_vocab_loads_frozen_file(tmp_path):
    path = tmp_path / "vocab.json"
    path.write_text(
        json.dumps(
            {
                "card_index": {"Hulk": 205},
                "location_index": {"Ruins": 773},
                "vocab_size": 1000,
            }
        ),
        encoding="utf-8",
    )

    vocab = CardVocab.from_file(path, registry=REGISTRY)

    assert vocab.get("Hulk") == 205
    assert vocab.get_location("Ruins") == 773
