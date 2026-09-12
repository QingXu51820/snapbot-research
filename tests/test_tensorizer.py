import numpy as np

from snapbot.cards import default_registry
from snapbot.engine.env import MatchConfig, SnapEnv, default_deck
from snapbot.ml.actions import CANDIDATE_COUNT, action_index, index_to_action, legal_mask
from snapbot.ml.tensorizer import MAX_TOKENS, CardVocab, encode_observation, stack_batch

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
    assert encoded["token_features"].shape == (MAX_TOKENS, 12)
    assert encoded["global_features"].shape == (20,)
    assert encoded["candidate_features"].shape == (CANDIDATE_COUNT, 10)
    assert encoded["legal_mask"].shape == (CANDIDATE_COUNT,)
    assert encoded["legal_mask"].any()


def test_legal_mask_matches_engine_actions():
    env = make_env(seed=4)
    observation = env.observation()
    mask = legal_mask(observation, REGISTRY)
    engine_actions = env.legal_actions()
    engine_indices = {action_index(observation, action) for action in engine_actions}
    mask_indices = {index for index, allowed in enumerate(mask) if allowed}
    assert engine_indices <= mask_indices
    assert len(engine_indices) == len(engine_actions)


def test_index_roundtrip():
    env = make_env(seed=6)
    observation = env.observation()
    for index, allowed in enumerate(legal_mask(observation, REGISTRY)):
        if not allowed:
            continue
        action = index_to_action(observation, index)
        assert action is not None
        assert action_index(observation, action) == index


def test_stack_batch():
    env = make_env(seed=7)
    encoded = encode_observation(env.observation(), registry=REGISTRY)
    batch = stack_batch([encoded, encoded])
    assert batch["token_ids"].shape == (2, MAX_TOKENS)
    assert batch["legal_mask"].dtype == np.bool_


def test_vocab_handles_aliases():
    vocab = CardVocab(REGISTRY)
    assert vocab.get("Hulk") == vocab.get("hulk") != 0
    assert vocab.get("Ant Man") == vocab.get("AntMan")
    assert vocab.get("NotACard") == 0
