from snapbot.cards import default_registry
from snapbot.engine.env import MatchConfig, SnapEnv
from snapbot.engine.state import LocationInPlay, MatchState
from snapbot.ml.actions import action_index, index_to_action
from snapbot.ml.dataset import stack_sample_arrays
from snapbot.ml.model import (
    ModelConfig,
    SnapPolicy,
    batch_from_samples,
    empty_batch,
)
from snapbot.ml.tensorizer import (
    CANDIDATE_FEATURES,
    GLOBAL_FEATURES,
    MAX_TOKENS,
    TOKEN_FEATURES,
    CardVocab,
    encode_observation,
)
from snapbot.types import Action, ActionType
import torch


def _choice_state() -> tuple[MatchState, list[int]]:
    state = MatchState(seed=1)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    state.turn = 3
    cards = []
    for index in range(2):
        eid = state.new_card("Hulk", 0, "hand")
        state.players[0].hand.append(eid)
        cards.append(eid)
    state.request_choice(
        player=0,
        op="discard",
        candidates=cards,
        prompt="Choose a card to discard",
    )
    return state, cards


def test_pending_choice_exposes_only_candidate_actions():
    state, cards = _choice_state()
    env = SnapEnv(MatchConfig(deck0=("Hulk",) * 12, deck1=("Hulk",) * 12))
    env.state = state

    actions = env.legal_actions()

    assert {action.type for action in actions} == {ActionType.CHOOSE}
    assert {action.card_eid for action in actions} == set(cards)


def test_choose_action_resolves_pending_discard_once():
    state, cards = _choice_state()
    env = SnapEnv(MatchConfig(deck0=("Hulk",) * 12, deck1=("Hulk",) * 12))
    env.state = state

    result = env.step(Action.choose(cards[1]))

    assert state.cards[cards[1]].zone == "discard"
    assert state.cards[cards[0]].zone == "hand"
    assert state.pending_choices == []
    assert result.info["resolved"] == "discard"


def test_pending_choice_uses_dynamic_action_and_candidate_width():
    state, cards = _choice_state()
    env = SnapEnv(MatchConfig(deck0=("Hulk",) * 12, deck1=("Hulk",) * 12))
    env.state = state
    observation = env.observation()
    encoded = encode_observation(observation)

    assert encoded["candidate_ids"].shape == (2,)
    assert encoded["legal_mask"].tolist() == [True, True]
    assert index_to_action(observation, 1) == Action.choose(cards[1])
    assert action_index(observation, Action.choose(cards[0])) == 0


def test_model_pads_ragged_candidate_batches():
    state, cards = _choice_state()
    env = SnapEnv(MatchConfig(deck0=("Hulk",) * 12, deck1=("Hulk",) * 12))
    env.state = state
    choice_batch = encode_observation(env.observation())
    empty = {
        "token_ids": torch.zeros(MAX_TOKENS, dtype=torch.long).numpy(),
        "token_features": torch.zeros(MAX_TOKENS, TOKEN_FEATURES).numpy(),
        "token_mask": torch.zeros(MAX_TOKENS, dtype=torch.bool).numpy(),
        "global_features": torch.zeros(GLOBAL_FEATURES).numpy(),
        "candidate_ids": torch.zeros(39, dtype=torch.long).numpy(),
        "candidate_features": torch.zeros(39, CANDIDATE_FEATURES).numpy(),
        "legal_mask": torch.ones(39, dtype=torch.bool).numpy(),
    }
    batch = batch_from_samples([choice_batch, empty])
    model = SnapPolicy(
        ModelConfig(
            vocab_size=len(CardVocab(default_registry())),
            d_model=32,
            layers=1,
            heads=2,
        )
    )

    logits, value = model(batch)

    assert logits.shape == (2, 39)
    assert value.shape == (2,)


def test_each_candidate_attends_only_to_visible_state_tokens() -> None:
    token_mask = torch.zeros(MAX_TOKENS, dtype=torch.bool)
    token_mask[:5] = True
    batch = empty_batch(
        token_mask=token_mask.unsqueeze(0),
        candidate_ids=torch.zeros(1, 6, dtype=torch.long),
        candidate_features=torch.zeros(1, 6, CANDIDATE_FEATURES),
        legal_mask=torch.ones(1, 6, dtype=torch.bool),
    )
    model = SnapPolicy(
        ModelConfig(
            vocab_size=len(CardVocab(default_registry())),
            d_model=32,
            layers=1,
            heads=2,
        )
    )

    logits, value, attention = model(batch, return_attention=True)

    assert logits.shape == (1, 6)
    assert value.shape == (1,)
    assert attention.shape == (1, 2, 6, MAX_TOKENS)
    assert torch.allclose(
        attention.sum(dim=-1),
        torch.ones(1, 2, 6),
        atol=1e-5,
    )
    assert torch.equal(attention[..., 5:], torch.zeros_like(attention[..., 5:]))


def test_numpy_dataset_stacking_pads_dynamic_candidates():
    state, _cards = _choice_state()
    env = SnapEnv(MatchConfig(deck0=("Hulk",) * 12, deck1=("Hulk",) * 12))
    env.state = state
    choice = encode_observation(env.observation())
    empty = {
        key: torch.zeros_like(torch.as_tensor(value)).numpy()
        for key, value in encode_observation(
            SnapEnv(MatchConfig(deck0=("Hulk",) * 12, deck1=("Hulk",) * 12)).reset()
        ).items()
    }

    arrays = stack_sample_arrays([choice, empty])

    assert arrays["candidate_ids"].shape == (2, 39)
    assert arrays["legal_mask"].shape == (2, 39)


def test_choice_effect_can_buff_selected_card():
    state = MatchState(seed=1)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    state.turn = 3
    target = state.new_card("Hulk", 0, "board", location=0)
    source = state.new_card("Hulk", 0, "board", location=0)
    for eid in (target, source):
        state.cards[eid].revealed = True
        state.players[0].lanes[0].append(eid)
    state.request_choice(
        player=0,
        op="buff",
        candidates=[target],
        prompt="Choose a card",
        params={"amount": 2},
    )

    state.resolve_choice(player=0, target_eid=target)

    assert state.card_power(target) == 14


def test_activate_is_a_dynamic_action_and_is_encoded_after_moves() -> None:
    state = MatchState(seed=1)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    state.turn = 5
    kale = state.new_card("JenniferKale", 0, "board", location=0)
    state.cards[kale].revealed = True
    state.players[0].lanes[0].append(kale)
    env = SnapEnv(MatchConfig(deck0=("Hulk",) * 12, deck1=("Hulk",) * 12))
    env.state = state

    actions = env.legal_actions()
    observation = env.observation()

    assert Action.activate(kale, "JenniferKale") in actions
    assert observation["available_activates"] == [
        {"eid": kale, "def_id": "JenniferKale"}
    ]
    encoded = encode_observation(observation)
    activate_index = len(encoded["candidate_ids"]) - 1
    assert index_to_action(observation, activate_index) == Action.activate(
        kale, "JenniferKale"
    )
