from snapbot.engine.env import MatchConfig, SnapEnv
from snapbot.engine.state import LocationInPlay, MatchState
from snapbot.ml.actions import action_index, index_to_action
from snapbot.ml.dataset import stack_sample_arrays
from snapbot.ml.model import ModelConfig, SnapPolicy, batch_from_samples
from snapbot.ml.tensorizer import encode_observation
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
        "token_ids": torch.zeros(40, dtype=torch.long).numpy(),
        "token_features": torch.zeros(40, 12).numpy(),
        "token_mask": torch.zeros(40, dtype=torch.bool).numpy(),
        "global_features": torch.zeros(20).numpy(),
        "candidate_ids": torch.zeros(39, dtype=torch.long).numpy(),
        "candidate_features": torch.zeros(39, 10).numpy(),
        "legal_mask": torch.ones(39, dtype=torch.bool).numpy(),
    }
    batch = batch_from_samples([choice_batch, empty])
    model = SnapPolicy(ModelConfig(vocab_size=80, d_model=32, layers=1, heads=2))

    logits, value = model(batch)

    assert logits.shape == (2, 39)
    assert value.shape == (2,)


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
