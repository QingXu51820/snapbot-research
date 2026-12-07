import json
import random

import numpy as np
import pytest
import torch

from snapbot.cards import default_registry
from snapbot.engine.env import default_deck
from snapbot.live.deck_strategy import DeckStrategy
from snapbot.ml.ppo import (
    PPOConfig,
    collect_update,
    model_training_action,
    training_legal_actions,
    train_ppo,
)
from snapbot.types import Action


class EmptyEnv:
    configs = []

    def __init__(self, config):
        self.__class__.configs.append(config)
        self.state = None

    def reset(self):
        return {}

    def legal_actions(self):
        return []


class Opponent:
    def act(self, observation, legal_actions):
        raise AssertionError("empty environment should not request an action")


class League:
    def sample_opponent(self, rng):
        return Opponent()


def test_two_fixed_decks_alternate_the_model_training_seat(monkeypatch):
    from snapbot.ml import ppo

    EmptyEnv.configs.clear()
    monkeypatch.setattr(ppo, "SnapEnv", EmptyEnv)
    deck_a = [f"A{i}" for i in range(12)]
    deck_b = [f"B{i}" for i in range(12)]
    config = PPOConfig(
        matches_per_update=2,
        alternate_decks=True,
    )

    result = collect_update(
        model=object(),
        registry=object(),
        vocab=object(),
        league=League(),
        rng=random.Random(1),
        config=config,
        deck=deck_a,
        opponent_decks=[deck_b],
    )

    assert result["samples"] == 0
    assert [tuple(match.deck0) for match in EmptyEnv.configs] == [
        tuple(deck_a),
        tuple(deck_b),
    ]
    assert [tuple(match.deck1) for match in EmptyEnv.configs] == [
        tuple(deck_b),
        tuple(deck_a),
    ]


def test_train_ppo_writes_both_players_action_trace(tmp_path):
    registry = default_registry()
    deck = default_deck(registry)
    config = PPOConfig(
        updates=1,
        matches_per_update=1,
        epochs=1,
        minibatch=16,
        d_model=16,
        layers=1,
        heads=2,
        eval_every=100,
        trace_matches=True,
        separate_critic=False,
        gate_matches=0,
    )

    result = train_ppo(
        config=config,
        output_dir=tmp_path,
        registry=registry,
        deck=list(deck),
        opponent_decks=[list(deck)],
    )

    trace = json.loads(
        (tmp_path / "matches.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[0]
    )
    assert trace["deck0"] == list(deck)
    assert trace["deck1"] == list(deck)
    assert {step["player"] for step in trace["steps"]} == {0, 1}
    assert all("locations" in step for step in trace["steps"])
    assert trace["result"]["winner"] in (0, 1, None)
    assert (tmp_path / "best.pt").exists()
    assert (tmp_path / "power_metrics.json").exists()
    assert (tmp_path / "location_sampling.json").exists()
    assert (tmp_path / "stage_gate.json").exists()
    assert (tmp_path / "stage-power.pt").exists()
    metrics = result["history"][0]
    assert metrics["post_play_power_samples"] > 0
    assert np.isfinite(metrics["post_play_power_mae"])
    assert metrics["candidate_final_power_samples"] > 0
    assert metrics["candidate_final_allocation_samples"] > 0
    assert metrics["candidate_terminal_cube_samples"] > 0
    assert np.isfinite(metrics["candidate_final_power_mae"])
    assert np.isfinite(metrics["candidate_final_allocation_mae"])
    assert np.isfinite(metrics["candidate_terminal_cube_mae"])


def test_training_can_defer_retreat_until_combo_development_turns() -> None:
    from snapbot.types import Action, ActionType

    legal = [Action.retreat(), Action.end_turn()]

    early = training_legal_actions(
        legal,
        turn=3,
        min_retreat_turn=5,
    )
    late = training_legal_actions(
        legal,
        turn=5,
        min_retreat_turn=5,
    )

    assert [action.type for action in early] == [ActionType.END_TURN]
    assert {action.type for action in late} == {
        ActionType.RETREAT,
        ActionType.END_TURN,
    }


def test_training_can_use_a_fixed_opponent_pool(monkeypatch) -> None:
    from snapbot.ml import ppo

    EmptyEnv.configs.clear()
    monkeypatch.setattr(ppo, "SnapEnv", EmptyEnv)

    class Opponent:
        def __init__(self):
            self.resets = 0

        def reset(self):
            self.resets += 1

    class League:
        def sample_opponent(self, rng):
            raise AssertionError("fixed opponents must replace league sampling")

    opponents = [Opponent(), Opponent()]
    result = collect_update(
        model=object(),
        registry=object(),
        vocab=object(),
        league=League(),
        rng=random.Random(2),
        config=PPOConfig(matches_per_update=2),
        deck=[f"A{i}" for i in range(12)],
        opponent_agents=opponents,
    )

    assert result["samples"] == 0
    assert sum(opponent.resets for opponent in opponents) == 2


def test_training_strategy_override_retargets_ppo_probability() -> None:
    observation = {
        "turn": 4,
        "energy": 4,
        "hand": [
            {"eid": 1, "def_id": "MarvelBoy", "cost": 3, "power": 2},
            {"eid": 2, "def_id": "Venus", "cost": 3, "power": 2},
        ],
        "board": [[[], [], []], [[], [], []]],
        "lane_power": [[0, 0, 0], [0, 0, 0]],
        "locations": [
            {"def_id": "Ruins"},
            {"def_id": "Wakanda"},
            {"def_id": "Nexus"},
        ],
    }
    marvel_boy = Action.play(1, 0, "MarvelBoy")
    venus = Action.play(2, 1, "Venus")
    strategy = DeckStrategy(
        ordering_pairs=(("Venus", "MarvelBoy"),),
    )

    class Model:
        def act(self, _batch, *, deterministic):
            assert deterministic is False
            return (
                torch.tensor([0]),
                torch.tensor([-2.0]),
                torch.tensor([0.1]),
            )

        def evaluate_actions(self, _batch, _actions):
            return (
                torch.tensor([-0.25]),
                torch.tensor([0.0]),
                torch.tensor([0.7]),
            )

    chosen, log_prob, value, action = model_training_action(
        Model(),
        {},
        observation,
        [marvel_boy, venus],
        registry=default_registry(),
        strategy=strategy,
    )

    assert action == venus
    assert chosen is not None
    assert log_prob == -0.25
    assert value == pytest.approx(0.7)


def test_training_exploration_samples_different_locations() -> None:
    observation = {
        "turn": 3,
        "energy": 3,
        "hand": [
            {"eid": 1, "def_id": "Nebula", "cost": 1, "power": 1},
        ],
        "board": [[[], [], []], [[], [], []]],
        "lane_power": [[0, 0, 0], [0, 0, 0]],
        "locations": [
            {"def_id": "Ruins"},
            {"def_id": "Wakanda"},
            {"def_id": "Nexus"},
        ],
    }
    legal = [
        Action.play(1, 0, "Nebula"),
        Action.play(1, 1, "Nebula"),
        Action.play(1, 2, "Nebula"),
        Action.end_turn(),
    ]

    class ForcedExploration:
        def random(self):
            return 0.0

        def choice(self, values):
            return values[1]

    class Model:
        def act(self, _batch, *, deterministic):
            raise AssertionError("exploration must bypass model sampling")

        def evaluate_actions(self, _batch, _actions):
            return (
                torch.tensor([-0.5]),
                torch.tensor([0.0]),
                torch.tensor([0.2]),
            )

    chosen, _log_prob, _value, action = model_training_action(
        Model(),
        {},
        observation,
        legal,
        registry=default_registry(),
        rng=ForcedExploration(),
        exploration=1.0,
    )

    assert action == legal[1]
    assert chosen is not None


def test_training_exploration_does_not_randomly_retreat() -> None:
    observation = {
        "turn": 4,
        "energy": 0,
        "hand": [],
        "board": [[[], [], []], [[], [], []]],
        "lane_power": [[0, 0, 0], [0, 0, 0]],
        "locations": [],
    }
    retreat = Action.retreat()
    end_turn = Action.end_turn()

    class ForcedExploration:
        def random(self):
            return 0.0

        def choice(self, values):
            return values[0]

    class Model:
        def act(self, _batch, *, deterministic):
            raise AssertionError("exploration must bypass model sampling")

        def evaluate_actions(self, _batch, _actions):
            return (
                torch.tensor([-0.5]),
                torch.tensor([0.0]),
                torch.tensor([0.2]),
            )

    _chosen, _log_prob, _value, action = model_training_action(
        Model(),
        {},
        observation,
        [retreat, end_turn],
        registry=default_registry(),
        rng=ForcedExploration(),
        exploration=1.0,
    )

    assert action == end_turn
