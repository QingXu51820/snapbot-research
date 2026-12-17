from pathlib import Path

import numpy as np

from snapbot.cards import default_registry
from snapbot.ml.model import ModelConfig, SnapPolicy
from snapbot.ml.online import OnlinePPOLearner
from snapbot.ml.tensorizer import CardVocab
from snapbot.types import Action


def _observation() -> dict:
    return {
        "turn": 2,
        "total_turns": 6,
        "player": 0,
        "finished": False,
        "energy": 1,
        "max_energy": 2,
        "stake": 1,
        "snaps_left": 1,
        "hand": [
            {
                "eid": 101,
                "def_id": "Blade",
                "cost": 1,
                "power": 3,
                "location": -1,
            }
        ],
        "hand_count": 1,
        "deck_count": 11,
        "opponent_hand_count": 5,
        "opponent_deck_count": 11,
        "opponent_snaps": 0,
        "board": [[[], [], []], [[], [], []]],
        "lane_power": [[0, 0, 0], [0, 0, 0]],
        "locations": [
            {"def_id": "Ruins", "revealed": True},
            {"def_id": "Wakanda", "revealed": True},
            {"def_id": "Nexus", "revealed": False},
        ],
        "history": [],
        "discard": [],
        "available_moves": [],
        "available_activates": [],
        "opponent_revealed": [],
    }


def _tiny_model(registry) -> SnapPolicy:
    return SnapPolicy(
        ModelConfig(
            vocab_size=len(CardVocab(registry)),
            d_model=16,
            layers=1,
            heads=2,
        )
    )


def test_online_learner_updates_from_executed_cube_result(
    tmp_path: Path,
) -> None:
    registry = default_registry()
    model = _tiny_model(registry)
    checkpoint = tmp_path / "online-policy.pt"
    learner = OnlinePPOLearner(
        model,
        registry=registry,
        checkpoint=checkpoint,
        device="cpu",
        learning_rate=1e-5,
        minibatch=16,
    )
    observation = _observation()
    action = Action.play(101, 0, "Blade")

    learner.begin_match()
    assert learner.record(observation, [action], action)
    metrics = learner.finish_match(winner=0, cubes=4)

    assert metrics["samples"] == 1
    assert metrics["reward"] == np.float32(4.0)
    assert metrics["policy_loss"] == metrics["policy_loss"]
    assert metrics["total_samples"] == 1
    assert checkpoint.exists()
    saved = SnapPolicy.load(checkpoint)
    assert saved.vocabulary_metadata() == learner.vocab.to_metadata()

    resumed_model = _tiny_model(registry)
    resumed = OnlinePPOLearner(
        resumed_model,
        registry=registry,
        checkpoint=checkpoint,
        device="cpu",
    )
    assert resumed.total_samples == 1


def test_online_learner_ignores_unexecuted_or_unknown_action(
    tmp_path: Path,
) -> None:
    registry = default_registry()
    learner = OnlinePPOLearner(
        _tiny_model(registry),
        registry=registry,
        checkpoint=tmp_path / "online-policy.pt",
        device="cpu",
    )
    observation = _observation()

    learner.begin_match()

    assert not learner.record(
        observation,
        [Action.play(101, 0, "Blade")],
        Action.end_turn(),
    )
    assert not learner.record(
        observation,
        [Action.play(999, 0, "Hulk")],
        Action.play(999, 0, "Hulk"),
    )
    assert learner.pending_samples == 0
