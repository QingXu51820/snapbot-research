import json
from pathlib import Path

import numpy as np
import torch

from snapbot.cards import default_registry
from snapbot.live.control import (
    LiveControlCenter,
    actions_from_observation,
    observation_for_policy,
)
from snapbot.live.decision_advisor import LiveDecisionAdvisor
from snapbot.live.geometry import Rect
from snapbot.live.observation import ActionRef, GameObservation, LivePhase
from snapbot.ml.actions import END_TURN_INDEX, RETREAT_INDEX, SNAP_INDEX
from snapbot.ml.dataset import SampleSet
from snapbot.ml.model import ModelConfig, SnapPolicy, empty_batch
from snapbot.ml.ppo import (
    PPOConfig,
    behaviour_clone_step,
    behaviour_clone_weights,
)
from snapbot.types import ActionType
from tools.live_matches_to_dataset import convert_matches


def test_behaviour_clone_weights_emphasize_waiting_when_snap_is_legal():
    actions = np.asarray([SNAP_INDEX, 0, 0], dtype=np.int64)
    legal_mask = np.zeros((3, RETREAT_INDEX + 1), dtype=bool)
    legal_mask[:, 0] = True
    legal_mask[:, SNAP_INDEX] = True

    weights = behaviour_clone_weights(
        actions,
        legal_mask,
        snap_negative_multiplier=3.0,
        retreat_negative_multiplier=1.0,
    )

    assert np.allclose(weights, [1.0, 3.0, 3.0])


def _observation() -> GameObservation:
    return GameObservation(
        "snapshot",
        1,
        LivePhase.IN_MATCH,
        turn=2,
        energy=1,
        max_energy=2,
        hand=[
            {
                "slot": 0,
                "def_id": "AntMan",
                "cost": 1,
                "entity_id": 10,
            }
        ],
        board=[[[], [], []], [[], [], []]],
        locations=[
            {"def_id": "Ruins"},
            {"def_id": "Wakanda"},
            {"def_id": "Nexus"},
        ],
        legal_actions=[
            ActionRef(
                "play:0:0",
                "play",
                card_slot=0,
                card_def_id="AntMan",
                lane=0,
            ),
            ActionRef(
                "play:0:1",
                "play",
                card_slot=0,
                card_def_id="AntMan",
                lane=1,
            ),
            ActionRef("end_turn", "end_turn"),
        ],
    )


class _FixedLanePolicy:
    def __init__(self, lane: int) -> None:
        self.lane = lane

    def act(self, observation, legal_actions):
        return next(
            action
            for action in legal_actions
            if action.type is ActionType.PLAY
            and action.location == self.lane
        )


def test_live_decision_advisor_records_executed_candidate_and_teacher() -> None:
    executed = _FixedLanePolicy(0)
    candidate = _FixedLanePolicy(1)
    teacher = _FixedLanePolicy(0)
    advisor = LiveDecisionAdvisor(
        candidate_policy=candidate,
        teacher_policy=teacher,
        executed_name="v7",
        candidate_name="stage-a",
        teacher_name="two-lane-teacher",
        metadata={"candidate_sha256": "abc"},
    )
    observation = _observation()
    legal = [
        action
        for action in actions_from_observation(observation)
        if action.type is ActionType.PLAY
    ]
    model_observation = observation_for_policy(
        observation,
        registry=default_registry(),
    )
    actual_action = executed.act(model_observation, legal)

    advice = advisor.advise(
        model_observation,
        legal,
        actual_action,
    )

    assert advice["executed"]["name"] == "v7"
    assert advice["candidate"]["action"]["location"] == 1
    assert advice["teacher"]["action"]["location"] == 0
    assert advice["metadata"]["candidate_sha256"] == "abc"
    assert len(advice["legal_candidates"]) >= 2


def test_control_center_serializes_shadow_advice_without_changing_action() -> None:
    before = _observation()
    ended = GameObservation(
        "ended",
        2,
        LivePhase.MATCH_ENDED,
        winner=0,
        cubes=2,
    )

    class Source:
        def observe(self):
            return ended

    class Executor:
        def __init__(self) -> None:
            self.actions = []

        def execute(self, action, observation):
            self.actions.append(action)
            return "submitted"

    class Pointer:
        def click(self, point, rect):
            return None

        def drag(self, start, end, rect):
            return None

    advisor = LiveDecisionAdvisor(
        candidate_policy=_FixedLanePolicy(1),
        teacher_policy=_FixedLanePolicy(0),
        executed_name="v7",
        candidate_name="stage-a",
        teacher_name="two-lane-teacher",
        metadata={"model_id": "spectrum-zoo-v7-il"},
    )
    executor = Executor()
    center = LiveControlCenter(
        source=Source(),
        pointer=Pointer(),
        policy=_FixedLanePolicy(0),
        decision_advisor=advisor,
        metadata={"model_id": "spectrum-zoo-v7-il"},
        sleep=lambda _seconds: None,
    )
    center.executor = executor

    result = center.play_until_end(before, max_decisions=2)

    assert result["ok"]
    assert executor.actions[0].location == 0
    assert result["log"][0]["advice"]["candidate"]["action"]["location"] == 1
    assert result["log"][0]["accepted"] is True
    assert result["metadata"]["model_id"] == "spectrum-zoo-v7-il"


def test_live_converter_prefers_legal_teacher_label(
    tmp_path: Path,
) -> None:
    state = {
        "turn": 2,
        "energy": 1,
        "max_energy": 2,
        "hand": [
            {
                "slot": 0,
                "def_id": "AntMan",
                "cost": 1,
                "power": 1,
                "entity_id": 10,
            }
        ],
        "board": [[[], [], []], [[], [], []]],
        "locations": [
            {"def_id": "Ruins"},
            {"def_id": "Wakanda"},
            {"def_id": "Nexus"},
        ],
    }
    actual = {
        "type": "play",
        "card_eid": 1,
        "card_def_id": "AntMan",
        "location": 0,
    }
    teacher = {
        "type": "play",
        "card_eid": 1,
        "card_def_id": "AntMan",
        "location": 1,
    }
    payload = {
        "ok": True,
        "reason": "match ended",
        "winner": 0,
        "cubes": 2,
        "log": [
            {
                "snapshot": "accepted",
                "turn": 2,
                "action": actual,
                "accepted": True,
                "state_advanced": True,
                "advice": {
                    "teacher": {"action": teacher},
                    "candidate": {"action": actual},
                },
                "before": state,
                "after": state,
                "board_events": [],
            },
        ],
    }
    path = tmp_path / "match-0001.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    dataset, report = convert_matches(
        [path],
        registry=default_registry(),
    )

    assert report["labels_teacher"] == 1
    assert int(dataset.actions[0]) == 1


def test_live_converter_excludes_accepted_action_without_state_change(
    tmp_path: Path,
) -> None:
    state = {
        "turn": 2,
        "energy": 1,
        "max_energy": 2,
        "hand": [
            {
                "slot": 0,
                "def_id": "AntMan",
                "cost": 1,
                "power": 1,
                "entity_id": 10,
            }
        ],
        "board": [[[], [], []], [[], [], []]],
        "locations": [
            {"def_id": "Ruins"},
            {"def_id": "Wakanda"},
            {"def_id": "Nexus"},
        ],
    }
    payload = {
        "ok": True,
        "reason": "match ended",
        "winner": 0,
        "cubes": 2,
        "log": [
            {
                "snapshot": "accepted-without-change",
                "turn": 2,
                "action": {
                    "type": "play",
                    "card_eid": 1,
                    "card_def_id": "AntMan",
                    "location": 0,
                },
                "accepted": True,
                "state_advanced": False,
                "before": state,
                "after": state,
                "board_events": [],
            },
            {
                "snapshot": "advanced",
                "turn": 2,
                "action": {
                    "type": "play",
                    "card_eid": 1,
                    "card_def_id": "AntMan",
                    "location": 1,
                },
                "accepted": True,
                "state_advanced": True,
                "before": state,
                "after": state,
                "board_events": [],
            },
        ],
    }
    path = tmp_path / "match-0001.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    _, report = convert_matches(
        [path],
        registry=default_registry(),
        label_source="actual",
    )

    assert report["accepted_without_state_advanced"] == 1
    assert report["samples"] == 1


def test_live_converter_does_not_fallback_when_teacher_label_is_illegal(
    tmp_path: Path,
) -> None:
    state = {
        "turn": 2,
        "energy": 1,
        "max_energy": 2,
        "hand": [
            {
                "slot": 0,
                "def_id": "AntMan",
                "cost": 1,
                "power": 1,
                "entity_id": 10,
            }
        ],
        "board": [[[], [], []], [[], [], []]],
        "locations": [
            {"def_id": "Ruins"},
            {"def_id": "Wakanda"},
            {"def_id": "Nexus"},
        ],
    }
    actual = {
        "type": "play",
        "card_eid": 1,
        "card_def_id": "AntMan",
        "location": 0,
    }
    illegal_teacher = {
        "type": "play",
        "card_eid": 2,
        "card_def_id": "AntMan",
        "location": 0,
    }
    legal_teacher = {
        "type": "play",
        "card_eid": 1,
        "card_def_id": "AntMan",
        "location": 1,
    }
    payload = {
        "ok": True,
        "reason": "match ended",
        "winner": 0,
        "cubes": 2,
        "log": [
            {
                "snapshot": "bad-teacher",
                "turn": 2,
                "action": actual,
                "accepted": True,
                "state_advanced": True,
                "advice": {
                    "teacher": {"action": illegal_teacher},
                    "candidate": {"action": actual},
                },
                "before": state,
                "after": state,
                "board_events": [],
            },
            {
                "snapshot": "good-teacher",
                "turn": 2,
                "action": actual,
                "accepted": True,
                "state_advanced": True,
                "advice": {
                    "teacher": {"action": legal_teacher},
                    "candidate": {"action": actual},
                },
                "before": state,
                "after": state,
                "board_events": [],
            },
        ],
    }
    path = tmp_path / "match-0001.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    dataset, report = convert_matches(
        [path],
        registry=default_registry(),
        label_source="teacher",
    )

    assert report["skipped_invalid_label"] == 1
    assert report["labels_teacher"] == 1
    assert len(dataset) == 1
    assert int(dataset.actions[0]) == 1


def test_bc_step_discards_illegal_labels_before_sampling() -> None:
    base = {
        key: value.detach().cpu().numpy().copy()
        for key, value in empty_batch().items()
    }
    arrays = {
        key: np.concatenate([value, value], axis=0)
        for key, value in base.items()
    }
    arrays["legal_mask"][:] = False
    arrays["legal_mask"][0, 0] = True
    dataset = SampleSet(
        arrays=arrays,
        actions=np.asarray([0, 1], dtype=np.int64),
        rewards=np.asarray([1.0, 1.0], dtype=np.float32),
        groups=np.asarray(["match-a", "match-a"], dtype=str),
    )
    model = SnapPolicy(
        ModelConfig(
            vocab_size=16,
            d_model=32,
            layers=1,
            heads=4,
        )
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    config = PPOConfig(
        bc_coef=0.2,
        bc_batch=2,
        device="cpu",
    )

    metrics = behaviour_clone_step(
        model,
        dataset,
        optimizer,
        rng=np.random.default_rng(0),
        config=config,
    )

    assert np.isfinite(metrics["bc_loss"])
    assert metrics["bc_samples"] == 1
    assert int(dataset.actions[0]) != END_TURN_INDEX


def test_bc_step_discards_snap_labels_when_snap_is_blocked() -> None:
    base = {
        key: value.detach().cpu().numpy().copy()
        for key, value in empty_batch().items()
    }
    arrays = {
        key: np.concatenate([value, value], axis=0)
        for key, value in base.items()
    }
    arrays["legal_mask"][:] = False
    arrays["legal_mask"][:, 0] = True
    arrays["legal_mask"][:, SNAP_INDEX] = True
    dataset = SampleSet(
        arrays=arrays,
        actions=np.asarray([SNAP_INDEX, 0], dtype=np.int64),
        rewards=np.asarray([1.0, 1.0], dtype=np.float32),
        groups=np.asarray(["match-a", "match-a"], dtype=str),
    )
    model = SnapPolicy(
        ModelConfig(
            vocab_size=16,
            d_model=32,
            layers=1,
            heads=4,
        )
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    metrics = behaviour_clone_step(
        model,
        dataset,
        optimizer,
        rng=np.random.default_rng(0),
        config=PPOConfig(
            bc_coef=0.2,
            bc_batch=2,
            block_snap=True,
            device="cpu",
        ),
    )

    assert np.isfinite(metrics["bc_loss"])
    assert metrics["bc_samples"] == 1
