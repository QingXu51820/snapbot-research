import json
from pathlib import Path

import numpy as np

from snapbot.cards import default_registry
from snapbot.ml.actions import END_TURN_INDEX
from tools.live_matches_to_dataset import convert_matches


def test_live_match_converter_filters_invalid_and_premature_end_turn(
    tmp_path: Path,
) -> None:
    path = tmp_path / "match-0001.json"
    state = {
        "turn": 2,
        "energy": 1,
        "max_energy": 2,
        "hand": [
            {
                "slot": 0,
                "def_id": "SquirrelGirl",
                "cost": 1,
                "power": 2,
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
        "decisions": 3,
        "winner": 0,
        "cubes": 4,
        "log": [
            {
                "snapshot": "valid",
                "turn": 2,
                "action": {
                    "type": "play",
                    "card_eid": 1,
                    "card_def_id": "SquirrelGirl",
                    "location": 0,
                },
                "detail": "staged",
                "before": state,
                "after": state,
                "board_events": [],
            },
            {
                "snapshot": "valid",
                "turn": 2,
                "action": {
                    "type": "play",
                    "card_eid": 1,
                    "card_def_id": "SquirrelGirl",
                    "location": 1,
                },
                "detail": "staged",
                "before": state,
                "after": state,
                "board_events": [],
            },
            {
                "snapshot": "rejected",
                "turn": 2,
                "action": {
                    "type": "play",
                    "card_eid": 1,
                    "card_def_id": "SquirrelGirl",
                    "location": 1,
                },
                "detail": "action rejected: StageCard rejected",
                "before": state,
                "after": state,
                "board_events": [],
            },
            {
                "snapshot": "premature-end",
                "turn": 2,
                "action": {"type": "end_turn"},
                "detail": "submitted end turn",
                "before": state,
                "after": state,
                "board_events": [],
            },
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")

    dataset, report = convert_matches(
        [path],
        registry=default_registry(),
    )

    assert report["samples"] == 1
    assert report["skipped_duplicate_snapshot"] == 1
    assert report["skipped_invalid_label"] == 1
    assert report["rejected"] == 1
    assert len(dataset) == 1
    assert int(dataset.actions[0]) != END_TURN_INDEX
    assert np.isclose(float(dataset.rewards[0]), 4.0)


def test_live_match_converter_can_select_one_model_history(
    tmp_path: Path,
) -> None:
    state = {
        "turn": 2,
        "energy": 1,
        "max_energy": 2,
        "hand": [
            {
                "slot": 0,
                "def_id": "SquirrelGirl",
                "cost": 1,
                "power": 2,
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
    action = {
        "type": "play",
        "card_eid": 1,
        "card_def_id": "SquirrelGirl",
        "location": 0,
    }

    def write_match(index: int, model_id: str) -> Path:
        path = tmp_path / f"match-{index:04d}.json"
        path.write_text(
            json.dumps(
                {
                    "metadata": {"model_id": model_id},
                    "ok": True,
                    "winner": 0,
                    "cubes": 2,
                    "log": [
                        {
                            "snapshot": f"{model_id}-{index}",
                            "turn": 2,
                            "action": action,
                            "before": state,
                            "after": state,
                            "board_events": [],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        return path

    strong = write_match(1, "strong-guy")
    other = write_match(2, "anti-polar-magneto")

    dataset, report = convert_matches(
        [strong, other],
        registry=default_registry(),
        model_id="strong-guy",
        label_source="actual",
    )

    assert report["files"] == 2
    assert report["skipped_other_model"] == 1
    assert report["terminal_matches"] == 1
    assert report["samples"] == 1
    assert len(dataset) == 1
