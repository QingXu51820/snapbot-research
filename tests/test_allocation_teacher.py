from __future__ import annotations

from pathlib import Path

from snapbot.agents import GreedyAgent
from snapbot.cards import Registry
from snapbot.catalog import CatalogStore
from snapbot.knowledge.strategy_profiles import StrategyProfiles
from snapbot.types import Action


ROOT = Path(__file__).resolve().parents[1]


def _registry() -> tuple[Registry, StrategyProfiles]:
    snapshot = CatalogStore(ROOT / "data" / "catalog").load_current()
    assert snapshot is not None
    registry = Registry.from_snapshot(snapshot)
    return registry, StrategyProfiles.build(registry)


def test_allocation_teacher_prefers_flipping_second_lane_to_overkill() -> None:
    registry, profiles = _registry()
    observation = {
        "turn": 6,
        "player": 0,
        "energy": 6,
        "max_energy": 6,
        "hand": [
            {"eid": 1, "def_id": "Hulk", "cost": 6, "power": 12}
        ],
        "hand_count": 1,
        "locations": [
            {"def_id": "Ruins", "revealed": True},
            {"def_id": "Ruins", "revealed": True},
            {"def_id": "Ruins", "revealed": True},
        ],
        "lane_power": [[10, 5, 1], [0, 0, 0]],
        "board": [[[], [], []], [[], [], []]],
        "snaps_left": 1,
    }
    legal = [
        Action.play(1, 0, "Hulk"),
        Action.play(1, 1, "Hulk"),
    ]

    baseline = GreedyAgent(
        registry=registry,
        profiles=profiles,
    ).act(observation, legal)
    teacher = GreedyAgent(
        registry=registry,
        profiles=profiles,
        allocation_weight=1.0,
    ).act(observation, legal)

    assert teacher.location == 1  # less overkill among two winning lanes
