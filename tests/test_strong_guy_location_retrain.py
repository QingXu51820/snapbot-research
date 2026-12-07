from __future__ import annotations

from pathlib import Path

from snapbot.agents import ComboAgent, GreedyAgent
from snapbot.catalog import CatalogStore
from snapbot.cards import Registry
from snapbot.knowledge.strategy_profiles import StrategyProfiles
from snapbot.live.deck_strategy import DeckStrategy
from snapbot.ml.model import SnapPolicy
from snapbot.ml.tensorizer import CANDIDATE_FEATURES, GLOBAL_FEATURES, TOKEN_FEATURES
from snapbot.types import Action


ROOT = Path(__file__).resolve().parents[1]


def _setup() -> tuple[Registry, StrategyProfiles, DeckStrategy]:
    snapshot = CatalogStore(ROOT / "data" / "catalog").load_current()
    assert snapshot is not None
    registry = Registry.from_snapshot(snapshot)
    profiles = StrategyProfiles.build(registry)
    strategy = DeckStrategy.load(ROOT / "runs" / "strong-guy.strategy.json")
    return registry, profiles, strategy


def _observation(
    locations: list[str],
    *,
    turn: int = 4,
    hand: list[dict] | None = None,
    lane_power: list[list[int]] | None = None,
) -> dict:
    return {
        "turn": turn,
        "total_turns": 6,
        "player": 0,
        "energy": 6,
        "max_energy": 6,
        "hand": hand or [],
        "hand_count": len(hand or []),
        "locations": [
            {
                "def_id": def_id,
                "revealed": True,
                "player1_power": lane_power[0][index]
                if lane_power
                else 0,
                "player2_power": lane_power[1][index]
                if lane_power
                else 0,
            }
            for index, def_id in enumerate(locations)
        ],
        "lane_power": lane_power or [[0, 0, 0], [0, 0, 0]],
        "board": [[[], [], []], [[], [], []]],
        "snaps_left": 1,
    }


def test_migrated_strong_guy_model_uses_current_feature_widths() -> None:
    model = SnapPolicy.load(ROOT / "runs" / "models" / "strong-guy" / "best.pt")

    assert model.token_proj.in_features == TOKEN_FEATURES
    assert model.global_proj.in_features == GLOBAL_FEATURES
    assert model.candidate_proj.in_features == CANDIDATE_FEATURES
    assert TOKEN_FEATURES == 58
    assert GLOBAL_FEATURES == 40
    assert CANDIDATE_FEATURES == 32


def test_strong_guy_strategy_avoids_brooklyn_on_turn_five() -> None:
    registry, _, strategy = _setup()
    observation = _observation(
        ["BrooklynBridge", "Ruins", "Ruins"],
        turn=5,
        hand=[{"eid": 1, "def_id": "BlueMarvel", "cost": 5, "power": 3}],
    )
    legal = [
        Action.play(1, lane, "BlueMarvel")
        for lane in range(3)
    ]

    action = strategy.adjust(
        observation,
        legal,
        legal[0],
        registry=registry,
    )

    assert action.location in {1, 2}


def test_strong_guy_strategy_targets_bifrost_destination_semantics() -> None:
    registry, _, strategy = _setup()
    hand = [{"eid": 1, "def_id": "Angela", "cost": 2, "power": 0}]
    legal = [
        Action.play(1, lane, "Angela")
        for lane in range(3)
    ]
    good = _observation(
        ["Bifrost", "KunLun", "Ruins"],
        hand=hand,
    )
    bad = _observation(
        ["Bifrost", "FiskTower", "Ruins"],
        hand=hand,
    )

    good_action = strategy.adjust(good, legal, legal[1], registry=registry)
    bad_action = strategy.adjust(bad, legal, legal[1], registry=registry)

    assert good_action.location == 0
    assert bad_action.location in {1, 2}


def test_vormir_favors_strong_guy_fodder_over_ongoing_core() -> None:
    registry, profiles, _ = _setup()
    observation = _observation(
        ["Vormir", "Ruins", "Ruins"],
        turn=2,
        hand=[
            {"eid": 1, "def_id": "SquirrelGirl", "cost": 1, "power": 2},
            {"eid": 2, "def_id": "BlueMarvel", "cost": 5, "power": 3},
        ],
    )
    legal = [
        Action.play(1, 0, "SquirrelGirl"),
        Action.play(2, 0, "BlueMarvel"),
    ]

    action = GreedyAgent(
        registry=registry,
        profiles=profiles,
    ).act(observation, legal)
    fodder = profiles.evaluate_play(
        "SquirrelGirl",
        "Vormir",
        observation,
        location_index=0,
    )
    core = profiles.evaluate_play(
        "BlueMarvel",
        "Vormir",
        observation,
        location_index=0,
    )

    assert action.card_def_id == "SquirrelGirl"
    assert fodder.compatibility > core.compatibility


def test_revised_base_location_tags_remove_mechanical_penalties() -> None:
    registry, _, strategy = _setup()
    assert strategy.location_strategy is not None
    plans = strategy.location_strategy.plans(registry)

    assert "fill_payoff" not in plans["ReedsLab"].tags
    assert "fill_payoff" not in plans["Clubhouse"].tags
    assert "fill_payoff" not in plans["SanctumInfinitum"].tags
    assert "destroy_hazard" not in plans["Vormir"].tags
    assert "destroy_hazard" not in plans["HotelInferno"].tags
    assert "positive_play" in plans["HotelInferno"].tags
    assert "card_advantage" not in plans["OrchisForge"].tags


def test_final_turn_planner_balances_two_lanes_over_raw_power() -> None:
    registry, _, strategy = _setup()
    observation = _observation(
        ["Ruins", "Ruins", "Ruins"],
        turn=6,
        hand=[
            {
                "eid": 1,
                "def_id": "SwordMaster",
                "cost": 3,
                "power": 7,
            },
            {
                "eid": 2,
                "def_id": "KaZar",
                "cost": 4,
                "power": 6,
            },
        ],
        lane_power=[[4, 5, 50], [10, 6, 30]],
    )
    observation["board"][0] = [
        [
            {"def_id": "MistyKnight", "power": 2},
            {"def_id": "Iceman", "power": 2},
            {"def_id": "AntMan", "power": 1},
            {"def_id": "Squirrel", "power": 1},
        ],
        [
            {"def_id": "Squirrel", "power": 1},
            {"def_id": "Squirrel", "power": 1},
            {"def_id": "MistyKnight", "power": 2},
            {"def_id": "Iceman", "power": 2},
        ],
        [],
    ]
    sword = Action.play(1, 0, "SwordMaster")
    kazar = Action.play(2, 2, "KaZar")

    selected = strategy.adjust(
        observation,
        [sword, kazar],
        sword,
        registry=registry,
    )

    assert selected.card_def_id == "KaZar"


def test_strategy_overrides_premature_greedy_retreat() -> None:
    registry, _, strategy = _setup()
    observation = _observation(
        ["Ruins", "Ruins", "Ruins"],
        turn=6,
        hand=[
            {
                "eid": 1,
                "def_id": "BlueMarvel",
                "cost": 5,
                "power": 3,
            }
        ],
        lane_power=[[10, 10, 20], [20, 20, 0]],
    )
    observation["opponent_snaps"] = 1
    observation["stake"] = 4
    play = Action.play(1, 0, "BlueMarvel")

    selected = ComboAgent(
        strategy,
        registry=registry,
    ).act(
        observation,
        [play, Action.retreat()],
    )

    assert selected.type.value == "play"


def test_strategy_still_retreats_at_large_deficit() -> None:
    registry, _, strategy = _setup()
    observation = _observation(
        ["Ruins", "Ruins", "Ruins"],
        turn=6,
        hand=[],
        lane_power=[[0, 0, 20], [20, 20, 0]],
    )
    observation["opponent_snaps"] = 1
    observation["stake"] = 4

    selected = strategy.adjust(
        observation,
        [Action.end_turn(), Action.retreat()],
        Action.retreat(),
        registry=registry,
    )

    assert selected.type.value == "retreat"


def test_bar_with_no_name_rejects_positive_power_while_already_lowest() -> None:
    registry, _, strategy = _setup()
    observation = _observation(
        ["BarWithNoName", "Ruins", "Ruins"],
        turn=4,
        hand=[
            {
                "eid": 1,
                "def_id": "StrongGuy",
                "cost": 3,
                "power": 3,
            }
        ],
        lane_power=[[1, 0, 0], [0, 0, 0]],
    )
    observation["locations"][0]["player1_power"] = 1
    observation["locations"][0]["player2_power"] = 0
    observation["board"][0][0] = [
        {"def_id": "ZombieHorde", "power": 1}
    ]
    legal = [
        Action.play(1, lane, "StrongGuy")
        for lane in range(3)
    ]
    assert (
        strategy.location_strategy is not None
        and not strategy.location_strategy.evaluate_lane(
            observation,
            legal[0],
            registry=registry,
        ).ability_safe
    )

    selected = strategy.adjust(
        observation,
        legal,
        legal[0],
        registry=registry,
    )

    assert selected.location != 0
