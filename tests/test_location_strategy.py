from pathlib import Path

import pytest

from snapbot.catalog import CatalogStore
from snapbot.cards import default_registry
from snapbot.cards.registry import Registry
from snapbot.live.deck_strategy import BASE_GAME_STRATEGY_PATH, DeckStrategy
from snapbot.live.location_strategy import LocationStrategy, build_location_plans
from snapbot.types import Action


def _strategy() -> DeckStrategy:
    path = (
        Path(__file__).resolve().parent.parent
        / "runs"
        / "strong-guy.strategy.json"
    )
    return DeckStrategy.load(path)


def _observation(
    *,
    locations: list[str],
    board: list[list[list[dict]]],
    turn: int = 5,
) -> dict:
    lane_power = [
        [sum(int(card.get("power", 0)) for card in lane) for lane in side]
        for side in board
    ]
    return {
        "turn": turn,
        "player": 0,
        "energy": 6,
        "hand": [
            {
                "eid": 1,
                "def_id": "Hulk",
                "cost": 6,
                "power": 12,
            }
        ],
        "board": board,
        "lane_power": lane_power,
        "locations": [
            {
                "def_id": def_id,
                "player1_power": lane_power[0][lane],
                "player2_power": lane_power[1][lane],
            }
            for lane, def_id in enumerate(locations)
        ],
        "history": [],
    }


def test_base_strategy_builds_a_plan_for_every_catalog_location() -> None:
    registry = default_registry()

    plans = build_location_plans(registry)

    assert len(registry.locations) == 205
    assert set(plans) == {
        location.def_id for location in registry.locations.values()
    }
    assert all(plan.tags for plan in plans.values())
    assert "fill_payoff" in plans["Raft"].tags
    assert "fill_zero_six" in plans["Raft"].tags
    assert "fill_payoff" in plans["WhiteHotRoom"].tags
    assert "fill_max_energy" in plans["WhiteHotRoom"].tags
    assert "energy_if_full" in plans["ReedsLab"].tags
    assert "keep_empty" in plans["Superflow"].tags
    assert "single_card" in plans["Atlantis"].tags
    assert "max_one_card" in plans["RicketyBridge"].tags
    assert "ability_disabled" in plans["DeepSpace"].tags
    assert "switch_hazard" in plans["OscorpTower"].tags
    assert "positive_end_turn" in plans["MuirIsland"].tags
    assert "more_cards_wins" in plans["Mojoworld"].tags
    assert "least_power_wins" in plans["BarWithNoName"].tags


def test_location_strategy_uses_declared_card_keywords() -> None:
    snapshot = CatalogStore(
        Path(__file__).resolve().parent.parent / "data" / "catalog"
    ).load_current()
    assert snapshot is not None
    registry = Registry.from_snapshot(snapshot)
    board = [[[], [], []], [[], [], []]]

    red_observation = _observation(
        locations=["Ruins", "Ruins", "Ruins"], board=board
    )
    red_observation["hand"] = [
        {"eid": 1, "def_id": "RedOnslaught", "cost": 6, "power": 9}
    ]
    red = LocationStrategy._card_state(
        red_observation,
        Action.play(1, 0, "RedOnslaught"),
        registry,
    )
    assert red["ongoing"]
    assert not red["on_reveal"]

    nova_observation = _observation(
        locations=["Ruins", "Ruins", "Ruins"], board=board
    )
    nova_observation["hand"] = [
        {"eid": 1, "def_id": "ZombieNova", "cost": 2, "power": 0}
    ]
    nova = LocationStrategy._card_state(
        nova_observation,
        Action.play(1, 0, "ZombieNova"),
        registry,
    )
    assert nova["on_reveal"]
    assert not nova["ongoing"]


def test_rickety_bridge_waits_until_the_final_turn() -> None:
    strategy = _strategy().location_strategy
    assert strategy is not None
    empty = _observation(
        locations=["RicketyBridge", "Ruins", "Ruins"],
        board=[[[], [], []], [[], [], []]],
    )
    occupied = _observation(
        locations=["RicketyBridge", "Ruins", "Ruins"],
        board=[
            [[{"def_id": "Iceman", "power": 2}], [], []],
            [[], [], []],
        ],
    )
    final_turn = _observation(
        locations=["RicketyBridge", "Ruins", "Ruins"],
        board=[
            [[{"def_id": "Iceman", "power": 2}], [], []],
            [[], [], []],
        ],
        turn=6,
    )
    final_turn["total_turns"] = 6
    final_empty = _observation(
        locations=["RicketyBridge", "Ruins", "Ruins"],
        board=[[[], [], []], [[], [], []]],
        turn=6,
    )
    final_empty["total_turns"] = 6
    play = Action.play(1, 0, "Hulk")

    assert not strategy.evaluate_lane(
        empty,
        play,
        registry=default_registry(),
    ).ability_safe
    assert not strategy.evaluate_lane(
        occupied,
        play,
        registry=default_registry(),
    ).ability_safe
    assert not strategy.evaluate_lane(
        final_turn,
        play,
        registry=default_registry(),
    ).ability_safe
    assert strategy.evaluate_lane(
        final_empty,
        play,
        registry=default_registry(),
    ).ability_safe


def test_squirrel_girl_does_not_generate_into_rickety_bridge() -> None:
    strategy = _strategy().location_strategy
    assert strategy is not None
    observation = _observation(
        locations=["RicketyBridge", "Krakoa", "Ruins"],
        board=[[[], [], []], [[], [], []]],
        turn=6,
    )
    observation["total_turns"] = 6
    observation["hand"] = [
        {
            "eid": 1,
            "def_id": "SquirrelGirl",
            "cost": 1,
            "power": 2,
        }
    ]
    elsewhere = Action.play(1, 1, "SquirrelGirl")
    on_rickety = Action.play(1, 0, "SquirrelGirl")

    assert not strategy.evaluate_lane(
        observation,
        elsewhere,
        registry=default_registry(),
    ).ability_safe
    assert strategy.evaluate_lane(
        observation,
        on_rickety,
        registry=default_registry(),
    ).ability_safe

@pytest.mark.parametrize("location_id", ["Raft", "WhiteHotRoom"])
def test_fill_payoff_location_takes_the_fourth_card(
    location_id: str,
) -> None:
    board = [
        [
            [
                {"def_id": "MistyKnight", "power": 2},
                {"def_id": "MistyKnight", "power": 2},
                {"def_id": "MistyKnight", "power": 2},
            ],
            [],
            [],
        ],
        [[], [], []],
    ]
    observation = _observation(
        locations=[location_id, "Ruins", "Ruins"],
        board=board,
    )
    fill = Action.play(1, 0, "Hulk")
    left = Action.play(1, 1, "Hulk")
    right = Action.play(1, 2, "Hulk")

    chosen = _strategy().adjust(
        observation,
        [fill, left, right],
        left,
        registry=default_registry(),
    )

    assert chosen == fill


def test_first_fill_reward_is_not_taken_after_the_opponent_filled_first() -> None:
    board = [
        [
            [
                {"def_id": "MistyKnight", "power": 2},
                {"def_id": "MistyKnight", "power": 2},
                {"def_id": "MistyKnight", "power": 2},
            ],
            [],
            [],
        ],
        [
            [
                {"def_id": "Hulk", "power": 12},
                {"def_id": "Hulk", "power": 12},
                {"def_id": "Hulk", "power": 12},
                {"def_id": "Hulk", "power": 12},
            ],
            [],
            [],
        ],
    ]
    observation = _observation(
        locations=["Raft", "Ruins", "Ruins"],
        board=board,
    )
    observation["turn_start_lane_counts"] = [[3, 0, 0], [4, 0, 0]]
    contested_fill = Action.play(1, 0, "Hulk")
    plain_lane = Action.play(1, 1, "Hulk")

    chosen = DeckStrategy.load(BASE_GAME_STRATEGY_PATH).adjust(
        observation,
        [contested_fill, plain_lane],
        plain_lane,
        registry=default_registry(),
    )

    assert chosen == plain_lane


def test_first_fill_reward_remains_available_for_a_same_turn_tie() -> None:
    board = [
        [
            [
                {"def_id": "MistyKnight", "power": 2},
                {"def_id": "MistyKnight", "power": 2},
                {"def_id": "MistyKnight", "power": 2},
            ],
            [],
            [],
        ],
        [
            [
                {"def_id": "Hulk", "power": 12},
                {"def_id": "Hulk", "power": 12},
                {"def_id": "Hulk", "power": 12},
            ],
            [],
            [],
        ],
    ]
    observation = _observation(
        locations=["Raft", "Ruins", "Ruins"],
        board=board,
    )
    observation["turn_start_lane_counts"] = [[3, 0, 0], [3, 0, 0]]
    contested_fill = Action.play(1, 0, "Hulk")
    plain_lane = Action.play(1, 1, "Hulk")

    chosen = DeckStrategy.load(BASE_GAME_STRATEGY_PATH).adjust(
        observation,
        [contested_fill, plain_lane],
        plain_lane,
        registry=default_registry(),
    )

    assert chosen == contested_fill


def test_superflow_stays_empty_when_another_lane_is_available() -> None:
    board = [[[], [], []], [[], [], []]]
    observation = _observation(
        locations=["Superflow", "Ruins", "Ruins"],
        board=board,
    )
    superflow = Action.play(1, 0, "Hulk")
    ruins = Action.play(1, 1, "Hulk")
    other = Action.play(1, 2, "Hulk")

    chosen = _strategy().adjust(
        observation,
        [superflow, ruins, other],
        superflow,
        registry=default_registry(),
    )

    assert chosen == ruins


def test_atlantis_keeps_the_existing_card_alone() -> None:
    board = [
        [
            [{"def_id": "MistyKnight", "power": 2}],
            [],
            [],
        ],
        [[], [], []],
    ]
    observation = _observation(
        locations=["Atlantis", "Ruins", "Ruins"],
        board=board,
    )
    atlantis = Action.play(1, 0, "Hulk")
    ruins = Action.play(1, 1, "Hulk")
    other = Action.play(1, 2, "Hulk")

    chosen = _strategy().adjust(
        observation,
        [atlantis, ruins, other],
        atlantis,
        registry=default_registry(),
    )

    assert chosen == ruins


def test_squirrel_girl_generates_into_panoptichron_from_another_lane() -> None:
    board = [[[], [], []], [[], [], []]]
    observation = _observation(
        locations=["Panoptichron", "Ruins", "Ruins"],
        board=board,
    )
    observation["hand"] = [
        {
            "eid": 1,
            "def_id": "SquirrelGirl",
            "cost": 1,
            "power": 2,
        }
    ]
    actions = [
        Action.play(1, lane, "SquirrelGirl")
        for lane in range(3)
    ]

    chosen = _strategy().adjust(
        observation,
        actions,
        actions[0],
        registry=default_registry(),
    )

    assert chosen.location != 0


def test_muir_island_gets_a_card_before_a_plain_lane() -> None:
    board = [[[], [], []], [[], [], []]]
    observation = _observation(
        locations=["MuirIsland", "Ruins", "Ruins"],
        board=board,
    )
    muir = Action.play(1, 0, "Hulk")
    ruins = Action.play(1, 1, "Hulk")
    other = Action.play(1, 2, "Hulk")

    chosen = _strategy().adjust(
        observation,
        [muir, ruins, other],
        ruins,
        registry=default_registry(),
    )

    assert chosen == muir


def test_ability_card_avoids_card_text_disabled_location_without_a_deck_rule() -> None:
    board = [[[], [], []], [[], [], []]]
    observation = _observation(
        locations=["DeepSpace", "Ruins", "Ruins"],
        board=board,
    )
    observation["hand"] = [
        {
            "eid": 2,
            "def_id": "DoctorStrange",
            "cost": 5,
            "power": 5,
        }
    ]
    disabled = Action.play(2, 0, "DoctorStrange")
    enabled = Action.play(2, 1, "DoctorStrange")
    other = Action.play(2, 2, "DoctorStrange")

    chosen = _strategy().adjust(
        observation,
        [disabled, enabled, other],
        disabled,
        registry=default_registry(),
    )

    assert chosen == enabled


def test_mr_fantastic_does_not_pollute_bar_with_no_name_when_tied() -> None:
    board = [[[], [], []], [[], [], []]]
    observation = _observation(
        locations=["NewYork", "BarWithNoName", "XMansion"],
        board=board,
    )
    observation["hand"] = [
        {"eid": 1, "def_id": "MrFantastic", "cost": 3, "power": 1},
        {"eid": 2, "def_id": "SquirrelGirl", "cost": 1, "power": 2},
    ]
    strategy = _strategy()
    mr_fantastic = [
        Action.play(1, lane, "MrFantastic")
        for lane in range(3)
    ]
    assert not any(
        strategy.location_strategy.evaluate_lane(
            observation,
            action,
            registry=default_registry(),
        ).ability_safe
        for action in mr_fantastic
    )
    squirrel_girl = [
        Action.play(2, lane, "SquirrelGirl")
        for lane in range(3)
    ]

    chosen = strategy.adjust(
        observation,
        mr_fantastic + squirrel_girl,
        Action.play(1, 1, "MrFantastic"),
        registry=default_registry(),
    )

    assert chosen.card_def_id == "SquirrelGirl"
