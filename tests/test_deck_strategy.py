import json
from pathlib import Path

import pytest

from snapbot.agent.config import DeckConfig
from snapbot.agents import ComboAgent
from snapbot.catalog import CatalogStore
from snapbot.cards import default_registry
from snapbot.cards.registry import Registry
from snapbot.live.deck_strategy import DeckStrategy
from snapbot.live.location_strategy import build_location_plans
from snapbot.types import Action, ActionType


def _observation(
    *,
    turn: int = 4,
    hand: list[str] | None = None,
    board: list[list[list[dict]]] | None = None,
) -> dict:
    hand = hand or ["Killmonger", "Demon"]
    board = board or [[[], [], []], [[], [], []]]
    return {
        "turn": turn,
        "hand": [
            {
                "eid": index + 1,
                "def_id": def_id,
                "cost": 1,
                "power": 1,
            }
            for index, def_id in enumerate(hand)
        ],
        "board": board,
        "lane_power": [[0, 0, 0], [0, 0, 0]],
    }


def _active_registry() -> Registry:
    root = Path(__file__).resolve().parent.parent
    snapshot = CatalogStore(root / "data" / "catalog").load_current()
    return Registry.from_snapshot(snapshot) if snapshot is not None else default_registry()


def _strong_guy_discard_observation(
    *,
    turn: int,
    total_turns: int,
) -> dict:
    observation = _observation(
        turn=turn,
        hand=["Blade", "SwordMaster", "AntMan"],
        board=[
            [
                [{"eid": 20, "def_id": "Sunspot", "power": 5}],
                [{"eid": 21, "def_id": "Angela", "power": 4}],
                [{"eid": 22, "def_id": "KaZar", "power": 6}],
            ],
            [[], [], []],
        ],
    )
    observation["total_turns"] = total_turns
    observation["energy"] = turn
    observation["hand"] = [
        {"eid": 1, "def_id": "Blade", "cost": 1, "power": 3},
        {"eid": 2, "def_id": "SwordMaster", "cost": 2, "power": 6},
        {"eid": 3, "def_id": "AntMan", "cost": 1, "power": 1},
    ]
    return observation


def test_fixed_deck_strategy_loads_discard_and_placement_rules() -> None:
    path = (
        Path(__file__).resolve().parent.parent
        / "runs"
        / "fixed-deck.strategy.json"
    )

    strategy = DeckStrategy.load(path)

    assert strategy.discard_rules["Blade"]["position"] == "rightmost"
    assert strategy.discard_rules["Blade"]["allow_for_body"] is True
    assert strategy.placement_rules["max_stack_advantage"] == 1


def test_current_deck_code_and_combo_strategy_load() -> None:
    root = Path(__file__).resolve().parent.parent / "runs"

    deck = DeckConfig.load(root / "current-deck.json")
    strategy = DeckStrategy.load(root / "current-deck.strategy.json")

    assert deck.card_def_ids == (
        "Sunspot",
        "AntMan",
        "AmericaChavez",
        "Iceman",
        "SquirrelGirl",
        "Blade",
        "Angela",
        "Bishop",
        "StrongGuy",
        "SwordMaster",
        "KaZar",
        "BlueMarvel",
    )
    assert deck.model_id == "strong-guy"
    assert strategy.deck_id == deck.model_id
    assert ("SwordMaster", "Blade") in strategy.ordering_pairs
    assert strategy.combo_notes


def test_deck_strategy_inherits_base_game_rules(tmp_path: Path) -> None:
    path = tmp_path / "deploy.strategy.json"
    path.write_text(
        json.dumps(
            {
                "deck_id": "deploy",
                "priority_cards": ["Spectrum"],
            }
        ),
        encoding="utf-8",
    )

    strategy = DeckStrategy.load(path)

    assert strategy.retreat_rules["min_turn"] == 6
    assert strategy.snap_rules["min_winning_lanes"] == 2
    assert strategy.lane_occupancy_rules["avoid_filling_before_turn"] == 6
    assert strategy.placement_rules["prefer_losing"] is True
    assert strategy.game_rules["avoid_disabled_card_text"] is True
    assert strategy.allocation_rules["mode"] == "win_two_lanes"
    assert strategy.priority_cards == ("Spectrum",)


def test_base_allocation_rule_flips_second_lane_instead_of_overkilling(
    tmp_path: Path,
) -> None:
    path = tmp_path / "deploy.strategy.json"
    path.write_text(
        json.dumps({"deck_id": "deploy"}),
        encoding="utf-8",
    )
    strategy = DeckStrategy.load(path)
    observation = {
        "turn": 6,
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
        "board": [[[], [], []], [[], [], []]],
        "lane_power": [[20, 5, 0], [0, 8, 2]],
        "locations": [
            {
                "def_id": "Ruins",
                "revealed": True,
                "player1_power": 20,
                "player2_power": 0,
            },
            {
                "def_id": "Ruins",
                "revealed": True,
                "player1_power": 5,
                "player2_power": 8,
            },
            {
                "def_id": "Ruins",
                "revealed": True,
                "player1_power": 0,
                "player2_power": 2,
            },
        ],
    }
    legal = [
        Action.play(1, location, "Hulk")
        for location in range(3)
    ]

    adjusted = strategy.adjust(
        observation,
        legal,
        legal[0],
        registry=default_registry(),
    )

    assert adjusted.location == 2


def test_deck_strategy_deep_overrides_base_game_rules(
    tmp_path: Path,
) -> None:
    path = tmp_path / "deploy.strategy.json"
    path.write_text(
        json.dumps(
            {
                "deck_id": "deploy",
                "retreat_rules": {"min_turn": 6},
                "placement_rules": {
                    "max_stack_advantage": 2,
                },
            }
        ),
        encoding="utf-8",
    )

    strategy = DeckStrategy.load(path)

    assert strategy.retreat_rules["min_turn"] == 6
    assert strategy.retreat_rules["losing_lanes"] == 2
    assert strategy.placement_rules["max_stack_advantage"] == 2
    assert strategy.placement_rules["prefer_losing"] is True


def test_zabu_front_row_deck_and_combo_strategy_load() -> None:
    root = Path(__file__).resolve().parent.parent / "runs"

    deck = DeckConfig.load(root / "zabu-front-row.deck.json")
    strategy = DeckStrategy.load(root / "zabu-front-row.strategy.json")

    assert deck.card_def_ids == (
        "Zabu",
        "CaptainBritain",
        "DraxAvatarOfLife",
        "Warlock",
        "ArthurPendragon",
        "EnSabahNur",
        "Doom2099",
        "Jocasta",
        "IronLad",
        "CosmicGhostRider",
        "DrDoom",
        "AntiPolarMagneto",
    )
    assert deck.model_id == "zabu-front-row-v1"
    assert strategy.deck_id == deck.model_id
    assert set(strategy.card_combo_rules or {}) == set(deck.card_def_ids)


def test_strong_guy_deck_and_strategy_load() -> None:
    root = Path(__file__).resolve().parent.parent / "runs"

    deck = DeckConfig.load(root / "strong-guy.deck.json")
    strategy = DeckStrategy.load(root / "strong-guy.strategy.json")

    assert deck.name == "Strong Guy"
    assert deck.card_def_ids == (
        "Sunspot",
        "AntMan",
        "AmericaChavez",
        "Iceman",
        "SquirrelGirl",
        "Blade",
        "Angela",
        "Bishop",
        "StrongGuy",
        "SwordMaster",
        "KaZar",
        "BlueMarvel",
    )
    assert deck.model_id == "strong-guy"
    assert strategy.deck_id == "strong-guy"
    assert set(strategy.card_combo_rules or {}) == set(deck.card_def_ids)
    assert {"SwordMaster", "Blade"}.issubset(
        strategy.priority_on_turns[6]
    )
    assert strategy.discard_rules["Blade"]["only_on_final_turn"] is True
    assert (
        strategy.discard_rules["SwordMaster"]["only_on_final_turn"]
        is True
    )
    assert strategy.allocation_rules["margin_scale"] == 3.0
    assert strategy.allocation_rules["overkill_coefficient"] == 2.0


def test_strong_guy_strategy_plays_sword_master_before_blade() -> None:
    root = Path(__file__).resolve().parent.parent / "runs"
    strategy = DeckStrategy.load(root / "strong-guy.strategy.json")
    observation = {
        "turn": 6,
        "energy": 4,
        "hand": [
            {"eid": 1, "def_id": "SwordMaster", "cost": 3, "power": 7},
            {"eid": 2, "def_id": "Blade", "cost": 1, "power": 3},
        ],
        "board": [
            [[{"eid": 20, "def_id": "StrongGuy", "power": 9}], [], []],
            [[], [], []],
        ],
        "lane_power": [[0, 0, 0], [0, 0, 0]],
        "locations": [
            {"def_id": "Ruins"},
            {"def_id": "Wakanda"},
            {"def_id": "Nexus"},
        ],
    }
    sword_master = Action.play(1, 0, "SwordMaster")
    blade = Action.play(2, 0, "Blade")

    chosen = strategy.adjust(
        observation,
        [blade, sword_master],
        blade,
        registry=default_registry(),
    )

    assert chosen == sword_master


def test_strong_guy_plays_hand_copy_before_discards_for_final_power() -> None:
    root = Path(__file__).resolve().parent.parent / "runs"
    strategy = DeckStrategy.load(root / "strong-guy.strategy.json")
    observation = {
        "turn": 6,
        "total_turns": 6,
        "player": 0,
        "energy": 6,
        "hand": [
            {"eid": 1, "def_id": "Blade", "cost": 1, "power": 3},
            {"eid": 2, "def_id": "SwordMaster", "cost": 3, "power": 7},
            {"eid": 3, "def_id": "StrongGuy", "cost": 3, "power": 3},
        ],
        "board": [
            [
                [{"eid": 20, "def_id": "Sunspot", "power": 6}],
                [{"eid": 21, "def_id": "Angela", "power": 4}],
                [{"eid": 22, "def_id": "KaZar", "power": 6}],
            ],
            [[], [], []],
        ],
        "lane_power": [[6, 4, 6], [0, 0, 0]],
        "locations": [
            {"def_id": "Ruins"},
            {"def_id": "Ruins"},
            {"def_id": "Ruins"},
        ],
    }
    blade = Action.play(1, 0, "Blade")
    sword_master = Action.play(2, 1, "SwordMaster")
    strong_guy = Action.play(3, 0, "StrongGuy")

    chosen = strategy.adjust(
        observation,
        [blade, sword_master, strong_guy, Action.end_turn()],
        sword_master,
        registry=default_registry(),
    )

    assert chosen.card_def_id == "StrongGuy"


def test_strong_guy_does_not_win_power_evaluation_if_bonus_is_unreachable() -> None:
    root = Path(__file__).resolve().parent.parent / "runs"
    strategy = DeckStrategy.load(root / "strong-guy.strategy.json")
    observation = {
        "turn": 6,
        "total_turns": 6,
        "player": 0,
        "energy": 3,
        "hand": [
            {"eid": 1, "def_id": "Blade", "cost": 1, "power": 3},
            {"eid": 2, "def_id": "SwordMaster", "cost": 3, "power": 7},
            {"eid": 3, "def_id": "StrongGuy", "cost": 3, "power": 3},
        ],
        "board": [[[], [], []], [[], [], []]],
        "lane_power": [[0, 0, 0], [0, 0, 0]],
        "locations": [
            {"def_id": "Ruins"},
            {"def_id": "Ruins"},
            {"def_id": "Ruins"},
        ],
    }
    blade = Action.play(1, 0, "Blade")
    sword_master = Action.play(2, 1, "SwordMaster")
    strong_guy = Action.play(3, 2, "StrongGuy")

    chosen = strategy.adjust(
        observation,
        [blade, sword_master, strong_guy, Action.end_turn()],
        strong_guy,
        registry=default_registry(),
    )

    assert chosen.card_def_id == "SwordMaster"


def test_strong_guy_fills_lane_with_ant_man_when_power_is_higher() -> None:
    root = Path(__file__).resolve().parent.parent / "runs"
    strategy = DeckStrategy.load(root / "strong-guy.strategy.json")
    observation = {
        "turn": 7,
        "total_turns": 7,
        "player": 0,
        "energy": 4,
        "hand": [
            {"eid": 1, "def_id": "AntMan", "cost": 1, "power": 1},
            {"eid": 2, "def_id": "AmericaChavez", "cost": 1, "power": 2},
        ],
        "board": [
            [
                [
                    {"eid": 20, "def_id": "Iceman", "power": 3},
                    {"eid": 21, "def_id": "BlueMarvel", "power": 3},
                    {"eid": 22, "def_id": "Squirrel", "power": 2},
                ],
                [
                    {"eid": 23, "def_id": "Angela", "power": 4},
                    {"eid": 24, "def_id": "Bishop", "power": 4},
                    {"eid": 25, "def_id": "StrongGuy", "power": 9},
                    {"eid": 26, "def_id": "Squirrel", "power": 2},
                ],
                [
                    {"eid": 27, "def_id": "KaZar", "power": 6},
                    {"eid": 28, "def_id": "SquirrelGirl", "power": 3},
                    {"eid": 29, "def_id": "Magik", "power": 5},
                    {"eid": 30, "def_id": "Blade", "power": 3},
                ],
            ],
            [[], [], []],
        ],
        "lane_power": [[7, 19, 17], [10, 22, 11]],
        "locations": [
            {
                "def_id": "Limbo",
                "player1_power": 7,
                "player2_power": 10,
            },
            {
                "def_id": "DreamDimension",
                "player1_power": 19,
                "player2_power": 22,
            },
            {
                "def_id": "DailyBugle",
                "player1_power": 17,
                "player2_power": 11,
            },
        ],
    }
    ant_man = Action.play(1, 0, "AntMan")
    america_chavez = Action.play(2, 0, "AmericaChavez")

    chosen = strategy.adjust(
        observation,
        [ant_man, america_chavez, Action.end_turn()],
        america_chavez,
        registry=default_registry(),
    )

    assert chosen == ant_man


def test_strong_guy_does_not_fill_unwinnable_lane_for_ant_man_bonus() -> None:
    root = Path(__file__).resolve().parent.parent / "runs"
    strategy = DeckStrategy.load(root / "strong-guy.strategy.json")
    observation = {
        "turn": 6,
        "total_turns": 6,
        "player": 0,
        "energy": 6,
        "hand": [
            {"eid": 1, "def_id": "Bishop", "cost": 3, "power": 2},
        ],
        "board": [
            [
                [
                    {"eid": 20, "def_id": "Iceman", "power": 3},
                    {"eid": 21, "def_id": "Squirrel", "power": 2},
                    {"eid": 22, "def_id": "AntMan", "power": 2},
                ],
                [
                    {"eid": 23, "def_id": "SquirrelGirl", "power": 3},
                    {"eid": 24, "def_id": "StrongGuy", "power": 10},
                    {"eid": 25, "def_id": "Angela", "power": 3},
                    {"eid": 26, "def_id": "Blade", "power": 4},
                ],
                [
                    {"eid": 27, "def_id": "Sunspot", "power": 1},
                    {"eid": 28, "def_id": "Squirrel", "power": 0},
                    {"eid": 29, "def_id": "KaZar", "power": 4},
                ],
            ],
            [[], [], []],
        ],
        "lane_power": [[7, 20, 5], [19, 10, 0]],
        "locations": [
            {
                "def_id": "WeaponXFacility",
                "player1_power": 7,
                "player2_power": 19,
            },
            {
                "def_id": "GrandCentral",
                "player1_power": 20,
                "player2_power": 10,
            },
            {
                "def_id": "ThunderboltsTower",
                "player1_power": 5,
                "player2_power": 0,
            },
        ],
    }
    lane_zero = Action.play(1, 0, "Bishop")
    lane_two = Action.play(1, 2, "Bishop")

    chosen = strategy.adjust(
        observation,
        [lane_zero, lane_two, Action.end_turn()],
        lane_zero,
        registry=default_registry(),
    )

    assert chosen == lane_two


def test_strong_guy_plays_angela_before_final_turn_follow_up_cards() -> None:
    root = Path(__file__).resolve().parent.parent / "runs"
    strategy = DeckStrategy.load(root / "strong-guy.strategy.json")
    observation = {
        "turn": 6,
        "total_turns": 6,
        "player": 0,
        "energy": 6,
        "hand": [
            {"eid": 1, "def_id": "SwordMaster", "cost": 3, "power": 7},
            {"eid": 2, "def_id": "KaZar", "cost": 4, "power": 4},
            {"eid": 3, "def_id": "Angela", "cost": 2, "power": 3},
        ],
        "board": [[[], [], []], [[], [], []]],
        "lane_power": [[0, 0, 0], [0, 0, 0]],
        "locations": [
            {"def_id": "Ruins"},
            {"def_id": "Ruins"},
            {"def_id": "Ruins"},
        ],
    }
    legal = [
        Action.play(1, lane, "SwordMaster")
        for lane in range(3)
    ] + [
        Action.play(2, lane, "KaZar")
        for lane in range(3)
    ] + [
        Action.play(3, lane, "Angela")
        for lane in range(3)
    ] + [Action.end_turn()]

    chosen = strategy.adjust(
        observation,
        legal,
        Action.play(1, 2, "SwordMaster"),
        registry=default_registry(),
    )

    assert chosen.card_def_id == "Angela"
    assert chosen.location == 0


def test_strong_guy_routes_follow_up_play_to_angela_lane() -> None:
    root = Path(__file__).resolve().parent.parent / "runs"
    strategy = DeckStrategy.load(root / "strong-guy.strategy.json")
    observation = {
        "turn": 6,
        "total_turns": 6,
        "player": 0,
        "energy": 4,
        "hand": [
            {"eid": 1, "def_id": "SwordMaster", "cost": 3, "power": 7},
            {"eid": 2, "def_id": "KaZar", "cost": 4, "power": 4},
        ],
        "board": [
            [
                [{"eid": 3, "def_id": "Angela", "power": 3}],
                [],
                [],
            ],
            [[], [], []],
        ],
        "lane_power": [[3, 0, 0], [0, 0, 0]],
        "locations": [
            {"def_id": "Ruins"},
            {"def_id": "Ruins"},
            {"def_id": "Ruins"},
        ],
    }
    legal = [
        Action.play(1, lane, "SwordMaster")
        for lane in range(3)
    ] + [
        Action.play(2, lane, "KaZar")
        for lane in range(3)
    ] + [Action.end_turn()]

    chosen = strategy.adjust(
        observation,
        legal,
        Action.play(1, 2, "SwordMaster"),
        registry=default_registry(),
    )

    assert chosen.card_def_id == "SwordMaster"
    assert chosen.location == 0


def test_strong_guy_plays_discard_bodies_on_final_turn_without_strong_guy() -> None:
    root = Path(__file__).resolve().parent.parent / "runs"
    strategy = DeckStrategy.load(root / "strong-guy.strategy.json")
    observation = {
        "turn": 6,
        "total_turns": 6,
        "player": 0,
        "energy": 5,
        "hand": [
            {"eid": 1, "def_id": "Blade", "cost": 1, "power": 3},
            {"eid": 2, "def_id": "SwordMaster", "cost": 2, "power": 6},
            {"eid": 3, "def_id": "AntMan", "cost": 1, "power": 1},
        ],
        "board": [
            [
                [
                    {"eid": 20, "def_id": "Sunspot", "power": 5},
                    {"eid": 21, "def_id": "Squirrel", "power": 3},
                ],
                [
                    {"eid": 22, "def_id": "AmericaChavez", "power": 4},
                    {"eid": 23, "def_id": "SquirrelGirl", "power": 4},
                    {"eid": 24, "def_id": "BlueMarvel", "power": 3},
                ],
                [
                    {"eid": 25, "def_id": "Squirrel", "power": 3},
                    {"eid": 26, "def_id": "KaZar", "power": 10},
                    {"eid": 27, "def_id": "Angela", "power": 4},
                ],
            ],
            [[], [], []],
        ],
        "lane_power": [[8, 11, 17], [4, 21, 12]],
        "locations": [
            {"def_id": "MiniaturizedLab"},
            {"def_id": "BaxterBuilding"},
            {"def_id": "StarkIsland"},
        ],
    }
    blade = Action.play(1, 0, "Blade")
    sword_master = Action.play(2, 1, "SwordMaster")
    ant_man = Action.play(3, 0, "AntMan")
    legal = [blade, sword_master, ant_man, Action.end_turn()]

    admissible = strategy.admissible_actions(
        observation,
        legal,
        registry=default_registry(),
    )
    chosen = strategy.adjust(
        observation,
        legal,
        ant_man,
        registry=default_registry(),
    )

    assert blade in admissible
    assert sword_master in admissible
    assert chosen.card_def_id == "SwordMaster"


def test_strong_guy_holds_discard_bodies_until_limbo_turn_seven() -> None:
    root = Path(__file__).resolve().parent.parent / "runs"
    strategy = DeckStrategy.load(root / "strong-guy.strategy.json")
    observation = _strong_guy_discard_observation(
        turn=6,
        total_turns=7,
    )
    blade = Action.play(1, 0, "Blade")
    sword_master = Action.play(2, 1, "SwordMaster")
    ant_man = Action.play(3, 0, "AntMan")
    legal = [blade, sword_master, ant_man, Action.end_turn()]

    turn_six = strategy.admissible_actions(
        observation,
        legal,
        registry=default_registry(),
    )
    observation["turn"] = 7
    observation["energy"] = 6
    turn_seven = strategy.admissible_actions(
        observation,
        legal,
        registry=default_registry(),
    )
    chosen = strategy.adjust(
        observation,
        legal,
        ant_man,
        registry=default_registry(),
    )

    assert blade not in turn_six
    assert sword_master not in turn_six
    assert blade in turn_seven
    assert sword_master in turn_seven
    assert chosen.card_def_id == "SwordMaster"


@pytest.mark.parametrize("turn", [4, 5])
def test_strong_guy_uses_early_location_end_as_final_discard_turn(
    turn: int,
) -> None:
    root = Path(__file__).resolve().parent.parent / "runs"
    strategy = DeckStrategy.load(root / "strong-guy.strategy.json")
    observation = _strong_guy_discard_observation(
        turn=turn,
        total_turns=turn,
    )
    blade = Action.play(1, 0, "Blade")
    sword_master = Action.play(2, 1, "SwordMaster")
    ant_man = Action.play(3, 0, "AntMan")

    chosen = strategy.adjust(
        observation,
        [blade, sword_master, ant_man, Action.end_turn()],
        ant_man,
        registry=default_registry(),
    )

    assert chosen.card_def_id == "SwordMaster"


def test_strong_guy_prioritizes_bishop_before_power_only_bundle() -> None:
    root = Path(__file__).resolve().parent.parent / "runs"
    strategy = DeckStrategy.load(root / "strong-guy.strategy.json")
    observation = _observation(
        turn=4,
        hand=["SwordMaster", "AntMan", "Bishop", "Blade"],
        board=[[[], [], []], [[], [], []]],
    )
    observation["energy"] = 4
    observation["lane_power"] = [[2, 4, 3], [7, 6, 6]]
    observation["locations"] = [
        {"def_id": "Knowhere"},
        {"def_id": "Boardwalk"},
        {"def_id": "StarkTower"},
    ]
    observation["hand"] = [
        {"eid": 1, "def_id": "SwordMaster", "cost": 3, "power": 6},
        {"eid": 2, "def_id": "AntMan", "cost": 1, "power": 1},
        {"eid": 3, "def_id": "Bishop", "cost": 3, "power": 2},
        {"eid": 4, "def_id": "Blade", "cost": 1, "power": 3},
    ]
    sword_master = Action.play(1, 0, "SwordMaster")
    ant_man = Action.play(2, 2, "AntMan")
    bishop = Action.play(3, 1, "Bishop")
    blade = Action.play(4, 0, "Blade")

    chosen = strategy.adjust(
        observation,
        [sword_master, ant_man, bishop, blade],
        sword_master,
        registry=default_registry(),
    )

    assert chosen.card_def_id == "Bishop"


def test_strong_guy_keeps_angela_priority_before_early_bundle() -> None:
    root = Path(__file__).resolve().parent.parent / "runs"
    strategy = DeckStrategy.load(root / "strong-guy.strategy.json")
    observation = _observation(
        turn=3,
        hand=["SwordMaster", "Angela", "Bishop"],
        board=[[[], [], []], [[], [], []]],
    )
    observation["energy"] = 5
    observation["hand"] = [
        {"eid": 1, "def_id": "SwordMaster", "cost": 3, "power": 6},
        {"eid": 2, "def_id": "Angela", "cost": 2, "power": 3},
        {"eid": 3, "def_id": "Bishop", "cost": 3, "power": 2},
    ]
    legal = [
        Action.play(1, lane, "SwordMaster")
        for lane in range(3)
    ] + [
        Action.play(2, lane, "Angela")
        for lane in range(3)
    ] + [
        Action.play(3, lane, "Bishop")
        for lane in range(3)
    ]

    chosen = strategy.adjust(
        observation,
        legal,
        Action.play(1, 0, "SwordMaster"),
        registry=default_registry(),
    )

    assert chosen.card_def_id == "Angela"


def test_oscorp_tower_is_avoided_until_its_switch_has_resolved() -> None:
    root = Path(__file__).resolve().parent.parent / "runs"
    strategy = DeckStrategy.load(root / "strong-guy.strategy.json")
    board = [[[], [], []], [[], [], []]]
    before_switch = _observation(
        turn=3,
        hand=["StrongGuy"],
        board=board,
    )
    before_switch["locations"] = [
        {"def_id": "OscorpTower", "player1_power": 0, "player2_power": 0},
        {"def_id": "Ruins", "player1_power": 0, "player2_power": 0},
        {"def_id": "Ruins", "player1_power": 0, "player2_power": 0},
    ]
    after_switch = dict(before_switch)
    after_switch["turn"] = 4
    oscorp = Action.play(1, 0, "StrongGuy")
    ruins = Action.play(1, 1, "StrongGuy")
    other = Action.play(1, 2, "StrongGuy")

    chosen = strategy.adjust(
        before_switch,
        [oscorp, ruins, other],
        oscorp,
        registry=default_registry(),
    )

    assert chosen == ruins
    assert strategy.location_strategy is not None
    assert strategy.location_strategy.evaluate_lane(
        after_switch,
        oscorp,
        registry=default_registry(),
    ).score > strategy.location_strategy.evaluate_lane(
        before_switch,
        oscorp,
        registry=default_registry(),
    ).score


def test_bishop_priority_runs_before_final_turn_discard_sequence() -> None:
    root = Path(__file__).resolve().parent.parent / "runs"
    strategy = DeckStrategy.load(root / "strong-guy.strategy.json")
    observation = _observation(
        turn=6,
        hand=["Bishop", "SwordMaster", "Blade"],
        board=[
            [[{"eid": 20, "def_id": "StrongGuy", "power": 9}], [], []],
            [[], [], []],
        ],
    )
    observation["energy"] = 6
    observation["hand"] = [
        {"eid": 1, "def_id": "Bishop", "cost": 3, "power": 2},
        {"eid": 2, "def_id": "SwordMaster", "cost": 3, "power": 6},
        {"eid": 3, "def_id": "Blade", "cost": 1, "power": 3},
    ]
    bishop = Action.play(1, 0, "Bishop")
    sword_master = Action.play(2, 1, "SwordMaster")
    blade = Action.play(3, 2, "Blade")

    chosen = strategy.adjust(
        observation,
        [bishop, sword_master, blade],
        bishop,
        registry=default_registry(),
    )

    assert chosen.card_def_id == "Bishop"


def test_final_turn_sequence_chooses_sword_when_bishop_has_no_follow_up() -> None:
    root = Path(__file__).resolve().parent.parent / "runs"
    strategy = DeckStrategy.load(root / "strong-guy.strategy.json")
    observation = _observation(
        turn=6,
        hand=["Bishop", "SwordMaster"],
        board=[[[], [], []], [[], [], []]],
    )
    observation["energy"] = 3
    observation["hand"] = [
        {"eid": 1, "def_id": "Bishop", "cost": 3, "power": 2},
        {"eid": 2, "def_id": "SwordMaster", "cost": 3, "power": 6},
    ]
    legal = [
        Action.play(1, lane, "Bishop")
        for lane in range(3)
    ] + [
        Action.play(2, lane, "SwordMaster")
        for lane in range(3)
    ] + [Action.end_turn()]

    chosen = strategy.adjust(
        observation,
        legal,
        Action.play(1, 0, "Bishop"),
        registry=default_registry(),
    )

    assert chosen.card_def_id == "SwordMaster"


def test_strategy_orders_killmonger_before_demon() -> None:
    strategy = DeckStrategy(
        ordering_pairs=(("Killmonger", "Demon"),),
    )
    observation = _observation()
    killmonger = Action.play(1, 0, "Killmonger")
    demon = Action.play(2, 0, "Demon")

    chosen = strategy.adjust(
        observation,
        [demon, killmonger],
        demon,
        registry=default_registry(),
    )

    assert chosen == killmonger


def test_strategy_allows_blade_for_body_when_target_is_not_marrow() -> None:
    strategy = DeckStrategy(
        discard_rules={
            "Blade": {
                "position": "rightmost",
                "preferred_targets": ["Marrow"],
                "allow_for_body": True,
            }
        }
    )
    observation = _observation(hand=["Blade", "Fantomex", "WildChild"])
    blade = Action.play(1, 0, "Blade")
    wild_child = Action.play(3, 1, "WildChild")

    chosen = strategy.adjust(
        observation,
        [blade, wild_child],
        blade,
        registry=default_registry(),
    )

    assert chosen == blade


def test_strategy_prioritizes_blade_when_marrow_is_rightmost() -> None:
    strategy = DeckStrategy(
        discard_rules={
            "Blade": {
                "position": "rightmost",
                "preferred_targets": ["Marrow"],
                "allow_for_body": True,
            }
        }
    )
    observation = _observation(hand=["Blade", "WildChild", "Marrow"])
    blade = Action.play(1, 0, "Blade")
    wild_child = Action.play(2, 1, "WildChild")

    chosen = strategy.adjust(
        observation,
        [blade, wild_child],
        wild_child,
        registry=default_registry(),
    )

    assert chosen == blade


def test_strategy_can_require_a_discard_rule_when_body_is_disabled() -> None:
    strategy = DeckStrategy(
        discard_rules={
            "Blade": {
                "position": "rightmost",
                "preferred_targets": ["Marrow"],
                "allow_for_body": False,
            }
        }
    )
    observation = _observation(hand=["Blade", "Fantomex", "WildChild"])
    blade = Action.play(1, 0, "Blade")
    wild_child = Action.play(3, 1, "WildChild")

    chosen = strategy.adjust(
        observation,
        [blade, wild_child],
        blade,
        registry=default_registry(),
    )

    assert chosen == wild_child


def test_strong_guy_does_not_play_blade_on_turn_two_for_strong_guy_in_hand() -> None:
    root = Path(__file__).resolve().parent.parent / "runs"
    strategy = DeckStrategy.load(root / "strong-guy.strategy.json")
    observation = _observation(
        turn=2,
        hand=["Blade", "AntMan", "StrongGuy", "Bishop"],
        board=[[[], [], []], [[], [], []]],
    )
    observation["energy"] = 2
    blade = Action.play(1, 0, "Blade")
    ant_man = Action.play(2, 1, "AntMan")

    chosen = strategy.adjust(
        observation,
        [blade, ant_man],
        blade,
        registry=default_registry(),
    )

    assert chosen.card_def_id == "AntMan"


def test_strong_guy_prioritizes_bishop_over_strong_guy_on_turn_three() -> None:
    root = Path(__file__).resolve().parent.parent / "runs"
    strategy = DeckStrategy.load(root / "strong-guy.strategy.json")
    observation = {
        "turn": 3,
        "total_turns": 6,
        "player": 0,
        "energy": 3,
        "hand": [
            {
                "eid": 1,
                "def_id": "SwordMaster",
                "cost": 3,
                "power": 6,
            },
            {
                "eid": 2,
                "def_id": "KaZar",
                "cost": 4,
                "power": 4,
            },
            {
                "eid": 3,
                "def_id": "StrongGuy",
                "cost": 3,
                "power": 3,
            },
            {
                "eid": 4,
                "def_id": "Bishop",
                "cost": 3,
                "power": 2,
            },
        ],
        "board": [
            [
                [],
                [{"eid": 28, "def_id": "Iceman", "power": 2}],
                [{"eid": 49, "def_id": "Monster", "power": 10}],
            ],
            [
                [{"eid": 36, "def_id": "Colossus", "power": 4}],
                [{"eid": 30, "def_id": "AmericaChavez", "power": 2}],
                [{"eid": 48, "def_id": "Monster", "power": 10}],
            ],
        ],
        "lane_power": [[0, 2, 10], [4, 2, 10]],
        "locations": [
            {"def_id": "Necrosha"},
            {"def_id": "StarkIndustries"},
            {"def_id": "MonsterIsland"},
        ],
    }
    strong_guy = Action.play(3, 1, "StrongGuy")
    bishop = Action.play(4, 1, "Bishop")

    chosen = strategy.adjust(
        observation,
        [strong_guy, bishop],
        strong_guy,
        registry=default_registry(),
    )

    assert chosen.card_def_id == "Bishop"


def test_strong_guy_keeps_on_reveal_card_off_knowhere() -> None:
    root = Path(__file__).resolve().parent.parent / "runs"
    strategy = DeckStrategy.load(root / "strong-guy.strategy.json")
    registry = _active_registry()
    observation = {
        "turn": 1,
        "total_turns": 6,
        "player": 0,
        "energy": 1,
        "hand": [
            {
                "eid": 1,
                "def_id": "AmericaChavez",
                "cost": 1,
                "power": 2,
            }
        ],
        "board": [[[], [], []], [[], [], []]],
        "lane_power": [[0, 0, 0], [0, 0, 0]],
        "locations": [
            {"def_id": "Knowhere"},
            {"def_id": "Ruins"},
            {"def_id": "Ruins"},
        ],
    }
    blocked = Action.play(1, 0, "AmericaChavez")
    safe_left = Action.play(1, 1, "AmericaChavez")
    safe_right = Action.play(1, 2, "AmericaChavez")

    chosen = strategy.adjust(
        observation,
        [blocked, safe_left, safe_right],
        blocked,
        registry=registry,
    )

    assert chosen.location in {1, 2}


def test_strong_guy_keeps_america_chavez_off_deaths_domain() -> None:
    root = Path(__file__).resolve().parent.parent / "runs"
    strategy = DeckStrategy.load(root / "strong-guy.strategy.json")
    registry = _active_registry()
    observation = {
        "turn": 2,
        "total_turns": 6,
        "player": 0,
        "energy": 2,
        "hand": [
            {
                "eid": 1,
                "def_id": "AmericaChavez",
                "cost": 1,
                "power": 2,
            }
        ],
        "board": [
            [
                [
                    {"def_id": "Sunspot", "power": 0},
                    {"def_id": "Sunspot", "power": 0},
                    {"def_id": "Sunspot", "power": 0},
                    {"def_id": "Sunspot", "power": 0},
                ],
                [],
                [{"def_id": "SquirrelGirl", "power": 2}],
            ],
            [
                [
                    {"def_id": "AmericaChavez", "power": 2},
                    {"def_id": "AmericaChavez", "power": 2},
                    {"def_id": "AmericaChavez", "power": 2},
                    {"def_id": "AmericaChavez", "power": 2},
                ],
                [],
                [],
            ],
        ],
        "lane_power": [[0, 0, 2], [8, 0, 0]],
        "locations": [
            {
                "def_id": "BarSinister",
                "player1_power": 0,
                "player2_power": 8,
            },
            {
                "def_id": "DeathsDomain",
                "player1_power": 0,
                "player2_power": 0,
            },
            {
                "def_id": "RevealOn2",
                "player1_power": 2,
                "player2_power": 0,
            },
        ],
    }
    deaths_domain = Action.play(1, 1, "AmericaChavez")
    safe_lane = Action.play(1, 2, "AmericaChavez")

    chosen = strategy.adjust(
        observation,
        [deaths_domain, safe_lane, Action.end_turn()],
        deaths_domain,
        registry=registry,
    )

    assert chosen == safe_lane


def test_murderworld_is_a_destroy_hazard_before_turn_three_resolves() -> None:
    root = Path(__file__).resolve().parent.parent / "runs"
    strategy = DeckStrategy.load(root / "strong-guy.strategy.json")
    registry = _active_registry()
    observation = {
        "turn": 3,
        "total_turns": 6,
        "player": 0,
        "energy": 3,
        "hand": [
            {
                "eid": 1,
                "def_id": "StrongGuy",
                "cost": 3,
                "power": 3,
            }
        ],
        "board": [[[], [], []], [[], [], []]],
        "lane_power": [[0, 0, 0], [0, 0, 0]],
        "locations": [
            {"def_id": "Murderworld"},
            {"def_id": "Ruins"},
            {"def_id": "Ruins"},
        ],
    }
    risky = Action.play(1, 0, "StrongGuy")

    evaluation = strategy.location_strategy.evaluate_lane(
        observation,
        risky,
        registry=registry,
    )

    assert "scheduled_destroy_hazard" in evaluation.tags
    assert evaluation.score < 0


def test_murderworld_hazard_clears_after_turn_three_resolves() -> None:
    root = Path(__file__).resolve().parent.parent / "runs"
    strategy = DeckStrategy.load(root / "strong-guy.strategy.json")
    registry = _active_registry()
    observation = {
        "turn": 4,
        "total_turns": 6,
        "player": 0,
        "energy": 3,
        "hand": [
            {
                "eid": 1,
                "def_id": "StrongGuy",
                "cost": 3,
                "power": 3,
            }
        ],
        "board": [[[], [], []], [[], [], []]],
        "lane_power": [[0, 0, 0], [0, 0, 0]],
        "locations": [
            {"def_id": "Murderworld"},
            {"def_id": "Ruins"},
            {"def_id": "Ruins"},
        ],
    }

    evaluation = strategy.location_strategy.evaluate_lane(
        observation,
        Action.play(1, 0, "StrongGuy"),
        registry=registry,
    )

    assert "scheduled_destroy_hazard" not in evaluation.tags
    assert evaluation.score == 0


def test_strong_guy_avoids_murderworld_while_destroy_is_pending() -> None:
    root = Path(__file__).resolve().parent.parent / "runs"
    strategy = DeckStrategy.load(root / "strong-guy.strategy.json")
    registry = _active_registry()
    observation = {
        "turn": 3,
        "total_turns": 6,
        "player": 0,
        "energy": 3,
        "hand": [
            {
                "eid": 1,
                "def_id": "StrongGuy",
                "cost": 3,
                "power": 3,
            }
        ],
        "board": [[[], [], []], [[], [], []]],
        "lane_power": [[0, 0, 0], [0, 0, 0]],
        "locations": [
            {"def_id": "Murderworld"},
            {"def_id": "Ruins"},
            {"def_id": "Ruins"},
        ],
    }
    risky = Action.play(1, 0, "StrongGuy")
    safe = Action.play(1, 1, "StrongGuy")

    chosen = strategy.adjust(
        observation,
        [risky, safe],
        risky,
        registry=registry,
    )

    assert chosen == safe


def test_every_active_scheduled_destroy_location_is_a_live_hazard() -> None:
    registry = _active_registry()
    plans = build_location_plans(registry)

    def nested_ops(effect):
        yield str(effect.get("op", ""))
        for child in effect.get("effects", ()):
            if isinstance(child, dict):
                yield from nested_ops(child)

    destructive = set()
    for spec in registry.locations.values():
        for effect in spec.effects:
            if effect.get("op") != "location_scheduled_effect":
                continue
            operations = set(nested_ops(effect))
            if any(
                operation == "destroy"
                or operation.startswith("destroy_")
                for operation in operations
            ):
                destructive.add(spec.def_id)

    assert "Murderworld" in destructive
    assert all(
        "scheduled_destroy_hazard" in plans[def_id].tags
        for def_id in destructive
    )


def test_generic_lane_spreading_is_opt_in() -> None:
    strategy = DeckStrategy(
        placement_rules={
            "max_stack_advantage": 1,
            "prefer_losing": True,
        },
        location_strategy=None,
    )
    observation = _observation(
        turn=4,
        hand=["AmericaChavez"],
        board=[
            [
                [{"def_id": "Sunspot", "power": 2}],
                [],
                [],
            ],
            [[], [], []],
        ],
    )
    observation["energy"] = 1
    stay = Action.play(1, 0, "AmericaChavez")
    spread_left = Action.play(1, 1, "AmericaChavez")
    spread_right = Action.play(1, 2, "AmericaChavez")

    chosen = strategy.adjust(
        observation,
        [stay, spread_left, spread_right],
        stay,
        registry=default_registry(),
    )

    assert chosen == stay


def test_priority_path_does_not_fill_a_lane_before_turn_six() -> None:
    strategy = DeckStrategy(
        priority_on_turns={5: ("Sunspot",)},
        lane_occupancy_rules={
            "avoid_filling_before_turn": 6,
            "lane_capacity": 4,
        },
        placement_rules={"max_stack_advantage": 99},
    )
    observation = {
        "turn": 5,
        "total_turns": 6,
        "player": 0,
        "energy": 5,
        "hand": [
            {
                "eid": 1,
                "def_id": "Sunspot",
                "cost": 1,
                "power": 1,
            }
        ],
        "board": [
            [
                [
                    {"def_id": "AmericaChavez", "power": 3},
                    {"def_id": "SwordMaster", "power": 7},
                    {"def_id": "StrongGuy", "power": 4},
                ],
                [{"def_id": "Angela", "power": 3}],
                [{"def_id": "KaZar", "power": 6}],
            ],
            [[], [], []],
        ],
        "lane_power": [[14, 3, 6], [0, 0, 0]],
        "locations": [
            {"def_id": "Knowhere"},
            {"def_id": "Limbo"},
            {"def_id": "KunLun"},
        ],
    }
    would_fill = Action.play(1, 0, "Sunspot")
    end_turn = Action.end_turn()

    chosen = strategy.adjust(
        observation,
        [would_fill, end_turn],
        would_fill,
        registry=_active_registry(),
    )

    assert chosen == end_turn


def test_extra_turn_delays_lane_fill_until_turn_seven() -> None:
    strategy = DeckStrategy(
        priority_on_turns={6: ("Sunspot",)},
        lane_occupancy_rules={
            "avoid_filling_before_turn": 6,
            "avoid_filling_until_final_turn": True,
            "lane_capacity": 4,
        },
        placement_rules={"max_stack_advantage": 99},
    )
    observation = {
        "turn": 6,
        "total_turns": 7,
        "player": 0,
        "energy": 6,
        "hand": [
            {
                "eid": 1,
                "def_id": "Sunspot",
                "cost": 1,
                "power": 1,
            }
        ],
        "board": [
            [
                [
                    {"def_id": "AmericaChavez", "power": 3},
                    {"def_id": "SwordMaster", "power": 7},
                    {"def_id": "StrongGuy", "power": 4},
                ],
                [{"def_id": "Angela", "power": 3}],
                [{"def_id": "KaZar", "power": 6}],
            ],
            [[], [], []],
        ],
        "lane_power": [[14, 3, 6], [0, 0, 0]],
        "locations": [
            {"def_id": "Knowhere"},
            {"def_id": "Limbo"},
            {"def_id": "KunLun"},
        ],
    }
    would_fill = Action.play(1, 0, "Sunspot")
    end_turn = Action.end_turn()

    chosen_on_six = strategy.adjust(
        observation,
        [would_fill, end_turn],
        would_fill,
        registry=_active_registry(),
    )
    observation["turn"] = 7
    chosen_on_seven = strategy.adjust(
        observation,
        [would_fill, end_turn],
        would_fill,
        registry=_active_registry(),
    )

    assert chosen_on_six == end_turn
    assert chosen_on_seven == would_fill


def test_final_turn_two_lane_allocation_precedes_growth_card() -> None:
    root = Path(__file__).resolve().parent.parent / "runs"
    strategy = DeckStrategy.load(root / "strong-guy.strategy.json")
    registry = _active_registry()
    observation = {
        "turn": 6,
        "total_turns": 6,
        "player": 0,
        "energy": 6,
        "stake": 2,
        "hand": [
            {
                "eid": 1,
                "def_id": "SwordMaster",
                "cost": 3,
                "power": 6,
            },
            {
                "eid": 2,
                "def_id": "Angela",
                "cost": 2,
                "power": 3,
            },
            {
                "eid": 3,
                "def_id": "BlueMarvel",
                "cost": 5,
                "power": 5,
            },
            {
                "eid": 4,
                "def_id": "Iceman",
                "cost": 1,
                "power": 2,
            },
        ],
        "board": [
            [
                [{"eid": 11, "def_id": "StrongGuy", "power": 7}],
                [{"eid": 12, "def_id": "KaZar", "power": 6}],
                [{"eid": 13, "def_id": "Bishop", "power": 4}],
            ],
            [
                [
                    {"eid": 21, "def_id": "Nova", "power": 1},
                    {"eid": 22, "def_id": "Deadpool", "power": 2},
                ],
                [
                    {"eid": 23, "def_id": "Squirrel", "power": 1},
                    {"eid": 24, "def_id": "Elektra", "power": 2},
                    {"eid": 25, "def_id": "ZombieHorde", "power": 3},
                    {"eid": 26, "def_id": "RocketRaccoon", "power": 5},
                ],
                [
                    {"eid": 27, "def_id": "SquirrelGirl", "power": 2},
                    {"eid": 28, "def_id": "X23", "power": 1},
                    {"eid": 29, "def_id": "NicoMinoru", "power": 2},
                ],
            ],
        ],
            "lane_power": [[7, 6, 4], [3, 11, 5]],
        "locations": [
            {
                "def_id": "Murderworld",
                    "player1_power": 7,
                "player2_power": 3,
            },
            {
                "def_id": "DreamDimension",
                "player1_power": 6,
                "player2_power": 11,
            },
            {
                "def_id": "Genosha",
                "player1_power": 4,
                "player2_power": 5,
            },
        ],
    }
    legal = [
        Action.play(eid, lane, def_id)
        for eid, def_id in (
            (1, "SwordMaster"),
            (2, "Angela"),
            (3, "BlueMarvel"),
            (4, "Iceman"),
        )
        for lane in range(3)
    ]

    chosen = strategy.adjust(
        observation,
        legal,
        Action.play(2, 0, "Angela"),
        registry=registry,
    )

    assert chosen.card_def_id == "BlueMarvel"
    assert chosen.location == 2


def test_admissible_actions_removes_unsafe_discards() -> None:
    root = Path(__file__).resolve().parent.parent / "runs"
    strategy = DeckStrategy.load(root / "strong-guy.strategy.json")
    observation = _observation(
        turn=2,
        hand=["Blade", "AntMan", "StrongGuy"],
        board=[[[], [], []], [[], [], []]],
    )
    observation["energy"] = 2
    blade = Action.play(1, 0, "Blade")
    ant_man = Action.play(2, 1, "AntMan")

    admissible = strategy.admissible_actions(
        observation,
        [blade, ant_man],
        registry=default_registry(),
    )

    assert ant_man in admissible
    assert blade not in admissible


def test_strong_guy_holds_sword_master_until_final_turn() -> None:
    root = Path(__file__).resolve().parent.parent / "runs"
    strategy = DeckStrategy.load(root / "strong-guy.strategy.json")
    observation = _observation(
        turn=4,
        hand=["SwordMaster", "AntMan", "Blade"],
        board=[
            [[{"eid": 20, "def_id": "StrongGuy", "power": 9}], [], []],
            [[], [], []],
        ],
    )
    observation["energy"] = 4
    sword_master = Action.play(1, 0, "SwordMaster")
    ant_man = Action.play(2, 1, "AntMan")
    blade = Action.play(3, 2, "Blade")

    chosen = strategy.adjust(
        observation,
        [sword_master, ant_man, blade],
        sword_master,
        registry=default_registry(),
    )

    assert chosen.card_def_id == "AntMan"


def test_strong_guy_moves_second_card_off_rickety_bridge() -> None:
    root = Path(__file__).resolve().parent.parent / "runs"
    strategy = DeckStrategy.load(root / "strong-guy.strategy.json")
    observation = _observation(
        turn=3,
        hand=["AntMan"],
        board=[
            [[{"def_id": "Iceman", "power": 2}], [], []],
            [[], [], []],
        ],
    )
    observation["energy"] = 1
    observation["locations"] = [
        {"def_id": "RicketyBridge"},
        {"def_id": "Krakoa"},
        {"def_id": "WakandanEmbassy"},
    ]
    rickety = Action.play(1, 0, "AntMan")
    middle = Action.play(1, 1, "AntMan")
    right = Action.play(1, 2, "AntMan")

    chosen = strategy.adjust(
        observation,
        [rickety, middle, right],
        rickety,
        registry=default_registry(),
    )

    assert chosen.card_def_id == "AntMan"
    assert chosen.location != 0


def test_strong_guy_plays_squirrel_girl_on_rickety_bridge_on_final_turn() -> None:
    root = Path(__file__).resolve().parent.parent / "runs"
    strategy = DeckStrategy.load(root / "strong-guy.strategy.json")
    observation = _observation(
        turn=6,
        hand=["SquirrelGirl"],
        board=[[[], [], []], [[], [], []]],
    )
    observation["total_turns"] = 6
    observation["energy"] = 1
    observation["locations"] = [
        {"def_id": "RicketyBridge"},
        {"def_id": "Krakoa"},
        {"def_id": "Ruins"},
    ]
    rickety = Action.play(1, 0, "SquirrelGirl")
    elsewhere = Action.play(1, 1, "SquirrelGirl")

    chosen = strategy.adjust(
        observation,
        [rickety, elsewhere],
        elsewhere,
        registry=default_registry(),
    )

    assert chosen == rickety


def test_squirrel_girl_generated_units_do_not_fill_lane_before_final_turn() -> None:
    root = Path(__file__).resolve().parent.parent / "runs"
    strategy = DeckStrategy.load(root / "strong-guy.strategy.json")
    observation = _observation(
        turn=4,
        hand=["SquirrelGirl", "AntMan"],
        board=[
            [
                [{"def_id": "Sunspot", "power": 1}],
                [{"def_id": "Angela", "power": 3}, {"def_id": "Squirrel", "power": 2}],
                [
                    {"def_id": "Bishop", "power": 2},
                    {"def_id": "Squirrel", "power": 2},
                    {"def_id": "KaZar", "power": 4},
                ],
            ],
            [[], [], []],
        ],
    )
    observation["total_turns"] = 7
    observation["energy"] = 4
    observation["locations"] = [
        {"def_id": "Ruins"},
        {"def_id": "Ruins"},
        {"def_id": "Ruins"},
    ]
    legal = [
        Action.play(1, lane, "SquirrelGirl")
        for lane in range(3)
    ] + [
        Action.play(2, lane, "AntMan")
        for lane in range(3)
    ] + [Action.end_turn()]

    chosen = strategy.adjust(
        observation,
        legal,
        Action.play(1, 0, "SquirrelGirl"),
        registry=default_registry(),
    )

    assert chosen.card_def_id == "AntMan"
    assert chosen.location in {0, 1}


def test_squirrel_girl_ends_turn_when_all_generated_placements_fill() -> None:
    root = Path(__file__).resolve().parent.parent / "runs"
    strategy = DeckStrategy.load(root / "strong-guy.strategy.json")
    observation = _observation(
        turn=4,
        hand=["SquirrelGirl"],
        board=[
            [
                [{"def_id": "Sunspot", "power": 1}],
                [{"def_id": "Angela", "power": 3}, {"def_id": "Squirrel", "power": 2}],
                [
                    {"def_id": "Bishop", "power": 2},
                    {"def_id": "Squirrel", "power": 2},
                    {"def_id": "KaZar", "power": 4},
                ],
            ],
            [[], [], []],
        ],
    )
    observation["total_turns"] = 7
    observation["energy"] = 4
    observation["locations"] = [
        {"def_id": "Ruins"},
        {"def_id": "Ruins"},
        {"def_id": "Ruins"},
    ]
    legal = [
        Action.play(1, lane, "SquirrelGirl")
        for lane in range(3)
    ] + [Action.end_turn()]

    chosen = strategy.adjust(
        observation,
        legal,
        Action.play(1, 0, "SquirrelGirl"),
        registry=default_registry(),
    )

    assert chosen == Action.end_turn()


def test_generated_squirrel_may_fill_a_payoff_location() -> None:
    root = Path(__file__).resolve().parent.parent / "runs"
    strategy = DeckStrategy.load(root / "strong-guy.strategy.json")
    observation = _observation(
        turn=4,
        hand=["SquirrelGirl"],
        board=[
            [
                [{"def_id": "Sunspot", "power": 1}],
                [{"def_id": "Angela", "power": 3}, {"def_id": "Squirrel", "power": 2}],
                [
                    {"def_id": "Bishop", "power": 2},
                    {"def_id": "Squirrel", "power": 2},
                    {"def_id": "KaZar", "power": 4},
                ],
            ],
            [[], [], []],
        ],
    )
    observation["total_turns"] = 7
    observation["energy"] = 4
    observation["locations"] = [
        {"def_id": "Ruins"},
        {"def_id": "Ruins"},
        {"def_id": "Raft"},
    ]
    legal = [
        Action.play(1, lane, "SquirrelGirl")
        for lane in range(3)
    ] + [Action.end_turn()]

    chosen = strategy.adjust(
        observation,
        legal,
        Action.play(1, 0, "SquirrelGirl"),
        registry=default_registry(),
    )

    assert chosen.card_def_id == "SquirrelGirl"


def test_strategy_breaks_excessive_first_lane_stacking() -> None:
    strategy = DeckStrategy(
        placement_rules={
                "auto_spread": True,
            "max_stack_advantage": 1,
            "prefer_losing": True,
        }
    )
    observation = _observation(
        hand=["WildChild"],
        board=[
            [
                [{"def_id": "Marrow"}, {"def_id": "BuckyBarnes"}],
                [],
                [],
            ],
            [
                [{"def_id": "Hulk"}],
                [{"def_id": "Hulk"}],
                [{"def_id": "Hulk"}, {"def_id": "Hulk"}],
            ],
        ],
    )
    observation["locations"] = [
        {"player1_power": 10, "player2_power": 1},
        {"player1_power": 0, "player2_power": 8},
        {"player1_power": 0, "player2_power": 12},
    ]
    lane0 = Action.play(1, 0, "WildChild")
    lane1 = Action.play(1, 1, "WildChild")
    lane2 = Action.play(1, 2, "WildChild")

    chosen = strategy.adjust(
        observation,
        [lane0, lane1, lane2],
        lane0,
        registry=default_registry(),
    )

    assert chosen == lane2


def test_strategy_places_mr_fantastic_in_center_lane() -> None:
    strategy = DeckStrategy(
        placement_rules={
            "max_stack_advantage": 1,
            "card_location_preferences": {
                "MrFantastic": ["center"],
            },
        }
    )
    observation = _observation(
        turn=4,
        hand=["MrFantastic"],
        board=[[[], [], []], [[], [], []]],
    )
    observation["locations"] = [
        {"player1_power": 0, "player2_power": 0},
        {"player1_power": 0, "player2_power": 0},
        {"player1_power": 0, "player2_power": 0},
    ]
    left = Action.play(1, 0, "MrFantastic")
    center = Action.play(1, 1, "MrFantastic")
    right = Action.play(1, 2, "MrFantastic")

    chosen = strategy.adjust(
        observation,
        [left, center, right],
        left,
        registry=default_registry(),
    )

    assert chosen == center


def test_turn_priority_still_places_mr_fantastic_center() -> None:
    strategy = DeckStrategy(
        priority_on_turns={3: ("MrFantastic",)},
        placement_rules={
            "max_stack_advantage": 1,
            "card_location_preferences": {
                "MrFantastic": ["center"],
            },
        },
    )
    observation = _observation(
        turn=3,
        hand=["MrFantastic"],
        board=[[[], [], []], [[], [], []]],
    )
    observation["locations"] = [
        {"player1_power": 0, "player2_power": 3},
        {"player1_power": 0, "player2_power": 1},
        {"player1_power": 0, "player2_power": 2},
    ]
    left = Action.play(1, 0, "MrFantastic")
    center = Action.play(1, 1, "MrFantastic")
    right = Action.play(1, 2, "MrFantastic")

    chosen = strategy.adjust(
        observation,
        [left, center, right],
        left,
        registry=default_registry(),
    )

    assert chosen == center


def test_priority_card_still_places_mr_fantastic_center() -> None:
    strategy = DeckStrategy(
        priority_cards=("MrFantastic",),
        placement_rules={
            "max_stack_advantage": 1,
            "card_location_preferences": {
                "MrFantastic": ["center"],
            },
        },
    )
    observation = _observation(
        turn=4,
        hand=["MrFantastic"],
        board=[[[], [], []], [[], [], []]],
    )
    observation["locations"] = [
        {"def_id": "TinkerersWorkshop", "player1_power": 0, "player2_power": 0},
        {"def_id": "Superflow", "player1_power": 0, "player2_power": 0},
        {"def_id": "Kvch", "player1_power": 0, "player2_power": 0},
    ]
    left = Action.play(1, 0, "MrFantastic")
    center = Action.play(1, 1, "MrFantastic")
    right = Action.play(1, 2, "MrFantastic")

    chosen = strategy.adjust(
        observation,
        [right, left, center],
        right,
        registry=default_registry(),
    )

    assert chosen == center


def test_strategy_avoids_ongoing_disabled_center_for_mr_fantastic() -> None:
    strategy = DeckStrategy(
        placement_rules={
            "max_stack_advantage": 1,
            "card_location_preferences": {
                "MrFantastic": ["center"],
            },
        },
    )
    observation = _observation(
        turn=3,
        hand=["MrFantastic"],
        board=[[[], [], []], [[], [], []]],
    )
    observation["locations"] = [
        {
            "def_id": "Ruins",
            "player1_power": 0,
            "player2_power": 3,
        },
        {
            "def_id": "IsleOfSilence",
            "player1_power": 0,
            "player2_power": 1,
        },
        {
            "def_id": "Ruins",
            "player1_power": 0,
            "player2_power": 2,
        },
    ]
    left = Action.play(1, 0, "MrFantastic")
    center = Action.play(1, 1, "MrFantastic")
    right = Action.play(1, 2, "MrFantastic")

    chosen = strategy.adjust(
        observation,
        [left, center, right],
        center,
        registry=default_registry(),
    )

    assert chosen == left


def test_strategy_does_not_move_location_sensitive_cards() -> None:
    strategy = DeckStrategy(
        placement_rules={
            "max_stack_advantage": 1,
            "location_sensitive_cards": ["Rogue"],
        }
    )
    observation = _observation(
        hand=["Rogue"],
        board=[
            [
                [{"def_id": "Marrow"}, {"def_id": "BuckyBarnes"}],
                [],
                [],
            ],
            [[], [], []],
        ],
    )
    rogue_lane0 = Action.play(1, 0, "Rogue")
    rogue_lane1 = Action.play(1, 1, "Rogue")

    chosen = strategy.adjust(
        observation,
        [rogue_lane0, rogue_lane1],
        rogue_lane0,
        registry=default_registry(),
    )

    assert chosen == rogue_lane0


def test_strategy_does_not_force_available_fantomex_activation() -> None:
    strategy = DeckStrategy()
    observation = _observation(hand=["WildChild"])
    activate = Action.activate(38, "Fantomex")
    play = Action.play(1, 0, "WildChild")

    chosen = strategy.adjust(
        observation,
        [play, activate],
        play,
        registry=default_registry(),
    )

    assert chosen == play


def test_strategy_waits_for_fantomex_activation_requirements() -> None:
    strategy = DeckStrategy(
        activation_requirements={"Fantomex": ("discard", "destroy")},
    )
    activate = Action.activate(38, "Fantomex")
    play = Action.play(1, 0, "WildChild")
    observation = _observation(hand=["WildChild"])

    waiting = strategy.adjust(
        observation,
        [play, activate],
        play,
        registry=default_registry(),
    )
    observation["history"] = [
        {"event": "discard", "owner": 0},
        {"event": "destroy", "owner": 0},
    ]
    ready = strategy.adjust(
        observation,
        [play, activate],
        play,
        registry=default_registry(),
    )

    assert waiting == play
    assert ready == play


def test_strategy_vetoes_activation_until_requirements_are_met() -> None:
    strategy = DeckStrategy(
        activation_requirements={"Fantomex": ("discard", "destroy")},
    )
    activate = Action.activate(38, "Fantomex")
    play = Action.play(1, 0, "WildChild")
    observation = _observation(hand=["WildChild"])

    waiting = strategy.adjust(
        observation,
        [play, activate],
        activate,
        registry=default_registry(),
    )
    observation["history"] = [
        {"event": "discard", "owner": 0},
        {"event": "destroy", "owner": 0},
    ]
    ready = strategy.adjust(
        observation,
        [play, activate],
        activate,
        registry=default_registry(),
    )

    assert waiting == play
    assert ready == activate


def test_strategy_skips_unproductive_shadow_king() -> None:
    strategy = DeckStrategy(
        conditional_play={
            "ShadowKing": {"min_reset_benefit": 2},
        }
    )
    observation = _observation(hand=["ShadowKing", "WildChild"])
    shadow_king = Action.play(1, 0, "ShadowKing")
    wild_child = Action.play(2, 1, "WildChild")

    chosen = strategy.adjust(
        observation,
        [shadow_king, wild_child],
        shadow_king,
        registry=default_registry(),
    )

    assert chosen == wild_child


def test_strategy_allows_shadow_king_against_enemy_buffs() -> None:
    strategy = DeckStrategy(
        conditional_play={
            "ShadowKing": {"min_reset_benefit": 2},
        }
    )
    observation = _observation(
        hand=["ShadowKing", "WildChild"],
        board=[
            [[], [], []],
            [
                [{"def_id": "Kraven", "power": 7, "location": 0}],
                [],
                [],
            ],
        ],
    )
    shadow_king = Action.play(1, 0, "ShadowKing")
    wild_child = Action.play(2, 1, "WildChild")

    chosen = strategy.adjust(
        observation,
        [shadow_king, wild_child],
        shadow_king,
        registry=default_registry(),
    )

    assert chosen == shadow_king


def test_strategy_avoids_playing_fantomex_too_late() -> None:
    strategy = DeckStrategy(play_by_turn={"Fantomex": 5})
    observation = _observation(turn=6, hand=["Fantomex", "WildChild"])
    fantomex = Action.play(1, 0, "Fantomex")
    wild_child = Action.play(2, 1, "WildChild")

    chosen = strategy.adjust(
        observation,
        [fantomex, wild_child],
        fantomex,
        registry=default_registry(),
    )

    assert chosen.type is ActionType.PLAY
    assert chosen.card_def_id == "WildChild"


def test_strategy_plays_marvel_boy_before_venus_in_archived_deck() -> None:
    strategy = DeckStrategy.load(
        Path(__file__).resolve().parent.parent
        / "runs"
        / "archive"
        / "current-deck-venus-kitty-20261127"
        / "current-deck.strategy.json"
    )
    observation = _observation(hand=["MarvelBoy", "Venus"])
    marvel_boy = Action.play(1, 0, "MarvelBoy")
    marvel_boy_same_lane = Action.play(1, 1, "MarvelBoy")
    venus = Action.play(2, 1, "Venus")

    chosen = strategy.adjust(
        observation,
        [marvel_boy, marvel_boy_same_lane, venus],
        venus,
        registry=default_registry(),
    )

    assert chosen == Action.play(1, 1, "MarvelBoy")


def test_strategy_skips_venus_without_a_permanent_buff_enabler() -> None:
    strategy = DeckStrategy(
        combo_requirements={
            "Venus": {
                "requires_any_in_play": [
                    "MarvelBoy",
                    "JaneFosterFracturedFrontier",
                ]
            }
        }
    )
    observation = _observation(hand=["Venus", "KittyPryde"])
    venus = Action.play(1, 0, "Venus")
    kitty = Action.play(2, 1, "KittyPryde")

    skipped = strategy.adjust(
        observation,
        [venus, kitty],
        venus,
        registry=default_registry(),
    )
    observation["board"][0][0] = [
        {"def_id": "MarvelBoy", "power": 2}
    ]
    enabled = strategy.adjust(
        observation,
        [venus, kitty],
        venus,
        registry=default_registry(),
    )

    assert skipped == kitty
    assert enabled == venus


def test_strategy_never_skips_available_thanos() -> None:
    strategy = DeckStrategy(
        priority_cards=("ThanosFracturedFrontier",),
    )
    observation = _observation(
        turn=5,
        hand=["KittyPryde", "ThanosFracturedFrontier"],
    )
    kitty = Action.play(1, 0, "KittyPryde")
    thanos = Action.play(2, 1, "ThanosFracturedFrontier")

    chosen = strategy.adjust(
        observation,
        [kitty, thanos],
        kitty,
        registry=default_registry(),
    )

    assert chosen == thanos


def test_strategy_uses_nico_destroy_spell_on_a_low_power_reveal_card() -> None:
    strategy = DeckStrategy(
        nico_spell_priorities={
            "2": {
                "prefer_keywords": ["on_reveal"],
                "prefer_low_power": True,
            }
        }
    )
    observation = _observation(
        turn=4,
        hand=["MarvelBoy", "AmericaChavez"],
    )
    observation["special_state"] = {
        "nico": {"source_eid": 9, "spell": 2},
        "thanos": {"quickdraw": False, "loaded_shots": []},
    }
    marvel_boy = Action.play(1, 0, "MarvelBoy")
    america = Action.play(2, 1, "AmericaChavez")

    chosen = strategy.adjust(
        observation,
        [marvel_boy, america],
        marvel_boy,
        registry=default_registry(),
    )

    assert chosen == america


def test_strategy_uses_nico_reality_spell_on_limbo_before_turn_seven() -> None:
    strategy = DeckStrategy(
        nico_spell_priorities={
            "5": {
                "prefer_locations": ["Limbo"],
                "prefer_turn": 6,
            }
        }
    )
    observation = _observation(
        turn=6,
        hand=["MarvelBoy", "KittyPryde"],
    )
    observation["locations"] = [
        {"def_id": "Ruins", "revealed": True},
        {"def_id": "Limbo", "revealed": True},
        {"def_id": "Wakanda", "revealed": True},
    ]
    observation["special_state"] = {
        "nico": {"source_eid": 9, "spell": 5},
        "thanos": {"quickdraw": False, "loaded_shots": []},
    }
    marvel_boy = Action.play(1, 0, "MarvelBoy")
    kitty = Action.play(2, 1, "KittyPryde")

    chosen = strategy.adjust(
        observation,
        [marvel_boy, kitty],
        marvel_boy,
        registry=default_registry(),
    )

    assert chosen == kitty


def test_strategy_avoids_soul_shot_lane_with_negative_enemy_power() -> None:
    strategy = DeckStrategy(
        thanos_lane_rules={
            "high_value_copy_targets": ["Venus", "MarvelBoy"],
        }
    )
    observation = _observation(
        turn=6,
        hand=["ThanosFracturedFrontier"],
        board=[
            [[], [], []],
            [
                [{"def_id": "Hulk", "power": 12}],
                [],
                [{"def_id": "Hood", "power": -3}],
            ],
        ],
    )
    observation["special_state"] = {
        "nico": None,
        "thanos": {
            "quickdraw": True,
            "loaded_shots": ["SoulShot"],
        },
    }
    lane0 = Action.play(1, 0, "ThanosFracturedFrontier")
    lane1 = Action.play(1, 1, "ThanosFracturedFrontier")
    lane2 = Action.play(1, 2, "ThanosFracturedFrontier")

    chosen = strategy.adjust(
        observation,
        [lane0, lane1, lane2],
        lane2,
        registry=default_registry(),
    )

    assert chosen == lane0


def test_strategy_uses_reality_shot_target_not_any_high_value_card() -> None:
    strategy = DeckStrategy(
        thanos_lane_rules={
            "high_value_copy_targets": [
                "Venus",
                "MarvelBoy",
                "JaneFosterFracturedFrontier",
            ],
        }
    )
    observation = _observation(
        turn=6,
        hand=["ThanosFracturedFrontier"],
        board=[
            [
                [
                    {"def_id": "NicoMinoru", "power": 2},
                    {"def_id": "Venus", "power": 2},
                ],
                [{"def_id": "MarvelBoy", "power": 2}],
                [],
            ],
            [[], [], []],
        ],
    )
    observation["special_state"] = {
        "nico": None,
        "thanos": {
            "quickdraw": True,
            "loaded_shots": ["RealityShot"],
        },
    }
    lane0 = Action.play(1, 0, "ThanosFracturedFrontier")
    lane1 = Action.play(1, 1, "ThanosFracturedFrontier")
    lane2 = Action.play(1, 2, "ThanosFracturedFrontier")

    chosen = strategy.adjust(
        observation,
        [lane0, lane1, lane2],
        lane0,
        registry=default_registry(),
    )

    assert chosen == lane1


def test_strategy_places_nebula_in_the_hostile_losing_lane() -> None:
    strategy = DeckStrategy(
        placement_rules={
            "max_stack_advantage": 1,
            "card_location_preferences": {
                "Nebula": ["negative_power", "losing"],
            },
        }
    )
    observation = _observation(hand=["Nebula"])
    observation["locations"] = [
        {"player1_power": 8, "player2_power": 1},
        {"player1_power": 4, "player2_power": 0},
        {"player1_power": -3, "player2_power": 8},
    ]
    lane0 = Action.play(1, 0, "Nebula")
    lane1 = Action.play(1, 1, "Nebula")
    lane2 = Action.play(1, 2, "Nebula")

    chosen = strategy.adjust(
        observation,
        [lane0, lane1, lane2],
        lane0,
        registry=default_registry(),
    )

    assert chosen == lane2


def test_strategy_places_adam_warlock_in_the_winning_lane() -> None:
    strategy = DeckStrategy(
        placement_rules={
            "card_location_preferences": {
                "AdamWarlock": ["winning"],
            },
        }
    )
    observation = _observation(hand=["AdamWarlock"])
    observation["locations"] = [
        {"player1_power": 1, "player2_power": 8},
        {"player1_power": 3, "player2_power": 3},
        {"player1_power": 9, "player2_power": 2},
    ]
    lane0 = Action.play(1, 0, "AdamWarlock")
    lane1 = Action.play(1, 1, "AdamWarlock")
    lane2 = Action.play(1, 2, "AdamWarlock")

    chosen = strategy.adjust(
        observation,
        [lane0, lane1, lane2],
        lane1,
        registry=default_registry(),
    )

    assert chosen == lane2


def test_strategy_uses_kitty_to_fill_a_location() -> None:
    strategy = DeckStrategy(
        placement_rules={
            "max_stack_advantage": 1,
            "card_location_preferences": {
                "KittyPryde": ["fills", "most_cards"],
            },
        }
    )
    observation = _observation(
        hand=["KittyPryde"],
        board=[
            [
                [
                    {"def_id": "A"},
                    {"def_id": "B"},
                    {"def_id": "C"},
                ],
                [
                    {"def_id": "D"},
                    {"def_id": "E"},
                    {"def_id": "F"},
                    {"def_id": "G"},
                ],
                [{"def_id": "F"}],
            ],
            [[], [], []],
        ],
    )
    lane0 = Action.play(1, 0, "KittyPryde")
    lane1 = Action.play(1, 1, "KittyPryde")
    lane2 = Action.play(1, 2, "KittyPryde")

    chosen = strategy.adjust(
        observation,
        [lane0, lane1, lane2],
        lane0,
        registry=default_registry(),
    )

    assert chosen == lane1


def test_strategy_prioritizes_an_early_setup_card_on_its_turn() -> None:
    strategy = DeckStrategy(
        priority_on_turns={1: ("Zabu",)},
    )
    observation = _observation(turn=1, hand=["IronLad", "Zabu"])
    iron_lad = Action.play(1, 0, "IronLad")
    zabu_same_lane = Action.play(2, 0, "Zabu")
    zabu = Action.play(2, 1, "Zabu")

    chosen = strategy.adjust(
        observation,
        [iron_lad, zabu_same_lane, zabu],
        iron_lad,
        registry=default_registry(),
    )

    assert chosen == Action.play(2, 0, "Zabu")


def test_strategy_does_not_override_a_model_retreat_with_a_combo_priority() -> None:
    strategy = DeckStrategy(
        priority_on_turns={4: ("Zabu",)},
    )
    observation = _observation(hand=["Zabu"])
    zabu = Action.play(1, 0, "Zabu")
    retreat = Action.retreat()

    chosen = strategy.adjust(
        observation,
        [zabu, retreat],
        retreat,
        registry=default_registry(),
    )

    assert chosen == retreat


def test_strategy_retreats_from_a_snapped_two_lane_loss() -> None:
    strategy = DeckStrategy(
        retreat_rules={
            "min_turn": 5,
            "require_opponent_snap": True,
            "losing_lanes": 2,
            "deficit": 6,
        }
    )
    observation = _observation(turn=5, hand=["IronLad"])
    observation["opponent_snaps"] = 1
    observation["stake"] = 2
    observation["lane_power"] = [[1, 2, 9], [5, 8, 0]]
    play = Action.play(1, 0, "IronLad")
    retreat = Action.retreat()

    chosen = strategy.adjust(
        observation,
        [play, retreat],
        play,
        registry=default_registry(),
    )

    assert chosen == retreat


def test_strategy_holds_when_the_snap_deficit_is_small() -> None:
    strategy = DeckStrategy(
        retreat_rules={
            "min_turn": 5,
            "require_opponent_snap": True,
            "losing_lanes": 2,
            "deficit": 6,
        }
    )
    observation = _observation(turn=5, hand=["IronLad"])
    observation["opponent_snaps"] = 1
    observation["stake"] = 2
    observation["lane_power"] = [[3, 4, 9], [5, 6, 0]]
    play = Action.play(1, 0, "IronLad")
    retreat = Action.retreat()

    chosen = strategy.adjust(
        observation,
        [play, retreat],
        play,
        registry=default_registry(),
    )

    assert chosen == play


def test_strategy_rejects_a_blind_first_turn_snap() -> None:
    strategy = DeckStrategy(
        snap_rules={
            "min_turn": 4,
            "min_winning_lanes": 2,
            "min_total_advantage": 0,
        }
    )
    observation = _observation(turn=1, hand=["Zabu"])
    play = Action.play(1, 1, "Zabu")
    snap = Action.snap()

    chosen = strategy.adjust(
        observation,
        [play, snap],
        snap,
        registry=default_registry(),
    )

    assert chosen == play


def test_strategy_allows_a_snap_while_winning_two_lanes() -> None:
    strategy = DeckStrategy(
        snap_rules={
            "min_turn": 4,
            "min_winning_lanes": 2,
            "min_total_advantage": 0,
        }
    )
    observation = _observation(turn=4, hand=["IronLad"])
    observation["lane_power"] = [[8, 7, 2], [3, 4, 9]]
    snap = Action.snap()
    play = Action.play(1, 0, "IronLad")

    chosen = strategy.adjust(
        observation,
        [play, snap],
        snap,
        registry=default_registry(),
    )

    assert chosen == snap


def test_strategy_forces_a_snap_with_all_lanes_safely_ahead() -> None:
    strategy = DeckStrategy(
        snap_rules={
            "force_min_turn": 5,
            "force_min_winning_lanes": 3,
            "force_min_total_advantage": 6,
        }
    )
    observation = _observation(turn=5, hand=["IronLad"])
    observation["lane_power"] = [[8, 7, 6], [3, 4, 2]]
    play = Action.play(1, 0, "IronLad")
    snap = Action.snap()

    chosen = strategy.adjust(
        observation,
        [play, snap],
        play,
        registry=default_registry(),
    )

    assert chosen == snap


def test_strategy_activates_warlock_only_while_it_can_reduce_hand_cost() -> None:
    strategy = DeckStrategy(
        activation_rules={
            "Warlock": {
                "min_unspent_energy": 1,
                "min_hand": 1,
            }
        }
    )
    observation = _observation(
        turn=4,
        hand=["Warlock", "IronLad"],
        board=[
            [[{"eid": 9, "def_id": "Warlock", "slot_index": 0}]],
            [[], [], []],
        ],
    )
    observation["energy"] = 2
    activate = Action.activate(9, "Warlock")
    play = Action.play(2, 1, "IronLad")

    chosen = strategy.adjust(
        observation,
        [play, activate],
        play,
        registry=default_registry(),
    )

    assert chosen == activate


def test_strategy_uses_jocasta_only_beside_warlock() -> None:
    strategy = DeckStrategy(
        activation_rules={
            "Jocasta": {"same_lane_in_play": "Warlock"},
        }
    )
    observation = _observation(
        hand=["Jocasta"],
        board=[
            [
                [],
                [],
                [
                    {"eid": 8, "def_id": "Warlock", "slot_index": 0},
                    {"eid": 9, "def_id": "Jocasta", "slot_index": 1},
                ],
            ],
            [[], [], []],
        ],
    )
    activate = Action.activate(9, "Jocasta")
    end_turn = Action.end_turn()

    chosen = strategy.adjust(
        observation,
        [activate, end_turn],
        end_turn,
        registry=default_registry(),
    )

    assert chosen == activate


def test_strategy_preserves_exactly_one_card_for_doom_2099() -> None:
    strategy = DeckStrategy(
        max_plays_when_in_play={
            "Doom2099": {"max_plays": 1, "through_turn": 6},
        }
    )
    observation = _observation(
        turn=4,
        hand=["IronLad"],
        board=[
            [[{"eid": 9, "def_id": "Doom2099", "slot_index": 0}]],
            [[], [], []],
        ],
    )
    observation["history"] = [
        {
            "event": "play",
            "player": 0,
            "turn": 4,
            "def_id": "Doom2099",
        }
    ]
    iron_lad = Action.play(1, 1, "IronLad")
    end_turn = Action.end_turn()

    chosen = strategy.adjust(
        observation,
        [iron_lad, end_turn],
        iron_lad,
        registry=default_registry(),
    )

    assert chosen == end_turn


def test_strategy_prioritizes_doom_2099_and_preserves_model_lane() -> None:
    strategy = DeckStrategy(priority_cards=("Doom2099",))
    observation = _observation(
        turn=4,
        hand=["IronLad", "Doom2099"],
    )
    iron_lad = Action.play(1, 0, "IronLad")
    doom_lane0 = Action.play(2, 0, "Doom2099")
    doom_lane1 = Action.play(2, 1, "Doom2099")

    chosen = strategy.adjust(
        observation,
        [iron_lad, doom_lane0, doom_lane1],
        iron_lad,
        registry=default_registry(),
    )

    assert chosen == doom_lane0


def test_exactly_one_play_reads_live_owner_history() -> None:
    strategy = DeckStrategy(
        max_plays_when_in_play={
            "Doom2099": {"max_plays": 1, "through_turn": 6},
        }
    )
    observation = _observation(
        turn=4,
        hand=["DraxAvatarOfLife"],
        board=[
            [[{"eid": 9, "def_id": "Doom2099", "slot_index": 0}]],
            [[], [], []],
        ],
    )
    observation["history"] = [
        {
            "event": "play",
            "owner": 0,
            "turn": 4,
            "def_id": "Doom2099",
        }
    ]
    drax = Action.play(1, 1, "DraxAvatarOfLife")
    end_turn = Action.end_turn()

    chosen = strategy.adjust(
        observation,
        [drax, end_turn],
        drax,
        registry=default_registry(),
    )

    assert chosen == end_turn


def test_play_selection_fills_energy_then_prefers_total_power() -> None:
    strategy = DeckStrategy(
        play_selection={
            "maximize_energy": True,
            "tie_break": "total_power",
        }
    )
    observation = _observation(
        turn=5,
        hand=["EnSabahNur", "Zabu", "DrDoom"],
    )
    observation["energy"] = 5
    en_sabah = Action.play(1, 1, "EnSabahNur")
    zabu = Action.play(2, 1, "Zabu")
    dr_doom = Action.play(3, 1, "DrDoom")

    chosen = strategy.adjust(
        observation,
        [en_sabah, zabu, dr_doom],
        zabu,
        registry=default_registry(),
    )

    assert chosen == en_sabah


def test_energy_bundle_precedes_priority_card_that_strands_energy() -> None:
    strategy = DeckStrategy(
        priority_on_turns={5: ("IronMan",)},
        play_selection={"maximize_energy": True},
    )
    observation = _observation(
        turn=5,
        hand=["IronMan", "KaZar", "Colossus"],
        board=[[[], [], []], [[], [], []]],
    )
    observation["energy"] = 6
    observation["hand"] = [
        {"eid": 1, "def_id": "IronMan", "cost": 5, "power": 0},
        {"eid": 2, "def_id": "KaZar", "cost": 4, "power": 6},
        {"eid": 3, "def_id": "Colossus", "cost": 2, "power": 2},
    ]
    iron_man = Action.play(1, 0, "IronMan")
    kazar = Action.play(2, 0, "KaZar")
    colossus = Action.play(3, 1, "Colossus")

    chosen = strategy.adjust(
        observation,
        [iron_man, kazar, colossus],
        iron_man,
        registry=default_registry(),
    )

    assert chosen.card_def_id == "KaZar"


def test_strategy_avoids_filling_a_lane_before_turn_six() -> None:
    strategy = DeckStrategy(
        lane_occupancy_rules={"avoid_filling_before_turn": 6},
        placement_rules={"auto_spread": True},
    )
    observation = _observation(
        turn=5,
        hand=["IronLad"],
        board=[
            [
                [
                    {"def_id": "A"},
                    {"def_id": "B"},
                    {"def_id": "C"},
                    {"def_id": "D"},
                ],
                [{"def_id": "D"}, {"def_id": "E"}],
                [],
            ],
            [[], [], []],
        ],
    )
    lane0 = Action.play(1, 0, "IronLad")
    lane1 = Action.play(1, 1, "IronLad")
    lane2 = Action.play(1, 2, "IronLad")

    chosen = strategy.adjust(
        observation,
        [lane0, lane1, lane2],
        lane0,
        registry=default_registry(),
    )

    assert chosen == lane2


def test_strategy_ends_turn_when_every_lane_would_fill_before_six() -> None:
    strategy = DeckStrategy(
        lane_occupancy_rules={"avoid_filling_before_turn": 6},
    )
    observation = _observation(
        turn=5,
        hand=["IronLad"],
        board=[
            [
                [
                    {"def_id": "A"},
                    {"def_id": "B"},
                    {"def_id": "C"},
                    {"def_id": "D"},
                ],
                [
                    {"def_id": "D"},
                    {"def_id": "E"},
                    {"def_id": "F"},
                    {"def_id": "G"},
                ],
                [
                    {"def_id": "G"},
                    {"def_id": "H"},
                    {"def_id": "I"},
                    {"def_id": "J"},
                ],
            ],
            [[], [], []],
        ],
    )
    lane0 = Action.play(1, 0, "IronLad")
    lane1 = Action.play(1, 1, "IronLad")
    lane2 = Action.play(1, 2, "IronLad")
    end_turn = Action.end_turn()

    chosen = strategy.adjust(
        observation,
        [lane0, lane1, lane2, end_turn],
        lane0,
        registry=default_registry(),
    )

    assert chosen == end_turn


def test_strategy_allows_filling_lanes_on_turn_six() -> None:
    strategy = DeckStrategy(
        lane_occupancy_rules={"avoid_filling_before_turn": 6},
    )
    observation = _observation(
        turn=6,
        hand=["IronLad"],
        board=[
            [
                [{"def_id": "A"}, {"def_id": "B"}, {"def_id": "C"}],
                [],
                [],
            ],
            [[], [], []],
        ],
    )
    lane0 = Action.play(1, 0, "IronLad")
    end_turn = Action.end_turn()

    chosen = strategy.adjust(
        observation,
        [lane0, end_turn],
        lane0,
        registry=default_registry(),
    )

    assert chosen == lane0


def test_strategy_places_en_sabah_nur_to_complete_front_rows() -> None:
    strategy = DeckStrategy(
        placement_rules={
            "card_location_preferences": {
                "EnSabahNur": ["fewest_front_row_cards", "losing"],
            }
        }
    )
    observation = _observation(hand=["EnSabahNur"])
    observation["board"][0] = [
        [
            {"eid": 1, "def_id": "Zabu", "slot_index": 0},
            {"eid": 2, "def_id": "CaptainBritain", "slot_index": 1},
        ],
        [{"eid": 3, "def_id": "Warlock", "slot_index": 0}],
        [
            {"eid": 4, "def_id": "ArthurPendragon", "slot_index": 0},
            {"eid": 5, "def_id": "IronLad", "slot_index": 1},
        ],
    ]
    observation["locations"] = [
        {"player1_power": 10, "player2_power": 2},
        {"player1_power": 4, "player2_power": 9},
        {"player1_power": 8, "player2_power": 2},
    ]
    lane0 = Action.play(1, 0, "EnSabahNur")
    lane1 = Action.play(1, 1, "EnSabahNur")
    lane2 = Action.play(1, 2, "EnSabahNur")

    chosen = strategy.adjust(
        observation,
        [lane0, lane1, lane2],
        lane0,
        registry=default_registry(),
    )

    assert chosen == lane1


def test_strategy_targets_cosmic_ghost_rider_at_enemy_front_text() -> None:
    strategy = DeckStrategy(
        placement_rules={
            "card_location_preferences": {
                "CosmicGhostRider": [
                    "enemy_front_text",
                    "enemy_front_cards",
                ],
            }
        }
    )
    observation = _observation(hand=["CosmicGhostRider"])
    observation["board"][1] = [
        [],
        [
            {"eid": 20, "def_id": "IronLad", "slot_index": None},
            {"eid": 21, "def_id": "Hulk", "slot_index": 1},
        ],
        [
            {"eid": 22, "def_id": "Hulk", "slot_index": 2},
            {"eid": 23, "def_id": "Hulk", "slot_index": 3},
        ],
    ]
    lane0 = Action.play(1, 0, "CosmicGhostRider")
    lane1 = Action.play(1, 1, "CosmicGhostRider")
    lane2 = Action.play(1, 2, "CosmicGhostRider")

    chosen = strategy.adjust(
        observation,
        [lane0, lane1, lane2],
        lane0,
        registry=default_registry(),
    )

    assert chosen == lane1


def test_strategy_places_jocasta_beside_warlock() -> None:
    strategy = DeckStrategy(
        placement_rules={
            "card_location_preferences": {
                "Jocasta": ["same_lane_as:Warlock", "fewest_cards"],
            }
        }
    )
    observation = _observation(hand=["Jocasta"])
    observation["board"][0][2] = [
        {"eid": 9, "def_id": "Warlock", "slot_index": 0}
    ]
    lane0 = Action.play(1, 0, "Jocasta")
    lane1 = Action.play(1, 1, "Jocasta")
    lane2 = Action.play(1, 2, "Jocasta")

    chosen = strategy.adjust(
        observation,
        [lane0, lane1, lane2],
        lane0,
        registry=default_registry(),
    )

    assert chosen == lane2


def test_combo_agent_applies_the_strategy_to_its_base_move() -> None:
    strategy = DeckStrategy(
        ordering_pairs=(("Zabu", "IronLad"),),
    )
    observation = _observation(turn=4, hand=["IronLad", "Zabu"])
    iron_lad = Action.play(1, 0, "IronLad")
    zabu_same_lane = Action.play(2, 0, "Zabu")
    zabu = Action.play(2, 1, "Zabu")
    agent = ComboAgent(strategy)

    chosen = agent.act(
        observation,
        [iron_lad, zabu_same_lane, zabu, Action.end_turn()],
    )

    assert chosen == Action.play(2, 0, "Zabu")
