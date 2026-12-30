from __future__ import annotations

import pytest
import torch

from snapbot.cards import default_registry
from snapbot.cards.registry import Registry
from snapbot.catalog import CatalogStore
from snapbot.paths import DATA_DIR
from snapbot.ml.action_preview import (
    ACTION_PREVIEW_FEATURES,
    action_preview_feature,
    encode_action_previews,
    location_effect_signature,
)
from snapbot.ml.model import (
    ModelConfig,
    SnapPolicy,
    batch_from_samples,
    empty_batch,
)
from snapbot.ml.tensorizer import CardVocab, encode_observation


REGISTRY = default_registry()


def _card(
    eid: int,
    def_id: str,
    *,
    cost: int | None = None,
    power: int = 1,
    revealed: bool = True,
) -> dict:
    spec = REGISTRY.try_card(def_id)
    return {
        "eid": eid,
        "def_id": def_id,
        "cost": spec.cost if cost is None and spec else (cost or 0),
        "initial_cost": (
            spec.cost if cost is None and spec else (cost or 0)
        ),
        "power": spec.power if spec else power,
        "revealed": revealed,
    }


def _observation(
    hand: list[dict],
    board_lanes: list[list[dict]] | None = None,
    *,
    locations: tuple[str, str, str] = ("Ruins", "Ruins", "Ruins"),
    turn: int = 2,
    total_turns: int = 6,
    deck_count: int = 3,
    deck: list[str] | None = None,
    history: list[dict] | None = None,
    pending_choice: dict | None = None,
) -> dict:
    lanes = board_lanes or [[], [], []]
    observation = {
        "turn": turn,
        "total_turns": total_turns,
        "player": 0,
        "energy": 6,
        "max_energy": 6,
        "deck_count": deck_count,
        "deck": list(deck or ()),
        "hand": hand,
        "hand_count": len(hand),
        "board": [lanes, [[], [], []]],
        "lane_power": [[0, 0, 0], [0, 0, 0]],
        "locations": [
            {"def_id": def_id, "revealed": True} for def_id in locations
        ],
        "history": history or [],
        "available_moves": [],
        "available_activates": [],
    }
    if pending_choice is not None:
        observation["pending_choice"] = pending_choice
    return observation


def _allocation_observation(
    hand: list[dict],
    *,
    own_power: list[float],
    opponent_power: list[float],
    own_counts: tuple[int, int, int] = (1, 1, 1),
    opponent_counts: tuple[int, int, int] = (1, 1, 1),
    locations: tuple[str, str, str] = ("Ruins", "Ruins", "Ruins"),
) -> dict:
    observation = _observation(
        hand,
        locations=locations,
    )
    board = [[], []]
    eid = 1_000
    for owner, counts in enumerate((own_counts, opponent_counts)):
        for count in counts:
            lane = []
            for _ in range(count):
                card = _card(eid, "Hulk", power=0)
                card["power"] = 0
                lane.append(card)
                eid += 1
            board[owner].append(lane)
    observation["board"] = board
    observation["lane_power"] = [
        list(own_power),
        list(opponent_power),
    ]
    return observation


def _feature(
    observation: dict,
    *,
    hand_slot: int,
    location: int,
    name: str,
    registry: Registry = REGISTRY,
) -> float:
    rows = encode_action_previews(observation, registry=registry)
    index = action_preview_feature(name)
    return float(rows[hand_slot * 3 + location, index])


def test_jubilee_previews_success_only_when_a_slot_and_deck_card_exist() -> None:
    ordinary = [_card(index + 1, "Hulk") for index in range(2)]
    jubilee = {**_card(10, "Jubilee"), "cost": 4, "power": 1}
    with_space = _observation([jubilee], [ordinary, [], []], deck_count=1)
    no_deck = _observation([jubilee], [ordinary, [], []], deck_count=0)

    assert _feature(
        with_space,
        hand_slot=0,
        location=0,
        name="predicted_successful_deploys",
    ) == 0.25
    assert _feature(
        with_space,
        hand_slot=0,
        location=0,
        name="required_total_slots",
    ) == 0.5
    assert _feature(
        no_deck,
        hand_slot=0,
        location=0,
        name="predicted_successful_deploys",
    ) == 0.0
    assert _feature(
        no_deck,
        hand_slot=0,
        location=0,
        name="predicted_empty_deploys",
    ) == 0.0


def test_placeholder_before_jubilee_causes_an_empty_pull() -> None:
    board = [
        _card(1, "Hulk"),
        _card(2, "Hulk"),
        _card(3, "Hulk", revealed=False),
    ]
    jubilee = {**_card(10, "Jubilee"), "cost": 4, "power": 1}
    observation = _observation([jubilee], [board, [], []], deck_count=2)

    assert _feature(
        observation,
        hand_slot=0,
        location=0,
        name="free_slots_after_candidate",
    ) == 0.0
    assert _feature(
        observation,
        hand_slot=0,
        location=0,
        name="predicted_successful_deploys",
    ) == 0.0
    assert _feature(
        observation,
        hand_slot=0,
        location=0,
        name="predicted_empty_deploys",
    ) == 0.25


def test_second_card_can_block_an_already_staged_jubilee() -> None:
    jubilee_card = _card(10, "Jubilee", revealed=False)
    placeholder = _card(11, "Hulk", cost=2)
    ordinary = [_card(1, "Hulk"), _card(2, "Hulk")]
    observation = _observation(
        [placeholder],
        [ordinary + [jubilee_card], [], []],
        deck_count=2,
    )

    same_lane = encode_action_previews(observation)[0]
    other_lane = encode_action_previews(observation)[1]
    pending = action_preview_feature("pending_deploys_now")
    with_candidate = action_preview_feature("pending_deploys_with_candidate")
    delta = action_preview_feature("pending_deploy_delta")
    blocked = action_preview_feature("blocks_pending_deploy")

    assert same_lane[pending] == 0.25
    assert same_lane[with_candidate] == 0.0
    assert same_lane[delta] == -0.25
    assert same_lane[blocked] == 1.0
    assert other_lane[pending] == 0.25
    assert other_lane[with_candidate] == 0.25
    assert other_lane[delta] == 0.0
    assert other_lane[blocked] == 0.0


def test_staged_self_destroy_frees_space_before_jubilee_resolves() -> None:
    registry = Registry.from_json(
        [
            {
                "card_def_id": "TestDestroy",
                "name": "Test Destroy",
                "cost": 2,
                "power": 1,
                "triggers": [
                    {
                        "event": "on_reveal",
                        "effects": [{"op": "destroy", "target": "self"}],
                    }
                ],
            },
            {
                "card_def_id": "Jubilee",
                "name": "Jubilee",
                "cost": 4,
                "power": 1,
                "triggers": [
                    {
                        "event": "on_reveal",
                        "effects": [{"op": "play_deck_top_here"}],
                    }
                ],
            },
        ],
        [{"def_id": "Ruins", "name": "Ruins"}],
    )
    board = [_card(1, "Hulk"), _card(2, "Hulk")]
    staged = {"eid": 3, "def_id": "TestDestroy", "cost": 2, "power": 1, "revealed": False}
    jubilee = {"eid": 10, "def_id": "Jubilee", "cost": 4, "power": 1, "revealed": True}
    observation = _observation([jubilee], [board + [staged], [], []], deck_count=1)

    rows = encode_action_previews(observation, registry=registry)
    row = rows[0]

    assert row[action_preview_feature("predicted_successful_deploys")] == 0.25


def test_random_staged_movement_is_marked_uncertain() -> None:
    registry = Registry.from_json(
        [
            {
                "card_def_id": "TestRandomMove",
                "name": "Test Random Move",
                "cost": 2,
                "power": 1,
                "triggers": [
                    {
                        "event": "on_reveal",
                        "effects": [{"op": "move_self_random"}],
                    }
                ],
            },
            {
                "card_def_id": "Hulk",
                "name": "Hulk",
                "cost": 6,
                "power": 12,
            },
            {
                "card_def_id": "Jubilee",
                "name": "Jubilee",
                "cost": 4,
                "power": 1,
                "triggers": [
                    {
                        "event": "on_reveal",
                        "effects": [{"op": "play_deck_top_here"}],
                    }
                ],
            },
        ],
        [{"def_id": "Ruins", "name": "Ruins"}],
    )
    board = [_card(1, "Hulk"), _card(2, "Hulk")]
    staged = {
        "eid": 3,
        "def_id": "TestRandomMove",
        "cost": 2,
        "power": 1,
        "revealed": False,
    }
    jubilee = {"eid": 10, "def_id": "Jubilee", "cost": 4, "power": 1}
    observation = _observation([jubilee], [board + [staged], [], []], deck_count=1)

    rows = encode_action_previews(observation, registry=registry)

    assert rows[0, action_preview_feature("preview_uncertain")] == 1.0


def test_dragon_lord_uses_the_same_extra_slot_contract() -> None:
    dragon = {
        **_card(10, "DragonLord"),
        "cost": 5,
        "power": 5,
    }
    hulk = _card(11, "Hulk")
    two_free = _observation([dragon, hulk], [[_card(1, "Hulk")], [], []])
    one_free = _observation(
        [dragon, hulk],
        [[_card(1, "Hulk"), _card(2, "Hulk"), _card(3, "Hulk")], [], []],
    )
    last_hand_card = _observation([dragon], [[_card(1, "Hulk")], [], []])

    for observation, success, empty in (
        (two_free, 0.25, 0.0),
        (one_free, 0.0, 0.25),
        (last_hand_card, 0.0, 0.0),
    ):
        assert _feature(
            observation,
            hand_slot=0,
            location=0,
            name="predicted_successful_deploys",
        ) == success
        assert _feature(
            observation,
            hand_slot=0,
            location=0,
            name="predicted_empty_deploys",
        ) == empty


def test_dragon_lord_exposes_remaining_hand_pull_value_for_the_actual_slot() -> None:
    hulk = _card(1, "Hulk")
    dragon = {**_card(2, "DragonLord"), "cost": 5, "power": 5}
    misty = _card(3, "MistyKnight")
    observation = _observation([hulk, dragon, misty])

    rows = encode_action_previews(observation)
    row = rows[1 * 3]

    assert row[action_preview_feature("same_lane_hand_pull_expected_power")] == (
        pytest.approx((12 + 2) / 2 / 20)
    )
    assert row[action_preview_feature("same_lane_hand_pull_best_power")] == (
        pytest.approx(12 / 20)
    )


def test_jubilee_exposes_remaining_deck_pull_value() -> None:
    jubilee = {**_card(10, "Jubilee"), "cost": 4, "power": 1}
    observation = _observation(
        [jubilee],
        deck=["Hulk", "MistyKnight", "Hulk"],
        deck_count=3,
    )

    row = encode_action_previews(observation)[0]

    assert row[
        action_preview_feature("same_lane_deck_pull_expected_power")
    ] == pytest.approx((12 + 2 + 12) / 3 / 20)
    assert row[
        action_preview_feature("same_lane_deck_pull_high_power_fraction")
    ] == pytest.approx(2 / 3)


def test_same_location_generation_uses_generic_extra_slot_and_capacity() -> None:
    registry = Registry.from_json(
        [
            {
                "card_def_id": "TestDrop",
                "name": "Test Drop",
                "cost": 4,
                "power": 4,
                "triggers": [
                    {
                        "event": "on_reveal",
                        "effects": [
                            {
                                "op": "add_to_self_location",
                                "card_def_id": "TestToken",
                            }
                        ],
                    }
                ],
            },
            {
                "card_def_id": "TestToken",
                "name": "Test Token",
                "cost": 0,
                "power": 0,
            },
        ],
        [
            {
                "def_id": "Restricted",
                "name": "Restricted",
                "effects": [{"op": "location_capacity", "amount": 1}],
            },
            {"def_id": "Ruins", "name": "Ruins"},
        ],
    )
    candidate = {
        "eid": 10,
        "def_id": "TestDrop",
        "cost": 4,
        "initial_cost": 4,
        "power": 4,
        "revealed": True,
    }
    observation = _observation(
        [candidate],
        locations=("Restricted", "Ruins", "Ruins"),
    )

    rows = encode_action_previews(observation, registry=registry)
    restricted = rows[0]
    normal = rows[1]

    assert restricted[action_preview_feature("current_free_slots")] == 0.25
    assert restricted[action_preview_feature("free_slots_after_candidate")] == 0.0
    assert restricted[action_preview_feature("required_total_slots")] == 0.5
    assert restricted[action_preview_feature("predicted_successful_deploys")] == 0.0
    assert restricted[action_preview_feature("predicted_empty_deploys")] == 0.25
    assert normal[action_preview_feature("current_free_slots")] == 1.0
    assert normal[action_preview_feature("free_slots_after_candidate")] == 0.75
    assert normal[action_preview_feature("required_total_slots")] == 0.5
    assert normal[action_preview_feature("predicted_successful_deploys")] == 0.25
    assert normal[action_preview_feature("predicted_empty_deploys")] == 0.0


def test_here_token_generation_counts_each_missing_slot() -> None:
    registry = Registry.from_json(
        [
            {
                "card_def_id": "TestTokens",
                "name": "Test Tokens",
                "cost": 4,
                "power": 4,
                "triggers": [
                    {
                        "event": "on_reveal",
                        "effects": [
                            {
                                "op": "create_tokens_here",
                                "card_def_id": "TestToken",
                                "count": 2,
                            }
                        ],
                    }
                ],
            },
            {
                "card_def_id": "TestToken",
                "name": "Test Token",
                "cost": 0,
                "power": 0,
            },
        ],
        [
            {
                "def_id": "Restricted",
                "name": "Restricted",
                "effects": [{"op": "location_capacity", "amount": 1}],
            },
            {"def_id": "Ruins", "name": "Ruins"},
        ],
    )
    candidate = {
        "eid": 10,
        "def_id": "TestTokens",
        "cost": 4,
        "initial_cost": 4,
        "power": 4,
        "revealed": True,
    }
    observation = _observation(
        [candidate],
        locations=("Restricted", "Ruins", "Ruins"),
    )

    rows = encode_action_previews(observation, registry=registry)

    assert rows[0, action_preview_feature("required_total_slots")] == 0.75
    assert rows[0, action_preview_feature("predicted_successful_deploys")] == 0.0
    assert rows[0, action_preview_feature("predicted_empty_deploys")] == 0.5
    assert rows[1, action_preview_feature("required_total_slots")] == 0.75
    assert rows[1, action_preview_feature("predicted_successful_deploys")] == 0.5
    assert rows[1, action_preview_feature("predicted_empty_deploys")] == 0.0


def test_scheduled_highest_cost_destruction_reports_candidate_and_lane_loss() -> None:
    registry = Registry.from_json(
        [
            {"card_def_id": "Cost2", "name": "Cost 2", "cost": 2, "power": 8},
            {"card_def_id": "Cost3", "name": "Cost 3", "cost": 3, "power": 10},
            {"card_def_id": "Cost4", "name": "Cost 4", "cost": 4, "power": 4},
            {"card_def_id": "Cost5", "name": "Cost 5", "cost": 5, "power": 6},
        ],
        [
            {
                "def_id": "Genosha",
                "name": "Genosha",
                "effects": [
                    {
                        "op": "location_scheduled_effect",
                        "turn": 5,
                        "effects": [
                            {"op": "destroy_all_but_highest_cost_here"}
                        ],
                    }
                ],
            },
            {"def_id": "Ruins", "name": "Ruins"},
        ],
    )
    lane = [
        {"eid": 1, "def_id": "Cost2", "cost": 2, "power": 8, "revealed": True},
        {"eid": 2, "def_id": "Cost3", "cost": 3, "power": 10, "revealed": True},
        {"eid": 3, "def_id": "Cost4", "cost": 4, "power": 4, "revealed": True},
    ]
    low = {
        "eid": 10,
        "def_id": "Cost2",
        "cost": 2,
        "initial_cost": 2,
        "power": 8,
        "revealed": True,
    }
    high = {
        "eid": 11,
        "def_id": "Cost5",
        "cost": 5,
        "initial_cost": 5,
        "power": 6,
        "revealed": True,
    }

    low_rows = encode_action_previews(
        _observation([low], [lane, [], []], locations=("Genosha", "Ruins", "Ruins"), turn=4),
        registry=registry,
    )
    high_rows = encode_action_previews(
        _observation([high], [lane, [], []], locations=("Genosha", "Ruins", "Ruins"), turn=4),
        registry=registry,
    )
    resolved_rows = encode_action_previews(
        _observation([low], [lane, [], []], locations=("Genosha", "Ruins", "Ruins"), turn=6),
        registry=registry,
    )

    assert low_rows[0, action_preview_feature("scheduled_removal_present")] == 1.0
    assert (
        low_rows[0, action_preview_feature("scheduled_removal_hits_candidate")]
        == 1.0
    )
    assert (
        low_rows[0, action_preview_feature("scheduled_removal_friendly_count")]
        == 0.75
    )
    assert low_rows[0, action_preview_feature("scheduled_removal_friendly_power")] == 1.3
    assert (
        high_rows[0, action_preview_feature("scheduled_removal_hits_candidate")]
        == 0.0
    )
    assert (
        high_rows[0, action_preview_feature("scheduled_removal_friendly_count")]
        == 0.75
    )
    assert high_rows[0, action_preview_feature("scheduled_removal_friendly_power")] == 1.1
    assert resolved_rows[0, action_preview_feature("scheduled_removal_present")] == 0.0


def test_doomsday_copy_expands_the_copied_same_location_slot_requirement() -> None:
    registry = Registry.from_json(
        [
            {
                "card_def_id": "DrDoomDoomsday",
                "name": "Dr Doom Doomsday",
                "cost": 6,
                "power": 7,
                "triggers": [
                    {
                        "event": "on_reveal",
                        "effects": [
                            {"op": "copy_highest_cost_on_reveal_and_ongoing"}
                        ],
                    }
                ],
            },
            {
                "card_def_id": "ArthurPendragon",
                "name": "Arthur Pendragon",
                "cost": 4,
                "power": 4,
                "keywords": ["on_reveal"],
                "triggers": [
                    {
                        "event": "on_reveal",
                        "effects": [
                            {
                                "op": "add_to_self_location",
                                "card_def_id": "Excalibur",
                            }
                        ],
                    }
                ],
            },
            {
                "card_def_id": "LowReveal",
                "name": "Low Reveal",
                "cost": 3,
                "power": 2,
                "keywords": ["on_reveal"],
                "triggers": [
                    {
                        "event": "on_reveal",
                        "effects": [{"op": "modify_power", "amount": 1}],
                    }
                ],
            },
            {
                "card_def_id": "Filler",
                "name": "Filler",
                "cost": 1,
                "power": 1,
            },
            {
                "card_def_id": "Excalibur",
                "name": "Excalibur",
                "cost": 0,
                "power": 1,
            },
        ],
        [{"def_id": "Ruins", "name": "Ruins"}],
    )
    doom = {
        "eid": 10,
        "def_id": "DrDoomDoomsday",
        "cost": 6,
        "initial_cost": 6,
        "power": 7,
        "revealed": True,
    }
    arthur = {
        "eid": 1,
        "def_id": "ArthurPendragon",
        "cost": 4,
        "initial_cost": 4,
        "power": 4,
        "revealed": True,
    }
    low_reveal = {
        "eid": 2,
        "def_id": "LowReveal",
        "cost": 3,
        "initial_cost": 3,
        "power": 2,
        "revealed": True,
    }
    fillers = [
        {"eid": index + 3, "def_id": "Filler", "cost": 1, "power": 1}
        for index in range(3)
    ]
    observation = _observation(
        [doom],
        [fillers, [arthur, low_reveal], []],
    )

    rows = encode_action_previews(observation, registry=registry)

    assert rows[0, action_preview_feature("required_total_slots")] == 0.5
    assert rows[0, action_preview_feature("predicted_successful_deploys")] == 0.0
    assert rows[0, action_preview_feature("predicted_empty_deploys")] == 0.25
    assert rows[2, action_preview_feature("required_total_slots")] == 0.5
    assert rows[2, action_preview_feature("predicted_successful_deploys")] == 0.25
    assert rows[2, action_preview_feature("predicted_empty_deploys")] == 0.0


def test_doomsday_copy_exposes_dragon_lord_and_jubilee_pull_value() -> None:
    registry = Registry.from_json(
        [
            {
                "card_def_id": "DrDoomDoomsday",
                "name": "Dr Doom Doomsday",
                "cost": 6,
                "power": 7,
                "triggers": [
                    {
                        "event": "on_reveal",
                        "effects": [
                            {"op": "copy_highest_cost_on_reveal_and_ongoing"}
                        ],
                    }
                ],
            },
            {
                "card_def_id": "DragonLord",
                "name": "Dragon Lord",
                "cost": 5,
                "power": 5,
                "triggers": [
                    {
                        "event": "on_reveal",
                        "effects": [{"op": "play_random_hand_card_here"}],
                    }
                ],
            },
            {
                "card_def_id": "Jubilee",
                "name": "Jubilee",
                "cost": 4,
                "power": 1,
                "triggers": [
                    {
                        "event": "on_reveal",
                        "effects": [{"op": "play_deck_top_here"}],
                    }
                ],
            },
            {"card_def_id": "Hulk", "name": "Hulk", "cost": 6, "power": 12},
            {
                "card_def_id": "MistyKnight",
                "name": "Misty Knight",
                "cost": 1,
                "power": 2,
            },
        ],
        [{"def_id": "Ruins", "name": "Ruins"}],
    )
    doom = {**_card(10, "DrDoomDoomsday"), "cost": 6, "power": 7}
    dragon = {**_card(1, "DragonLord"), "cost": 5, "power": 5}
    jubilee = {**_card(2, "Jubilee"), "cost": 4, "power": 1}
    hulk = _card(11, "Hulk")
    misty = _card(12, "MistyKnight")

    copying_dragon = _observation(
        [doom, hulk, misty],
        [[], [dragon], []],
    )
    dragon_row = encode_action_previews(
        copying_dragon,
        registry=registry,
    )[0]

    assert dragon_row[action_preview_feature("required_total_slots")] == 0.5
    assert dragon_row[
        action_preview_feature("same_lane_hand_pull_expected_power")
    ] == pytest.approx((12 + 2) / 2 / 20)
    assert dragon_row[
        action_preview_feature("same_lane_deck_pull_expected_power")
    ] == 0.0

    copying_jubilee = _observation(
        [doom, hulk],
        [[], [jubilee], []],
        deck=["Hulk", "MistyKnight", "Hulk"],
        deck_count=3,
    )
    jubilee_row = encode_action_previews(
        copying_jubilee,
        registry=registry,
    )[0]

    assert jubilee_row[action_preview_feature("required_total_slots")] == 0.5
    assert jubilee_row[
        action_preview_feature("same_lane_deck_pull_expected_power")
    ] == pytest.approx((12 + 2 + 12) / 3 / 20)
    assert jubilee_row[
        action_preview_feature("same_lane_hand_pull_expected_power")
    ] == 0.0


def test_cosmic_ghost_rider_reads_opponent_front_row_value() -> None:
    registry = Registry.from_json(
        [
            {
                "card_def_id": "CosmicGhostRider",
                "name": "Cosmic Ghost Rider",
                "cost": 5,
                "power": 6,
                "triggers": [
                    {
                        "event": "on_reveal",
                        "effects": [
                            {
                                "op": "silence_first_front_enemy_cards_here",
                                "count": 2,
                            }
                        ],
                    }
                ],
            },
            {
                "card_def_id": "FrontAbilityA",
                "name": "Front Ability A",
                "cost": 6,
                "power": 12,
                "triggers": [
                    {
                        "event": "on_reveal",
                        "effects": [{"op": "draw", "count": 1}],
                    }
                ],
            },
            {
                "card_def_id": "FrontAbilityB",
                "name": "Front Ability B",
                "cost": 5,
                "power": 10,
                "triggers": [
                    {
                        "event": "on_reveal",
                        "effects": [{"op": "draw", "count": 1}],
                    }
                ],
            },
            {
                "card_def_id": "BackAbility",
                "name": "Back Ability",
                "cost": 8,
                "power": 20,
                "triggers": [
                    {
                        "event": "on_reveal",
                        "effects": [{"op": "draw", "count": 1}],
                    }
                ],
            },
        ],
        [{"def_id": "Ruins", "name": "Ruins"}],
    )
    rider = {
        "eid": 10,
        "def_id": "CosmicGhostRider",
        "cost": 5,
        "initial_cost": 5,
        "power": 6,
        "revealed": True,
    }
    opponent_lane = [
        {
            "eid": 1,
            "def_id": "FrontAbilityA",
            "slot_index": 0,
            "cost": 6,
            "initial_cost": 6,
            "power": 12,
            "revealed": True,
        },
        {
            "eid": 2,
            "def_id": "FrontAbilityB",
            "slot_index": 1,
            "cost": 5,
            "initial_cost": 5,
            "power": 10,
            "revealed": True,
        },
        {
            "eid": 3,
            "def_id": "BackAbility",
            "slot_index": 2,
            "cost": 8,
            "initial_cost": 8,
            "power": 20,
            "revealed": True,
        },
        {
            "eid": 4,
            "def_id": "FrontAbilityA",
            "slot_index": 3,
            "cost": 6,
            "initial_cost": 6,
            "power": 12,
            "revealed": False,
        },
    ]
    observation = _observation([rider])
    observation["board"][1][0] = opponent_lane

    rows = encode_action_previews(observation, registry=registry)
    target = rows[0]
    other_lane = rows[1]

    assert target[
        action_preview_feature("target_opponent_front_row_count")
    ] == 1.0
    assert target[
        action_preview_feature("target_opponent_front_row_ability_count")
    ] == 1.0
    assert target[
        action_preview_feature("target_opponent_front_row_cost_sum")
    ] == pytest.approx(11 / 12)
    assert target[
        action_preview_feature("target_opponent_front_row_power_sum")
    ] == 1.0
    assert target[
        action_preview_feature("target_opponent_front_row_best_cost")
    ] == 1.0
    assert target[
        action_preview_feature("target_opponent_front_row_best_power")
    ] == pytest.approx(12 / 20)
    assert target[
        action_preview_feature("silence_enemy_front_targets")
    ] == 1.0
    assert target[
        action_preview_feature("silence_enemy_front_ability_targets")
    ] == 1.0
    assert target[
        action_preview_feature("silence_enemy_front_cost_value")
    ] == pytest.approx(11 / 12)
    assert target[
        action_preview_feature("silence_enemy_front_power_value")
    ] == 1.0
    assert other_lane[
        action_preview_feature("target_opponent_front_row_count")
    ] == 0.0
    assert other_lane[
        action_preview_feature("silence_enemy_front_targets")
    ] == 0.0


def test_bar_sinister_copy_fill_is_predicted_from_remaining_capacity() -> None:
    registry = Registry.from_json(
        [
            {
                "card_def_id": "TestCopy",
                "name": "Test Copy",
                "cost": 2,
                "power": 1,
            }
        ],
        [
            {
                "def_id": "BarSinister",
                "name": "Bar Sinister",
                "effects": [
                    {
                        "op": "location_when_card_played_here",
                        "effects": [{"op": "fill_here_with_copies"}],
                    }
                ],
            },
            {"def_id": "Ruins", "name": "Ruins"},
        ],
    )
    card = {
        "eid": 10,
        "def_id": "TestCopy",
        "cost": 2,
        "initial_cost": 2,
        "power": 1,
        "revealed": True,
    }
    three_existing = [
        {"eid": index + 1, "def_id": "TestCopy", "cost": 2, "power": 1}
        for index in range(3)
    ]

    empty_rows = encode_action_previews(
        _observation(
            [card],
            locations=("BarSinister", "Ruins", "Ruins"),
        ),
        registry=registry,
    )
    full_rows = encode_action_previews(
        _observation(
            [card],
            [three_existing, [], []],
            locations=("BarSinister", "Ruins", "Ruins"),
        ),
        registry=registry,
    )

    assert empty_rows[0, action_preview_feature("predicted_successful_deploys")] == 0.75
    assert full_rows[0, action_preview_feature("predicted_successful_deploys")] == 0.0


def test_unmodeled_or_future_board_addition_is_never_silently_ignored() -> None:
    registry = Registry.from_json(
        [
            {
                "card_def_id": "KnownSpread",
                "name": "Known Spread",
                "cost": 4,
                "power": 4,
                "triggers": [
                    {
                        "event": "on_reveal",
                        "effects": [
                            {
                                "op": "add_random_character_to_each_location",
                                "cost": 1,
                            }
                        ],
                    }
                ],
            },
            {
                "card_def_id": "FutureAdd",
                "name": "Future Add",
                "cost": 4,
                "power": 4,
                "triggers": [
                    {
                        "event": "on_reveal",
                        "effects": [{"op": "add_future_card_here"}],
                    }
                ],
            },
        ],
        [{"def_id": "Ruins", "name": "Ruins"}],
    )

    for def_id in ("KnownSpread", "FutureAdd"):
        card = {
            "eid": 10,
            "def_id": def_id,
            "cost": 4,
            "initial_cost": 4,
            "power": 4,
            "revealed": True,
        }
        rows = encode_action_previews(
            _observation([card]),
            registry=registry,
        )
        assert rows[0, action_preview_feature("preview_uncertain")] == 1.0


def test_anti_polar_magneto_counts_other_lane_capacity_and_matching_costs() -> None:
    magneto = _card(10, "AntiPolarMagneto", cost=6)
    three_cost = _card(11, "Hulk", cost=3)
    four_cost = _card(12, "Hulk", cost=4)
    wrong_cost = _card(13, "Hulk", cost=2)
    observation = _observation(
        [magneto, three_cost, four_cost, wrong_cost],
        [
            [],
            [
                _card(1, "Hulk"),
                _card(2, "Hulk"),
                _card(3, "Hulk"),
                _card(4, "Hulk"),
            ],
            [],
        ],
    )

    row = encode_action_previews(observation)[0]

    assert row[action_preview_feature("eligible_remaining_hand")] == pytest.approx(
        2 / 7
    )
    assert row[action_preview_feature("other_regions_with_space")] == 0.5
    assert row[action_preview_feature("min_other_free_slots")] == 0.0
    assert row[action_preview_feature("predicted_other_region_deploys")] == 0.25
    assert row[action_preview_feature("predicted_successful_deploys")] == 0.25


def test_repeated_location_gain_depends_on_remaining_turns_and_existing_cards() -> None:
    hulk = _card(10, "Hulk")
    early = _observation(
        [hulk],
        [[_card(1, "Hulk"), _card(2, "Hulk")], [], []],
        locations=("MuirIsland", "Ruins", "Ruins"),
        turn=2,
    )
    last = _observation(
        [hulk],
        [[_card(1, "Hulk"), _card(2, "Hulk")], [], []],
        locations=("MuirIsland", "Ruins", "Ruins"),
        turn=6,
    )

    early_candidate = _feature(
        early,
        hand_slot=0,
        location=0,
        name="cumulative_terrain_candidate",
    )
    early_existing = _feature(
        early,
        hand_slot=0,
        location=0,
        name="cumulative_terrain_existing",
    )
    late_candidate = _feature(
        last,
        hand_slot=0,
        location=0,
        name="cumulative_terrain_candidate",
    )

    assert _feature(
        early,
        hand_slot=0,
        location=0,
        name="remaining_terrain_ticks",
    ) == pytest.approx(5 / 7)
    assert early_candidate == pytest.approx(5 / 140)
    assert early_existing == pytest.approx(10 / 140)
    assert late_candidate == pytest.approx(1 / 140)
    assert _feature(
        early,
        hand_slot=0,
        location=0,
        name="delay_terrain_loss",
    ) == pytest.approx(1 / 20)


def test_conditional_location_gain_is_not_reported_as_certain() -> None:
    registry = Registry.from_json(
        [
            {
                "card_def_id": "Hulk",
                "name": "Hulk",
                "cost": 6,
                "power": 12,
            }
        ],
        [
            {
                "def_id": "ConditionalGain",
                "name": "Conditional Gain",
                "effects": [
                    {
                        "op": "location_end_turn_buff_exactly_two_played",
                        "count": 2,
                        "amount": 2,
                    }
                ],
            }
        ],
    )
    observation = _observation(
        [_card(10, "Hulk")],
        locations=("ConditionalGain", "Ruins", "Ruins"),
    )

    rows = encode_action_previews(observation, registry=registry)

    assert rows.shape[1] == ACTION_PREVIEW_FEATURES == 197
    assert rows[0, action_preview_feature("cumulative_terrain_candidate")] == 0.0
    assert rows[0, action_preview_feature("preview_uncertain")] == 1.0


def test_every_active_location_has_an_explicit_effect_signature() -> None:
    snapshot = CatalogStore(DATA_DIR / "catalog").load_current()
    if snapshot is None:
        pytest.skip("no active catalogue snapshot")
    registry = default_registry().from_snapshot(snapshot)
    by_structure: dict[str, bytes] = {}
    for spec in registry.locations.values():
        signature = location_effect_signature(registry, spec.def_id)
        if spec.effects:
            assert float(signature.sum()) > 0.0
        encoded = signature.tobytes()
        structure = repr(spec.effects)
        if structure in by_structure:
            assert by_structure[structure] == encoded
        else:
            by_structure[structure] = encoded
    assert len(set(by_structure.values())) == len(by_structure)


def test_candidate_preview_contains_target_location_signature() -> None:
    snapshot = CatalogStore(DATA_DIR / "catalog").load_current()
    if snapshot is None:
        pytest.skip("no active catalogue snapshot")
    registry = default_registry().from_snapshot(snapshot)
    observation = _observation(
        [_card(10, "Hulk")],
        locations=("Genosha", "Ruins", "Ruins"),
    )

    rows = encode_action_previews(observation, registry=registry)
    start = action_preview_feature("location_effect_signature_000")
    expected = location_effect_signature(registry, "Genosha")

    assert rows[0, start : start + 128].tolist() == expected.tolist()
    assert not rows[1, start : start + 128].any()


def test_keep_empty_energy_is_a_late_play_timing_benefit() -> None:
    hulk = _card(10, "Hulk")
    early = _observation(
        [hulk],
        locations=("Superflow", "Ruins", "Ruins"),
        turn=2,
    )
    final_turn = _observation(
        [hulk],
        locations=("Superflow", "Ruins", "Ruins"),
        turn=6,
    )

    early_row = encode_action_previews(early)[0]
    final_row = encode_action_previews(final_turn)[0]

    assert early_row[
        action_preview_feature("cumulative_terrain_candidate")
    ] == pytest.approx(-4 / 140)
    assert early_row[
        action_preview_feature("delay_terrain_loss")
    ] == pytest.approx(-1 / 20)
    assert final_row[
        action_preview_feature("cumulative_terrain_candidate")
    ] == 0.0
    assert final_row[
        action_preview_feature("delay_terrain_loss")
    ] == 0.0


def test_full_lane_energy_reward_is_an_early_play_timing_benefit() -> None:
    hulk = _card(10, "Hulk")
    fill_now = _observation(
        [hulk],
        [[_card(1, "Hulk"), _card(2, "Hulk"), _card(3, "Hulk")], [], []],
        locations=("ReedsLab", "Ruins", "Ruins"),
        turn=2,
    )
    not_full = _observation(
        [hulk],
        [[_card(1, "Hulk"), _card(2, "Hulk")], [], []],
        locations=("ReedsLab", "Ruins", "Ruins"),
        turn=2,
    )

    filled = encode_action_previews(fill_now)[0]
    partial = encode_action_previews(not_full)[0]

    assert filled[
        action_preview_feature("cumulative_terrain_candidate")
    ] == pytest.approx(4 / 140)
    assert filled[
        action_preview_feature("delay_terrain_loss")
    ] == pytest.approx(1 / 20)
    assert partial[
        action_preview_feature("cumulative_terrain_candidate")
    ] == 0.0


def test_single_nexus_makes_only_its_zone_a_shared_power_source() -> None:
    observation = _observation(
        [_card(10, "Hulk")],
        locations=("Ruins", "TheNexus", "Ruins"),
    )
    rows = encode_action_previews(observation)
    left = rows[0]
    nexus = rows[1]
    right = rows[2]

    assert left[
        action_preview_feature("power_share_source")
    ] == 0.0
    assert nexus[
        action_preview_feature("power_share_source")
    ] == 1.0
    assert nexus[
        action_preview_feature("power_share_fanout")
    ] == pytest.approx(3 / 9)
    assert nexus[
        action_preview_feature("power_share_total_delta")
    ] == pytest.approx(36 / 180)
    assert nexus[
        action_preview_feature("power_share_other_lanes_delta")
    ] == pytest.approx(24 / 180)
    assert right[
        action_preview_feature("power_share_other_lanes_delta")
    ] == 0.0


def test_three_nexus_slots_have_left_to_right_propagation_priority() -> None:
    observation = _observation(
        [_card(10, "Hulk")],
        locations=("TheNexus", "TheNexus", "TheNexus"),
    )
    rows = encode_action_previews(observation)
    left, middle, right = rows[0], rows[1], rows[2]

    fanout = action_preview_feature("power_share_fanout")
    total = action_preview_feature("power_share_total_delta")
    other = action_preview_feature("power_share_other_lanes_delta")

    assert left[fanout] == pytest.approx(9 / 9)
    assert middle[fanout] == pytest.approx(5 / 9)
    assert right[fanout] == pytest.approx(3 / 9)
    assert left[total] == pytest.approx(108 / 180)
    assert middle[total] == pytest.approx(60 / 180)
    assert right[total] == pytest.approx(36 / 180)
    assert left[other] == pytest.approx(60 / 180)
    assert middle[other] == pytest.approx(36 / 180)
    assert right[other] == pytest.approx(24 / 180)


def test_unrevealed_banishing_skill_fills_now_but_frees_its_slot_later() -> None:
    registry = Registry.from_json(
        [
            {
                "card_def_id": "Hulk",
                "name": "Hulk",
                "cost": 6,
                "power": 12,
            },
            {
                "card_def_id": "TestBanishSkill",
                "name": "Test Banish Skill",
                "kind": "skill",
                "cost": 1,
                "power": 0,
                "text": "On Reveal: Banish this. Gain +2 Energy next turn.",
                "triggers": [
                    {
                        "event": "on_reveal",
                        "effects": [
                            {"op": "banish", "target": "self"},
                            {"op": "gain_energy_next_turn", "amount": 2},
                        ],
                    }
                ],
            },
        ],
        [
            {"def_id": "ReedsLab", "name": "Reed's Lab", "effects": [
                {"op": "location_energy_if_side_full"}
            ]},
            {"def_id": "Ruins", "name": "Ruins"},
        ],
    )
    board = [_card(1, "Hulk"), _card(2, "Hulk"), _card(3, "Hulk")]
    skill = {
        "eid": 10,
        "def_id": "TestBanishSkill",
        "cost": 1,
        "initial_cost": 1,
        "power": 0,
    }
    observation = _observation(
        [skill],
        [board, [], []],
        locations=("ReedsLab", "Ruins", "Ruins"),
    )

    row = encode_action_previews(
        observation,
        registry=registry,
    )[0]

    assert row[
        action_preview_feature("free_slots_after_candidate")
    ] == 0.0
    assert row[
        action_preview_feature("projected_free_slots_end_turn")
    ] == 0.25
    assert row[
        action_preview_feature("cumulative_terrain_candidate")
    ] == 0.0


def test_unrevealed_skill_counts_for_an_earlier_full_lane_payoff() -> None:
    staged_payoff = _card(3, "UltronSoulStone", revealed=False)
    board = [_card(1, "Hulk"), _card(2, "Hulk"), staged_payoff]
    banishing_skill = _card(10, "AdamantiumInfusion", cost=4)
    observation = _observation(
        [banishing_skill],
        [board, [], []],
    )

    row = encode_action_previews(observation)[0]

    assert row[
        action_preview_feature("free_slots_after_candidate")
    ] == 0.0
    assert row[
        action_preview_feature("immediate_power_delta")
    ] == pytest.approx(3 / 20)


def test_tensorizer_exposes_one_preview_vector_per_candidate() -> None:
    observation = _observation([_card(10, "Hulk")])

    encoded = encode_observation(observation, registry=REGISTRY)

    assert encoded["preview_features"].shape == (
        len(encoded["candidate_ids"]),
        ACTION_PREVIEW_FEATURES,
    )
    assert encoded["preview_features"].dtype.name == "float32"


def test_preview_branch_is_zero_initialized_and_receives_gradients() -> None:
    observation = _observation(
        [_card(10, "Jubilee", cost=4), _card(11, "Hulk")],
        [[_card(1, "Hulk"), _card(2, "Hulk")], [], []],
        deck_count=1,
    )
    sample = encode_observation(observation, registry=REGISTRY)
    batch = batch_from_samples([sample])
    model = SnapPolicy(
        ModelConfig(
            vocab_size=len(CardVocab(REGISTRY)),
            d_model=16,
            layers=1,
            heads=2,
        ),
        vocabulary=CardVocab(REGISTRY),
    )
    zero_preview = batch["preview_features"].clone().zero_()

    logits_with_preview, _ = model(batch)
    logits_zero, _ = model({**batch, "preview_features": zero_preview})

    assert torch.allclose(logits_with_preview, logits_zero)
    assert torch.count_nonzero(model.preview_proj.weight) == 0

    target = torch.zeros_like(logits_with_preview)
    target[:, 0] = 1.0
    loss = (logits_with_preview * target).sum()
    loss.backward()

    assert torch.count_nonzero(model.preview_proj.weight.grad) > 0


def test_preview_features_pad_with_dynamic_candidate_batches() -> None:
    first = encode_observation(
        _observation([_card(10, "Hulk")]),
        registry=REGISTRY,
    )
    second = encode_observation(
        _observation(
            [],
            pending_choice={
                "candidates": [100, 101],
                "allow_skip": False,
            },
        ),
        registry=REGISTRY,
    )

    batch = batch_from_samples([first, second])

    assert batch["preview_features"].shape[:2] == batch["legal_mask"].shape
    assert torch.count_nonzero(
        batch["preview_features"][1]
    ) == 0


def test_checkpoint_migration_keeps_legacy_logits_and_restores_new_branch(
    tmp_path,
) -> None:
    config = ModelConfig(
        vocab_size=len(CardVocab(REGISTRY)),
        d_model=16,
        layers=1,
        heads=2,
    )
    vocabulary = CardVocab(REGISTRY)
    sample = encode_observation(
        _observation([_card(10, "Hulk")]),
        registry=REGISTRY,
    )
    batch = batch_from_samples([sample])
    legacy_path = tmp_path / "legacy.pt"
    current_path = tmp_path / "current.pt"

    source = SnapPolicy(config, vocabulary=vocabulary)
    with torch.no_grad():
        source.preview_proj.weight.fill_(0.25)
        source.preview_proj.bias.fill_(0.5)
    torch.save(
        {
            "config": config.__dict__,
            "state_dict": {
                key: value
                for key, value in source.state_dict().items()
                if not key.startswith("preview_proj.")
            },
            "vocabulary": vocabulary.to_metadata(),
        },
        legacy_path,
    )
    source.save(current_path)

    migrated = SnapPolicy.load(legacy_path)
    restored = SnapPolicy.load(current_path)

    assert torch.count_nonzero(migrated.preview_proj.weight) == 0
    assert torch.count_nonzero(migrated.preview_proj.bias) == 0
    assert torch.equal(
        restored.preview_proj.weight,
        source.preview_proj.weight,
    )
    reference = SnapPolicy(config, vocabulary=vocabulary)
    reference.load_state_dict(
        {
            key: value
            for key, value in source.state_dict().items()
            if not key.startswith("preview_proj.")
        },
        strict=False,
    )
    migrated_logits, _ = migrated(batch)
    reference_logits, _ = reference(batch)
    assert torch.allclose(migrated_logits, reference_logits)


def test_checkpoint_migration_zero_pads_legacy_preview_columns(
    tmp_path,
) -> None:
    config = ModelConfig(
        vocab_size=len(CardVocab(REGISTRY)),
        d_model=16,
        layers=1,
        heads=2,
    )
    vocabulary = CardVocab(REGISTRY)
    path = tmp_path / "preview24.pt"
    source = SnapPolicy(config, vocabulary=vocabulary)
    with torch.no_grad():
        source.preview_proj.weight.fill_(0.25)
        source.preview_proj.bias.fill_(0.5)
    state = {
        key: value
        for key, value in source.state_dict().items()
    }
    state["preview_proj.weight"] = state[
        "preview_proj.weight"
    ][:, :24]
    torch.save(
        {
            "config": config.__dict__,
            "state_dict": state,
            "vocabulary": vocabulary.to_metadata(),
        },
        path,
    )

    loaded = SnapPolicy.load(path)

    assert loaded.preview_proj.weight.shape[1] == ACTION_PREVIEW_FEATURES
    assert torch.equal(
        loaded.preview_proj.weight[:, :24],
        torch.full((16, 24), 0.25),
    )
    assert torch.count_nonzero(
        loaded.preview_proj.weight[:, 24:]
    ) == 0
    assert torch.equal(
        loaded.preview_proj.bias,
        torch.full((16,), 0.5),
    )


def test_lane_allocation_preview_exposes_opponent_concentration() -> None:
    hulk = _card(10, "Hulk", power=4)
    hulk["power"] = 4
    observation = _allocation_observation(
        [hulk],
        own_power=[5, 7, 4],
        opponent_power=[10, 2, 2],
        opponent_counts=(2, 1, 0),
    )

    rows = encode_action_previews(observation, registry=REGISTRY)
    row = rows[0]

    assert row[
        action_preview_feature("target_opponent_lane_power")
    ] == pytest.approx(10 / 20)
    assert row[
        action_preview_feature("target_opponent_power_share")
    ] == pytest.approx(10 / 14)
    assert row[
        action_preview_feature("target_opponent_power_vs_other_max")
    ] == pytest.approx((10 - 2) / 20)
    assert row[
        action_preview_feature("target_opponent_card_count")
    ] == pytest.approx(2 / 4)
    assert row[
        action_preview_feature("target_own_lane_power_before")
    ] == pytest.approx(5 / 20)
    assert row[
        action_preview_feature("target_own_lane_power_after")
    ] == pytest.approx(9 / 20)
    assert row[
        action_preview_feature("target_lane_advantage_before")
    ] == pytest.approx(-5 / 20)
    assert row[
        action_preview_feature("target_lane_advantage_after")
    ] == pytest.approx(-1 / 20)
    assert row[
        action_preview_feature("target_lane_result_before")
    ] == -1.0
    assert row[
        action_preview_feature("target_lane_result_after")
    ] == -1.0
    assert row[
        action_preview_feature("target_lane_result_delta")
    ] == 0.0
    assert row[
        action_preview_feature("winning_lanes_before")
    ] == pytest.approx(2 / 3)
    assert row[
        action_preview_feature("winning_lanes_after")
    ] == pytest.approx(2 / 3)
    assert row[
        action_preview_feature("winning_lanes_delta")
    ] == 0.0
    assert row[
        action_preview_feature("second_weakest_lane_advantage_before")
    ] == pytest.approx(2 / 20)
    assert row[
        action_preview_feature("second_weakest_lane_advantage_delta")
    ] == 0.0
    assert row[
        action_preview_feature("target_own_power_share_before")
    ] == pytest.approx(5 / 16)
    assert row[
        action_preview_feature("target_own_power_share_after")
    ] == pytest.approx(9 / 20)
    assert row[
        action_preview_feature("target_own_power_share_delta")
    ] == pytest.approx(9 / 20 - 5 / 16)
    assert row[
        action_preview_feature("target_own_card_count")
    ] == pytest.approx(1 / 4)
    assert row[
        action_preview_feature("lane_allocation_uncertain")
    ] == 0.0


def test_lane_allocation_preview_distinguishes_overstack_and_pivotal_lane() -> None:
    hulk = _card(10, "Hulk", power=6)
    hulk["power"] = 6
    observation = _allocation_observation(
        [hulk],
        own_power=[15, 5, 5],
        opponent_power=[5, 10, 10],
    )

    rows = encode_action_previews(observation, registry=REGISTRY)
    overstack = rows[0]
    pivotal = rows[1]

    assert overstack[
        action_preview_feature("target_lane_advantage_delta")
    ] == pytest.approx(6 / 20)
    assert overstack[
        action_preview_feature("winning_lanes_before")
    ] == pytest.approx(1 / 3)
    assert overstack[
        action_preview_feature("winning_lanes_after")
    ] == pytest.approx(1 / 3)
    assert overstack[
        action_preview_feature("winning_lanes_delta")
    ] == 0.0
    assert overstack[
        action_preview_feature("second_weakest_lane_advantage_delta")
    ] == 0.0
    assert overstack[
        action_preview_feature("target_own_power_share_delta")
    ] == pytest.approx(21 / 31 - 15 / 25)

    assert pivotal[
        action_preview_feature("winning_lanes_before")
    ] == pytest.approx(1 / 3)
    assert pivotal[
        action_preview_feature("winning_lanes_after")
    ] == pytest.approx(2 / 3)
    assert pivotal[
        action_preview_feature("winning_lanes_delta")
    ] == pytest.approx(1 / 3)
    assert pivotal[
        action_preview_feature("target_lane_result_before")
    ] == -1.0
    assert pivotal[
        action_preview_feature("target_lane_result_after")
    ] == 1.0
    assert pivotal[
        action_preview_feature("second_weakest_lane_advantage_before")
    ] == pytest.approx(-5 / 20)
    assert pivotal[
        action_preview_feature("second_weakest_lane_advantage_after")
    ] == pytest.approx(1 / 20)
    assert pivotal[
        action_preview_feature("second_weakest_lane_advantage_delta")
    ] == pytest.approx(6 / 20)


def test_lane_allocation_preview_obeys_location_winner_rules() -> None:
    hulk = _card(10, "Hulk", power=3)
    hulk["power"] = 3
    observation = _allocation_observation(
        [hulk],
        own_power=[6, 10, 4],
        opponent_power=[10, 10, 2],
        locations=("BarWithNoName", "Cancun", "Ruins"),
    )

    rows = encode_action_previews(observation, registry=REGISTRY)
    least_power = rows[0]
    no_power = rows[1]

    assert least_power[
        action_preview_feature("target_lane_advantage_before")
    ] == pytest.approx(4 / 20)
    assert least_power[
        action_preview_feature("target_lane_advantage_after")
    ] == pytest.approx(1 / 20)
    assert least_power[
        action_preview_feature("target_lane_advantage_delta")
    ] == pytest.approx(-3 / 20)
    assert no_power[
        action_preview_feature("target_lane_advantage_before")
    ] == 0.0
    assert no_power[
        action_preview_feature("target_lane_advantage_after")
    ] == 0.0
    assert no_power[
        action_preview_feature("target_lane_result_delta")
    ] == 0.0


def test_lane_allocation_preview_marks_unrevealed_location_uncertain() -> None:
    hulk = _card(10, "Hulk", power=4)
    hulk["power"] = 4
    observation = _allocation_observation(
        [hulk],
        own_power=[5, 7, 4],
        opponent_power=[10, 2, 2],
    )
    observation["locations"][0] = {
        "def_id": "Unknown",
        "revealed": False,
    }

    row = encode_action_previews(observation, registry=REGISTRY)[0]

    assert row[
        action_preview_feature("lane_allocation_uncertain")
    ] == 1.0


def test_checkpoint_migration_zero_pads_28_feature_preview_columns(
    tmp_path,
) -> None:
    config = ModelConfig(
        vocab_size=len(CardVocab(REGISTRY)),
        d_model=16,
        layers=1,
        heads=2,
    )
    vocabulary = CardVocab(REGISTRY)
    path = tmp_path / "preview28.pt"
    source = SnapPolicy(config, vocabulary=vocabulary)
    with torch.no_grad():
        source.preview_proj.weight.fill_(0.25)
        source.preview_proj.bias.fill_(0.5)
    state = dict(source.state_dict())
    state["preview_proj.weight"] = state[
        "preview_proj.weight"
    ][:, :28]
    torch.save(
        {
            "config": config.__dict__,
            "state_dict": state,
            "vocabulary": vocabulary.to_metadata(),
        },
        path,
    )

    loaded = SnapPolicy.load(path)
    sample = encode_observation(
        _allocation_observation(
            [_card(10, "Hulk", power=4)],
            own_power=[5, 7, 4],
            opponent_power=[10, 2, 2],
        ),
        registry=REGISTRY,
    )
    batch = batch_from_samples([sample])
    old_only = {
        **batch,
        "preview_features": torch.cat(
            [
                batch["preview_features"][..., :28],
                torch.zeros(
                    *batch["preview_features"].shape[:2],
                    ACTION_PREVIEW_FEATURES - 28,
                    dtype=batch["preview_features"].dtype,
                    device=batch["preview_features"].device,
                ),
            ],
            dim=-1,
        ),
    }

    assert loaded.preview_proj.weight.shape[1] == ACTION_PREVIEW_FEATURES
    assert torch.equal(
        loaded.preview_proj.weight[:, :28],
        torch.full((16, 28), 0.25),
    )
    assert torch.count_nonzero(
        loaded.preview_proj.weight[:, 28:]
    ) == 0
    assert torch.equal(loaded.preview_proj.bias, torch.full((16,), 0.5))
    with torch.no_grad():
        logits, _ = loaded(batch)
        logits_old_only, _ = loaded(old_only)
    assert torch.allclose(logits, logits_old_only)
