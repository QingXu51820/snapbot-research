from __future__ import annotations

import pytest
import torch

from snapbot.cards import default_registry
from snapbot.cards.registry import Registry
from snapbot.ml.action_preview import (
    ACTION_PREVIEW_FEATURES,
    action_preview_feature,
    encode_action_previews,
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

    assert rows.shape[1] == ACTION_PREVIEW_FEATURES == 28
    assert rows[0, action_preview_feature("cumulative_terrain_candidate")] == 0.0
    assert rows[0, action_preview_feature("preview_uncertain")] == 1.0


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


def test_checkpoint_migration_zero_pads_24_to_28_preview_columns(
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

    assert loaded.preview_proj.weight.shape[1] == 28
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
