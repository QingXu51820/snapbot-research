from __future__ import annotations

from pathlib import Path

from snapbot.agents.greedy import GreedyAgent
from snapbot.catalog import CatalogStore
from snapbot.cards import Registry
from snapbot.knowledge.strategy_profiles import StrategyProfiles, _effect_text
from snapbot.ml.tensorizer import encode_observation
from snapbot.types import Action


ROOT = Path(__file__).resolve().parents[1]


def test_effect_text_handles_cyclic_rule_structures() -> None:
    effect: dict[str, object] = {"op": "buff", "power_delta": 2}
    effect["child"] = effect

    text = _effect_text(effect)

    assert "buff" in text
    assert "2" in text
    assert text.count("buff") == 2


def _profiles() -> tuple[Registry, StrategyProfiles]:
    snapshot = CatalogStore(ROOT / "runs" / "spectrum-zoo.catalog").load_current()
    assert snapshot is not None
    registry = Registry.from_snapshot(snapshot)
    return registry, StrategyProfiles.build(registry)


def test_every_runtime_card_and_location_has_a_strategy_profile() -> None:
    registry, profiles = _profiles()

    assert len(registry.locations) == 249
    assert set(profiles.cards) == set(registry.cards)
    assert set(profiles.locations) == set(registry.locations)
    assert len(profiles.cards) >= 592
    assert profiles.validate() == ()


def test_profile_manifest_tracks_catalogue_and_rule_coverage() -> None:
    registry, profiles = _profiles()
    manifest = profiles.manifest()

    assert manifest["cards"] == len(registry.cards)
    assert manifest["ranked_cards"] == 592
    assert manifest["client_generated_cards"] == 15
    assert manifest["locations"] == 249
    assert manifest["catalogue_sha256"]
    assert manifest["profile_sha256"]
    assert manifest["missing_card_ids"] == []
    assert manifest["missing_location_ids"] == []
    assert manifest["invalid_rules"] == []
    assert manifest["tested_entities"] == 841


def test_sparse_card_location_rules_are_resolved_and_explained() -> None:
    _, profiles = _profiles()

    ironheart_kamar = profiles.rules[
        ("ironheart", "kamar-taj".replace("-", ""))
    ]
    assert ironheart_kamar.relation == "positive"
    assert ironheart_kamar.timing == "on_reveal"
    assert ironheart_kamar.reason

    armor_altar = profiles.rule(
        "Armor",
        "AltarOfDeath",
    )
    assert armor_altar is not None
    assert armor_altar.timing == "ongoing"
    assert armor_altar.reason


def test_profile_interaction_is_visible_to_shared_feature_resolver() -> None:
    _, profiles = _profiles()

    synergy, risk = profiles.interaction("Ironheart", "KamarTaj")
    assert synergy > 0
    assert risk > synergy

    negative, _ = profiles.interaction("MrFantastic", "DeepSpace")
    assert negative < 0


def test_tensorizer_builds_profiles_for_the_supplied_registry() -> None:
    registry, _ = _profiles()
    encoded = encode_observation(
        {
            "turn": 2,
            "player": 0,
            "energy": 4,
            "max_energy": 4,
            "hand": [
                {
                    "eid": 1,
                    "def_id": "KnightsVow",
                    "cost": 3,
                    "power": 2,
                }
            ],
            "hand_count": 1,
            "locations": [
                {"def_id": "KamarTaj", "revealed": True},
                {"def_id": "Ruins", "revealed": True},
                {"def_id": "Ruins", "revealed": True},
            ],
            "lane_power": [[0, 0, 0], [0, 0, 0]],
            "board": [[[], [], []], [[], [], []]],
            "snaps_left": 1,
        },
        registry=registry,
    )

    assert encoded["token_features"][3, 18:26].any()


def test_expert_uses_the_same_profile_interactions() -> None:
    registry, profiles = _profiles()
    agent = GreedyAgent(
        registry=registry,
        profiles=profiles,
    )
    observation = {
        "turn": 3,
        "lane_power": [[0, 0, 0], [0, 0, 0]],
        "hand": [
            {
                "eid": 1,
                "def_id": "Ironheart",
                "cost": 3,
                "power": 0,
            }
        ],
        "locations": [
            {"def_id": "Ruins", "revealed": True},
            {"def_id": "KamarTaj", "revealed": True},
            {"def_id": "Ruins", "revealed": True},
        ],
        "snaps_left": 1,
    }
    actions = [
        Action.play(1, location, "Ironheart")
        for location in range(3)
    ]

    assert agent.act(observation, actions).location == 1
