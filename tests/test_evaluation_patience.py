from __future__ import annotations

import pytest

from snapbot.cards import default_registry
from snapbot.engine.env import default_deck
from snapbot.ml.ppo import (
    PPOConfig,
    CurriculumConfig,
    CurriculumStage,
    _next_non_promotions,
    _patience_active,
    _restored_non_promotions,
    train_ppo,
)


def test_restores_trailing_non_promotions_from_gates() -> None:
    payload = {
        "gates": [
            {"promoted": True},
            {"promoted": False},
            {"promoted": True},
            {"promoted": False},
            {"promoted": False},
        ]
    }

    assert _restored_non_promotions(
        payload,
        reset_history=False,
    ) == 2
    assert _restored_non_promotions(
        payload,
        reset_history=True,
    ) == 0


def test_stored_patience_counter_takes_precedence() -> None:
    payload = {
        "consecutive_non_promotions": 4,
        "gates": [{"promoted": False}],
    }

    assert _restored_non_promotions(
        payload,
        reset_history=False,
    ) == 4
    assert _next_non_promotions(4, promoted=True) == 0
    assert _next_non_promotions(4, promoted=False) == 5


def test_patience_start_update_delays_counting() -> None:
    assert _patience_active(update=0, start_update=0) is True
    assert _patience_active(update=3999, start_update=4000) is False
    assert _patience_active(update=4000, start_update=4000) is True


@pytest.mark.filterwarnings("ignore:enable_nested_tensor is True:UserWarning")
def test_training_stops_after_patience_exhausted(
    tmp_path,
    monkeypatch,
) -> None:
    def reject(*_args, **_kwargs):
        return {
            "accepted": False,
            "reason": "patience_test",
            "behavior_blockers": [],
            "production_floor_failures": [],
            "regressions": {},
        }

    monkeypatch.setattr("snapbot.ml.ppo.promotion_decision", reject)
    registry = default_registry()
    deck = list(default_deck(registry))
    result = train_ppo(
        config=PPOConfig(
            updates=6,
            matches_per_update=1,
            parallel_envs=1,
            epochs=1,
            minibatch=8,
            eval_every=1,
            eval_matches=2,
            gate_matches=2,
            evaluation_patience=2,
            screening_every=0,
            d_model=16,
            layers=1,
            heads=2,
            separate_critic=False,
            curriculum=CurriculumConfig.for_stage(CurriculumStage.CUBE),
        ),
        output_dir=tmp_path,
        registry=registry,
        deck=deck,
        opponent_decks=[deck],
    )

    assert result["updates"] == 2
    assert result["early_stopped"] is True
    assert result["early_stop_reason"] == "evaluation_patience"
    assert result["consecutive_non_promotions"] == 2


@pytest.mark.filterwarnings("ignore:enable_nested_tensor is True:UserWarning")
def test_patience_does_not_count_before_start_update(
    tmp_path,
    monkeypatch,
) -> None:
    def reject(*_args, **_kwargs):
        return {
            "accepted": False,
            "reason": "patience_test",
            "behavior_blockers": [],
            "production_floor_failures": [],
            "regressions": {},
        }

    monkeypatch.setattr("snapbot.ml.ppo.promotion_decision", reject)
    registry = default_registry()
    deck = list(default_deck(registry))
    result = train_ppo(
        config=PPOConfig(
            updates=6,
            matches_per_update=1,
            parallel_envs=1,
            epochs=1,
            minibatch=8,
            eval_every=1,
            eval_matches=2,
            gate_matches=2,
            evaluation_patience=2,
            evaluation_patience_start_update=4,
            screening_every=0,
            d_model=16,
            layers=1,
            heads=2,
            separate_critic=False,
            curriculum=CurriculumConfig.for_stage(CurriculumStage.CUBE),
        ),
        output_dir=tmp_path,
        registry=registry,
        deck=deck,
        opponent_decks=[deck],
    )

    assert result["updates"] == 5
    assert result["early_stopped"] is True
    assert result["early_stop_reason"] == "evaluation_patience"
    assert result["consecutive_non_promotions"] == 2
    assert result["evaluation_patience_start_update"] == 4
