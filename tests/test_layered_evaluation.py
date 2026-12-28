from __future__ import annotations

import json

import pytest

from snapbot.cards import default_registry
from snapbot.engine.env import default_deck
from snapbot.ml.ppo import (
    PPOConfig,
    CurriculumConfig,
    CurriculumStage,
    _retain_screening_candidates,
    screening_panel_seed,
    train_ppo,
)


def test_screening_retains_only_top_k_by_cube_gain() -> None:
    rows = []
    for update, gain, cubes in (
        (20, 0.01, 0.51),
        (40, 0.08, 0.60),
        (60, -0.02, 0.48),
        (100, 0.04, 0.55),
    ):
        rows = _retain_screening_candidates(
            rows,
            {
                "update": update,
                "path": f"screening-{update:06d}.pt",
                "cube_gain": gain,
                "candidate_mean_cubes": cubes,
                "candidate_win_rate": 0.7,
            },
            top_k=2,
        )

    assert [row["update"] for row in rows] == [40, 100]


def test_screening_seed_changes_every_update() -> None:
    first = screening_panel_seed(validation_seed=20261225, update=20)
    second = screening_panel_seed(validation_seed=20261225, update=40)

    assert first != second
    assert first != 20261225


@pytest.mark.filterwarnings("ignore:enable_nested_tensor is True:UserWarning")
def test_smoke_training_builds_screening_history_and_final_audit(
    tmp_path,
) -> None:
    registry = default_registry()
    deck = list(default_deck(registry))
    result = train_ppo(
        config=PPOConfig(
            updates=3,
            matches_per_update=1,
            parallel_envs=1,
            epochs=1,
            minibatch=8,
            eval_every=100,
            eval_matches=2,
            screening_every=1,
            screening_matches=2,
            screening_top_k=1,
            screening_final_matches=2,
            d_model=16,
            layers=1,
            heads=2,
            separate_critic=False,
            gate_matches=0,
            curriculum=CurriculumConfig.for_stage(CurriculumStage.CUBE),
        ),
        output_dir=tmp_path,
        registry=registry,
        deck=deck,
        opponent_decks=[deck],
    )

    assert len(
        (tmp_path / "screening-history.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ) == 2
    screening = json.loads(
        (tmp_path / "screening.json").read_text(encoding="utf-8")
    )
    assert len(screening["candidates"]) == 1
    assert len(list(tmp_path.glob("screening-*.pt"))) == 1
    assert (tmp_path / "audited-best.pt").is_file()
    audit = json.loads(
        (tmp_path / "screening-audit.json").read_text(encoding="utf-8")
    )
    assert len(audit["candidates"]) == 2
    assert audit["selected"]["update"] in {1, 2, 3}
    assert "screening" in result["history"][0]
