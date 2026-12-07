from pathlib import Path

import numpy as np
import torch

from snapbot.cards import default_registry
from snapbot.engine.env import MatchConfig, SnapEnv, default_deck
from snapbot.ml.actions import END_TURN_INDEX, legal_mask
from snapbot.ml.critic import (
    CRITIC_CARD_FEATURES,
    CRITIC_CARD_SLOTS,
    encode_private_state,
)
from snapbot.ml.dataset import stack_sample_arrays
from snapbot.ml.curriculum import CurriculumConfig, CurriculumStage
from snapbot.ml.il import split_indices
from snapbot.ml.league import League, LeagueConfig
from snapbot.ml.model import ModelConfig, SnapPolicy
from snapbot.ml.ppo import (
    PPOConfig,
    _encoded_legal_mask,
    ppo_update,
    train_ppo,
    training_legal_actions,
)
from snapbot.ml.promotion import (
    exact_binomial_tail,
    paired_benchmark_panel,
    promotion_decision,
)
from snapbot.ml.tensorizer import CardVocab, encode_observation
from snapbot.types import Action


def _observation(*, energy: int = 1) -> dict:
    return {
        "turn": 1,
        "energy": energy,
        "hand": [
            {
                "eid": 1,
                "def_id": "AntMan",
                "cost": 1,
                "power": 1,
            }
        ],
        "board": [[[], [], []], [[], [], []]],
        "lane_power": [[0, 0, 0], [0, 0, 0]],
        "locations": [
            {"def_id": "Ruins", "revealed": True},
            {"def_id": "Wakanda", "revealed": True},
            {"def_id": "Nexus", "revealed": True},
        ],
    }


def test_action_mask_excludes_end_turn_when_a_play_is_available() -> None:
    available = legal_mask(_observation())
    blocked = legal_mask(_observation(energy=0))

    assert any(available[:END_TURN_INDEX])
    assert available[END_TURN_INDEX] is False
    assert blocked[END_TURN_INDEX] is True


def test_training_legal_actions_excludes_end_turn_with_a_play() -> None:
    play = Action.play(1, 0, "AntMan")
    end_turn = Action.end_turn()

    assert training_legal_actions(
        [play, end_turn],
        turn=1,
        min_retreat_turn=5,
    ) == [play]
    assert training_legal_actions(
        [end_turn],
        turn=1,
        min_retreat_turn=5,
    ) == [end_turn]


def test_encoded_mask_uses_engine_actions_as_authority() -> None:
    registry = default_registry()
    observation = _observation()
    encoded = encode_observation(observation, registry=registry)
    play = Action.play(1, 0, "AntMan")
    end_turn = Action.end_turn()

    play_mask = _encoded_legal_mask(encoded, observation, [play])
    terminal_mask = _encoded_legal_mask(encoded, observation, [end_turn])

    assert bool(play_mask[0])
    assert not bool(play_mask[END_TURN_INDEX])
    assert bool(terminal_mask[END_TURN_INDEX])


def test_match_level_validation_split_keeps_groups_disjoint() -> None:
    groups = np.asarray(
        ["a", "a", "a", "b", "b", "c", "c", "d"],
        dtype=str,
    )
    train, validation = split_indices(
        len(groups),
        groups=groups,
        val_fraction=0.25,
        rng=np.random.default_rng(1),
    )

    assert not set(groups[train]) & set(groups[validation])
    assert len(validation) >= 2


def test_private_critic_state_is_not_part_of_actor_encoding() -> None:
    registry = default_registry()
    env = SnapEnv(
        MatchConfig(
            deck0=("AntMan", "SquirrelGirl"),
            deck1=("Hulk", "Blade"),
            seed=3,
            registry=registry,
        )
    )
    env.reset()
    private = encode_private_state(
        env.state,
        player=0,
        vocab=CardVocab(registry),
    )

    assert private["critic_card_ids"].shape == (CRITIC_CARD_SLOTS,)
    assert private["critic_card_features"].shape == (
        CRITIC_CARD_SLOTS,
        CRITIC_CARD_FEATURES,
    )
    assert private["critic_card_features"][:, 0].sum() > 0


def test_league_rollover_keeps_snapshot_agent_cache_aligned() -> None:
    registry = default_registry()
    model = SnapPolicy(
        ModelConfig(
            vocab_size=len(CardVocab(registry)),
            d_model=16,
            layers=1,
            heads=2,
        )
    )
    league = League(
        model=model,
        registry=registry,
        config=LeagueConfig(history_size=2, history_weight=1.0),
    )
    for value in range(4):
        with torch.no_grad():
            model.value_head[-1].weight.fill_(float(value + 1))
        league.snapshot()

    assert len(league.snapshots) == 2
    assert len(league._snapshot_agents) == 2
    league.record_result("scripted-greedy", 0.0)
    report = league.describe()["opponents"]["scripted-greedy"]
    assert report["win_rate"] == 0.0
    assert report["pfsp_weight"] > 0.05


def test_complete_checkpoint_resumes_optimizer_and_history(
    tmp_path: Path,
) -> None:
    registry = default_registry()
    deck = list(default_deck(registry))
    config = PPOConfig(
        updates=1,
        matches_per_update=1,
        parallel_envs=1,
        epochs=1,
        minibatch=8,
        eval_every=1,
        eval_matches=2,
        d_model=16,
        layers=1,
        heads=2,
        separate_critic=False,
        gate_matches=0,
    )
    first = train_ppo(
        config=config,
        output_dir=tmp_path,
        registry=registry,
        deck=deck,
        opponent_decks=[deck],
    )
    payload = torch.load(
        tmp_path / "latest.pt",
        map_location="cpu",
        weights_only=False,
    )

    assert payload["schema_version"] == 2
    assert payload["model_config"]["d_model"] == 16
    assert payload["config"]["curriculum"]["stage"] == "power"
    assert payload["stage_location_counts"]
    assert payload["last_stage_gate"]["stage"] == "power"
    assert SnapPolicy.load(tmp_path / "latest.pt").config.d_model == 16
    assert payload["optimizer"]
    assert payload["league"]
    resumed = train_ppo(
        config=config,
        output_dir=tmp_path,
        resume=tmp_path / "latest.pt",
        registry=registry,
        deck=deck,
        opponent_decks=[deck],
    )

    assert first["updates"] == 1
    assert resumed["updates"] == 2


def test_train_ppo_stage_evaluation_uses_curriculum_actions(
    monkeypatch,
    tmp_path: Path,
) -> None:
    captured = {}

    def fake_evaluate(*_args, curriculum=None, **_kwargs):
        captured["curriculum"] = curriculum
        captured["deck1"] = tuple(_kwargs["deck1"])
        return {
            "matches": 2,
            "wins": 1,
            "losses": 1,
            "draws": 0,
            "win_rate": 0.5,
            "mean_cubes": 0.0,
            "retreats": 0,
            "opponent_retreats": 0,
            "avg_loss_cubes": 1.0,
            "avg_turns": 6.0,
            "strategy_metrics": {},
            "location_counts": {},
        }

    monkeypatch.setattr("snapbot.ml.ppo.evaluate", fake_evaluate)
    registry = default_registry()
    deck = list(default_deck(registry))
    alt_deck = [
        spec.card_def_id
        for spec in registry.cards.values()
        if spec.card_def_id not in deck
    ][:12]
    train_ppo(
        config=PPOConfig(
            updates=1,
            matches_per_update=1,
            parallel_envs=1,
            epochs=1,
            minibatch=8,
            eval_every=1,
            eval_matches=2,
            d_model=16,
            layers=1,
            heads=2,
            separate_critic=False,
            gate_matches=0,
        ),
        output_dir=tmp_path,
        registry=registry,
        deck=deck,
        opponent_decks=[alt_deck],
    )

    assert captured["curriculum"] is not None
    assert captured["curriculum"].stage is CurriculumStage.POWER
    assert captured["deck1"] == tuple(deck)


def test_cross_stage_resume_resets_stage_metrics(
    tmp_path: Path,
) -> None:
    registry = default_registry()
    deck = list(default_deck(registry))
    base = dict(
        updates=1,
        matches_per_update=1,
        parallel_envs=1,
        epochs=1,
        minibatch=8,
        eval_every=100,
        eval_matches=2,
        d_model=16,
        layers=1,
        heads=2,
        separate_critic=False,
        gate_matches=0,
    )
    train_ppo(
        config=PPOConfig(
            **base,
            curriculum=CurriculumConfig.for_stage(
                CurriculumStage.POWER
            ),
        ),
        output_dir=tmp_path,
        registry=registry,
        deck=deck,
        opponent_decks=[deck],
    )

    result = train_ppo(
        config=PPOConfig(
            **base,
            curriculum=CurriculumConfig.for_stage(
                CurriculumStage.ALLOCATION
            ),
        ),
        output_dir=tmp_path,
        resume=tmp_path / "latest.pt",
        registry=registry,
        deck=deck,
        opponent_decks=[deck],
    )
    payload = torch.load(
        tmp_path / "latest.pt",
        map_location="cpu",
        weights_only=False,
    )

    assert result["updates"] == 1
    assert result["history"][0]["update"] == 1
    assert payload["metadata"]["previous_stage_history"]["stage"] == "power"
    assert sum(payload["stage_location_counts"].values()) <= 3


def test_paired_panel_promotes_consistent_improvement(monkeypatch) -> None:
    def fake_play_match(
        agent0,
        agent1,
        *,
        deck0,
        deck1,
        seed,
        registry,
        max_steps=256,
    ):
        candidate_seat = (
            0 if getattr(agent0, "name", "") == "candidate" else 1
        )
        candidate_present = any(
            getattr(agent, "name", "") == "candidate"
            for agent in (agent0, agent1)
        )
        champion_present = any(
            getattr(agent, "name", "") == "champion"
            for agent in (agent0, agent1)
        )
        champion_seat = (
            0 if getattr(agent0, "name", "") == "champion" else 1
        )
        return {
            "seed": seed,
            "winner": (
                candidate_seat
                if candidate_present
                else 1 - champion_seat
                if champion_present
                else candidate_seat
            ),
            "cubes": 2,
            "retreat_player": None,
            "turns": 6,
            "steps": 10,
        }

    monkeypatch.setattr("snapbot.ml.promotion.play_match", fake_play_match)
    deck = ["AntMan"] * 12
    report = paired_benchmark_panel(
        candidate_factory=lambda: type("Agent", (), {"name": "candidate"})(),
        champion_factory=lambda: type("Agent", (), {"name": "champion"})(),
        benchmarks=[
            ("greedy", lambda: type("Agent", (), {"name": "greedy"})())
        ],
        matches=20,
        seed=2,
        deck=deck,
        opponent_decks=[deck],
    )
    decision = promotion_decision(report)

    assert report["gain"] == 1.0
    assert decision["accepted"] is True
    assert exact_binomial_tail(20, 20) == 1 / 2**20


def test_ppo_update_clamps_extreme_ratios_before_zero_advantage() -> None:
    registry = default_registry()
    encoded = encode_observation(_observation(), registry=registry)
    arrays = stack_sample_arrays([encoded])
    arrays["actions"] = np.asarray([0], dtype=np.int64)
    arrays["log_probs"] = np.asarray([-10_000.0], dtype=np.float32)
    arrays["values"] = np.asarray([0.0], dtype=np.float32)
    arrays["returns"] = np.asarray([0.0], dtype=np.float32)
    arrays["advantages"] = np.asarray([0.0], dtype=np.float32)
    arrays["power_targets"] = np.asarray([3.0], dtype=np.float32)
    arrays["allocation_targets"] = np.asarray([0.5], dtype=np.float32)
    model = SnapPolicy(
        ModelConfig(
            vocab_size=len(CardVocab(registry)),
            d_model=16,
            layers=1,
            heads=2,
        )
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    config = PPOConfig(
        epochs=1,
        minibatch=1,
        learner_temperature=0.5,
        learner_mix=0.1,
    )
    power_head_before = model.power_head[-1].weight.detach().clone()

    metrics = ppo_update(
        model,
        arrays,
        optimizer,
        config,
        train_value=False,
    )

    assert np.isfinite(metrics["policy_loss"])
    assert np.isfinite(metrics["approx_kl"])
    assert np.isfinite(metrics["gradient_norm"])
    assert not torch.allclose(
        power_head_before,
        model.power_head[-1].weight,
    )


def test_ppo_update_trains_candidate_post_play_power_head() -> None:
    registry = default_registry()
    encoded = encode_observation(_observation(), registry=registry)
    arrays = stack_sample_arrays([encoded])
    arrays["actions"] = np.asarray([0], dtype=np.int64)
    arrays["log_probs"] = np.asarray([0.0], dtype=np.float32)
    arrays["values"] = np.asarray([0.0], dtype=np.float32)
    arrays["returns"] = np.asarray([0.0], dtype=np.float32)
    arrays["advantages"] = np.asarray([0.0], dtype=np.float32)
    arrays["post_play_power_targets"] = np.asarray([4.0], dtype=np.float32)
    arrays["post_play_power_masks"] = np.asarray([1.0], dtype=np.float32)
    model = SnapPolicy(
        ModelConfig(
            vocab_size=len(CardVocab(registry)),
            d_model=16,
            layers=1,
            heads=2,
        )
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = model.post_play_power_head[-1].weight.detach().clone()

    metrics = ppo_update(
        model,
        arrays,
        optimizer,
        PPOConfig(epochs=1, minibatch=1),
        train_value=False,
    )

    assert np.isfinite(metrics["post_play_power_mae"])
    assert metrics["post_play_power_samples"] == 1
    assert not torch.allclose(before, model.post_play_power_head[-1].weight)


def test_ppo_update_trains_candidate_post_play_allocation_head() -> None:
    registry = default_registry()
    encoded = encode_observation(_observation(), registry=registry)
    arrays = stack_sample_arrays([encoded])
    arrays["actions"] = np.asarray([0], dtype=np.int64)
    arrays["log_probs"] = np.asarray([0.0], dtype=np.float32)
    arrays["values"] = np.asarray([0.0], dtype=np.float32)
    arrays["returns"] = np.asarray([0.0], dtype=np.float32)
    arrays["advantages"] = np.asarray([0.0], dtype=np.float32)
    arrays["post_play_allocation_targets"] = np.asarray(
        [0.5],
        dtype=np.float32,
    )
    arrays["post_play_allocation_masks"] = np.asarray(
        [1.0],
        dtype=np.float32,
    )
    model = SnapPolicy(
        ModelConfig(
            vocab_size=len(CardVocab(registry)),
            d_model=16,
            layers=1,
            heads=2,
        )
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = model.post_play_allocation_head[-2].weight.detach().clone()

    metrics = ppo_update(
        model,
        arrays,
        optimizer,
        PPOConfig(epochs=1, minibatch=1),
        train_value=False,
    )

    assert np.isfinite(metrics["post_play_allocation_mae"])
    assert metrics["post_play_allocation_samples"] == 1
    assert not torch.allclose(
        before,
        model.post_play_allocation_head[-2].weight,
    )


def test_ppo_update_trains_candidate_long_horizon_heads() -> None:
    registry = default_registry()
    encoded = encode_observation(_observation(), registry=registry)
    arrays = stack_sample_arrays([encoded])
    arrays["actions"] = np.asarray([0], dtype=np.int64)
    arrays["log_probs"] = np.asarray([0.0], dtype=np.float32)
    arrays["values"] = np.asarray([0.0], dtype=np.float32)
    arrays["returns"] = np.asarray([0.0], dtype=np.float32)
    arrays["advantages"] = np.asarray([0.0], dtype=np.float32)
    arrays["candidate_final_power_targets"] = np.asarray(
        [24.0],
        dtype=np.float32,
    )
    arrays["candidate_final_power_masks"] = np.asarray(
        [1.0],
        dtype=np.float32,
    )
    arrays["candidate_final_allocation_targets"] = np.asarray(
        [0.4],
        dtype=np.float32,
    )
    arrays["candidate_final_allocation_masks"] = np.asarray(
        [1.0],
        dtype=np.float32,
    )
    arrays["candidate_terminal_cube_targets"] = np.asarray(
        [4.0],
        dtype=np.float32,
    )
    arrays["candidate_terminal_cube_masks"] = np.asarray(
        [1.0],
        dtype=np.float32,
    )
    model = SnapPolicy(
        ModelConfig(
            vocab_size=len(CardVocab(registry)),
            d_model=16,
            layers=1,
            heads=2,
        )
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = {
        "candidate_final_power_head": (
            model.candidate_final_power_head[-1].weight.detach().clone()
        ),
        "candidate_final_allocation_head": (
            model.candidate_final_allocation_head[-2].weight.detach().clone()
        ),
        "candidate_terminal_cube_head": (
            model.candidate_terminal_cube_head[-2].weight.detach().clone()
        ),
    }

    metrics = ppo_update(
        model,
        arrays,
        optimizer,
        PPOConfig(
            epochs=1,
            minibatch=1,
            long_horizon_coef=1.0,
        ),
        train_value=False,
    )

    assert metrics["candidate_final_power_samples"] == 1
    assert metrics["candidate_final_allocation_samples"] == 1
    assert metrics["candidate_terminal_cube_samples"] == 1
    assert np.isfinite(metrics["candidate_final_power_mae"])
    assert np.isfinite(metrics["candidate_final_allocation_mae"])
    assert np.isfinite(metrics["candidate_terminal_cube_mae"])
    for name in before:
        index = -1 if name == "candidate_final_power_head" else -2
        assert not torch.allclose(
            before[name],
            getattr(model, name)[index].weight,
        )


def test_ppo_update_stops_on_extreme_kl_before_policy_loss_explodes() -> None:
    registry = default_registry()
    encoded = encode_observation(_observation(), registry=registry)
    arrays = stack_sample_arrays([encoded])
    arrays["actions"] = np.asarray([0], dtype=np.int64)
    arrays["log_probs"] = np.asarray([-100.0], dtype=np.float32)
    arrays["values"] = np.asarray([0.0], dtype=np.float32)
    arrays["returns"] = np.asarray([1.0], dtype=np.float32)
    arrays["advantages"] = np.asarray([1.0], dtype=np.float32)
    arrays["power_targets"] = np.asarray([3.0], dtype=np.float32)
    arrays["allocation_targets"] = np.asarray([0.5], dtype=np.float32)
    model = SnapPolicy(
        ModelConfig(
            vocab_size=len(CardVocab(registry)),
            d_model=16,
            layers=1,
            heads=2,
        )
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    config = PPOConfig(
        epochs=8,
        minibatch=1,
        learner_temperature=0.5,
        learner_mix=0.1,
        target_kl=0.03,
    )

    metrics = ppo_update(
        model,
        arrays,
        optimizer,
        config,
        train_value=False,
    )

    assert metrics["early_stop"] is True
    assert np.isfinite(metrics["policy_loss"])
    assert metrics["policy_loss"] < 50.0
