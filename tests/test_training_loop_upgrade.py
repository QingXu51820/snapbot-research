import random
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from snapbot.cards import default_registry
from snapbot.cli import build_parser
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
from snapbot.ml.model import (
    ModelConfig,
    SnapPolicy,
    batch_from_samples,
)
from snapbot.ml.ppo import (
    PPOConfig,
    _encoded_legal_mask,
    adapt_learning_rate,
    collect_update,
    ppo_update,
    recompute_gae_from_values,
    snap_retreat_candidates,
    train_ppo,
    training_legal_actions,
    opponent_agent_device,
    rollout_worker_count,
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


def _set_behavior_log_probs(
    model: SnapPolicy,
    encoded: dict,
    arrays: dict,
) -> None:
    batch = batch_from_samples([encoded], device="cpu")
    actions = torch.as_tensor(
        arrays["actions"],
        dtype=torch.long,
        device="cpu",
    )
    with torch.no_grad():
        log_probs, _entropy, _values = model.evaluate_actions(
            batch,
            actions,
            temperature=1.0,
            mix=0.0,
        )
    arrays["log_probs"] = (
        log_probs.detach().cpu().numpy().astype(np.float32)
    )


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


def test_training_can_retain_end_turn_as_a_strategic_action() -> None:
    play = Action.play(1, 0, "AntMan")
    end_turn = Action.end_turn()

    legal = training_legal_actions(
        [play, end_turn],
        turn=1,
        min_retreat_turn=5,
        allow_end_turn_with_play=True,
    )

    assert legal == [play, end_turn]


def test_training_can_temporarily_block_snap() -> None:
    play = Action.play(1, 0, "AntMan")
    snap = Action.snap()

    assert training_legal_actions(
        [play, snap],
        turn=1,
        min_retreat_turn=5,
        block_snap=True,
    ) == [play]


def test_snap_retreat_candidates_keep_expert_continue_action() -> None:
    play = Action.play(1, 0, "AntMan")
    snap = Action.snap()
    retreat = Action.retreat()
    end_turn = Action.end_turn()

    assert snap_retreat_candidates(
        [play, snap, retreat, end_turn],
        play,
    ) == [play, snap, retreat]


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


def test_evidence_rollout_can_disable_process_workers() -> None:
    config = PPOConfig(
        actual_quota_required=True,
        parallel_rollout_workers=0,
    )

    assert rollout_worker_count(
        config,
        strategy=None,
        opponent_agents=None,
    ) == 0

    config.parallel_rollout_workers = 4
    assert rollout_worker_count(
        config,
        strategy=None,
        opponent_agents=None,
    ) == 4
    assert rollout_worker_count(
        config,
        strategy=object(),
        opponent_agents=None,
    ) == 0


def test_opponent_agents_can_use_a_separate_device() -> None:
    config = PPOConfig(device="cuda")

    assert opponent_agent_device(config) == "cuda"

    config.opponent_device = "cpu"
    assert opponent_agent_device(config) == "cpu"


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


def test_recompute_gae_propagates_terminal_reward_backward() -> None:
    arrays = {
        "episode_lengths": np.asarray([3], dtype=np.int64),
        "rewards": np.asarray([0.0, 0.0, 4.0], dtype=np.float32),
        "dones": np.asarray([0.0, 0.0, 1.0], dtype=np.float32),
    }
    values = np.asarray([0.5, 0.5, 0.5], dtype=np.float32)
    config = PPOConfig(gamma=1.0, lam=1.0)

    recompute_gae_from_values(arrays, values, config=config)

    assert arrays["advantages"].tolist() == pytest.approx(
        [3.5, 3.5, 3.5]
    )
    assert arrays["returns"].tolist() == pytest.approx([4.0, 4.0, 4.0])


def test_collect_update_applies_opponent_terminal_reward_once(
    monkeypatch,
) -> None:
    from snapbot.ml import ppo

    class TerminalState:
        def __init__(self) -> None:
            self.turn = 1
            self.winner = None
            self.cubes = 0
            self.retreat_player = None
            self.flags = {"initial_location_def_ids": ("Ruins", "Wakanda", "Nexus")}
            self.log = []
            self.cards = {}
            self.players = [
                SimpleNamespace(hand=[], deck=[], energy=0, snaps=0),
                SimpleNamespace(hand=[], deck=[], energy=0, snaps=0),
            ]

        def total_power(self, _player: int) -> int:
            return 10

        def lane_power(self, _player: int, lane: int) -> int:
            return (4, 3, 3)[lane]

        def cost_of(self, _eid: int) -> int:
            return 0

        def card_power(self, _eid: int) -> int:
            return 0

        def current_stake(self) -> int:
            return max(1, int(self.cubes))

    class TerminalEnv:
        def __init__(self, _config) -> None:
            self.state = TerminalState()
            self.current_player = 0
            self.opponent_turns = 0

        def reset(self) -> dict:
            return _observation(energy=0)

        def legal_actions(self) -> list[Action]:
            return [Action.end_turn()]

        def step(self, _action, *, known_legal=None):
            if self.current_player == 0:
                self.current_player = 1
                self.state.turn += 1
                return SimpleNamespace(
                    observation=_observation(energy=0),
                    done=False,
                )
            self.opponent_turns += 1
            if self.opponent_turns == 1:
                self.current_player = 0
                self.state.turn += 1
                return SimpleNamespace(
                    observation=_observation(energy=0),
                    done=False,
                )
            self.state.winner = 1
            self.state.cubes = 4
            return SimpleNamespace(
                observation=_observation(energy=0),
                done=True,
            )

    class EndTurnOpponent:
        def reset(self) -> None:
            return None

        def act(self, _observation, _legal_actions) -> Action:
            return Action.end_turn()

    class RecordingLeague:
        def __init__(self) -> None:
            self.outcomes = []

        def record_result(self, key, outcome) -> None:
            self.outcomes.append((key, outcome))

    monkeypatch.setattr(ppo, "SnapEnv", TerminalEnv)
    registry = default_registry()
    model = SnapPolicy(
        ModelConfig(
            vocab_size=len(CardVocab(registry)),
            d_model=16,
            layers=1,
            heads=2,
        )
    )
    league = RecordingLeague()
    config = PPOConfig(
        matches_per_update=1,
        parallel_envs=1,
        d_model=16,
        layers=1,
        heads=2,
        separate_critic=False,
        block_snap=True,
        curriculum=CurriculumConfig.for_stage(CurriculumStage.CUBE),
    )

    rollout = collect_update(
        model,
        registry=registry,
        vocab=CardVocab(registry),
        league=league,
        rng=random.Random(7),
        config=config,
        deck=list(default_deck(registry)),
        opponent_agents=[EndTurnOpponent()],
    )

    assert rollout["arrays"]["rewards"].tolist() == pytest.approx([0.0, -4.0])
    assert rollout["arrays"]["dones"].tolist() == pytest.approx([0.0, 1.0])
    assert league.outcomes == [(rollout["matches"][0]["opponent_key"], 0.0)]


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
        config=LeagueConfig(
            history_size=2,
            latest_weight=0.0,
            history_weight=1.0,
            calibrated_weight=0.0,
        ),
    )
    for value in range(4):
        with torch.no_grad():
            model.value_head[-1].weight.fill_(float(value + 1))
        league.snapshot()

    assert len(league.snapshots) == 2
    assert len(league._snapshot_agents) == 2
    league.record_result("scripted-greedy", 0.0)
    description = league.describe()
    report = description["opponents"]["scripted-greedy"]
    assert report["win_rate"] == 0.0
    assert report["pfsp_weight"] > 0.05
    assert description["weights"]["history"] == 1.0


def test_league_loads_legacy_input_width_snapshots() -> None:
    registry = default_registry()
    model = SnapPolicy(
        ModelConfig(
            vocab_size=len(CardVocab(registry)),
            d_model=16,
            layers=1,
            heads=2,
        )
    )
    league = League(model=model, registry=registry)
    snapshot = {
        key: value.detach().clone()
        for key, value in model.state_dict().items()
    }
    for key in (
        "token_proj.weight",
        "global_proj.weight",
        "candidate_proj.weight",
    ):
        snapshot[key] = snapshot[key][:, :1].clone()

    agent = league._agent_for_snapshot(snapshot, 0)

    assert (
        agent.model.token_proj.weight.shape[1]
        == model.token_proj.weight.shape[1]
    )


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
    assert payload["vocabulary"] == CardVocab(registry).to_metadata()
    assert payload["config"]["curriculum"]["stage"] == "power"
    assert payload["stage_location_counts"]
    assert payload["last_stage_gate"]["stage"] == "power"
    loaded = SnapPolicy.load(tmp_path / "latest.pt")
    assert loaded.config.d_model == 16
    assert loaded.vocabulary_metadata() == CardVocab(registry).to_metadata()
    assert payload["optimizer"]
    assert payload["preview_optimizer"]
    assert payload["league"]
    resumed = train_ppo(
        config=config,
        output_dir=tmp_path,
        resume=tmp_path / "best.pt",
        registry=registry,
        deck=deck,
        opponent_decks=[deck],
    )

    assert first["updates"] == 1
    assert resumed["updates"] == 2
    resumed_payload = torch.load(
        tmp_path / "latest.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert resumed_payload["metadata"]["preview_optimizer_restored"] is True
    assert resumed_payload["metadata"]["optimizer_reset_for_new_parameters"] is False

    reset = train_ppo(
        config=replace(config, reset_history=True),
        output_dir=tmp_path,
        resume=tmp_path / "latest.pt",
        registry=registry,
        deck=deck,
        opponent_decks=[deck],
    )
    reset_payload = torch.load(
        tmp_path / "latest.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert reset["updates"] == 1
    assert reset_payload["metadata"]["reset_history"] is True


def test_reset_best_score_rebases_only_best_tracking_lineage(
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
    train_ppo(
        config=config,
        output_dir=tmp_path,
        registry=registry,
        deck=deck,
        opponent_decks=[deck],
    )

    rebased = train_ppo(
        config=replace(config, reset_best_score=True),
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

    assert rebased["updates"] == 2
    assert len(payload["history"]) == 2
    assert payload["best_score_history_start_update"] == 2
    assert payload["metadata"]["best_score_reset"]["source_update"] == 1
    assert payload["metadata"]["best_score_reset"]["history_start_update"] == 2
    assert payload["config"]["reset_best_score"] is False
    assert (tmp_path / "best.pt").is_file()
    assert (tmp_path / "best.json").is_file()

    train_ppo(
        config=config,
        output_dir=tmp_path,
        resume=tmp_path / "latest.pt",
        registry=registry,
        deck=deck,
        opponent_decks=[deck],
    )
    continued = torch.load(
        tmp_path / "latest.pt",
        map_location="cpu",
        weights_only=False,
    )

    assert len(continued["history"]) == 3
    assert continued["best_score_history_start_update"] == 2
    assert continued["config"]["reset_best_score"] is False


def test_legacy_checkpoint_adds_preview_optimizer_without_resetting_main(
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
    train_ppo(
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
    payload["state_dict"] = {
        key: value
        for key, value in payload["state_dict"].items()
        if not key.startswith("preview_proj.")
    }
    payload.pop("preview_optimizer", None)
    legacy = tmp_path / "legacy.pt"
    torch.save(payload, legacy)

    resumed = train_ppo(
        config=config,
        output_dir=tmp_path,
        resume=legacy,
        registry=registry,
        deck=deck,
        opponent_decks=[deck],
    )

    assert resumed["updates"] == 2
    migrated = torch.load(
        tmp_path / "latest.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert migrated["metadata"]["optimizer_reset_for_new_parameters"] is False
    assert migrated["metadata"]["preview_optimizer_restored"] is False
    assert all(
        key.startswith("preview_proj.")
        for key in migrated["metadata"]["resume_added_parameters"]
    )
    assert migrated["preview_optimizer"]["state"]


def test_resume_expands_preview_width_without_resetting_main_optimizer(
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
    train_ppo(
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
    preview_shape = tuple(payload["state_dict"]["preview_proj.weight"].shape)
    for state in payload["preview_optimizer"]["state"].values():
        for key, value in list(state.items()):
            if torch.is_tensor(value) and tuple(value.shape) == preview_shape:
                state[key] = value[:, :-4]
    payload["state_dict"]["preview_proj.weight"] = payload[
        "state_dict"
    ]["preview_proj.weight"][:, :-4]
    legacy = tmp_path / "narrow-preview.pt"
    torch.save(payload, legacy)

    resumed = train_ppo(
        config=config,
        output_dir=tmp_path,
        resume=legacy,
        registry=registry,
        deck=deck,
        opponent_decks=[deck],
    )

    assert resumed["updates"] == 2
    migrated = torch.load(
        tmp_path / "latest.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert migrated["metadata"]["preview_input_width_changed"] is True
    assert migrated["metadata"]["main_optimizer_restored"] is True
    assert migrated["metadata"]["preview_optimizer_restored"] is False
    assert migrated["metadata"]["optimizer_reset_for_new_parameters"] is False
    assert migrated["preview_optimizer"]["state"]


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


def test_resume_with_changed_location_pool_resets_stage_sampling(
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
            training_locations=("Ruins", "Xandar", "Atlantis"),
        ),
        output_dir=tmp_path,
        registry=registry,
        deck=deck,
        opponent_decks=[deck],
    )

    train_ppo(
        config=PPOConfig(
            **base,
            training_locations=("Ruins", "Xandar", "Wakanda"),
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

    assert sum(payload["stage_location_counts"].values()) <= 3


def test_legacy_resume_without_location_pool_provenance_resets_sampling(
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
        eval_every=100,
        eval_matches=2,
        d_model=16,
        layers=1,
        heads=2,
        separate_critic=False,
        gate_matches=0,
        training_locations=("Ruins", "Xandar", "Atlantis"),
    )
    train_ppo(
        config=config,
        output_dir=tmp_path,
        registry=registry,
        deck=deck,
        opponent_decks=[deck],
    )
    checkpoint_path = tmp_path / "latest.pt"
    payload = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    payload["metadata"].pop("training_locations", None)
    torch.save(payload, checkpoint_path)

    train_ppo(
        config=config,
        output_dir=tmp_path,
        resume=checkpoint_path,
        registry=registry,
        deck=deck,
        opponent_decks=[deck],
    )
    resumed = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    assert sum(resumed["stage_location_counts"].values()) <= 3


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
            "location_triplet": ["BarWithNoName", "Ruins", "Wakanda"],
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
    assert report["location_results"]["BarWithNoName"][
        "candidate_matches"
    ] == 20
    assert report["location_results"]["BarWithNoName"][
        "candidate_win_rate"
    ] == 1.0
    assert report["location_results"]["BarWithNoName"][
        "cube_gain"
    ] == 4.0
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
        target_kl=float("inf"),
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
    _set_behavior_log_probs(model, encoded, arrays)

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
    _set_behavior_log_probs(model, encoded, arrays)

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
    _set_behavior_log_probs(model, encoded, arrays)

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
    before = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
    }

    metrics = ppo_update(
        model,
        arrays,
        optimizer,
        config,
        train_value=False,
    )

    assert metrics["early_stop"] is True
    assert metrics["approx_kl"] > config.target_kl
    assert metrics["max_approx_kl"] > config.target_kl
    assert np.isfinite(metrics["policy_loss"])
    assert metrics["policy_loss"] < 50.0
    for name, parameter in model.named_parameters():
        assert torch.equal(parameter, before[name])


def test_adaptive_learning_rate_decays_on_kl_stress_and_hits_floor() -> None:
    parameter = torch.nn.Parameter(torch.zeros(1))
    optimiser = torch.optim.AdamW([parameter], lr=1e-4)
    config = PPOConfig(
        lr=1e-4,
        min_lr=1e-5,
        lr_decay=0.7,
    )

    first = adapt_learning_rate(
        optimiser,
        config,
        {
            "approx_kl": 0.01,
            "max_approx_kl": 0.04,
            "clip_frac": 0.02,
            "early_stop": True,
        },
    )
    assert first["learning_rate"] == pytest.approx(7e-5)
    assert first["learning_rate_changed"] is True
    assert optimiser.param_groups[0]["lr"] == pytest.approx(7e-5)
    assert config.lr == pytest.approx(7e-5)

    for _ in range(20):
        adapt_learning_rate(
            optimiser,
            config,
            {
                "approx_kl": 0.03,
                "max_approx_kl": 0.03,
                "clip_frac": 0.02,
            },
        )
    assert optimiser.param_groups[0]["lr"] == pytest.approx(1e-5)


def test_adaptive_learning_rate_holds_when_update_is_stable() -> None:
    parameter = torch.nn.Parameter(torch.zeros(1))
    optimiser = torch.optim.AdamW([parameter], lr=5e-5)
    config = PPOConfig(lr=5e-5, min_lr=1e-5, lr_decay=0.7)

    result = adapt_learning_rate(
        optimiser,
        config,
        {
            "approx_kl": 0.002,
            "max_approx_kl": 0.005,
            "clip_frac": 0.02,
            "early_stop": False,
        },
    )

    assert result["learning_rate_changed"] is False
    assert result["learning_rate_reason"] == "hold"
    assert optimiser.param_groups[0]["lr"] == pytest.approx(5e-5)


def test_train_ppo_cli_exposes_adaptive_learning_rate_controls() -> None:
    args = build_parser().parse_args(
        [
            "train-ppo",
            "--out",
            "runs/adaptive-lr",
            "--lr",
            "5e-5",
            "--min-lr",
            "1e-5",
            "--lr-decay",
            "0.7",
            "--reset-learning-rate",
        ]
    )

    assert args.lr == pytest.approx(5e-5)
    assert args.min_lr == pytest.approx(1e-5)
    assert args.lr_decay == pytest.approx(0.7)
    assert args.reset_learning_rate is True
