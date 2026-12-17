from __future__ import annotations

import json
from pathlib import Path
from collections import Counter
import random
from concurrent.futures.process import BrokenProcessPool
from types import SimpleNamespace

import torch

from snapbot.cards import default_registry
from snapbot.ml.curriculum import CurriculumConfig, CurriculumStage
from snapbot.ml.league import League, LeagueConfig
from snapbot.ml.model import ModelConfig, SnapPolicy
from snapbot.ml.parallel_rollout import (
    _move_model_to_cpu,
    _prepare_task_opponents,
    collect_update_parallel,
    worker_config_for_tasks,
)
from snapbot.ml.ppo import PPOConfig, collect_update
from snapbot.ml.tensorizer import CardVocab


def test_parallel_worker_respects_global_environment_cap() -> None:
    config = PPOConfig(
        matches_per_update=128,
        parallel_envs=64,
        device="cpu",
    )

    worker_config = worker_config_for_tasks(
        config,
        task_count=128,
        worker_count=4,
    )

    assert worker_config.matches_per_update == 128
    assert worker_config.parallel_envs == 16


def test_parallel_rollout_uses_spawn_context(monkeypatch) -> None:
    captured = {}

    class FakeExecutor:
        def __init__(self, *args, **kwargs) -> None:
            captured.update(kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

        def map(self, _function, batches):
            captured["batches"] = list(batches)
            return iter(())

    monkeypatch.setattr(
        "snapbot.ml.parallel_rollout.ProcessPoolExecutor",
        FakeExecutor,
    )
    registry = default_registry()
    vocab = CardVocab(registry)
    model = SnapPolicy(
        ModelConfig(
            vocab_size=len(vocab),
            d_model=16,
            layers=1,
            heads=2,
        ),
        vocabulary=vocab,
    )
    league = League(
        model=model,
        registry=registry,
        config=LeagueConfig(history_size=1),
    )
    league.ensure_history_snapshot()

    collect_update_parallel(
        model,
        registry=registry,
        vocab=vocab,
        league=league,
        rng=random.Random(7),
        config=PPOConfig(
            matches_per_update=2,
            parallel_envs=2,
            device="cpu",
        ),
        deck=["Sunspot"] * 12,
        parallel_workers=2,
    )

    assert captured["mp_context"].get_start_method() == "spawn"
    assert len(captured["batches"]) == 2


def test_each_shared_opponent_is_prepared_once(monkeypatch) -> None:
    calls = []
    shared = object()

    def prepare(opponent):
        calls.append(opponent)
        return opponent

    monkeypatch.setattr(
        "snapbot.ml.parallel_rollout._prepare_opponent",
        prepare,
    )
    tasks = [
        SimpleNamespace(opponent=shared, opponent_key="shared"),
        SimpleNamespace(opponent=shared, opponent_key="shared"),
        SimpleNamespace(opponent=object(), opponent_key="other"),
    ]

    _prepare_task_opponents(tasks)

    assert len(calls) == 2
    assert calls[0] is shared


def test_history_opponent_uses_configured_cpu_device(monkeypatch) -> None:
    from snapbot.ml.model import SnapPolicy

    registry = default_registry()
    vocab = CardVocab(registry)
    model = SnapPolicy(
        ModelConfig(
            vocab_size=len(vocab),
            d_model=16,
            layers=1,
            heads=2,
        ),
        vocabulary=vocab,
    )
    seen_devices = []
    original_to = SnapPolicy.to

    def tracked_to(self, device):
        seen_devices.append(str(device))
        return original_to(self, device)

    monkeypatch.setattr(SnapPolicy, "to", tracked_to)
    league = League(
        model=model,
        registry=registry,
        device="cuda:0",
        opponent_device="cpu",
        config=LeagueConfig(history_size=1),
    )
    league.ensure_history_snapshot()

    opponent = league.sample_opponent(
        random.Random(7),
        category="history",
    ).agent

    assert opponent.device == "cpu"
    assert next(opponent.model.parameters()).device.type == "cpu"
    assert seen_devices == ["cpu"]


def test_cpu_model_does_not_repeat_module_to() -> None:
    class CpuModel:
        def parameters(self):
            return iter([SimpleNamespace(device=torch.device("cpu"))])

        def to(self, *_args, **_kwargs):
            raise AssertionError("CPU model must not be moved again")

    _move_model_to_cpu(CpuModel())


def test_latest_opponent_uses_worker_cpu_model(monkeypatch) -> None:
    worker_opponent = object()
    import snapbot.ml.parallel_rollout as parallel_rollout

    monkeypatch.setitem(
        parallel_rollout._WORKER,
        "latest_opponent",
        worker_opponent,
    )
    monkeypatch.setattr(
        parallel_rollout,
        "_prepare_opponent",
        lambda opponent: opponent,
    )

    prepared = _prepare_task_opponents(
        [
            SimpleNamespace(
                opponent=None,
                opponent_key="latest",
            )
        ]
    )

    assert prepared["latest"] is worker_opponent


def test_parallel_rollout_retries_a_crashed_worker_pool(monkeypatch) -> None:
    calls = 0
    scheduled: list[list[tuple[int, int]]] = []

    class FakeExecutor:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

        def map(self, _function, batches):
            nonlocal calls
            calls += 1
            scheduled.append(
                [
                    [(task.seed, task.rng_seed) for task in batch]
                    for batch in batches
                ]
            )
            if calls == 1:
                raise BrokenProcessPool("worker exited")
            return iter(())

    monkeypatch.setattr(
        "snapbot.ml.parallel_rollout.ProcessPoolExecutor",
        FakeExecutor,
    )
    registry = default_registry()
    vocab = CardVocab(registry)
    model = SnapPolicy(
        ModelConfig(
            vocab_size=len(vocab),
            d_model=16,
            layers=1,
            heads=2,
        ),
        vocabulary=vocab,
    )
    league = League(
        model=model,
        registry=registry,
        config=LeagueConfig(history_size=1),
    )
    league.ensure_history_snapshot()
    rng = random.Random(7)
    initial_rng_state = rng.getstate()

    collect_update_parallel(
        model,
        registry=registry,
        vocab=vocab,
        league=league,
        rng=rng,
        config=PPOConfig(
            matches_per_update=2,
            parallel_envs=2,
            device="cpu",
        ),
        deck=["Sunspot"] * 12,
        parallel_workers=2,
    )

    assert calls == 2
    assert scheduled[0] == scheduled[1]
    assert rng.getstate() != initial_rng_state


def test_parallel_collect_update_collects_exact_scheduled_matches() -> None:
    registry = default_registry()
    vocab = CardVocab(registry)
    model = SnapPolicy(
        ModelConfig(
            vocab_size=len(vocab),
            d_model=16,
            layers=1,
            heads=2,
        ),
        vocabulary=vocab,
    )
    model.eval()
    deck = list(
        json.loads(
            Path("runs/strong-guy.deck.json").read_text(encoding="utf-8")
        )["card_def_ids"]
    )
    league = League(
        model=model,
        registry=registry,
        config=LeagueConfig(
            latest_weight=0.3,
            history_weight=0.3,
            calibrated_weight=0.4,
            history_size=1,
        ),
    )
    league.ensure_history_snapshot()
    config = PPOConfig(
        matches_per_update=2,
        parallel_envs=2,
        d_model=16,
        layers=1,
        heads=2,
        device="cpu",
        snap_retreat_only=True,
        block_snap=True,
        curriculum=CurriculumConfig.for_stage(CurriculumStage.CUBE),
    )

    result = collect_update(
        model,
        registry=registry,
        vocab=vocab,
        league=league,
        rng=__import__("random").Random(7),
        config=config,
        deck=deck,
        parallel_workers=2,
    )

    assert result["samples"] > 0
    assert len(result["matches"]) == 2
    assert result["arrays"]["token_ids"].shape[0] == result["samples"]
    assert result["strategy_metrics"]
    assert result["opponent_quota_requested"] is not None
    assert Counter(
        match["opponent_class"] for match in result["matches"]
    ) == result["opponent_quota_requested"]
