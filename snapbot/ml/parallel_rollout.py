"""Process-parallel match collection for evidence-scale PPO rollouts."""

from __future__ import annotations

import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, replace
from multiprocessing import get_context
from typing import Any, Mapping, Sequence

import numpy as np

from snapbot.ml.actions import CANDIDATE_COUNT
from snapbot.ml.curriculum import aggregate_strategy_metrics
from snapbot.ml.league import opponent_category


@dataclass(frozen=True)
class ParallelMatchTask:
    seed: int
    rng_seed: int
    training_deck: tuple[str, ...]
    opponent_deck: tuple[str, ...]
    opponent: Any
    opponent_key: str
    opponent_class: str
    opponent_is_fallback: bool


class _NoopLeague:
    """League hook used inside a worker; results are recorded by the parent."""

    def record_result(self, _key: str | None, _outcome: float) -> None:
        return


_WORKER: dict[str, Any] = {}
_CANDIDATE_ARRAY_KEYS = {
    "candidate_ids",
    "candidate_features",
    "preview_features",
    "legal_mask",
}
MAX_PARALLEL_ROLLOUT_ATTEMPTS = 3


def _init_worker(
    model_config: Any,
    state_dict: Mapping[str, Any],
    registry: Any,
    vocab: Any,
    profiles: Any,
    config: Any,
    strategy: Any,
    worker_count: int,
) -> None:
    from snapbot.ml.model import SnapPolicy
    import torch

    torch.set_num_threads(1)

    model = SnapPolicy(model_config, vocabulary=vocab)
    model.load_state_dict(
        {
            key: value.detach().cpu().clone()
            if hasattr(value, "detach")
            else value
            for key, value in state_dict.items()
        }
    )
    model.to("cpu")
    model.eval()
    from snapbot.ml.policy_agent import PolicyAgent

    _WORKER.clear()
    _WORKER.update(
        {
            "model": model,
            "registry": registry,
            "vocab": vocab,
            "profiles": profiles,
            "config": replace(
                config,
                device="cpu",
                critic_device="cpu",
            ),
            "worker_count": worker_count,
            "strategy": strategy,
            "latest_opponent": PolicyAgent(
                model,
                registry=registry,
                device="cpu",
                name="latest",
                profiles=profiles,
            ),
        }
    )


def worker_config_for_tasks(
    config: Any,
    *,
    task_count: int,
    worker_count: int,
) -> Any:
    """Keep per-worker environment concurrency within the global cap."""

    if task_count < 1:
        raise ValueError("task_count must be positive")
    if worker_count < 1:
        raise ValueError("worker_count must be positive")
    total_environment_cap = max(1, int(config.parallel_envs))
    per_worker_cap = max(1, total_environment_cap // worker_count)
    return replace(
        config,
        matches_per_update=task_count,
        parallel_envs=min(task_count, per_worker_cap),
    )


def _move_model_to_cpu(model: Any) -> None:
    if model is None or not hasattr(model, "to"):
        return
    parameters = getattr(model, "parameters", None)
    if callable(parameters):
        first = next(iter(parameters()), None)
        if first is None or getattr(first, "device", None) is None:
            return
        if str(first.device).startswith("cpu"):
            return
    model.to("cpu")


def _prepare_opponent(opponent: Any) -> Any:
    model = getattr(opponent, "model", None)
    if model is not None:
        _move_model_to_cpu(model)
        model.eval()
    if hasattr(opponent, "device"):
        opponent.device = "cpu"
    for name in ("continuation", "policy"):
        nested = getattr(opponent, name, None)
        if nested is None:
            continue
        nested_model = getattr(nested, "model", None)
        if nested_model is not None:
            _move_model_to_cpu(nested_model)
            nested_model.eval()
        if hasattr(nested, "device"):
            nested.device = "cpu"
    return opponent


def _prepare_task_opponents(
    tasks: Sequence[ParallelMatchTask],
) -> dict[str | int, Any]:
    """Convert each shared opponent object to CPU once per worker batch."""

    prepared: dict[str | int, Any] = {}
    for task in tasks:
        key: str | int
        if task.opponent_key == "latest" and task.opponent is None:
            key = "latest"
            opponent = _WORKER["latest_opponent"]
        else:
            key = id(task.opponent)
            opponent = task.opponent
        if key not in prepared:
            prepared[key] = _prepare_opponent(opponent)
    return prepared


def _collect_batch_worker(
    tasks: tuple[ParallelMatchTask, ...],
) -> dict[str, Any]:
    from snapbot.ml.ppo import collect_update

    specs = []
    prepared_opponents = _prepare_task_opponents(tasks)
    for task in tasks:
        opponent_key = (
            "latest"
            if task.opponent_key == "latest" and task.opponent is None
            else id(task.opponent)
        )
        opponent = prepared_opponents[opponent_key]
        setattr(opponent, "_league_key", task.opponent_key)
        setattr(opponent, "_league_class", task.opponent_class)
        setattr(
            opponent,
            "_league_is_fallback",
            task.opponent_is_fallback,
        )
        specs.append(
            {
                "seed": task.seed,
                "training_deck": task.training_deck,
                "opponent_deck": task.opponent_deck,
                "opponent": opponent,
                "opponent_key": task.opponent_key,
                "opponent_class": task.opponent_class,
                "opponent_is_fallback": task.opponent_is_fallback,
            }
        )
    worker_config = worker_config_for_tasks(
        _WORKER["config"],
        task_count=len(tasks),
        worker_count=_WORKER["worker_count"],
    )
    return collect_update(
        _WORKER["model"],
        registry=_WORKER["registry"],
        vocab=_WORKER["vocab"],
        league=_NoopLeague(),
        rng=random.Random(tasks[0].rng_seed),
        config=worker_config,
        deck=list(tasks[0].training_deck),
        strategy=_WORKER["strategy"],
        profiles=_WORKER["profiles"],
        match_specs=specs,
    )


def _merge_arrays(results: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    arrays = [
        result["arrays"]
        for result in results
        if result.get("arrays") is not None
    ]
    if not arrays:
        return {}
    keys = sorted(set().union(*(item.keys() for item in arrays)))
    candidate_counts = [
        int(item["candidate_ids"].shape[1])
        for item in arrays
        if "candidate_ids" in item
    ]
    max_candidates = max(candidate_counts, default=CANDIDATE_COUNT)
    merged: dict[str, np.ndarray] = {}
    for key in keys:
        values = [item[key] for item in arrays]
        if key in _CANDIDATE_ARRAY_KEYS:
            normalized = []
            for value in values:
                value = np.asarray(value)
                if value.shape[1] < max_candidates:
                    padding = np.zeros(
                        (
                            value.shape[0],
                            max_candidates - value.shape[1],
                            *value.shape[2:],
                        ),
                        dtype=value.dtype,
                    )
                    value = np.concatenate((value, padding), axis=1)
                normalized.append(value)
            merged[key] = np.concatenate(normalized, axis=0)
        else:
            merged[key] = np.concatenate(
                [np.asarray(value) for value in values],
                axis=0,
            )
    return merged


def _record_result(league: Any, match: Mapping[str, Any]) -> None:
    winner = match.get("winner")
    outcome = (
        0.5
        if winner is None
        else 1.0
        if int(winner) == 0
        else 0.0
    )
    league.record_result(match.get("opponent_key"), outcome)


def collect_update_parallel(
    model,
    *,
    registry,
    vocab,
    league,
    rng: random.Random,
    config,
    deck: list[str],
    training_decks: list[list[str]] | None = None,
    training_deck_weights: list[float] | None = None,
    opponent_decks: list[list[str]] | None = None,
    opponent_deck_weights: list[float] | None = None,
    strategy=None,
    opponent_agents=None,
    profiles=None,
    parallel_workers: int,
) -> dict[str, Any]:
    """Collect a fixed opponent schedule in worker batches.

    The category quota and match selection are frozen for the update. League
    outcomes are recorded once after the batch so PFSP state remains coherent
    for the next update.
    """

    if parallel_workers < 2:
        raise ValueError("parallel_workers must be at least 2")

    category_plan = (
        league.allocate_categories(config.matches_per_update, rng)
        if not opponent_agents
        and hasattr(league, "allocate_categories")
        else None
    )
    def build_tasks(start: int, stop: int) -> list[ParallelMatchTask]:
        tasks: list[ParallelMatchTask] = []
        for match_index in range(start, stop):
            seed = rng.randrange(1 << 30)
            rng_seed = rng.randrange(1 << 30)
            if training_decks:
                training_deck = list(
                    rng.choices(
                        training_decks,
                        weights=training_deck_weights,
                        k=1,
                    )[0]
                )
            else:
                training_deck = list(deck)

            if opponent_decks:
                opponent_deck = list(
                    rng.choices(
                        opponent_decks,
                        weights=opponent_deck_weights,
                        k=1,
                    )[0]
                )
            else:
                opponent_deck = list(deck)

            if opponent_agents:
                opponent = rng.choice(opponent_agents)
                key = getattr(
                    opponent,
                    "_league_key",
                    f"fixed-{id(opponent)}",
                )
                category = opponent_category(key)
                is_fallback = False
            else:
                selection = (
                    league.sample_opponent(
                        rng,
                        category=category_plan[match_index],
                    )
                    if category_plan is not None
                    else league.sample_opponent(rng)
                )
                opponent = selection.agent
                key = selection.key
                category = selection.category
                is_fallback = bool(selection.is_fallback)
                if selection.deck:
                    opponent_deck = list(selection.deck)
                if key == "latest":
                    opponent = None

            if config.alternate_decks and match_index % 2 == 1:
                training_deck, opponent_deck = (
                    opponent_deck,
                    training_deck,
                )
            tasks.append(
                ParallelMatchTask(
                    seed=seed,
                    rng_seed=rng_seed,
                    training_deck=tuple(training_deck),
                    opponent_deck=tuple(opponent_deck),
                    opponent=opponent,
                    opponent_key=str(key),
                    opponent_class=str(category),
                    opponent_is_fallback=is_fallback,
                )
            )
        return tasks

    state_dict = {
        key: value.detach().cpu().clone()
        if hasattr(value, "detach")
        else value
        for key, value in model.state_dict().items()
    }
    task_rng_state = rng.getstate()
    results: list[dict[str, Any]] = []
    for attempt in range(1, MAX_PARALLEL_ROLLOUT_ATTEMPTS + 1):
        tasks = build_tasks(0, config.matches_per_update)
        worker_count = max(2, min(int(parallel_workers), len(tasks)))
        batch_size = max(1, (len(tasks) + worker_count - 1) // worker_count)
        batches = [
            tuple(tasks[start : start + batch_size])
            for start in range(0, len(tasks), batch_size)
        ]
        try:
            with ProcessPoolExecutor(
                max_workers=worker_count,
                mp_context=get_context("spawn"),
                initializer=_init_worker,
                initargs=(
                    model.config,
                    state_dict,
                    registry,
                    vocab,
                    profiles,
                    config,
                    strategy,
                    worker_count,
                ),
            ) as executor:
                results = list(
                    executor.map(_collect_batch_worker, batches)
                )
            break
        except BrokenProcessPool:
            if attempt == MAX_PARALLEL_ROLLOUT_ATTEMPTS:
                raise
            print(
                "parallel rollout worker crashed; "
                f"retrying update ({attempt}/{MAX_PARALLEL_ROLLOUT_ATTEMPTS})",
                file=sys.stderr,
                flush=True,
            )
            rng.setstate(task_rng_state)

    for result in results:
        for match in result.get("matches", ()):
            _record_result(league, match)

    matches = [
        match
        for result in results
        for match in result.get("matches", ())
    ]
    traces = [
        trace
        for result in results
        for trace in result.get("traces", ())
    ]
    arrays = _merge_arrays(results)
    return {
        "samples": sum(int(result.get("samples", 0)) for result in results),
        "matches": matches,
        "traces": traces,
        "arrays": arrays or None,
        "strategy_metrics": aggregate_strategy_metrics(
            [
                match["strategy"]
                for match in matches
                if isinstance(match.get("strategy"), Mapping)
            ]
        ),
        "opponent_quota_requested": (
            dict(Counter(category_plan))
            if category_plan is not None
            else None
        ),
    }
