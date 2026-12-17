"""Generate match-grouped Strong Guy expert samples across the meta deck panel."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from snapbot.agent.config import DeckConfig
from snapbot.agents import ComboAgent, GreedyAgent
from snapbot.cards import default_registry
from snapbot.catalog import CatalogStore
from snapbot.live.deck_strategy import DeckStrategy
from snapbot.meta.snapcomplete import SnapCompleteMetaClient
from snapbot.ml.dataset import KEYS, SampleSet, expert_rollout_samples, zip_samples
from snapbot.ml.gate import require_training_registry
from snapbot.knowledge.active_locations import active_location_ids


def _generate_deck(
    *,
    deck: list[str],
    strategy_path: str,
    catalog_root: str,
    opponent: dict,
    episodes: int,
    seed: int,
    part_path: str,
    allocation_teacher: bool,
) -> dict:
    snapshot = CatalogStore(Path(catalog_root)).load_current()
    if snapshot is None:
        raise RuntimeError("no active catalogue snapshot")
    registry = require_training_registry(snapshot, deck=deck)
    strategy = DeckStrategy.load(Path(strategy_path))
    location_pool = active_location_ids(registry)
    teacher = (
        GreedyAgent(
            registry=registry,
            allocation_weight=1.0,
        )
        if allocation_teacher
        else None
    )
    agent = ComboAgent(
        strategy,
        registry=registry,
        base_agent=teacher,
    )
    samples = expert_rollout_samples(
        agent,
        episodes=episodes,
        seed=seed,
        registry=registry,
        deck0=deck,
        deck1=opponent["def_ids"],
        record_both_seats=True,
        location_pool=location_pool,
    )
    prefix = str(opponent["key"])
    for sample in samples:
        sample["meta_group"] = (
            f"{prefix}-{sample.get('meta_group', 'episode')}"
        )
    dataset = zip_samples(samples)
    path = Path(part_path)
    dataset.save(path)
    return {
        "deck": prefix,
        "samples": len(dataset),
        "part": str(path),
    }


def _combine(parts: list[SampleSet]) -> SampleSet:
    arrays: dict[str, np.ndarray] = {}
    for key in KEYS:
        width = max(part.arrays[key].shape[1] for part in parts)
        padded = []
        for part in parts:
            value = part.arrays[key]
            if value.shape[1] == width:
                padded.append(value)
                continue
            padding = [(0, 0)] * value.ndim
            padding[1] = (0, width - value.shape[1])
            padded.append(
                np.pad(value, padding, mode="constant", constant_values=0)
            )
        arrays[key] = np.concatenate(padded, axis=0)
    return SampleSet(
        arrays=arrays,
        actions=np.concatenate([part.actions for part in parts], axis=0),
        rewards=np.concatenate([part.rewards for part in parts], axis=0),
        groups=np.concatenate(
            [
                part.groups
                for part in parts
                if part.groups is not None
            ],
            axis=0,
        ),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--deck", required=True)
    parser.add_argument("--strategy", required=True)
    parser.add_argument("--catalog-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--episodes-per-deck", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--meta-period", default="week")
    parser.add_argument("--meta-min-games", type=int, default=250)
    parser.add_argument("--opponent-limit", type=int, default=0)
    parser.add_argument("--allocation-teacher", action="store_true")
    args = parser.parse_args()

    deck = list(DeckConfig.load(Path(args.deck)).card_def_ids)
    snapshot = CatalogStore(Path(args.catalog_root)).load_current()
    if snapshot is None:
        raise RuntimeError("no active catalogue snapshot")
    registry = default_registry().from_snapshot(snapshot)
    meta = SnapCompleteMetaClient().fetch(
        period=args.meta_period,
        min_games=args.meta_min_games,
    )
    opponents = [
        {"key": item.key, "def_ids": list(item.def_ids)}
        for item in meta
        if len(item.def_ids) == 12
        and len(set(item.def_ids)) == 12
        and all(registry.try_card(card) is not None for card in item.def_ids)
    ]
    if args.opponent_limit > 0:
        opponents = opponents[: args.opponent_limit]
    if not opponents:
        raise RuntimeError("no executable meta deck is available")

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    part_dir = output.parent / f".{output.stem}-parts"
    part_dir.mkdir(parents=True, exist_ok=True)
    tasks = []
    with ProcessPoolExecutor(
        max_workers=max(1, min(args.workers, len(opponents))),
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        for index, opponent in enumerate(opponents):
            part_path = part_dir / f"{index:02d}-{opponent['key']}.npz"
            tasks.append(
                pool.submit(
                    _generate_deck,
                    deck=deck,
                    strategy_path=args.strategy,
                    catalog_root=args.catalog_root,
                    opponent=opponent,
                    episodes=args.episodes_per_deck,
                    seed=args.seed + index * 100_000,
                    part_path=str(part_path),
                    allocation_teacher=args.allocation_teacher,
                )
            )
        completed = [task.result() for task in as_completed(tasks)]

    completed.sort(key=lambda item: item["deck"])
    parts = [SampleSet.load(Path(item["part"])) for item in completed]
    dataset = _combine(parts)
    dataset.save(output)
    report = {
        "out": str(output),
        "samples": len(dataset),
        "groups": int(len(np.unique(dataset.groups.astype(str)))),
        "episodes_per_deck": args.episodes_per_deck,
        "decks": completed,
    }
    Path(args.report).write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
