"""Migrate a checkpoint between catalogue vocabularies by stable def-id."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from snapbot.cards import default_registry
from snapbot.catalog import CatalogStore
from snapbot.ml.model import (
    ModelConfig,
    SnapPolicy,
    load_compatible_state_dict,
)
from snapbot.ml.tensorizer import CardVocab
from snapbot.paths import DATA_DIR


def _copy_embedding(
    state: dict[str, torch.Tensor],
    *,
    key: str,
    source_index: dict[str, int],
    target_index: dict[str, int],
    source_location_index: dict[str, int],
    target_location_index: dict[str, int],
) -> torch.Tensor:
    source = state[key]
    target = torch.zeros(
        max(
            len(target_index),
            max(target_location_index.values(), default=0),
        )
        + 1,
        source.shape[1],
        dtype=source.dtype,
    )
    target[: min(len(source), len(target))] = source[: len(target)]
    for def_id, source_id in source_index.items():
        target_id = target_index.get(def_id)
        if target_id is not None:
            target[target_id] = source[source_id]
    for def_id, source_id in source_location_index.items():
        target_id = target_location_index.get(def_id)
        if target_id is not None:
            target[target_id] = source[source_id]
    return target


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--from-version", required=True)
    parser.add_argument("--catalog-root", default=str(DATA_DIR / "catalog"))
    args = parser.parse_args()

    store = CatalogStore(Path(args.catalog_root))
    old_snapshot = store.load_version(args.from_version)
    new_snapshot = store.load_current()
    if old_snapshot is None or new_snapshot is None:
        raise RuntimeError("catalogue snapshot missing")
    old_registry = default_registry().from_snapshot(old_snapshot)
    new_registry = default_registry().from_snapshot(new_snapshot)
    old_vocab = CardVocab(old_registry)
    new_vocab = CardVocab(new_registry)

    payload = torch.load(
        Path(args.checkpoint),
        map_location="cpu",
        weights_only=False,
    )
    config = dict(
        payload.get("model_config")
        or payload.get("config")
        or {}
    )
    old_vocab_size = int(config.get("vocab_size", 0))
    if old_vocab_size != len(old_vocab):
        raise ValueError(
            "checkpoint vocabulary does not match the source snapshot"
        )

    def migrate_state(state: dict) -> dict:
        migrated = dict(state)
        if "card_embed.weight" in migrated:
            migrated["card_embed.weight"] = _copy_embedding(
                migrated,
                key="card_embed.weight",
                source_index=old_vocab.index,
                target_index=new_vocab.index,
                source_location_index=old_vocab.location_index,
                target_location_index=new_vocab.location_index,
            )
        if "candidate_card.weight" in migrated:
            migrated["candidate_card.weight"] = _copy_embedding(
                migrated,
                key="candidate_card.weight",
                source_index=old_vocab.index,
                target_index=new_vocab.index,
                source_location_index=old_vocab.location_index,
                target_location_index=new_vocab.location_index,
            )
        return migrated

    state = migrate_state(payload["state_dict"])
    config["vocab_size"] = len(new_vocab)
    model = SnapPolicy(ModelConfig(**config))
    load_compatible_state_dict(model, state)
    migration = {
        "from_version": old_snapshot.version,
        "to_version": new_snapshot.version,
        "old_vocab_size": len(old_vocab),
        "new_vocab_size": len(new_vocab),
    }
    result: dict = {
        "config": config,
        "state_dict": state,
        "vocab_migration": migration,
    }
    if "model_config" in payload:
        result = copy.deepcopy(payload)
        result["state_dict"] = state
        result["model_config"] = config
        for key in ("critic_state_dict", "champion_state_dict"):
            if result.get(key):
                result[key] = migrate_state(result[key])
        critic_config = result.get("critic_config")
        if isinstance(critic_config, dict):
            critic_config["vocab_size"] = len(new_vocab)
        league = result.get("league")
        if isinstance(league, dict):
            league["snapshots"] = [
                migrate_state(snapshot)
                for snapshot in league.get("snapshots", ())
            ]
        result["optimizer"] = None
        result["critic_optimizer"] = None
        result.setdefault("metadata", {})[
            "vocab_migration"
        ] = migration
        result["metadata"]["resume_compatible"] = False
        result["vocab_migration"] = migration
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result["state_dict"] = model.state_dict()
    torch.save(result, output)
    print(
        json.dumps(
            {
                "output": str(output),
                "from_version": old_snapshot.version,
                "to_version": new_snapshot.version,
                "old_vocab_size": len(old_vocab),
                "new_vocab_size": len(new_vocab),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
