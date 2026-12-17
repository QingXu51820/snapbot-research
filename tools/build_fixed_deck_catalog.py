"""Build a fresh, deck-scoped simulator catalogue for fixed-deck training."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from snapbot.agent.config import DeckConfig
from snapbot.catalog import CatalogSnapshot, CatalogStore
from snapbot.ml.gate import require_training_registry
from snapbot.paths import DATA_DIR


def _records(snapshot: CatalogSnapshot) -> dict[str, dict[str, Any]]:
    return {
        str(record["def_id"]): dict(record)
        for record in snapshot.resources["ranked_entities"]
    }


def _entities(snapshot: CatalogSnapshot) -> dict[str, dict[str, Any]]:
    manifest = snapshot.compiled_manifest or {}
    return {
        str(entity["def_id"]): dict(entity)
        for entity in manifest.get("entities", ())
    }


def build_deck_catalog(
    *,
    deck: DeckConfig,
    current: CatalogSnapshot,
    candidate: CatalogSnapshot | None,
    version: str,
    verified_at: float,
) -> CatalogSnapshot:
    current_records = _records(current)
    current_entities = _entities(current)
    candidate_records = _records(candidate) if candidate is not None else {}

    # Keep the complete executable simulator universe so location and dynamic
    # creation paths cannot miss entities that are not expressed as references.
    # Only the selected deck is refreshed to the latest candidate definitions.
    selected = set(current_records)

    records: dict[str, dict[str, Any]] = {}
    entities: dict[str, dict[str, Any]] = {}
    for def_id in sorted(selected):
        record = (
            candidate_records.get(def_id)
            if def_id in deck.card_def_ids
            else None
        )
        records[def_id] = dict(record or current_records[def_id])
        entity = current_entities.get(def_id)
        if entity is None:
            raise RuntimeError(f"selected entity has no compiled behavior: {def_id}")
        entities[def_id] = entity

    digest = hashlib.sha256(
        json.dumps(
            {
                "deck": deck.card_def_ids,
                "records": records,
                "entities": entities,
            },
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()[:16]
    snapshot = CatalogSnapshot(
        version=f"{version}-{digest}",
        fetched_at=verified_at,
        etags={},
        last_modified={},
        resources={
            "ranked_entities": tuple(records[key] for key in sorted(records)),
            "en_cards": tuple(
                records[key]
                for key in sorted(records)
                if records[key].get("kind") != "location"
            ),
            "en_locations": tuple(
                records[key]
                for key in sorted(records)
                if records[key].get("kind") == "location"
            ),
        },
        verified_at=verified_at,
        compiled_manifest={
            "source": "snapcomplete",
            "entities": [entities[key] for key in sorted(entities)],
            "unresolved": [],
        },
        candidate=False,
    )
    require_training_registry(snapshot, deck=deck.card_def_ids, now=verified_at)
    return snapshot


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--deck", required=True)
    parser.add_argument("--source-root", default=str(DATA_DIR / "catalog"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--version", default="fixed-deck-sandbox")
    args = parser.parse_args()

    deck = DeckConfig.load(Path(args.deck))
    source_store = CatalogStore(Path(args.source_root))
    current = source_store.load_current()
    if current is None:
        raise RuntimeError("no active catalogue snapshot")
    candidate = source_store.load_candidate()
    verified_at = time.time()
    snapshot = build_deck_catalog(
        deck=deck,
        current=current,
        candidate=candidate,
        version=args.version,
        verified_at=verified_at,
    )
    output = CatalogStore(Path(args.out))
    output.save(snapshot, activate=True)
    print(
        json.dumps(
            {
                "version": snapshot.version,
                "root": str(Path(args.out)),
                "entities": len(snapshot.resources["ranked_entities"]),
                "deck_cards": len(deck.card_def_ids),
                "gate": "passed",
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
