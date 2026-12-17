"""Recompile and activate an existing catalogue candidate without refetching."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from snapbot.catalog import CatalogStore
from snapbot.catalog.compiler import compile_catalog
from snapbot.catalog.snapcomplete import CatalogEntity, SnapCompleteCatalog


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--catalog-root",
        type=Path,
        default=Path("runs/spectrum-zoo.catalog"),
    )
    args = parser.parse_args()
    store = CatalogStore(args.catalog_root)
    snapshot = store.load_candidate()
    if snapshot is None:
        raise SystemExit("no candidate catalogue snapshot")
    raw = tuple(
        CatalogEntity(
            def_id=str(record["def_id"]),
            kind=str(record["kind"]),
            released=bool(record["released"]),
            ranked_legal=bool(record["ranked_legal"]),
            parent_def_ids=tuple(record.get("parent_def_ids", ())),
            name=str(record.get("name") or record["def_id"]),
            cost=int(record.get("cost") or 0),
            power=int(record.get("power") or 0),
            text=str(record.get("text") or ""),
            source_hash=str(record["source_hash"]),
            description_language=str(
                record.get("description_language") or "en"
            ),
            release_timestamps=tuple(
                float(value)
                for value in record.get("release_timestamps", ())
            ),
        )
        for record in snapshot.resources["ranked_entities"]
    )
    catalog = SnapCompleteCatalog(
        version=snapshot.version,
        fetched_at=snapshot.fetched_at,
        entities=raw,
        asset_urls=tuple(
            (snapshot.compiled_manifest or {}).get("asset_urls", ())
        ),
    )
    manifest = compile_catalog(catalog)
    if manifest["unresolved"]:
        print(json.dumps(manifest["unresolved"][:20], indent=2))
        return 1
    updated = catalog.to_snapshot(manifest)
    store.update_compiled_manifest(updated, activate=True)
    print(
        json.dumps(
            {
                "version": updated.version,
                "entities": len(manifest["entities"]),
                "compiled": sum(
                    bool(entity["effects"])
                    for entity in manifest["entities"]
                ),
                "tested": sum(
                    bool(entity["test_refs"])
                    for entity in manifest["entities"]
                ),
                "unresolved": len(manifest["unresolved"]),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
