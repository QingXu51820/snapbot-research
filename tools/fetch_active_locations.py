"""Fetch and persist the current SnapComplete active-location pool."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from snapbot.catalog import CatalogStore
from snapbot.cards import Registry
from snapbot.knowledge.active_locations import (
    ACTIVE_LOCATIONS_PATH,
    SnapCompleteLocationClient,
    save_active_location_snapshot,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog-root", default="data/catalog")
    parser.add_argument("--out", default=str(ACTIVE_LOCATIONS_PATH))
    args = parser.parse_args()

    snapshot = CatalogStore(Path(args.catalog_root)).load_current()
    if snapshot is None:
        raise SystemExit("no active catalogue snapshot")
    registry = Registry.from_snapshot(snapshot)
    active = SnapCompleteLocationClient().fetch_executable(registry)
    output = save_active_location_snapshot(active, Path(args.out))
    print(
        json.dumps(
            {
                "path": str(output.resolve()),
                "active_lifecycle_records": len(active.active_ids),
                "executable_locations": len(active.executable_ids),
                "missing_engine_ids": list(active.missing_engine_ids),
                "inactive_engine_locations": len(active.inactive_engine_ids),
                "source_sha256": active.source_sha256,
                "source_method": active.source_method,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
