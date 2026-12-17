"""Generate complete card, location and sparse interaction profiles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from snapbot.catalog import CatalogStore
from snapbot.cards import Registry
from snapbot.knowledge.strategy_profiles import StrategyProfiles


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--catalog-root",
        type=Path,
        default=Path("runs/spectrum-zoo.catalog"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("runs/strategy-profiles.json"),
    )
    args = parser.parse_args()
    snapshot = CatalogStore(args.catalog_root).load_current()
    if snapshot is None:
        raise SystemExit("no active catalogue snapshot")
    registry = Registry.from_snapshot(snapshot)
    profiles = StrategyProfiles.build(registry)
    errors = profiles.validate()
    if errors:
        print(json.dumps(errors[:50], indent=2))
        return 1
    profile_path, manifest_path = profiles.save(args.out)
    print(
        json.dumps(
            {
                "catalog_version": snapshot.version,
                "cards": len(profiles.cards),
                "locations": len(profiles.locations),
                "rules": len(profiles.rules),
                "profiles": str(profile_path),
                "manifest": str(manifest_path),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
