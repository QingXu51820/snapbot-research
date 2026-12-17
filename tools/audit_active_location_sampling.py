"""Audit initial active-location sampling without counting in-match replacements."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from snapbot.catalog import CatalogStore
from snapbot.cards import Registry
from snapbot.engine.rules import build_locations
from snapbot.knowledge.active_locations import active_location_ids
from snapbot.ml.curriculum import location_sampling_report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog-root", default="data/catalog")
    parser.add_argument("--matches", type=int, default=12032)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    snapshot = CatalogStore(Path(args.catalog_root)).load_current()
    if snapshot is None:
        raise SystemExit("no active catalogue snapshot")
    registry = Registry.from_snapshot(snapshot)
    pool = active_location_ids(registry)
    rng = random.Random(args.seed)
    counts: Counter[str] = Counter()
    for _ in range(args.matches):
        locations, _remaining = build_locations(
            registry,
            rng,
            location_pool=pool,
        )
        counts.update(location.def_id for location in locations)
    report = location_sampling_report(counts, pool)
    report.update(
        {
            "audit": "initial-active-location-sampling",
            "matches": args.matches,
            "seed": args.seed,
            "active_pool_size": len(pool),
            "excluded_non_active_locations": len(registry.locations)
            - len(pool),
        }
    )
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "out": str(output.resolve()),
                "matches": args.matches,
                "active_pool_size": len(pool),
                "chi_square": report["chi_square"],
                "critical_chi_square": report[
                    "critical_chi_square"
                ],
                "uniformity_ok": report["uniformity_ok"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
