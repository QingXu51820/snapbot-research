"""Copy the active catalogue snapshot between local catalogue stores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from snapbot.catalog import CatalogStore


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    args = parser.parse_args()
    snapshot = CatalogStore(args.source).load_current()
    if snapshot is None:
        raise SystemExit("source store has no active snapshot")
    target = CatalogStore(args.target)
    target.update_compiled_manifest(snapshot, activate=True)
    print(
        json.dumps(
            {
                "version": snapshot.version,
                "entities": len(
                    snapshot.resources.get("ranked_entities", ())
                ),
                "target": str(args.target),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
