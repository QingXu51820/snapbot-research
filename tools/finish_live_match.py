"""Advance the current SNAP result, or explicitly abandon a Conquest run."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snapbot.live.bepinex_backend import (
    BepInExBridgeClient,
    advance_match_result,
    end_conquest_match,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--abort",
        action="store_true",
        help="retreat and abandon the current Conquest run",
    )
    args = parser.parse_args()
    bridge = BepInExBridgeClient()
    if args.abort:
        end_conquest_match(bridge)
        print("Conquest run abandoned")
    else:
        advance_match_result(bridge)
        print("Match result advanced")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
