"""End-to-end demo: synthetic client state -> episode -> IL dataset.

    python tools/make_demo_data.py --out runs/demo --expert-episodes 32
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from snapbot.cli import cmd_dataset, cmd_demo_data  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "runs" / "demo"))
    parser.add_argument("--expert-episodes", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    out = Path(args.out)
    cmd_demo_data(argparse.Namespace(out=str(out / "state")))
    cmd_dataset(
        argparse.Namespace(
            out=str(out / "il.npz"),
            episodes=str(out / "state"),
            expert_episodes=args.expert_episodes,
            seed=args.seed,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
