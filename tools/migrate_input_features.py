"""Migrate a policy checkpoint to the current observation feature widths."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from snapbot.ml.model import SnapPolicy


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    source = Path(args.checkpoint)
    payload = torch.load(
        source,
        map_location="cpu",
        weights_only=False,
    )
    model = SnapPolicy.load(source)
    migrated = dict(payload)
    migrated["config"] = dict(model.config.__dict__)
    migrated["state_dict"] = model.state_dict()
    migrated["input_feature_migration"] = {
        "source_checkpoint": str(source.resolve()),
        "source_widths": {
            "token": int(
                payload["state_dict"]["token_proj.weight"].shape[1]
            ),
            "global": int(
                payload["state_dict"]["global_proj.weight"].shape[1]
            ),
            "candidate": int(
                payload["state_dict"]["candidate_proj.weight"].shape[1]
            ),
        },
        "target_widths": {
            "token": int(model.token_proj.in_features),
            "global": int(model.global_proj.in_features),
            "candidate": int(model.candidate_proj.in_features),
        },
        "new_channels": "zero-padded, then trained from the previous champion",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(migrated, output)
    print(
        json.dumps(
            {
                "output": str(output.resolve()),
                **migrated["input_feature_migration"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
