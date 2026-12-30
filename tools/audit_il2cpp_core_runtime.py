"""Verify that exported native source covers the client's core game runtime."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


_METHOD_LINE = re.compile(r"^// Method:\s*(.+)$", re.MULTILINE)
_CORE_CLASSES = (
    "Game",
    "Player",
    "Location",
    "Card",
    "Zone",
    "Deck",
    "AbilitySystem",
    "TriggerAbility",
    "OngoingAbility",
    "GameExtensions",
    "PlayerEnergySystem",
    "VictorySystem",
)
_CORE_METHOD = re.compile(
    rf"^CubeGame\.(?:{'|'.join(_CORE_CLASSES)})(?:\$\$|\.)"
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--script", type=Path, required=True)
    parser.add_argument("--exports", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    script = json.loads(args.script.read_text(encoding="utf-8"))
    targets = sorted(
        {
            str(row.get("Name", ""))
            for row in script.get("ScriptMethod", ())
            if _CORE_METHOD.match(str(row.get("Name", "")))
        }
    )
    exported: dict[str, Path] = {}
    for root in args.exports:
        if not root.exists():
            continue
        for path in root.rglob("*.c"):
            text = path.read_text(encoding="utf-8", errors="replace")
            for match in _METHOD_LINE.findall(text):
                name = match.strip()
                if _CORE_METHOD.match(name):
                    exported[name] = path
    missing = [name for name in targets if name not in exported]
    report = {
        "target_methods": len(targets),
        "exported_methods": len(exported),
        "missing_methods": missing,
        "exports": sorted(str(path) for path in exported.values()),
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )
    print(
        json.dumps(
            {
                "target_methods": report["target_methods"],
                "exported_methods": report["exported_methods"],
                "missing_method_count": len(missing),
            },
            indent=2,
        )
    )
    return int(bool(missing))


if __name__ == "__main__":
    raise SystemExit(main())
