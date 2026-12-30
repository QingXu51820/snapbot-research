"""Check current-client Behavior exports against the active training catalogue."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


_METHOD_LINE = re.compile(r"^// Method:\s*(.+)$", re.MULTILINE)
_CLASS_PATTERN = re.compile(
    r"^(CubeGame\.[A-Za-z0-9_]+Behavior)(?:\$\$|\.)"
)
_CALL_PATTERN = re.compile(r"\bc_(CubeGame\.[A-Za-z0-9_]+)")
_IGNORE_CALL_PREFIXES = (
    "Vfx_",
    "Fsm",
    "Audio",
    "Sfx",
)


def _methods(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="replace")
    return [match.strip() for match in _METHOD_LINE.findall(text)]


def _exported_methods(paths: list[Path]) -> dict[str, Path]:
    exported: dict[str, Path] = {}
    for root in paths:
        if not root.exists():
            continue
        for path in root.rglob("*.c"):
            for method in _methods(path):
                exported[method] = path
    return exported


def _native_calls(paths: list[Path]) -> list[str]:
    calls: set[str] = set()
    for path in paths:
        text = path.read_text(encoding="utf-8", errors="replace")
        for match in _CALL_PATTERN.findall(text):
            if not match.startswith(_IGNORE_CALL_PREFIXES):
                calls.add(match)
    return sorted(calls)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--script", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--exports", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    script = json.loads(args.script.read_text(encoding="utf-8"))
    methods_by_class: dict[str, list[str]] = defaultdict(list)
    for row in script.get("ScriptMethod", ()):
        name = str(row.get("Name", ""))
        match = _CLASS_PATTERN.match(name)
        if match:
            methods_by_class[match.group(1)].append(name)
    for names in methods_by_class.values():
        names.sort()

    index = json.loads(args.index.read_text(encoding="utf-8"))
    exported = _exported_methods(args.exports)
    entities: list[dict[str, Any]] = []
    missing_classes: list[str] = []
    missing_methods: list[str] = []
    for kind in ("cards", "locations"):
        for row in index[kind]["rows"]:
            if not row["has_gameplay_effect"]:
                continue
            behavior = row["behavior"]
            if behavior is None:
                missing_classes.append(str(row["def_id"]))
                continue
            class_name = f"CubeGame.{behavior}"
            required = methods_by_class.get(class_name, [])
            present = [name for name in required if name in exported]
            missing = [name for name in required if name not in exported]
            missing_methods.extend(missing)
            source_paths = sorted(
                {exported[name] for name in present}
            )
            entities.append(
                {
                    "kind": kind[:-1],
                    "def_id": row["def_id"],
                    "behavior": behavior,
                    "required_methods": required,
                    "missing_methods": missing,
                    "source_files": [str(path) for path in source_paths],
                    "native_calls": _native_calls(source_paths),
                }
            )

    report = {
        "script_methods": sum(
            len(values) for values in methods_by_class.values()
        ),
        "exported_methods": len(exported),
        "active_gameplay_entities": len(entities),
        "missing_behavior_classes": sorted(set(missing_classes)),
        "missing_method_count": len(missing_methods),
        "missing_methods": sorted(set(missing_methods)),
        "entities": entities,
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
                "script_methods": report["script_methods"],
                "exported_methods": report["exported_methods"],
                "active_gameplay_entities": report[
                    "active_gameplay_entities"
                ],
                "missing_behavior_classes": report[
                    "missing_behavior_classes"
                ],
                "missing_method_count": report["missing_method_count"],
            },
            indent=2,
        )
    )
    return int(
        bool(
            report["missing_behavior_classes"]
            or report["missing_method_count"]
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
