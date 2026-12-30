"""Index native client Behavior classes against the active catalogue.

The Unity client is IL2CPP, so ``dump.cs`` contains declarations and native
addresses rather than C# method bodies.  This indexer is the first stage of the
rule-porting pipeline:

1. map every active card/location to a client ``*Behavior`` class;
2. attach each native method name, RVA and export file;
3. fail coverage for gameplay entities with no corresponding behavior.

It is read-only and writes its JSON report only when ``--output`` is supplied.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from snapbot.cards import Registry
from snapbot.cards.registry import normalise_id
from snapbot.catalog import CatalogStore
from snapbot.paths import DATA_DIR, PROJECT_ROOT


_CLASS_HEADER = re.compile(
    r"^public (?:static |sealed |abstract )*class "
    r"([A-Za-z0-9_]+)\b(?:.*TypeDefIndex:\s*(\d+))?",
    re.MULTILINE,
)
_METHOD_RVA = re.compile(
    r"^\s*// RVA:\s*(0x[0-9A-Fa-f]+)\s+"
    r"Offset:\s*(0x[0-9A-Fa-f]+)\s+VA:\s*(0x[0-9A-Fa-f]+)"
)
_METHOD_SIGNATURE = re.compile(
    r"^\s*(?:public|private|protected|internal|static|sealed|virtual|"
    r"override|abstract|extern|unsafe|new|\s)+"
    r"(?:[A-Za-z0-9_<>.\[\],?]+\s+)+"
    r"([A-Za-z0-9_<>`]+)\s*\("
)


def parse_behavior_classes(dump_path: Path) -> dict[str, dict[str, Any]]:
    """Return CubeGame Behavior classes and their native method addresses."""

    text = dump_path.read_text(encoding="utf-8", errors="replace")
    classes: dict[str, dict[str, Any]] = {}
    marker = "// Namespace: CubeGame\n"
    for match in re.finditer(re.escape(marker), text):
        block_start = match.end()
        header_end = text.find("// TypeDefIndex:", block_start)
        if header_end < 0 or header_end - block_start > 1200:
            continue
        header_line_end = text.find("\n", header_end)
        header = text[block_start:header_line_end]
        class_match = _CLASS_HEADER.search(header)
        if class_match is None:
            continue
        class_name = class_match.group(1)
        if not class_name.endswith("Behavior"):
            continue
        body_start = text.find("\n", header_line_end) + 1
        body_end = text.find("\n}\n", body_start)
        if body_end < 0:
            body_end = min(len(text), body_start + 500_000)
        body = text[body_start:body_end]
        methods: list[dict[str, Any]] = []
        lines = body.splitlines()
        for index, line in enumerate(lines):
            rva = _METHOD_RVA.match(line)
            if rva is None:
                continue
            signature = ""
            method_name = ""
            for candidate in lines[index + 1 : index + 8]:
                candidate = candidate.strip()
                if not candidate or candidate.startswith("//"):
                    continue
                if "{" in candidate:
                    signature = candidate.split("{", 1)[0].strip()
                    signature_match = re.search(
                        r"([A-Za-z0-9_<>`]+)\s*\(",
                        signature,
                    )
                    if signature_match is not None:
                        method_name = signature_match.group(1)
                    break
            methods.append(
                {
                    "name": method_name,
                    "signature": signature,
                    "rva": rva.group(1),
                    "file_offset": rva.group(2),
                    "address": rva.group(3),
                }
            )
        classes[class_name] = {
            "type_def_index": (
                int(class_match.group(2))
                if class_match.group(2)
                else None
            ),
            "methods": methods,
        }
    return classes


def _behavior_map(
    entities: dict[str, Any],
    classes: dict[str, dict[str, Any]],
    *,
    location: bool,
) -> list[dict[str, Any]]:
    exact = set(classes)
    by_normalised: dict[str, str] = {}
    for class_name in exact:
        stem = class_name[: -len("Behavior")]
        by_normalised.setdefault(normalise_id(stem), class_name)
    rows: list[dict[str, Any]] = []
    for key, spec in sorted(entities.items()):
        def_id = str(spec.def_id if location else spec.card_def_id)
        name = str(spec.name)
        candidates = [f"{def_id}Behavior"]
        candidates.extend(
            class_name
            for class_name in exact
            if normalise_id(class_name[: -len("Behavior")])
            == normalise_id(def_id)
        )
        candidates.append(by_normalised.get(normalise_id(name), ""))
        behavior = next(
            (
                candidate
                for candidate in candidates
                if candidate and candidate in exact
            ),
            None,
        )
        has_gameplay_effect = bool(
            spec.effects
            if location
            else (spec.triggers or spec.statics)
        )
        rows.append(
            {
                "def_id": def_id,
                "name": name,
                "behavior": behavior,
                "has_gameplay_effect": has_gameplay_effect,
                "methods": (
                    classes[behavior]["methods"]
                    if behavior is not None
                    else []
                ),
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dump",
        type=Path,
        default=(
            PROJECT_ROOT
            / "data"
            / "client"
            / "il2cpp-25CFC489"
            / "dump.cs"
        ),
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    snapshot = CatalogStore(DATA_DIR / "catalog").load_current()
    if snapshot is None:
        raise RuntimeError("no active catalogue snapshot")
    registry = Registry.from_snapshot(snapshot)
    classes = parse_behavior_classes(args.dump)
    cards = _behavior_map(
        registry.cards,
        classes,
        location=False,
    )
    locations = _behavior_map(
        registry.locations,
        classes,
        location=True,
    )
    missing_cards = [
        row["def_id"]
        for row in cards
        if row["has_gameplay_effect"] and row["behavior"] is None
    ]
    missing_locations = [
        row["def_id"]
        for row in locations
        if row["has_gameplay_effect"] and row["behavior"] is None
    ]
    report = {
        "dump": str(args.dump),
        "catalog_version": snapshot.version,
        "behavior_classes": len(classes),
        "cards": {
            "total": len(cards),
            "mapped": sum(row["behavior"] is not None for row in cards),
            "gameplay_missing": missing_cards,
            "rows": cards,
        },
        "locations": {
            "total": len(locations),
            "mapped": sum(row["behavior"] is not None for row in locations),
            "gameplay_missing": missing_locations,
            "rows": locations,
        },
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
                "behavior_classes": len(classes),
                "cards_total": len(cards),
                "cards_mapped": report["cards"]["mapped"],
                "cards_gameplay_missing": missing_cards,
                "locations_total": len(locations),
                "locations_mapped": report["locations"]["mapped"],
                "locations_gameplay_missing": missing_locations,
            },
            indent=2,
        )
    )
    return int(bool(missing_cards or missing_locations))


if __name__ == "__main__":
    raise SystemExit(main())
