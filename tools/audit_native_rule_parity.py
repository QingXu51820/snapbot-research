"""Audit active catalogue entities against retained IL2CPP behavior exports."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping

from snapbot.catalog import CatalogStore
from snapbot.catalog.models import CatalogSnapshot


_CLASS_PATTERN = re.compile(
    r"CubeGame\.([A-Za-z0-9_]+Behavior)(?:\.|\$\$)"
)

NATIVE_BEHAVIOR_ALIASES = {
    "Doomstadt": "CastleDoomstadt",
    "JotunheimFoundry": "Jotunheim",
    "LosDiablosSauce": "LosDiablos",
    "NidavellirStarforge": "Nidavellir",
    "TheGrub": "TheGrubHub",
}


def normalize_identifier(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def effect_ops(value: Any) -> Iterable[str]:
    if isinstance(value, Mapping):
        op = value.get("op")
        if op:
            yield str(op)
        for key, item in value.items():
            if key not in {"condition", "conditions"}:
                yield from effect_ops(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from effect_ops(item)


def behavior_index(text: str) -> dict[str, dict[str, Any]]:
    classes = sorted(set(_CLASS_PATTERN.findall(text)))
    by_normalized: dict[str, dict[str, Any]] = {}
    for class_name in classes:
        base_name = class_name.removesuffix("Behavior")
        key = normalize_identifier(base_name)
        entry = by_normalized.setdefault(
            key,
            {
                "behavior_class": class_name,
                "method_count": 0,
            },
        )
        entry["method_count"] += text.count(
            f"CubeGame.{class_name}."
        ) + text.count(f"CubeGame.{class_name}$$")
    return by_normalized


def link_entity(
    entity: Mapping[str, Any],
    index: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    def_id = str(entity.get("def_id", ""))
    keys = [
        NATIVE_BEHAVIOR_ALIASES.get(def_id, def_id),
        def_id,
        *(
            str(parent)
            for parent in entity.get("parent_def_ids", ())
        ),
    ]
    for key in keys:
        normalized = normalize_identifier(key)
        if normalized and normalized in index:
            return {
                "status": "native_behavior",
                "behavior_class": index[normalized]["behavior_class"],
                "method_count": int(index[normalized]["method_count"]),
                "candidates": [],
            }
    candidates = sorted(
        {
            str(entry["behavior_class"])
            for normalized, entry in index.items()
            if any(
                key
                and (key in normalized or normalized in key)
                for key in map(normalize_identifier, keys)
            )
        }
    )[:8]
    return {
        "status": "candidate_behavior" if candidates else "generic_or_unmapped",
        "behavior_class": None,
        "method_count": None,
        "candidates": candidates,
    }


def build_report(
    snapshot: CatalogSnapshot,
    *,
    native_index_path: Path,
) -> dict[str, Any]:
    text = Path(native_index_path).read_text(
        encoding="utf-8",
        errors="replace",
    )
    index = behavior_index(text)
    entities = list(
        (snapshot.compiled_manifest or {}).get("entities", ())
    )
    rows = []
    for entity in entities:
        effects = sorted(
            set(effect_ops(entity.get("effects", ())))
        )
        link = (
            {
                "status": "no_effect",
                "behavior_class": None,
                "method_count": None,
                "candidates": [],
            }
            if not effects
            else link_entity(entity, index)
        )
        rows.append(
            {
                "def_id": str(entity.get("def_id", "")),
                "kind": str(entity.get("kind", "")),
                "effects": effects,
                "test_refs": list(entity.get("test_refs", ())),
                "unresolved": list(entity.get("unresolved", ())),
                **link,
            }
        )
    summary = {
        "catalog_version": snapshot.version,
        "entities": len(rows),
        "native_behavior": sum(
            row["status"] == "native_behavior" for row in rows
        ),
        "no_effect": sum(row["status"] == "no_effect" for row in rows),
        "candidate_behavior": sum(
            row["status"] == "candidate_behavior" for row in rows
        ),
        "generic_or_unmapped": sum(
            row["status"] == "generic_or_unmapped" for row in rows
        ),
        "unresolved": sum(bool(row["unresolved"]) for row in rows),
        "missing_tests": sum(not row["test_refs"] for row in rows),
    }
    return {
        "summary": summary,
        "native_index": str(Path(native_index_path).resolve()),
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog-root", default="data/catalog")
    parser.add_argument(
        "--native-index",
        default=(
            "data/client/native-rules-58.15.1/"
            "native-rules-fullanalysis/INDEX.md"
        ),
    )
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    snapshot = CatalogStore(Path(args.catalog_root)).load_current()
    if snapshot is None:
        raise SystemExit("no active catalogue snapshot")
    report = build_report(
        snapshot,
        native_index_path=Path(args.native_index),
    )
    output = (
        Path(args.output)
        if args.output
        else Path("data/client")
        / f"native-rule-parity-{snapshot.version}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["summary"], indent=2))
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
