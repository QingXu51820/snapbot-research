"""Inventory the active catalogue against executable engine semantics.

This complements the catalogue compiler audit.  It checks every active entity
for runtime registration, effect-handler coverage, keyword inference, and
generated-card type information, then writes one row per catalogue entity.
It does not claim semantic equivalence from a structural pass alone; focused
behaviour tests remain the authority for individual rules.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

from snapbot.catalog import CatalogStore
from snapbot.cards import Registry
from snapbot.cards.registry import infer_card_keywords
from snapbot.engine.effects import EFFECTS


def _effect_ops(value: Any) -> list[str]:
    ops: list[str] = []

    def visit(item: Any) -> None:
        if isinstance(item, Mapping):
            if item.get("op"):
                ops.append(str(item["op"]))
            for key, child in item.items():
                if key not in {"condition", "conditions"}:
                    visit(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                visit(child)

    visit(value)
    return sorted(set(ops))


def _conditions(value: Any) -> list[str]:
    conditions: list[str] = []

    def collect(item: Any) -> None:
        if isinstance(item, Mapping):
            if item.get("op"):
                conditions.append(str(item["op"]))
                return
            for child in item.values():
                collect(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                collect(child)

    def scan(item: Any) -> None:
        if isinstance(item, Mapping):
            for key, child in item.items():
                if key in {"condition", "conditions"}:
                    collect(child)
                elif key == "effects" and isinstance(child, (list, tuple)):
                    for effect in child:
                        scan(effect)
                elif isinstance(child, (Mapping, list, tuple)):
                    scan(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                scan(child)

    scan(value)
    return sorted(set(conditions))


def build_audit(snapshot, registry: Registry) -> dict[str, Any]:
    manifest = snapshot.compiled_manifest or {}
    rows: list[dict[str, Any]] = []
    for entity in manifest.get("entities", ()):
        def_id = str(entity["def_id"])
        kind = str(entity.get("kind") or "")
        spec = (
            registry.try_location(def_id)
            if kind == "location"
            else registry.try_card(def_id)
        )
        effects = entity.get("effects") or ()
        trigger_ops = _effect_ops(
            [
                trigger.get("effects") or ()
                for group in effects
                for trigger in group.get("triggers") or ()
            ]
        )
        static_ops = sorted(
            {
                str(static["op"])
                for group in effects
                for static in group.get("statics") or ()
                if static.get("op")
            }
        )
        trigger_events = sorted(
            {
                str(trigger["event"])
                for group in effects
                for trigger in group.get("triggers") or ()
                if trigger.get("event")
            }
        )
        issues: list[str] = []
        if spec is None:
            issues.append("missing_runtime_registration")
        if not entity.get("test_refs"):
            issues.append("missing_behavior_test_ref")
        missing_handlers = [
            op
            for op in trigger_ops
            if kind != "location" and op not in EFFECTS
        ]
        if missing_handlers:
            issues.append(
                "missing_effect_handlers:" + ",".join(missing_handlers)
            )
        keywords = list(getattr(spec, "keywords", ()))
        if kind != "location":
            expected_keywords = list(infer_card_keywords(spec.text))
            if keywords != expected_keywords:
                issues.append("keyword_inference_mismatch")
            if kind == "card_token" and not getattr(spec, "card_type", ""):
                issues.append("missing_generated_card_type")
        rows.append(
            {
                "def_id": def_id,
                "kind": kind,
                "card_type": getattr(spec, "card_type", ""),
                "is_character": bool(getattr(spec, "is_character", False)),
                "is_skill": bool(getattr(spec, "is_skill", False)),
                "keywords": keywords,
                "trigger_events": trigger_events,
                "trigger_ops": trigger_ops,
                "static_ops": static_ops,
                "conditions": _conditions(effects),
                "test_refs": list(entity.get("test_refs") or ()),
                "issues": issues,
            }
        )
    return {
        "catalog_version": snapshot.version,
        "summary": {
            "entities": len(rows),
            "by_kind": dict(sorted(Counter(row["kind"] for row in rows).items())),
            "by_card_type": dict(
                sorted(
                    Counter(
                        row["card_type"]
                        for row in rows
                        if row["card_type"]
                    ).items()
                )
            ),
            "issue_rows": sum(bool(row["issues"]) for row in rows),
            "issues": sorted(
                {
                    issue
                    for row in rows
                    for issue in row["issues"]
                }
            ),
            "trigger_ops": len(
                {op for row in rows for op in row["trigger_ops"]}
            ),
            "static_ops": len(
                {op for row in rows for op in row["static_ops"]}
            ),
            "conditions": len(
                {op for row in rows for op in row["conditions"]}
            ),
        },
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog-root", default="data/catalog")
    parser.add_argument("--output")
    args = parser.parse_args()
    snapshot = CatalogStore(Path(args.catalog_root)).load_current()
    if snapshot is None or snapshot.compiled_manifest is None:
        raise SystemExit("no active catalogue snapshot")
    report = build_audit(snapshot, Registry.from_snapshot(snapshot))
    output = (
        Path(args.output)
        if args.output
        else Path("runs") / f"card-engine-audit-{snapshot.version}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["summary"], indent=2, ensure_ascii=False))
    print(output)
    return 1 if report["summary"]["issue_rows"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
