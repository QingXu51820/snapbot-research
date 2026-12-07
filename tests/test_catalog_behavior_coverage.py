import pytest

import re
from pathlib import Path

from snapbot.catalog import CatalogStore
from snapbot.engine.effects import EFFECTS


ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = CatalogStore(ROOT / "data" / "catalog").load_current()
if SNAPSHOT is None:
    pytest.skip("requires a user-supplied data/catalog snapshot", allow_module_level=True)


def _behavior_test_text() -> str:
    files = [
        path
        for path in (ROOT / "tests").glob("test_*.py")
        if path.name.startswith(
            (
                "test_active_catalog",
                "test_cards_effects",
                "test_native",
                "test_ranked_catalog",
            )
        )
    ]
    return "\n".join(
        path.read_text(encoding="utf-8", errors="replace")
        for path in files
    )


def _effect_ops(value):
    if isinstance(value, dict):
        if value.get("op"):
            yield str(value["op"])
        for key, item in value.items():
            if key != "condition":
                yield from _effect_ops(item)
    elif isinstance(value, list):
        for item in value:
            yield from _effect_ops(item)


def test_every_active_catalog_entity_has_a_named_behavior_test() -> None:
    test_text = _behavior_test_text()
    missing = [
        entity["def_id"]
        for entity in SNAPSHOT.compiled_manifest["entities"]
        if not re.search(
            rf"""["']{re.escape(entity["def_id"])}["']""",
            test_text,
            re.IGNORECASE,
        )
    ]

    assert missing == []


def test_every_card_effect_op_has_a_runtime_handler() -> None:
    unknown: list[tuple[str, str]] = []
    for entity in SNAPSHOT.compiled_manifest["entities"]:
        if entity.get("kind") == "location":
            continue
        for group in entity.get("effects") or []:
            for trigger in group.get("triggers") or []:
                for effect in _effect_ops(trigger.get("effects") or []):
                    if effect not in EFFECTS:
                        unknown.append((entity["def_id"], effect))

    assert unknown == []
