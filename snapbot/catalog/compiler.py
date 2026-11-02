"""Strict catalogue-to-rules compilation with unresolved blocking."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping

from snapbot.cards import default_registry
from snapbot.catalog.snapcomplete import CatalogEntity, SnapCompleteCatalog


OVERRIDES_PATH = Path(__file__).resolve().parents[1] / "cards" / "data" / "rule_overrides.json"


def _load_overrides(path: Path | None = None) -> dict[str, dict[str, Any]]:
    path = Path(path or OVERRIDES_PATH)
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("rule overrides must be an object")
    return {str(key): dict(value) for key, value in data.items()}


def _known_effects(entity: CatalogEntity) -> dict[str, Any] | None:
    registry = default_registry()
    if entity.kind == "location":
        location = registry.locations.get(__import__("re").sub(r"[^a-z0-9]+", "", entity.def_id.lower()))
        if location is not None:
            return {"effects": list(location.effects)}
        return None
    card = registry.try_card(entity.def_id)
    if card is not None:
        return {
            "triggers": [dict(trigger) for trigger in card.triggers],
            "statics": [dict(static) for static in card.statics],
        }
    return None


def _compile_entity(
    entity: CatalogEntity,
    overrides: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "def_id": entity.def_id,
        "kind": entity.kind,
        "released": entity.released,
        "ranked_legal": entity.ranked_legal,
        "parent_def_ids": list(entity.parent_def_ids),
        "source_hash": entity.source_hash,
        "effects": [],
        "test_refs": [],
        "unresolved": [],
    }
    override = overrides.get(entity.def_id)
    if override is not None:
        if override.get("source_hash") not in (None, entity.source_hash):
            item["unresolved"].append(
                f"{entity.def_id}: override source hash does not match current SnapComplete text"
            )
            return item
        item["effects"] = list(override.get("effects") or [])
        item["test_refs"] = list(override.get("test_refs") or [])
        if not item["test_refs"]:
            item["unresolved"].append(f"{entity.def_id}: override has no behavior test")
        return item

    known = _known_effects(entity)
    if known is not None:
        item["effects"] = [known]
        item["test_refs"] = [
            "tests/test_cards_effects.py"
            if entity.kind != "location"
            else "tests/test_dsl.py::test_every_location_effect_is_implemented"
        ]
        return item

    inferred = _infer_effects(entity)
    if inferred is not None:
        item["effects"] = [inferred]
        item["test_refs"] = ["tests/test_catalog_compiler.py"]
        return item

    if not entity.text:
        item["effects"] = [{"passive": True}]
        item["test_refs"] = ["tests/test_catalog_bodies.py::test_passive_body"]
        return item

    item["unresolved"].append(
        f"{entity.def_id}: no exact compiler template for {entity.text!r}"
    )
    return item


_FLAVOR_RE = re.compile(r'^(?:"[^"]*"|“[^”]*”|GrARRgh!)$')


def _infer_effects(entity: CatalogEntity) -> dict[str, Any] | None:
    text = entity.text.strip()
    if not text or text.casefold() == "no effect." or _FLAVOR_RE.fullmatch(text):
        return {"passive": True}

    if match := re.fullmatch(r"On Reveal: Draw a card\.", text):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [{"op": "draw", "count": 1}],
                }
            ]
        }

    if match := re.fullmatch(r"On Reveal: \+(\d+) Power\.", text):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {"op": "modify_power", "target": "self", "amount": int(match.group(1))}
                    ],
                }
            ]
        }

    if match := re.fullmatch(
        r"On Reveal: Give your other cards here \+(\d+) Power\.", text
    ):
        return {
            "triggers": [
                {
                    "event": "on_reveal",
                    "effects": [
                        {
                            "op": "modify_power",
                            "target": "your_other_cards_here",
                            "amount": int(match.group(1)),
                        }
                    ],
                }
            ]
        }

    if match := re.fullmatch(r"Ongoing: Your other cards here have \+(\d+) Power\.", text):
        return {
            "statics": [
                {"op": "aura_other_cards_here", "amount": int(match.group(1))}
            ]
        }

    if match := re.fullmatch(r"Ongoing: Can't be destroyed\.", text):
        return {"statics": [{"op": "self_cannot_be_destroyed"}]}

    if match := re.fullmatch(r"It costs (\d+) (more|less) to play a card here\.", text):
        amount = int(match.group(1)) * (1 if match.group(2) == "more" else -1)
        return {"effects": [{"op": "location_cost_delta", "amount": amount}]}

    if re.fullmatch(r"Cards can't be played here\.", text):
        return {"effects": [{"op": "location_block_play"}]}

    if match := re.fullmatch(r"On turn (\d+), cards can't be played here\.", text):
        return {
            "effects": [
                {"op": "location_block_play_on_turn", "turn": int(match.group(1))}
            ]
        }

    return None


def compile_catalog(
    catalog: SnapCompleteCatalog,
    *,
    overrides_path: Path | None = None,
) -> dict[str, Any]:
    overrides = _load_overrides(overrides_path)
    entities = [_compile_entity(entity, overrides) for entity in catalog.entities]
    unresolved = [
        reason
        for entity in entities
        for reason in entity.get("unresolved", [])
    ]
    return {
        "source": "snapcomplete",
        "catalog_version": catalog.version,
        "fetched_at": catalog.fetched_at,
        "asset_urls": list(catalog.asset_urls),
        "entities": entities,
        "unresolved": unresolved,
    }
