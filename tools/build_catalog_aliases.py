"""Build the source-hash-guarded semantic alias manifest for a candidate."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from snapbot.catalog import CatalogStore
from snapbot.catalog.compiler import (
    _infer_effects,
    _normalise_effect_text,
    compile_catalog,
)
from snapbot.catalog.snapcomplete import CatalogEntity, SnapCompleteCatalog
from snapbot.cards import default_registry


SEMANTIC_CHANGES = {
    "CastleDoomstadt": (
        "The old rule added DoomGuard after turn 3; the candidate grants "
        "Max Energy on turn 4."
    ),
    "YashidaBase": (
        "The old rule destroyed the last arriving card; the candidate has "
        "no effect."
    ),
}

CANONICAL_TEXT = {
    "ApocalypseCelestialsChosen": (
        "On Reveal: Swap the lowest-Power character in your front row at "
        "any location with one from your deck."
    ),
    "Attuma": "End of Turn: Destroy one of your cards here with less Power.",
    "Beast": (
        "On Reveal: Return your other cards here to your hand. They cost "
        "1 less next turn."
    ),
    "Caiera": "Ongoing: Your 1 and 6-Cost cards can't be destroyed.",
    "Cannonball": (
        "On Reveal: Move the highest-Power enemy card here away. If you "
        "can't, destroy it with a Rock."
    ),
    "CaptainCarter": (
        "Ongoing: Add this card's Power to your back-row cards here. "
        "(can't add to itself)"
    ),
    "Cerebro": "Ongoing: Your highest-Power cards have +3 Power.",
    "ColonelAmerica": (
        "Ongoing: Your other cards here have +1 Power for each turn "
        "you've discarded a card."
    ),
    "CosmicGhostRider": (
        "On Reveal: Remove the text from front-row enemy cards here."
    ),
    "Fantomex": (
        "Activate: If you've had cards discarded and destroyed, afflict "
        "front-row enemy cards at each location with -2 Power."
    ),
    "FinFangFoom": (
        "On Reveal: Gain the Power of a front-row enemy card here."
    ),
    "Gambit": (
        "On Reveal: Discard a card from your hand to destroy a random "
        "enemy card."
    ),
    "Prodigy": (
        "On Reveal: If this is in the back row, copy the text of the card "
        "in front of it."
    ),
    "Sandstorm": (
        "On Reveal: Add 2 Rocks to your hand. Give them +1 Power for "
        "each of your front-Row characters."
    ),
    "ShangChi": (
        "On Reveal: Destroy an enemy card here that has 10 or more Power."
    ),
    "UltronMindStone": "Ongoing: Your On Reveal abilities here repeat.",
    "UltronSpaceStone": (
        "On Reveal: Move the lowest-Power enemy card here to the "
        "location of Infinity Ultron."
    ),
    "WeaponXWolverine": (
        "After one of your other cards is destroyed, +1 Power. After "
        "every 3rd time, improve this effect by 1. (0/3)"
    ),
    "ZombieMisterFantastic": (
        "On Reveal: Horde +2 . Activate: Give 4 of your created cards "
        "+1 Power."
    ),
    "ZombieSentry": (
        "On Reveal: Horde +1 for each of your cards at the right "
        "location."
    ),
    "ZombieVenom": (
        "On Reveal: Destroy your first other card here. After one of "
        "your other cards is destroyed, Horde +3 ."
    ),
}

DIRECT_TEXT = {
    "ElderDragonOfTheMoon": (
        "Costs 1 less for each ally with increased Power."
    ),
    "JotunheimFoundry": (
        "After you play a card here, set its Power to 6."
    ),
    "KnightsVow": (
        "On Reveal: Give a 4-Cost or more character in your hand -1 Cost "
        "and a 3-Cost or less one +3 Power."
    ),
    "Lancelot": (
        "Ongoing: Allies with increased Power have +1 Power."
    ),
    "NidavellirStarforge": "Draw an On Reveal card.",
}

CUSTOM_EFFECTS = {
    "CastleDoomstadt": [
        {
            "effects": [
                {
                    "op": "location_scheduled_effect",
                    "turn": 4,
                    "effects": [
                        {"op": "gain_energy_each", "amount": 1}
                    ],
                }
            ]
        }
    ],
    "HandCompound": [{"passive": True}],
    "YashidaBase": [{"passive": True}],
}


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--catalog-root",
        type=Path,
        default=Path("runs/spectrum-zoo.catalog"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("snapbot/cards/data/catalog_rule_aliases.json"),
    )
    parser.add_argument(
        "--overrides-out",
        type=Path,
        default=Path("snapbot/cards/data/rule_overrides.json"),
    )
    args = parser.parse_args()

    snapshot = CatalogStore(args.catalog_root).load_candidate()
    if snapshot is None or snapshot.compiled_manifest is None:
        raise SystemExit("no candidate catalogue snapshot")
    unresolved = {
        str(item.get("def_id")): item
        for item in snapshot.compiled_manifest.get("entities", ())
        if item.get("unresolved")
    }
    records = {
        str(record["def_id"]): record
        for record in snapshot.resources["ranked_entities"]
    }
    if not unresolved:
        raw_catalog = SnapCompleteCatalog(
            version=snapshot.version,
            fetched_at=snapshot.fetched_at,
            entities=tuple(
                CatalogEntity(
                    def_id=str(record["def_id"]),
                    kind=str(record["kind"]),
                    released=bool(record["released"]),
                    ranked_legal=bool(record["ranked_legal"]),
                    parent_def_ids=tuple(
                        record.get("parent_def_ids", ())
                    ),
                    name=str(record.get("name") or record["def_id"]),
                    cost=int(record.get("cost") or 0),
                    power=int(record.get("power") or 0),
                    text=str(record.get("text") or ""),
                    source_hash=str(record["source_hash"]),
                    description_language=str(
                        record.get("description_language") or "en"
                    ),
                    release_timestamps=tuple(
                        float(value)
                        for value in record.get(
                            "release_timestamps",
                            (),
                        )
                    ),
                )
                for record in records.values()
            ),
        )
        recompiled = compile_catalog(
            raw_catalog,
            aliases_path=args.out.with_name(
                "__catalog_aliases_disabled__.json"
            ),
        )
        unresolved = {
            str(item["def_id"]): item
            for item in recompiled["entities"]
            if item.get("unresolved")
        }
    registry = default_registry()
    aliases: dict[str, dict[str, object]] = {}
    overrides: dict[str, dict[str, object]] = {}
    skipped: list[str] = []
    source_ids = sorted(unresolved)
    for def_id in source_ids:
        if def_id in SEMANTIC_CHANGES:
            skipped.append(def_id)
            continue
        record = records[def_id]
        key = re.sub(r"[^a-z0-9]+", "", def_id.lower())
        previous = (
            registry.locations.get(key)
            if record["kind"] == "location"
            else registry.try_card(def_id)
        )
        previous_text = getattr(previous, "text", "") or ""
        if not previous_text:
            skipped.append(def_id)
            continue
        candidate_entity = unresolved.get(def_id)
        candidate_text = str(
            (
                candidate_entity["parsed_effect"]["raw_text"]
                if candidate_entity is not None
                else record.get("text") or ""
            )
        )
        if (
            _normalise_effect_text(previous_text)
            == _normalise_effect_text(candidate_text)
        ):
            continue
        aliases[def_id] = {
            "source_hash": str(record["source_hash"]),
            "previous_text_hash": _text_hash(previous_text),
            "candidate_text_hash": _text_hash(candidate_text),
            "previous_text": previous_text,
            "candidate_text": candidate_text,
            "reason": (
                "Same named entity; reviewed Snapshot terminology and wording "
                "change without a rule change."
            ),
        }

    names = {
        re.sub(r"[^a-z0-9]+", "", str(def_id).casefold()): str(def_id)
        for def_id in source_ids
    }
    for def_id in sorted(set(CANONICAL_TEXT) | set(DIRECT_TEXT)):
        record = records[def_id]
        canonical = CANONICAL_TEXT.get(def_id, record["text"])
        effect = _infer_effects(
            CatalogEntity(
                def_id=def_id,
                kind=str(record["kind"]),
                released=bool(record["released"]),
                ranked_legal=bool(record["ranked_legal"]),
                parent_def_ids=tuple(record.get("parent_def_ids", ())),
                name=str(record.get("name") or def_id),
                cost=int(record.get("cost") or 0),
                power=int(record.get("power") or 0),
                text=str(canonical),
                source_hash=str(record["source_hash"]),
            ),
            names,
        )
        if effect is None:
            raise SystemExit(f"no compiler template for canonical text: {def_id}")
        overrides[def_id] = {
            "source_hash": str(record["source_hash"]),
            "effects": [effect],
            "test_refs": [
                "tests/test_ranked_catalog_840.py::"
                "test_each_candidate_repair_has_named_behavior"
            ],
        }
    for def_id, effects in CUSTOM_EFFECTS.items():
        record = records[def_id]
        overrides[def_id] = {
            "source_hash": str(record["source_hash"]),
            "effects": effects,
            "test_refs": [
                "tests/test_ranked_catalog_840.py::"
                "test_each_candidate_repair_has_named_behavior"
            ],
        }

    payload = {
        "version": 1,
        "catalog_version": snapshot.version,
        "semantic_changes_requiring_overrides": SEMANTIC_CHANGES,
        "aliases": aliases,
    }
    args.out.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    args.overrides_out.write_text(
        json.dumps(
            dict(sorted(overrides.items())),
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "catalog_version": snapshot.version,
                "scanned": len(source_ids),
                "aliases": len(aliases),
                "overrides": len(overrides),
                "semantic_changes": sorted(SEMANTIC_CHANGES),
                "remaining": sorted(set(skipped) - set(overrides)),
                "out": str(args.out),
                "overrides_out": str(args.overrides_out),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
