from __future__ import annotations

import json

from snapbot.catalog.compiler import compile_catalog
from snapbot.catalog.snapcomplete import build_ranked_catalog
from snapbot.cli import build_parser


def test_compiler_keeps_known_cards_and_blocks_unknown_effects():
    catalog = build_ranked_catalog(
        [
            {
                "defId": "Hulk",
                "name": "Hulk",
                "cost": 6,
                "power": 12,
                "description": "",
                "cardType": "character",
                "released": True,
            },
            {
                "defId": "Mystery",
                "name": "Mystery",
                "cost": 2,
                "power": 2,
                "description": "On Reveal: Do an undocumented thing.",
                "cardType": "character",
                "released": True,
            },
        ],
        [],
        [],
        now=2_000_000_000.0,
    )

    manifest = compile_catalog(catalog)

    assert manifest["source"] == "snapcomplete"
    assert manifest["description_language"] == "en"
    assert manifest["entities"][0]["def_id"] == "Hulk"
    assert manifest["entities"][0]["test_refs"]
    assert all(entity["parsed_effect"]["event"] for entity in manifest["entities"])
    assert all(entity["parsed_effect"]["clauses"] for entity in manifest["entities"])
    json.dumps(manifest)
    assert any("Mystery" in item for item in manifest["unresolved"])


def test_cli_exposes_catalog_audit_and_hard_coverage_gate():
    parser = build_parser()

    audit = parser.parse_args(["catalog-audit", "--root", "catalog"])
    assert audit.command == "catalog-audit"

    coverage = parser.parse_args(
        ["coverage", "--ranked-only", "--require-released", "--require-tested"]
    )
    assert coverage.require_tested is True
