from __future__ import annotations

import json

from snapbot.cards import Registry
from snapbot.catalog.js_literals import extract_assigned_literal, parse_js_literal
from snapbot.catalog.snapcomplete import (
    CatalogEntity,
    SnapCompleteCatalogClient,
    build_ranked_catalog,
    decode_compressed_rows,
    parse_location_asset,
    parse_json_array_assignment,
)


class FakeHttp:
    def __init__(self, responses):
        self.responses = responses

    def get(self, url, etag=None):
        from snapbot.catalog.sync import HttpResponse

        return HttpResponse(200, self.responses[url].encode("utf-8"), {})


def test_parse_js_literal_supports_supported_literals():
    source = """prefix [null, true, !0, false, !1, -2, 3.5,
    `line\\nvalue`, {defId: `Hulk`, nested: [1, 2]}] suffix"""

    value, end = parse_js_literal(source, source.index("["))

    assert value == [
        None,
        True,
        True,
        False,
        False,
        -2,
        3.5,
        "line\nvalue",
        {"defId": "Hulk", "nested": [1, 2]},
    ]
    assert source[end:].lstrip().startswith("suffix")


def test_extract_assigned_literal_stops_at_next_statement():
    source = "var cards=[{defId:`Hulk`}],next=thing()"

    assert extract_assigned_literal(source, "cards=") == [{"defId": "Hulk"}]


def test_decode_compressed_rows_restores_shared_values():
    shared = ['"Series 1"', '{"name":"Artist"}']
    module = (
        "var[t,n,r]="
        + json.dumps(
            [
                    [[["defId", "name", "series", "artists"], "--rr"]],
                    [[0, "Hulk", "Hulk", 0, 1]],
                shared,
            ]
        )
        + ";"
        + "i=n.map(x=>x)"
    )

    rows = decode_compressed_rows(module)

    assert rows == [
        {
            "defId": "Hulk",
            "name": "Hulk",
            "series": "Series 1",
            "artists": {"name": "Artist"},
        }
    ]


def test_parse_json_array_assignment_reads_embedded_json():
    source = 'var t=JSON.parse(`[{"defId":"Hulk","cost":6}]`);export{t};'

    assert parse_json_array_assignment(source, "t") == [{"defId": "Hulk", "cost": 6}]


def test_parse_location_asset_reads_object_literal():
    source = "prefix;var t={Ruins:{name:`Ruins`,description:`No effect.`}};export{t};"

    assert parse_location_asset(source) == [
        {
            "defId": "Ruins",
            "name": "Ruins",
            "description": "No effect.",
            "released": True,
            "ranked_legal": True,
        }
    ]


def test_ranked_catalog_excludes_unreleased_and_event_only_objects():
    base = [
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
            "defId": "FutureHero",
            "name": "Future Hero",
            "cost": 3,
            "power": 4,
            "description": "On Reveal: Draw a card.",
            "cardType": "character",
            "released": False,
        },
        {
            "defId": "ConquestOnly",
            "name": "Conquest Only",
            "cost": 3,
            "power": 4,
            "description": "On Reveal: Draw a card.",
            "cardType": "character",
            "released": True,
            "ranked_legal": False,
        },
    ]
    generated = [
        {
            "defId": "Squirrel",
            "name": "Squirrel",
            "cost": 1,
            "power": 1,
            "description": "",
            "kind": "card_token",
            "parent_def_ids": ["Hulk"],
            "released": True,
        },
        {
            "defId": "FutureToken",
            "name": "Future Token",
            "cost": 1,
            "power": 1,
            "description": "",
            "kind": "card_token",
            "parent_def_ids": ["FutureHero"],
            "released": True,
        },
        {
            "defId": "Vibranium",
            "name": "Vibranium",
            "cost": 1,
            "power": 4,
            "description": "Ongoing: Can't be destroyed.",
            "kind": "card_token",
            "parentLocations": ["DestroyedMansion"],
            "released": True,
        },
    ]

    catalog = build_ranked_catalog(
        base,
        generated,
        [
            {
                "defId": "DestroyedMansion",
                "name": "Destroyed Mansion",
                "description": "Add a Rock here and a Vibranium to your hand.",
                "released": True,
                "ranked_legal": True,
            }
        ],
        now=2_000_000_000.0,
    )

    assert {entity.def_id for entity in catalog.entities} == {
        "DestroyedMansion",
        "Hulk",
        "Squirrel",
        "Vibranium",
    }
    hulk = next(
        entity for entity in catalog.entities if entity.def_id == "Hulk"
    )
    assert hulk == CatalogEntity(
        def_id="Hulk",
        kind="character",
        released=True,
        ranked_legal=True,
        parent_def_ids=(),
        name="Hulk",
        cost=6,
        power=12,
        text="",
        source_hash=hulk.source_hash,
    )


def test_ranked_catalog_keeps_only_active_location_lifecycle() -> None:
    catalog = build_ranked_catalog(
        [],
        [],
        [
            {
                "defId": "TheNexus",
                "name": "The Nexus",
                "description": "Your Power here is granted to other locations as well.",
                "released": True,
                "ranked_legal": True,
            },
            {
                "defId": "AlkaliLake",
                "name": "Alkali Lake",
                "description": "It costs 1 more to play a card here.",
                "released": True,
                "ranked_legal": True,
            },
        ],
        now=2_000_000_000.0,
        location_lifecycle={
            "TheNexus": {
                "category": "Released",
                "status": "active",
            },
            "AlkaliLake": {
                "category": "Unreleased",
                "status": "inactive",
            },
        },
    )

    assert [entity.def_id for entity in catalog.entities] == ["TheNexus"]


def test_ranked_catalog_uses_english_description_only():
    catalog = build_ranked_catalog(
        [
            {
                "defId": "Hulk",
                "name": "Hulk",
                "cost": 6,
                "power": 12,
                "description": "English rules text.",
                "description_zh": "错误的中文规则文本。",
                "cardType": "character",
                "released": True,
            }
        ],
        [],
        [],
        now=2_000_000_000.0,
    )

    assert catalog.entities[0].text == "English rules text."
    assert catalog.entities[0].description_language == "en"


def test_generated_cards_preserve_character_and_skill_types() -> None:
    catalog = build_ranked_catalog(
        [],
        [
            {
                "defId": "Squirrel",
                "name": "Squirrel",
                "cost": 1,
                "power": 1,
                "description": "",
                "kind": "card_token",
                "type": 0,
            },
            {
                "defId": "Spell01Agamotto",
                "name": "Winds of Watoomb",
                "cost": 2,
                "power": 0,
                "description": "On Reveal: Afflict an enemy here.",
                "kind": "card_token",
                "type": 1,
            },
        ],
        [],
        now=2_000_000_000.0,
    )

    by_id = {entity.def_id: entity for entity in catalog.entities}
    assert by_id["Squirrel"].kind == "card_token"
    assert by_id["Squirrel"].card_type == "character"
    assert by_id["Squirrel"].as_record()["card_type"] == "character"
    assert by_id["Spell01Agamotto"].card_type == "skill"
    assert by_id["Spell01Agamotto"].as_record()["card_type"] == "skill"


def test_location_parser_excludes_unrevealed_indicators() -> None:
    source = (
        "var t="
        + json.dumps(
            {
                "RevealOn2": {
                    "name": "Unrevealed",
                    "description": "Will be revealed next turn.",
                },
                "Krakoa": {
                    "name": "Krakoa",
                    "description": "After turn 4, add a card here.",
                },
            }
        )
        + ";"
    )
    records = parse_location_asset(source)

    assert {record["defId"] for record in records if record["released"]} == {
        "Krakoa"
    }


def test_client_discovers_assets_and_builds_ranked_catalog():
    home = """
    <link rel="modulepreload" href="https://assets.test/cards.json-test.js">
    <link rel="modulepreload" href="https://assets.test/cardRuntimeCache-test.js">
    <link rel="modulepreload" href="https://assets.test/route-preloads-test.js">
    """
    card_module = (
        "var[t,n,r]="
        + json.dumps(
            [
                [
                    [
                        [
                            "defId",
                            "name",
                            "cost",
                            "power",
                            "description",
                            "cardType",
                            "seriesStartTimestamps",
                        ],
                        "------r",
                    ]
                ],
                [[0, "Hulk", "Hulk", 6, 12, "", "character", 0]],
                [json.dumps([-62135596800000])],
            ]
        )
        + ";"
    )
    runtime = (
        'var t=JSON.parse(`[{"defId":"Squirrel","name":"Squirrel",'
        '"cost":1,"power":1,"description":"","parentCards":["Hulk"]}]`);'
    )
    locations = (
        "var t={Ruins:{name:`Ruins`,description:`No effect.`}};"
    )
    route = (
        'const x=[["/locations"],'
        '["https://assets.test/locationData-test.js"]];'
    )
    client = SnapCompleteCatalogClient(
        FakeHttp(
            {
                "https://snapcomplete.test/play/decks": home,
                "https://assets.test/cards.json-test.js": card_module,
                "https://assets.test/cardRuntimeCache-test.js": runtime,
                "https://assets.test/route-preloads-test.js": route,
                "https://assets.test/locationData-test.js": locations,
            }
        ),
        home_url="https://snapcomplete.test/play/decks",
        asset_base="https://assets.test/",
    )

    catalog = client.fetch(now=2_000_000_000.0)

    assert {entity.def_id for entity in catalog.entities} == {"Hulk", "Squirrel", "Ruins"}


def test_client_discovers_locations_from_current_route_prefetch_bundle():
    home = """
    <link rel="modulepreload" href="https://assets.test/cards.json-test.js">
    <link rel="modulepreload" href="https://assets.test/cardRuntimeCache-test.js">
    <link rel="modulepreload" href="https://assets.test/routePrefetch-test.js">
    """
    client = SnapCompleteCatalogClient(
        FakeHttp(
            {
                "https://assets.test/routePrefetch-test.js": (
                    '["https://assets.test/locationData-test.js"]'
                ),
            }
        ),
        home_url="https://app.test/play/decks",
        asset_base="https://assets.test/",
    )

    assets = client._discover(home)

    assert assets["cards"].endswith("cards.json-test.js")
    assert assets["runtime"].endswith("cardRuntimeCache-test.js")
    assert assets["routes"].endswith("routePrefetch-test.js")
    assert assets["locations"].endswith("locationData-test.js")


def test_source_hash_and_catalog_version_ignore_fetch_clock() -> None:
    card = {
        "defId": "Hulk",
        "name": "Hulk",
        "cost": 6,
        "power": 12,
        "description": "",
        "cardType": "character",
        "released": True,
    }

    first = build_ranked_catalog([card], [], [], now=1_000.0)
    second = build_ranked_catalog([card], [], [], now=2_000.0)

    assert first.version == second.version
    assert (
        first.by_id("Hulk").source_hash
        == second.by_id("Hulk").source_hash
    )


def test_registry_preserves_case_distinct_definition_ids() -> None:
    registry = Registry.from_json(
        [],
        [
            {"def_id": "MotherMold", "name": "Mother Mold"},
            {"def_id": "Mothermold", "name": "Mothermold"},
            {"def_id": "SouperFlow", "name": "Souper Flow"},
            {"def_id": "Souperflow", "name": "Souperflow"},
            {"def_id": "TVA", "name": "TVA"},
            {"def_id": "Tva", "name": "Tva"},
        ],
    )

    assert len(registry.locations) == 6
    assert {
        registry.location(def_id).name
        for def_id in (
            "MotherMold",
            "Mothermold",
            "SouperFlow",
            "Souperflow",
            "TVA",
            "Tva",
        )
    } == {
        "Mother Mold",
        "Mothermold",
        "Souper Flow",
        "Souperflow",
        "TVA",
        "Tva",
    }
