from snapbot.catalog.models import CatalogSnapshot
from tools.audit_native_rule_parity import build_report


def test_native_rule_parity_links_exact_and_parent_behaviors(tmp_path) -> None:
    index_path = tmp_path / "INDEX.md"
    index_path.write_text(
        "\n".join(
            [
                "CubeGame.ParentBehavior$$Reveal",
                "CubeGame.ParentBehavior.<>c$$.ctor",
                "CubeGame.OtherBehavior$$Reveal",
            ]
        ),
        encoding="utf-8",
    )
    snapshot = CatalogSnapshot(
        version="test",
        fetched_at=0.0,
        etags={},
        last_modified={},
        resources={},
        compiled_manifest={
            "entities": [
                {
                    "def_id": "Parent",
                    "kind": "character",
                    "effects": [{"triggers": [{"effects": [{"op": "draw"}]}]}],
                    "test_refs": ["test_parent"],
                    "unresolved": [],
                },
                {
                    "def_id": "Token",
                    "kind": "card_token",
                    "parent_def_ids": ["Parent"],
                    "effects": [{"triggers": [{"effects": [{"op": "draw"}]}]}],
                    "test_refs": ["test_token"],
                    "unresolved": [],
                },
                {
                    "def_id": "GenericLocation",
                    "kind": "location",
                    "effects": [{"op": "location_power_aura", "amount": 1}],
                    "test_refs": ["test_location"],
                    "unresolved": [],
                },
            ]
        },
    )

    report = build_report(snapshot, native_index_path=index_path)
    rows = {row["def_id"]: row for row in report["rows"]}

    assert rows["Parent"]["status"] == "native_behavior"
    assert rows["Token"]["status"] == "native_behavior"
    assert rows["GenericLocation"]["status"] == "generic_or_unmapped"
    assert report["summary"]["entities"] == 3
    assert report["summary"]["native_behavior"] == 2


def test_native_rule_parity_uses_known_behavior_aliases(tmp_path) -> None:
    index_path = tmp_path / "INDEX.md"
    index_path.write_text(
        "CubeGame.CastleDoomstadtBehavior$$Resolve",
        encoding="utf-8",
    )
    snapshot = CatalogSnapshot(
        version="test",
        fetched_at=0.0,
        etags={},
        last_modified={},
        resources={},
        compiled_manifest={
            "entities": [
                {
                    "def_id": "Doomstadt",
                    "kind": "location",
                    "effects": [{"op": "location_block_if_winning"}],
                    "test_refs": ["test_doomstadt"],
                    "unresolved": [],
                }
            ]
        },
    )

    report = build_report(snapshot, native_index_path=index_path)

    assert report["rows"][0]["status"] == "native_behavior"
    assert (
        report["rows"][0]["behavior_class"]
        == "CastleDoomstadtBehavior"
    )
