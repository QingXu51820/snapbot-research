from snapbot.catalog.compiler import compile_catalog
from snapbot.catalog.snapcomplete import CatalogEntity, SnapCompleteCatalog


def _entity(def_id: str, text: str, kind: str = "character") -> CatalogEntity:
    return CatalogEntity(
        def_id=def_id,
        kind=kind,
        released=True,
        ranked_legal=True,
        parent_def_ids=(),
        name=def_id,
        cost=1,
        power=1,
        text=text,
        source_hash=f"{def_id}-hash",
    )


def _manifest(*entities: CatalogEntity):
    catalog = SnapCompleteCatalog(
        version="test",
        fetched_at=1.0,
        entities=entities,
    )
    return compile_catalog(catalog)


def test_compiles_draw_and_flavor_as_exact_passes():
    manifest = _manifest(
        _entity("Drawer", "On Reveal: Draw a card."),
        _entity("Flavor", '"HULK SMASH!"'),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["Drawer"]["effects"][0]["triggers"][0]["effects"][0]["op"] == "draw"
    assert by_id["Flavor"]["effects"] == [{"passive": True}]
    assert manifest["unresolved"] == []


def test_compiles_simple_power_and_location_templates():
    manifest = _manifest(
        _entity("Buffer", "On Reveal: Give your other cards here +2 Power."),
        _entity("Aura", "Ongoing: Your other cards here have +1 Power."),
        _entity("Land", "It costs 1 more to play a card here.", kind="location"),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["Buffer"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "modify_power",
        "target": "your_other_cards_here",
        "amount": 2,
    }
    assert by_id["Aura"]["effects"][0]["statics"][0]["op"] == "aura_other_cards_here"
    assert by_id["Land"]["effects"][0]["effects"][0] == {
        "op": "location_cost_delta",
        "amount": 1,
    }


def test_compiles_safe_destroy_move_and_return_templates():
    manifest = _manifest(
        _entity("Doubler", "On Reveal: Double this card's Power."),
        _entity("Mover", "When this card moves, +4 Power."),
        _entity("Returner", "On Reveal: Return this to your hand."),
        _entity(
            "RockMaker",
            "On Reveal: Add a Rock to each other location.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["Doubler"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "multiply_power",
        "target": "self",
        "factor": 2,
    }
    assert by_id["Mover"]["effects"][0]["triggers"][0]["event"] == "on_self_moved"
    assert by_id["Returner"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "return_to_hand",
        "target": "self",
    }
    assert by_id["RockMaker"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "add_to_other_locations",
        "card_def_id": "Rock",
        "count": 1,
    }


def test_compiles_targeted_power_and_start_of_turn_templates():
    manifest = _manifest(
        _entity("Hammer", "On Reveal: Give Thor +7 Power."),
        _entity("Storm", "On Reveal: Double Beta Ray Bill's Power."),
        _entity(
            "Cells",
            "Ongoing: If your side of this location is full, +3 Power.",
        ),
        _entity(
            "Battery",
            "Start of Turn: +1 Energy. Then destroy this if your side is full here.",
        ),
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert by_id["Hammer"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "modify_power",
        "target": "owner_named_card",
        "card_def_id": "Thor",
        "amount": 7,
    }
    assert by_id["Storm"]["effects"][0]["triggers"][0]["effects"][0] == {
        "op": "multiply_power",
        "target": "owner_named_card",
        "card_def_id": "BetaRayBill",
        "factor": 2,
    }
    assert by_id["Cells"]["effects"][0]["statics"][0] == {
        "op": "conditional_power",
        "amount": 3,
        "condition": {"op": "side_full_here"},
    }
    assert [effect["op"] for effect in by_id["Battery"]["effects"][0]["triggers"][0]["effects"]] == [
        "gain_energy",
        "destroy_self_if_full_here",
    ]
