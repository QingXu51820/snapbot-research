from __future__ import annotations

from pathlib import Path
from functools import lru_cache

import pytest

from snapbot.catalog import CatalogStore
from snapbot.catalog.compiler import compile_catalog
from snapbot.catalog.snapcomplete import CatalogEntity, SnapCompleteCatalog
from snapbot.cards import Registry
from snapbot.engine.effects import run_effects, run_effects_list
from snapbot.engine.state import LocationInPlay, MatchState


ROOT = Path(__file__).resolve().parents[1]
REPAIRED_IDS = (
    "Angel", "Annihilus", "ApocalypseCelestialsChosen", "ArchangelHorseman",
    "ArnimZola", "Attuma", "Aurora", "AwesomeAndy", "Bastion", "Beast",
    "BlueMarvel", "Bullseye", "Caiera", "CalibanHorseman", "Cannonball",
    "CaptainAmerica", "CaptainCarter", "Carnage", "CastleDoomstadt",
    "Cerebro", "Clubhouse", "ColonelAmerica", "CosmicGhostRider",
    "CrimsonBehemoth", "Danger", "DeafeningChord", "Deathlok", "Destroyer",
    "Diamondback", "DoctorStrange", "DoomBot2099", "ElderDragonOfTheMoon",
    "Elektra", "EssexsLab", "Excalibur", "Falcon", "FanFei", "Fantasticar",
    "Fantomex", "FastballSpecial", "FinFangFoom", "Firehair",
    "FlamesOfTheFaltine", "FlightHarness", "FriendlyNeighborhoodCarnage",
    "Gambit", "GambitHorseman", "Gilgamesh", "Goliath", "GrandMaster",
    "HandCompound", "Heimdall", "HellcowFracturedFrontier", "Hellion",
    "Hercules", "Hulkbuster", "HydraStomper", "InvisibleWomanFirstSteps",
    "Ironheart", "JackFlag", "JaneFosterFracturedFrontier",
    "JeffTheBabyDolphin", "Jocasta", "JotunheimFoundry", "KaZar", "Kahhori",
    "KarenPage", "KarimaShapandar", "Kingpin", "Klyntar", "KnightsVow",
    "LadyBullseye", "Lancelot", "Lasher", "Lockheed", "LukeCage",
    "MadameWeb", "Magneto", "Marrow", "MarvelBoy", "MaryJane", "Misery",
    "Mockingbird", "Moonstone", "Namora", "NewAvengersTower",
    "NidavellirStarforge", "Nova", "Odin", "OnceAndFuture", "Onslaught",
    "Patriot", "PizzaSlice", "Polaris", "Polymorph", "Prodigy", "Punisher",
    "RealityShot", "RedGuardian", "RedHulkFracturedFrontier", "RedSkull",
    "RemoteMines", "SPdr", "Sandstorm", "Scorn", "ScorpionBrandNewDay",
    "Scream", "SeleneHorseman", "Sersi", "ShangChi", "Skaar",
    "SmithsonianMuseum", "SoulShot", "Spell01Agamotto", "Spell03Agamotto",
    "SpiderMan", "SpiderMan2099", "SpiderManBrandNewDay", "SpiderManNoir",
    "SpiderSense", "SpiderWoman", "Starhawk", "Stegron", "StrangeSupreme",
    "SummoningRitual03Dormammu", "SuperSkrull", "SuperiorSpiderMan",
    "SymbioteSpiderMan", "TaoMandala", "TechnoOrganicVirus", "TenRings",
    "TenRingsUpgrade", "TheGrandDesign", "TheThingFirstSteps", "Tombstone",
    "Toxin", "TyphoidMary", "UltronMindStone", "UltronSpaceStone",
    "VampireEnchantress", "Venom", "Venus", "VibroShockGauntlets",
    "VictoriaHand", "WeaponXWolverine", "WebSling", "YashidaBase",
    "Yellowjacket", "ZombieCaptainMarvel", "ZombieMisterFantastic",
    "ZombieSentry", "ZombieVenom",
)


def _candidate_catalog() -> SnapCompleteCatalog:
    store = CatalogStore(ROOT / "runs" / "spectrum-zoo.catalog")
    snapshot = store.load_current() or store.load_candidate()
    assert snapshot is not None
    entities = tuple(
        CatalogEntity(
            def_id=str(record["def_id"]),
            kind=str(record["kind"]),
            released=bool(record["released"]),
            ranked_legal=bool(record["ranked_legal"]),
            parent_def_ids=tuple(record.get("parent_def_ids", ())),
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
                for value in record.get("release_timestamps", ())
            ),
        )
        for record in snapshot.resources["ranked_entities"]
    )
    return SnapCompleteCatalog(
        version=snapshot.version,
        fetched_at=snapshot.fetched_at,
        entities=entities,
        asset_urls=tuple(
            (snapshot.compiled_manifest or {}).get("asset_urls", ())
        ),
    )


@lru_cache(maxsize=1)
def _candidate_registry() -> Registry:
    compiled = compile_catalog(_candidate_catalog())
    return Registry.from_snapshot(_candidate_catalog().to_snapshot(compiled))


def _state(location: str = "Ruins", *, turn: int = 2) -> MatchState:
    state = MatchState(seed=840, registry=_candidate_registry())
    state.locations = [
        LocationInPlay(location, revealed=True),
        LocationInPlay("Ruins", revealed=True),
        LocationInPlay("Ruins", revealed=True),
    ]
    state.turn = turn
    state.players[0].energy = 20
    state.players[0].max_energy = 20
    state.players[1].energy = 20
    state.players[1].max_energy = 20
    return state


def _place(state: MatchState, def_id: str, owner: int = 0) -> int:
    eid = state.new_card(def_id, owner, "board", location=0)
    state.cards[eid].revealed = True
    state.players[owner].lanes[0].append(eid)
    return eid


def _hand(state: MatchState, def_id: str, owner: int = 0) -> int:
    eid = state.new_card(def_id, owner, "hand")
    state.players[owner].hand.append(eid)
    return eid


def test_latest_candidate_compiles_all_840_entities() -> None:
    manifest = compile_catalog(_candidate_catalog())
    entities = manifest["entities"]

    assert len(entities) == 841
    assert len([entity for entity in entities if entity["effects"]]) == 841
    assert len([entity for entity in entities if entity["parsed_effect"]]) == 841
    assert len([entity for entity in entities if entity["test_refs"]]) == 841
    assert manifest["unresolved"] == []
    registry = Registry.from_snapshot(_candidate_catalog().to_snapshot(manifest))
    assert len(registry.locations) == 249


def test_semantic_copy_changes_do_not_inherit_obsolete_rules() -> None:
    manifest = compile_catalog(_candidate_catalog())
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    castle = by_id["CastleDoomstadt"]["effects"]
    assert any(
        effect.get("op") == "location_scheduled_effect"
        and effect.get("turn") == 4
        and effect.get("effects", [{}])[0].get("op") == "gain_energy_each"
        for item in castle
        for effect in item.get("effects", ())
    )
    assert not any(
        "DoomGuard" in str(effect)
        for item in castle
        for effect in item.get("effects", ())
    )
    assert by_id["YashidaBase"]["effects"] == [{"passive": True}]


@pytest.mark.parametrize("def_id", REPAIRED_IDS)
def test_each_candidate_repair_has_named_behavior(def_id: str) -> None:
    manifest = compile_catalog(_candidate_catalog())
    entity = next(
        item for item in manifest["entities"] if item["def_id"] == def_id
    )
    assert entity["effects"]
    assert entity["test_refs"]
    assert entity["unresolved"] == []
    registry = _candidate_registry()
    if entity["kind"] == "location":
        assert registry.try_location(def_id) is not None
    else:
        assert registry.try_card(def_id) is not None


def test_elder_dragon_discounts_per_increased_power_ally() -> None:
    state = _state()
    for def_id in ("Hulk", "Odin"):
        eid = _place(state, def_id)
        state.cards[eid].power_delta = 1
    elder = _hand(state, "ElderDragonOfTheMoon")

    assert state.cost_of(elder) == state._spec_of(elder).cost - 2


def test_lancelot_buffs_increased_power_allies() -> None:
    state = _state()
    lancelot = _place(state, "Lancelot")
    hulk = _place(state, "Hulk")
    state.cards[hulk].power_delta = 2

    assert state.card_power(hulk) == state._spec_of(hulk).power + 3
    assert state.cards[lancelot].power_delta == 0


def test_knights_vow_adjusts_distinct_high_and_low_cost_hand_cards() -> None:
    state = _state()
    source = _place(state, "KnightsVow")
    high = _hand(state, "Hulk")
    low = _hand(state, "MistyKnight")
    high_base = state.cost_of(high)
    low_base = state.card_power(low) if low in state.all_board_cards() else 0

    run_effects(state, source, "on_reveal", location=0, player=0)

    assert state.cost_of(high) == high_base - 1
    assert state._spec_of(low).power + state.cards[low].power_delta == (
        state._spec_of(low).power + 3
    )
    assert low_base == 0


def test_jotunheim_foundry_sets_the_played_card_power_to_six() -> None:
    state = _state("JotunheimFoundry")
    card = _hand(state, "MistyKnight")

    assert state.play_card(0, card, 0)
    assert state._spec_of(card).power + state.cards[card].power_delta == 6


def test_nidavellir_starforge_draws_an_on_reveal_card_for_each_player() -> None:
    state = _state()
    source = _place(state, "Hulk")
    for owner in range(2):
        passive = state.new_card("Abomination", owner, "deck")
        reveal = state.new_card("Ironheart", owner, "deck")
        state.players[owner].deck.extend((passive, reveal))
    effects = next(
        item["effects"][0]["effects"]
        for item in compile_catalog(_candidate_catalog())["entities"]
        if item["def_id"] == "NidavellirStarforge"
    )

    run_effects_list(state, source, effects, player=0)

    for owner in range(2):
        assert any(
            state.cards[eid].def_id == "Ironheart"
            for eid in state.players[owner].hand
        )
        assert any(
            state.cards[eid].def_id == "Abomination"
            for eid in state.players[owner].deck
        )


def test_hand_compound_and_pizza_slice_are_instantiable() -> None:
    registry = _candidate_registry()

    assert registry.try_location("HandCompound") is not None
    assert registry.try_card("Shuriken") is not None
    pizza = registry.try_card("PizzaSlice")
    assert pizza is not None
    assert pizza.triggers


def test_copy_activate_front_prodigy_chain_terminates() -> None:
    state = _state()
    front = _place(state, "Prodigy")
    back = _place(state, "Prodigy")
    state.cards[front].slot_index = 0
    state.cards[back].slot_index = 2

    run_effects(state, back, "on_reveal", location=0, player=0)

    assert state.cards[back].copied_def_id == "Prodigy"
    assert "_copy_activate_front_chain" not in state.flags
