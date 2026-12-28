from pathlib import Path

from snapbot.cards import default_registry
from snapbot.cards.registry import Registry
from snapbot.catalog import CatalogStore
from snapbot.catalog.compiler import compile_catalog
from snapbot.catalog.snapcomplete import CatalogEntity, SnapCompleteCatalog
from snapbot.engine.effects import run_effects
from snapbot.engine.state import LocationInPlay, MatchState


REGISTRY = default_registry()
ROOT = Path(__file__).resolve().parent.parent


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


def _state() -> MatchState:
    state = MatchState(seed=17, registry=REGISTRY)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    state.turn = 3
    return state


def _place(
    state: MatchState,
    def_id: str,
    *,
    owner: int = 0,
    location: int = 0,
) -> int:
    eid = state.new_card(def_id, owner, "board", location=location)
    state.cards[eid].revealed = True
    state.cards[eid].turn_resolved = state.turn
    state.players[owner].lanes[location].append(eid)
    state.invalidate_power()
    return eid


def _hand(state: MatchState, def_id: str, *, owner: int = 0) -> int:
    eid = state.new_card(def_id, owner, "hand")
    state.players[owner].hand.append(eid)
    return eid


def test_compiler_handles_ota_20261218_rule_changes() -> None:
    manifest = compile_catalog(
        SnapCompleteCatalog(
            version="ota-20261218",
            fetched_at=1.0,
            entities=(
                _entity(
                    "OnlyAlly",
                    "Ongoing: +6 Power if this is your only card here.",
                ),
                _entity(
                    "RandomFill",
                    "When Discarded: Fill your hand with random cards. "
                    "Give them -1 Cost.",
                ),
                _entity(
                    "HighestPowerDiscard",
                    "On Reveal: Discard the highest-Power character from your hand.",
                ),
                _entity(
                    "WeakHandBuff",
                    "Start of Turn: Give +1 Power to each character in your "
                    "hand with less Power than this.",
                ),
                _entity(
                    "ReplaceAndMove",
                    "On Reveal: Replace this location with a new one. Next turn, "
                    "all cards here are Moveable .",
                    kind="skill",
                ),
            ),
        )
    )
    by_id = {entity["def_id"]: entity for entity in manifest["entities"]}

    assert manifest["unresolved"] == []
    assert by_id["OnlyAlly"]["effects"][0]["statics"] == [
        {
            "op": "conditional_power",
            "amount": 6,
            "condition": {"op": "only_card_here"},
        }
    ]
    assert by_id["RandomFill"]["effects"][0]["triggers"][0]["effects"] == [
        {"op": "fill_hand_random", "cost_delta": -1}
    ]
    assert by_id["HighestPowerDiscard"]["effects"][0]["triggers"][0]["effects"] == [
        {
            "op": "discard",
            "target": "hand_highest_power_character",
            "count": 1,
        }
    ]
    assert by_id["WeakHandBuff"]["effects"][0]["triggers"][0] == {
        "event": "start_of_turn",
        "effects": [
            {"op": "buff_weaker_characters_in_hand", "amount": 1}
        ],
    }
    assert by_id["ReplaceAndMove"]["effects"][0]["triggers"][0][
        "effects"
    ] == [
        {"op": "replace_location", "mode": "random"},
        {"op": "grant_moveable_here_next_turn"},
    ]


def test_default_registry_uses_ota_20261218_stats() -> None:
    expected = {
        "Destroyer": (6, 20),
        "DevilDinosaur": (5, 5),
        "GhostRider": (4, 6),
        "Infinaut": (6, 22),
        "IronLad": (4, 6),
        "KingEitri": (1, 2),
        "Namor": (4, 6),
        "Punisher": (3, 4),
        "Stardust": (4, 5),
        "SwordMaster": (2, 5),
        "VictoriaHand": (2, 3),
        "Yondu": (1, 3),
        "ZombieGalacti": (7, 4),
        "ProfessorXDoomsday": (3, 5),
        "IncursionEvent": (2, 0),
    }

    for def_id, (cost, power) in expected.items():
        card = REGISTRY.card(def_id)
        assert (card.cost, card.power) == (cost, power)


def test_ota_snapshot_compiles_new_passive_entities() -> None:
    store = CatalogStore(ROOT / "data" / "catalog")
    snapshot = store.load_version("26f7c21cf40a283f")
    assert snapshot is not None
    registry = Registry.from_snapshot(snapshot)

    for def_id in ("Archdemon", "HellfireBlast"):
        card = registry.card(def_id)
        assert card.triggers == ()
        assert card.statics == ()
    for def_id in ("FireLake", "MephistosRealm"):
        location = registry.location(def_id)
        assert location.effects == ()


def test_helicarrier_discounts_only_cards_created_by_fill() -> None:
    state = _state()
    existing = _hand(state, "MistyKnight")
    carrier = _hand(state, "Helicarrier")

    assert state.discard(carrier)

    added = [eid for eid in state.players[0].hand if eid != existing]
    assert len(state.players[0].hand) == 7
    assert len(added) == 6
    assert all(state.cards[eid].created_in_hand for eid in added)
    assert all(state.cards[eid].cost_delta == -1 for eid in added)
    assert state.cards[existing].cost_delta == 0
    assert state.cost_of(existing) == REGISTRY.card("MistyKnight").cost


def test_sword_master_discards_highest_current_power_character() -> None:
    state = _state()
    sword = _place(state, "SwordMaster")
    hulk = _hand(state, "Hulk")
    cyclops = _hand(state, "Cyclops")
    misty = _hand(state, "MistyKnight")
    skill = _hand(state, "UltronSoulStone")
    state.cards[cyclops].power_delta = 9
    state.cards[skill].power_delta = 100

    run_effects(state, sword, "on_reveal", location=0, player=0)

    assert state.cards[cyclops].zone == "discard"
    assert state.cards[hulk].zone == "hand"
    assert state.cards[misty].zone == "hand"
    assert state.cards[skill].zone == "hand"


def test_professor_x_doomsday_buffs_weaker_characters_in_hand() -> None:
    state = _state()
    professor = _place(state, "ProfessorXDoomsday")
    cyclops = _hand(state, "Cyclops")
    misty = _hand(state, "MistyKnight")
    hulk = _hand(state, "Hulk")
    skill = _hand(state, "UltronSoulStone")

    run_effects(state, professor, "start_of_turn", location=0, player=0)
    assert state.cards[cyclops].power_delta == 1
    assert state.cards[misty].power_delta == 1
    assert state.cards[hulk].power_delta == 0
    assert state.cards[skill].power_delta == 0

    run_effects(state, professor, "start_of_turn", location=0, player=0)
    assert state.cards[cyclops].power_delta == 1
    assert state.cards[misty].power_delta == 2
    assert state.cards[hulk].power_delta == 0
    assert state.cards[skill].power_delta == 0


def test_incursion_event_grants_next_turn_movement_to_cards_here(
    monkeypatch,
) -> None:
    state = _state()
    ally = _place(state, "MistyKnight", location=0)
    enemy = _place(state, "Hulk", owner=1, location=0)
    event = _place(state, "IncursionEvent", location=0)
    monkeypatch.setattr(
        "snapbot.engine.rules.choose_replacement_location",
        lambda _state, mode="random": "Elysium",
    )

    run_effects(state, event, "on_reveal", location=0, player=0)

    assert state.locations[0].def_id == "Elysium"
    assert state.cards[ally].flags["moveable_turn"] == 4
    assert state.cards[enemy].flags["moveable_turn"] == 4
    assert state.cards[event].flags["moveable_turn"] == 4
    assert state.movable_limit(ally) == 0

    state.turn = 4
    assert state.movable_limit(ally) == 1
    assert state.movable_limit(enemy) == 1
    assert sorted(state.move_destinations(ally)) == [1, 2]
    assert sorted(state.move_destinations(enemy)) == [1, 2]
