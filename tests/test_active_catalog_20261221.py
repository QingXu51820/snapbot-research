from snapbot.cards import default_registry
from snapbot.catalog.compiler import compile_catalog
from snapbot.catalog.snapcomplete import CatalogEntity, SnapCompleteCatalog
from snapbot.engine.effects import run_effects
from snapbot.engine.state import LocationInPlay, MatchState


def _doom_guard_entity(def_id: str, bonus: int) -> CatalogEntity:
    return CatalogEntity(
        def_id=def_id,
        kind="card_token",
        released=True,
        ranked_legal=True,
        parent_def_ids=(),
        name=def_id,
        cost=2,
        power=2,
        text=(
            "On Reveal: Add Doctor Doom to your hand with +1 Power for "
            f"each game in a row you've won. (+{bonus})"
        ),
        source_hash=f"{def_id}-hash",
    )


def test_compiler_adds_doom_with_catalog_win_streak_bonus() -> None:
    manifest = compile_catalog(
        SnapCompleteCatalog(
            version="catalog-20261221",
            fetched_at=1.0,
            entities=(_doom_guard_entity("DoomGuardFuture", 3),),
        )
    )

    entity = manifest["entities"][0]
    assert manifest["unresolved"] == []
    assert entity["effects"][0]["triggers"][0]["effects"] == [
        {
            "op": "add_to_hand",
            "source": "card_def",
            "card_def_id": "DrDoom",
            "count": 1,
            "power_delta": 3,
        }
    ]


def test_doom_guard_adds_doctor_doom_to_hand() -> None:
    state = MatchState(seed=21, registry=default_registry())
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    state.turn = 3
    guard = state.new_card("DoomGuard", 0, "board", location=0)
    state.cards[guard].revealed = True
    state.players[0].lanes[0].append(guard)

    run_effects(state, guard, "on_reveal", location=0, player=0)

    added = [
        eid
        for eid in state.players[0].hand
        if state.cards[eid].def_id == "DrDoom"
    ]
    assert len(added) == 1
    assert state.cards[added[0]].power_delta == 0
