from __future__ import annotations

import pytest
import numpy as np

from snapbot.catalog import CatalogStore
from snapbot.cards import Registry
from snapbot.knowledge.strategy_profiles import StrategyProfiles
from snapbot.engine.rules import (
    LOCATION_END_TURN_OPS,
    RELATIVE_LOCATION_OPS,
    SCHEDULED_LOCATION_OPS,
    resolve_turn,
)
from snapbot.engine.state import LocationInPlay, MatchState
from snapbot.paths import DATA_DIR
from snapbot.ml.action_preview import (
    ACTION_PREVIEW_FEATURES,
    encode_action_previews,
)


def _active_registry() -> Registry:
    snapshot = CatalogStore(DATA_DIR / "catalog").load_current()
    assert snapshot is not None
    return Registry.from_snapshot(snapshot)


def test_every_active_timing_sensitive_location_operation_is_declared() -> None:
    registry = _active_registry()
    end_turn: set[str] = set()
    scheduled: set[str] = set()
    relative: set[str] = set()
    for spec in registry.locations.values():
        for effect in spec.effects:
            op = str(effect.get("op", ""))
            if op.startswith("location_end_turn_") or op == (
                "location_skip_destroy_cards_here"
            ):
                end_turn.add(op)
            nested = {
                str(child.get("op", ""))
                for child in effect.get("effects", ())
            }
            if op == "location_scheduled_effect":
                scheduled.update(nested)
            elif op == "location_schedule_after_this_turn":
                relative.update(nested)

    assert end_turn <= LOCATION_END_TURN_OPS
    assert scheduled <= SCHEDULED_LOCATION_OPS
    assert relative <= RELATIVE_LOCATION_OPS


def test_every_active_location_has_complete_profile_and_preview_coverage() -> None:
    registry = _active_registry()
    profiles = StrategyProfiles.build(registry)

    assert profiles.validate() == ()

    for spec in registry.locations.values():
        observation = {
            "turn": 4,
            "total_turns": 6,
            "energy": 6,
            "deck_count": 3,
            "hand": [
                {
                    "eid": 10,
                    "def_id": "Hulk",
                    "cost": 6,
                    "initial_cost": 6,
                    "power": 12,
                }
            ],
            "board": [[[], [], []], [[], [], []]],
            "locations": [
                {"def_id": spec.def_id, "revealed": True},
                {"def_id": "Ruins", "revealed": True},
                {"def_id": "Ruins", "revealed": True},
            ],
            "available_moves": [],
            "available_activates": [],
        }
        rows = encode_action_previews(
            observation,
            registry=registry,
        )
        assert rows.shape == (39, ACTION_PREVIEW_FEATURES)
        assert np.isfinite(rows).all()


@pytest.mark.parametrize(
    "location_key",
    sorted(_active_registry().locations),
)
def test_every_active_location_can_complete_turn_resolution(
    location_key: str,
) -> None:
    registry = _active_registry()
    spec = registry.location(location_key)
    state = MatchState(seed=17, registry=registry)
    state.locations = [
        LocationInPlay(spec.def_id, revealed=True),
        LocationInPlay("Ruins", revealed=True),
        LocationInPlay("Ruins", revealed=True),
    ]
    state.turn = 4
    state.total_turns = 6
    for owner in (0, 1):
        for location in range(3):
            eid = state.new_card(
                "Hulk",
                owner,
                "board",
                location=location,
            )
            state.cards[eid].revealed = True
            state.players[owner].lanes[location].append(eid)
        eid = state.new_card("Hulk", owner, "hand")
        state.players[owner].hand.append(eid)

    resolve_turn(state)

    assert all(0 <= card.location < 3 for card in state.cards.values() if card.zone == "board")
