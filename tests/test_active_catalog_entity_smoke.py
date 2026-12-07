from pathlib import Path

import pytest

from snapbot.catalog import CatalogStore
from snapbot.cards import Registry
from snapbot.engine.effects import run_effects
from snapbot.engine.rules import apply_location_reveal, resolve_turn
from snapbot.engine.state import LocationInPlay, MatchState


ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = CatalogStore(ROOT / "data" / "catalog").load_current()
if SNAPSHOT is None:
    pytest.skip("requires a user-supplied data/catalog snapshot", allow_module_level=True)
REGISTRY = Registry.from_snapshot(SNAPSHOT)
ENTITIES = SNAPSHOT.compiled_manifest["entities"]


def fresh_state(*locations: str) -> MatchState:
    state = MatchState(seed=37, registry=REGISTRY)
    state.locations = [
        LocationInPlay(def_id, revealed=True)
        for def_id in (*locations, *(("Ruins",) * (3 - len(locations))))
    ]
    state.turn = 4
    state.players[0].energy = 20
    state.players[1].energy = 20
    for owner in range(2):
        state.players[owner].max_energy = 6
        hand = state.new_card("MistyKnight", owner, "hand")
        state.players[owner].hand.append(hand)
        deck = state.new_card("Hulk", owner, "deck")
        state.players[owner].deck.append(deck)
        for location in range(3):
            card = state.new_card("Hulk", owner, "board", location=location)
            state.cards[card].revealed = True
            state.cards[card].turn_resolved = state.turn
            state.players[owner].lanes[location].append(card)
    state.invalidate_power()
    return state


def assert_legal_state(state: MatchState) -> None:
    for eid, card in state.cards.items():
        assert state.cost_of(eid) >= 0
        if card.zone == "board":
            assert card.location is not None
            assert 0 <= card.location < 3
    for player in state.players:
        assert len(player.hand) <= 7
        for lane in player.lanes:
            assert len(lane) == len(set(lane))


@pytest.mark.parametrize(
    "entity",
    ENTITIES,
    ids=[entity["def_id"] for entity in ENTITIES],
)
def test_active_catalog_entity_executes_through_public_engine(entity) -> None:
    if entity["kind"] == "location":
        state = fresh_state(entity["def_id"])
        state.locations[0].revealed = False
        apply_location_reveal(state, 0)
        resolve_turn(state)
        assert_legal_state(state)
        return

    state = fresh_state()
    eid = state.new_card(entity["def_id"], 0, "hand")
    state.players[0].hand.append(eid)
    state.invalidate_power()
    assert state.cost_of(eid) >= 0
    for location in range(3):
        state.can_play(0, eid, location)

    board_eid = state.new_card(
        entity["def_id"], 0, "board", location=1
    )
    card = state.cards[board_eid]
    card.revealed = True
    card.turn_resolved = state.turn
    state.players[0].lanes[1].append(board_eid)
    state.invalidate_power()
    state.card_power(board_eid)
    state.movable_limit(board_eid)
    state.is_immovable(board_eid)

    triggers = {
        str(trigger.get("event"))
        for group in entity.get("effects") or []
        for trigger in group.get("triggers") or []
        if trigger.get("event")
    }
    for event in triggers:
        trigger_state = fresh_state()
        source = trigger_state.new_card(
            entity["def_id"], 0, "board", location=1
        )
        source_card = trigger_state.cards[source]
        source_card.revealed = True
        source_card.turn_resolved = trigger_state.turn
        trigger_state.players[0].lanes[1].append(source)
        trigger_card = trigger_state.players[0].lanes[0][0]
        moved = trigger_state.players[1].lanes[0][0]
        trigger_state.invalidate_power()
        run_effects(
            trigger_state,
            source,
            event,
            location=1,
            player=0,
            moved=moved,
            trigger_card=trigger_card,
        )
        assert_legal_state(trigger_state)
