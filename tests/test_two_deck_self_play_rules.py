import pytest

import json
from pathlib import Path

from snapbot.agent.config import DeckConfig
from snapbot.catalog import CatalogStore
from snapbot.cards import Registry
from snapbot.engine.env import MatchConfig, SnapEnv
from snapbot.engine.effects import run_effects
from snapbot.engine.rules import new_match, resolve_turn


ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = CatalogStore(ROOT / "data" / "catalog").load_current()
if SNAPSHOT is None:
    pytest.skip("requires a user-supplied data/catalog snapshot", allow_module_level=True)
REGISTRY = Registry.from_snapshot(SNAPSHOT)
DECK0 = DeckConfig.load(ROOT / "runs" / "fixed-deck.json")
DECK1 = DeckConfig.load(ROOT / "runs" / "opponent-deck.json")


def test_self_play_uses_two_distinct_fixed_twelve_card_decks() -> None:
    assert len(DECK0.card_def_ids) == 12
    assert len(DECK1.card_def_ids) == 12
    assert len(set(DECK0.card_def_ids)) == 12
    assert len(set(DECK1.card_def_ids)) == 12
    assert set(DECK0.card_def_ids) != set(DECK1.card_def_ids)

    state = new_match(
        DECK0.card_def_ids,
        DECK1.card_def_ids,
        seed=41,
        registry=REGISTRY,
    )

    assert state.players[0].flags["starting_deck_def_ids"] == list(
        DECK0.card_def_ids
    )
    assert state.players[1].flags["starting_deck_def_ids"] == list(
        DECK1.card_def_ids
    )


def test_standard_turns_open_with_four_cards_and_ramp_energy_to_six() -> None:
    state = new_match(
        DECK0.card_def_ids,
        DECK1.card_def_ids,
        seed=42,
        registry=REGISTRY,
        location_def_ids=("Ruins", "Ruins", "Ruins"),
    )

    assert state.turn == 1
    assert [len(player.hand) for player in state.players] == [4, 4]
    assert [player.energy for player in state.players] == [1, 1]
    assert [player.max_energy for player in state.players] == [1, 1]

    while state.turn < 6:
        resolve_turn(state)

    assert state.turn == 6
    assert [player.energy for player in state.players] == [6, 6]
    assert [player.max_energy for player in state.players] == [6, 6]


def test_hand_limit_never_allows_an_eighth_card() -> None:
    state = new_match(
        DECK0.card_def_ids,
        DECK1.card_def_ids,
        seed=43,
        registry=REGISTRY,
    )
    player = state.players[0]
    while len(player.hand) < 7 and player.deck:
        state.draw(0, 1)
    assert len(player.hand) == 7

    before = set(player.hand)
    deck_before = list(player.deck)
    state.draw(0, 1)

    assert len(player.hand) == 7
    assert set(player.hand) == before
    assert player.deck == deck_before
    assert player.discard == []


def test_return_to_hand_is_skipped_when_hand_is_full() -> None:
    state = new_match(
        DECK0.card_def_ids,
        DECK1.card_def_ids,
        seed=45,
        registry=REGISTRY,
    )
    falcon = state.new_card("Falcon", 0, "board", location=0)
    state.cards[falcon].revealed = True
    state.players[0].lanes[0].append(falcon)
    cheap = state.new_card("MistyKnight", 0, "board", location=1)
    state.cards[cheap].revealed = True
    state.players[0].lanes[1].append(cheap)
    while len(state.players[0].hand) < 7 and state.players[0].deck:
        state.draw(0, 1)
    hand_before = list(state.players[0].hand)

    run_effects(state, falcon, "on_reveal", location=0, player=0)

    assert state.cards[cheap].zone == "board"
    assert state.cards[cheap].location == 1
    assert state.players[0].hand == hand_before


def test_each_side_is_limited_to_four_units_per_location() -> None:
    env = SnapEnv(
        MatchConfig(
            deck0=DECK0.card_def_ids,
            deck1=DECK1.card_def_ids,
            seed=44,
            registry=REGISTRY,
        )
    )
    env.reset()
    state = env._require_state()
    while len(state.players[0].lanes[0]) < 4:
        eid = state.new_card("MistyKnight", 0, "board", location=0)
        state.cards[eid].revealed = True
        state.players[0].lanes[0].append(eid)
    extra = state.new_card("MistyKnight", 0, "hand")
    state.players[0].hand.append(extra)

    assert not state.can_play(0, extra, 0)
    assert state.can_play(0, extra, 1)


def test_locations_are_three_unique_random_picks_from_full_pool() -> None:
    chosen: set[tuple[str, str, str]] = set()
    ids_seen: set[str] = set()
    for seed in range(30):
        state = new_match(
            DECK0.card_def_ids,
            DECK1.card_def_ids,
            seed=seed,
            registry=REGISTRY,
        )
        locations = tuple(location.def_id for location in state.locations)
        assert len(locations) == 3
        assert len(set(locations)) == 3
        chosen.add(locations)
        ids_seen.update(locations)

    assert len(chosen) > 1
    assert len(ids_seen) > 3
