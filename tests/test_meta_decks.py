from __future__ import annotations

from snapbot.meta.snapcomplete import (
    MetaDeck,
    SnapCompleteMetaClient,
    select_fixed_deck,
    train_test_split,
)


def _deck(*names: str, matches: int, wins: int, players: int = 10, cubes: int = 0):
    return MetaDeck(
        def_ids=tuple(names),
        players=players,
        matches=matches,
        wins=wins,
        cubes_won=cubes,
        cubes_lost=0,
    )


def test_select_fixed_deck_uses_raw_win_rate_and_tie_breaks_by_games():
    lower = _deck(*[f"A{i}" for i in range(12)], matches=300, wins=180)
    higher = _deck(*[f"B{i}" for i in range(12)], matches=400, wins=250)
    short = _deck(*[f"C{i}" for i in range(12)], matches=249, wins=249)

    selected = select_fixed_deck([lower, higher, short], min_games=250)

    assert selected == higher
    assert selected.win_rate == 0.625
    assert selected.cube_rate == 0.0


def test_train_test_split_is_deterministic_and_deduplicates_deck_contents():
    decks = [
        _deck(*[f"D{index}_{i}" for i in range(12)], matches=250 + index, wins=150)
        for index in range(10)
    ]
    decks.append(_deck(*[f"D0_{i}" for i in range(12)], matches=999, wins=700))

    train_a, test_a = train_test_split(decks, seed=7, test_fraction=0.2)
    train_b, test_b = train_test_split(list(reversed(decks)), seed=7, test_fraction=0.2)

    assert len(train_a) == 8
    assert len(test_a) == 2
    assert {deck.key for deck in train_a} == {deck.key for deck in train_b}
    assert {deck.key for deck in test_a} == {deck.key for deck in test_b}
    assert not ({deck.key for deck in train_a} & {deck.key for deck in test_a})


def test_snapcomplete_client_maps_dictionary_ids_to_def_ids():
    calls = []

    def post(method, payload):
        calls.append((method, payload))
        if method == "get_card_dictionary":
            return [[1, "Hulk"], *[[index + 10, f"Card{index}"] for index in range(11)]]
        return {
            "decks": [
                [
                    [1, *range(10, 21)],
                    12,
                    408,
                    247,
                    161,
                    718,
                    478,
                    0,
                    0,
                    0,
                    0,
                    34,
                    123,
                ]
            ]
        }

    client = SnapCompleteMetaClient(post)
    decks = client.fetch(mode="ranked-infinite", period="week", min_games=250)

    assert len(decks) == 1
    assert decks[0].def_ids[0] == "Hulk"
    assert decks[0].matches == 408
    assert decks[0].wins == 247
    assert calls[1][1]["p_mode_filter"] == "ranked-infinite"
