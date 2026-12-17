from pathlib import Path

from snapbot.agent.config import DeckConfig
from snapbot.catalog import CatalogStore
from snapbot.cards.registry import Registry
from snapbot.live.deck_strategy import DeckStrategy
from snapbot.types import Action


ROOT = Path(__file__).resolve().parent.parent


def _registry() -> Registry:
    snapshot = CatalogStore(ROOT / "data" / "catalog").load_current()
    assert snapshot is not None
    return Registry.from_snapshot(snapshot)


def _observation(
    *,
    turn: int = 4,
    energy: int = 4,
    hand: list[dict],
    board: list[list[list[dict]]] | None = None,
    locations: list[dict] | None = None,
) -> dict:
    return {
        "turn": turn,
        "total_turns": 6,
        "energy": energy,
        "player": 0,
        "history": [],
        "hand": hand,
        "board": board or [[[], [], []], [[], [], []]],
        "lane_power": [[0, 0, 0], [0, 0, 0]],
        "locations": locations
        or [
            {"def_id": "Ruins", "player1_power": 0, "player2_power": 0},
            {"def_id": "Ruins", "player1_power": 0, "player2_power": 0},
            {"def_id": "Ruins", "player1_power": 0, "player2_power": 0},
        ],
    }


def _card(
    eid: int,
    def_id: str,
    cost: int,
    power: int,
    *,
    initial_cost: int | None = None,
) -> dict:
    return {
        "eid": eid,
        "def_id": def_id,
        "cost": cost,
        "initial_cost": cost if initial_cost is None else initial_cost,
        "power": power,
    }


def _strategy() -> DeckStrategy:
    return DeckStrategy.load(
        ROOT / "runs" / "new-sabah-dump.strategy.json"
    )


def test_deck_and_strategy_cover_all_twelve_cards() -> None:
    deck = DeckConfig.load(ROOT / "runs" / "new-sabah-dump.deck.json")
    strategy = _strategy()
    registry = _registry()

    assert deck.name == "New Sabah Dump"
    assert deck.model_id == "new-sabah-dump"
    assert strategy.deck_id == deck.model_id
    assert set(strategy.card_combo_rules or {}) == set(deck.card_def_ids)
    assert "FinFangFoom" not in deck.card_def_ids
    assert "DrDoomDoomsday" in deck.card_def_ids
    assert all(
        registry.try_card(card) is not None for card in deck.card_def_ids
    )


def test_captain_britain_is_played_before_caliban() -> None:
    observation = _observation(
        turn=3,
        energy=3,
        hand=[
            _card(1, "CaptainBritain", 2, 2),
            _card(2, "CalibanHorseman", 3, 4),
        ],
    )
    captain = Action.play(1, 0, "CaptainBritain")
    caliban = Action.play(2, 1, "CalibanHorseman")

    chosen = _strategy().adjust(
        observation,
        [caliban, captain],
        caliban,
        registry=_registry(),
    )

    assert chosen == captain


def test_jubilee_prefers_a_front_row_slot_over_a_losing_back_row() -> None:
    board = [[[], [], []], [[], [], []]]
    board[0][0] = [
        {"eid": 10, "def_id": "IronLad", "slot_index": 0, "power": 7},
        {"eid": 11, "def_id": "CaptainMarvel", "slot_index": 1, "power": 6},
    ]
    board[0][1] = [
        {"eid": 12, "def_id": "ArthurPendragon", "slot_index": 0, "power": 4},
    ]
    observation = _observation(
        turn=4,
        energy=4,
        hand=[_card(1, "Jubilee", 4, 1)],
        board=board,
        locations=[
            {"def_id": "Ruins", "player1_power": 2, "player2_power": 10},
            {"def_id": "Ruins", "player1_power": 8, "player2_power": 3},
            {"def_id": "Ruins", "player1_power": 3, "player2_power": 3},
        ],
    )
    actions = [
        Action.play(1, lane, "Jubilee") for lane in range(3)
    ]

    chosen = _strategy().adjust(
        observation,
        actions,
        actions[0],
        registry=_registry(),
    )

    assert chosen == Action.play(1, 1, "Jubilee")


def test_arthur_avoids_an_empty_lane_when_another_lane_is_nonempty() -> None:
    board = [[[], [], []], [[], [], []]]
    board[0][1] = [
        {"eid": 10, "def_id": "CaptainBritain", "slot_index": 0, "power": 3},
    ]
    board[0][2] = [
        {"eid": 11, "def_id": "IronLad", "slot_index": 0, "power": 7},
        {"eid": 12, "def_id": "CaptainMarvel", "slot_index": 1, "power": 6},
    ]
    observation = _observation(
        hand=[_card(1, "ArthurPendragon", 4, 4)],
        board=board,
        locations=[
            {"def_id": "Ruins", "player1_power": 0, "player2_power": 9},
            {"def_id": "Ruins", "player1_power": 7, "player2_power": 2},
            {"def_id": "Ruins", "player1_power": 8, "player2_power": 3},
        ],
    )
    actions = [
        Action.play(1, lane, "ArthurPendragon") for lane in range(3)
    ]

    chosen = _strategy().adjust(
        observation,
        actions,
        actions[0],
        registry=_registry(),
    )

    assert chosen.location != 0


def test_dragon_lord_with_jubilee_requires_three_free_slots() -> None:
    board = [[[], [], []], [[], [], []]]
    board[0][0] = [
        {"eid": 10, "def_id": "IronLad", "slot_index": 0, "power": 7},
        {"eid": 11, "def_id": "CaptainMarvel", "slot_index": 1, "power": 6},
    ]
    board[0][1] = [
        {"eid": 12, "def_id": "ArthurPendragon", "slot_index": 0, "power": 4},
    ]
    observation = _observation(
        turn=5,
        energy=5,
        hand=[
            _card(1, "DragonLord", 5, 5),
            _card(2, "Jubilee", 4, 1),
        ],
        board=board,
    )
    actions = [
        Action.play(1, lane, "DragonLord") for lane in range(3)
    ]
    strategy = _strategy()

    admissible = strategy.admissible_actions(
        observation,
        [*actions, Action.end_turn()],
        registry=_registry(),
    )
    chosen = strategy.adjust(
        observation,
        [*actions, Action.end_turn()],
        actions[0],
        registry=_registry(),
    )

    assert actions[0] not in admissible
    assert action_lane(chosen) == 2


def test_dragon_lord_is_skipped_when_no_lane_can_fit_pulled_jubilee() -> None:
    board = [[[], [], []], [[], [], []]]
    for lane in range(3):
        board[0][lane] = [
            {"eid": 10 + lane * 2, "def_id": "IronLad", "slot_index": 0},
            {"eid": 11 + lane * 2, "def_id": "CaptainMarvel", "slot_index": 1},
        ]
    observation = _observation(
        turn=5,
        energy=5,
        hand=[
            _card(1, "DragonLord", 5, 5),
            _card(2, "Jubilee", 4, 1),
        ],
        board=board,
    )
    actions = [
        Action.play(1, lane, "DragonLord") for lane in range(3)
    ]

    chosen = _strategy().adjust(
        observation,
        [*actions, Action.end_turn()],
        actions[0],
        registry=_registry(),
    )

    assert chosen == Action.end_turn()


def test_anti_polar_magneto_counts_discounted_card_by_declared_cost() -> None:
    board = [[[], [], []], [[], [], []]]
    board[0][1] = [
        {"eid": 20, "def_id": "IronLad", "slot_index": 0},
        {"eid": 21, "def_id": "CaptainMarvel", "slot_index": 1},
        {"eid": 22, "def_id": "Gorr", "slot_index": 2},
    ]
    observation = _observation(
        turn=6,
        energy=6,
        hand=[
            _card(1, "AntiPolarMagneto", 6, 6),
            _card(2, "IronLad", 1, 7, initial_cost=4),
        ],
        board=board,
    )
    actions = [
        Action.play(1, lane, "AntiPolarMagneto") for lane in range(3)
    ]
    strategy = _strategy()

    admissible = strategy.admissible_actions(
        observation,
        [*actions, Action.end_turn()],
        registry=_registry(),
    )
    chosen = strategy.adjust(
        observation,
        [*actions, Action.end_turn()],
        actions[1],
        registry=_registry(),
    )

    assert any(
        action.type.value == "play"
        and action.card_def_id == "AntiPolarMagneto"
        for action in admissible
    )
    assert chosen.type.value == "play"
    assert chosen.card_def_id == "AntiPolarMagneto"
    assert chosen.location == 1


def test_anti_polar_magneto_skips_without_declared_three_or_four_cost() -> None:
    observation = _observation(
        turn=6,
        energy=6,
        hand=[
            _card(1, "AntiPolarMagneto", 6, 6),
            _card(2, "SirPercyBlackKnight", 1, 9, initial_cost=6),
        ],
    )
    actions = [
        Action.play(1, lane, "AntiPolarMagneto") for lane in range(3)
    ]

    chosen = _strategy().adjust(
        observation,
        [*actions, Action.end_turn()],
        actions[0],
        registry=_registry(),
    )

    assert chosen == Action.end_turn()


def test_anti_polar_magneto_requires_room_in_another_location() -> None:
    board = [[[], [], []], [[], [], []]]
    for lane in range(3):
        board[0][lane] = [
            {"eid": 30 + lane * 4 + index, "def_id": "IronLad", "slot_index": index}
            for index in range(3)
        ]
    # Make only lane 0 non-full while the other two have no free slot.
    for index in range(3):
        board[0][1].append(
            {"eid": 60 + index, "def_id": "CaptainMarvel", "slot_index": 3}
        )
        board[0][2].append(
            {"eid": 70 + index, "def_id": "CaptainMarvel", "slot_index": 3}
        )
    board[0][1] = board[0][1][-4:]
    board[0][2] = board[0][2][-4:]
    observation = _observation(
        turn=6,
        energy=6,
        hand=[
            _card(1, "AntiPolarMagneto", 6, 6),
            _card(2, "IronLad", 1, 7, initial_cost=4),
        ],
        board=board,
    )

    chosen = _strategy().adjust(
        observation,
        [
            Action.play(1, 0, "AntiPolarMagneto"),
            Action.end_turn(),
        ],
        Action.play(1, 0, "AntiPolarMagneto"),
        registry=_registry(),
    )

    assert chosen == Action.end_turn()


def action_lane(action: Action) -> int | None:
    return action.location
