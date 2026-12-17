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
        "locations": locations or [
            {"def_id": "Ruins", "player1_power": 0, "player2_power": 0},
            {"def_id": "Ruins", "player1_power": 0, "player2_power": 0},
            {"def_id": "Ruins", "player1_power": 0, "player2_power": 0},
        ],
    }


def _card(eid: int, def_id: str, cost: int, power: int) -> dict:
    return {
        "eid": eid,
        "def_id": def_id,
        "cost": cost,
        "power": power,
    }


def test_deck_and_strategy_are_consistent() -> None:
    deck = DeckConfig.load(ROOT / "runs" / "anti-polar-magneto.deck.json")
    strategy = DeckStrategy.load(
        ROOT / "runs" / "anti-polar-magneto.strategy.json"
    )

    assert deck.name == "Anti-Polar Magneto"
    assert deck.model_id == "anti-polar-magneto"
    assert len(deck.card_def_ids) == 12
    assert strategy.deck_id == deck.model_id
    assert set(strategy.card_combo_rules or {}) == set(deck.card_def_ids)


def test_all_deck_cards_resolve_in_the_active_engine() -> None:
    deck = DeckConfig.load(ROOT / "runs" / "anti-polar-magneto.deck.json")
    registry = _registry()

    assert all(registry.try_card(card) is not None for card in deck.card_def_ids)


def test_captain_britain_is_played_before_four_cost_bundle() -> None:
    strategy = DeckStrategy.load(
        ROOT / "runs" / "anti-polar-magneto.strategy.json"
    )
    observation = _observation(
        turn=2,
        energy=2,
        hand=[
            _card(1, "CaptainBritain", 2, 3),
            _card(2, "IronLad", 4, 7),
        ],
    )
    captain = Action.play(1, 0, "CaptainBritain")
    iron_lad = Action.play(2, 1, "IronLad")

    chosen = strategy.adjust(
        observation,
        [captain, iron_lad],
        iron_lad,
        registry=_registry(),
    )

    assert chosen == captain


def test_arthur_pendragon_uses_captain_britain_lane() -> None:
    strategy = DeckStrategy.load(
        ROOT / "runs" / "anti-polar-magneto.strategy.json"
    )
    board = [[[], [], []], [[], [], []]]
    board[0][2] = [{"eid": 10, "def_id": "CaptainBritain", "slot_index": 0}]
    observation = _observation(
        hand=[_card(1, "ArthurPendragon", 4, 4)],
        board=board,
    )
    lane0 = Action.play(1, 0, "ArthurPendragon")
    lane1 = Action.play(1, 1, "ArthurPendragon")
    lane2 = Action.play(1, 2, "ArthurPendragon")

    chosen = strategy.adjust(
        observation,
        [lane0, lane1, lane2],
        lane0,
        registry=_registry(),
    )

    assert chosen == lane2


def test_en_sabah_nur_finishes_the_open_front_row() -> None:
    strategy = DeckStrategy.load(
        ROOT / "runs" / "anti-polar-magneto.strategy.json"
    )
    board = [[[], [], []], [[], [], []]]
    board[0][0] = [
        {"eid": 10, "def_id": "CaptainBritain", "slot_index": 0},
        {"eid": 11, "def_id": "IronLad", "slot_index": 1},
    ]
    board[0][1] = [{"eid": 12, "def_id": "ArthurPendragon", "slot_index": 0}]
    board[0][2] = [
        {"eid": 13, "def_id": "CaptainMarvel", "slot_index": 0},
        {"eid": 14, "def_id": "Jubilee", "slot_index": 1},
    ]
    observation = _observation(
        hand=[_card(1, "EnSabahNur", 4, 5)],
        board=board,
        locations=[
            {"def_id": "Ruins", "player1_power": 10, "player2_power": 1},
            {"def_id": "Ruins", "player1_power": 4, "player2_power": 9},
            {"def_id": "Ruins", "player1_power": 10, "player2_power": 1},
        ],
    )
    lane0 = Action.play(1, 0, "EnSabahNur")
    lane1 = Action.play(1, 1, "EnSabahNur")
    lane2 = Action.play(1, 2, "EnSabahNur")

    chosen = strategy.adjust(
        observation,
        [lane0, lane1, lane2],
        lane0,
        registry=_registry(),
    )

    assert chosen == lane1


def test_fin_fang_foom_targets_enemy_front_row() -> None:
    strategy = DeckStrategy.load(
        ROOT / "runs" / "anti-polar-magneto.strategy.json"
    )
    board = [[[], [], []], [[], [], []]]
    board[1][1] = [{"eid": 20, "def_id": "Hulk", "slot_index": 0}]
    board[1][2] = [{"eid": 21, "def_id": "Hulk", "slot_index": 2}]
    observation = _observation(
        turn=7,
        energy=7,
        hand=[_card(1, "FinFangFoom", 7, 14)],
        board=board,
        locations=[
            {"def_id": "Ruins", "player1_power": 0, "player2_power": 0},
            {"def_id": "Ruins", "player1_power": 4, "player2_power": 12},
            {"def_id": "Ruins", "player1_power": 3, "player2_power": 9},
        ],
    )
    lane0 = Action.play(1, 0, "FinFangFoom")
    lane1 = Action.play(1, 1, "FinFangFoom")
    lane2 = Action.play(1, 2, "FinFangFoom")

    chosen = strategy.adjust(
        observation,
        [lane0, lane1, lane2],
        lane0,
        registry=_registry(),
    )

    assert chosen == lane1
