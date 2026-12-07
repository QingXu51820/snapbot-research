from snapbot.cards import Registry
from snapbot.engine.env import MatchConfig, SnapEnv
from snapbot.engine.state import LocationInPlay, MatchState
from snapbot.ml.actions import action_index, index_to_action
from snapbot.ml.tensorizer import encode_observation
from snapbot.types import Action, ActionType


def _registry() -> Registry:
    return Registry.from_json(
        [
            {
                "card_def_id": "Mover",
                "name": "Mover",
                "cost": 1,
                "power": 2,
                "series": "test",
                "keywords": ["moveable"],
                "statics": [{"op": "moveable", "amount": 1}],
            }
        ],
        [{"def_id": "Ruins", "name": "Ruins", "effects": []}],
    )


def test_moveable_card_exposes_move_action_once_per_turn():
    registry = _registry()
    state = MatchState(registry=registry)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    state.turn = 3
    card = state.new_card("Mover", 0, "board", location=0)
    state.cards[card].revealed = True
    state.players[0].lanes[0].append(card)
    env = SnapEnv(MatchConfig(deck0=("Mover",) * 12, deck1=("Mover",) * 12, registry=registry))
    env.state = state

    legal = env.legal_actions()
    moves = [action for action in legal if action.type is ActionType.MOVE]
    assert Action.move(card, 1) in moves

    result = env.step(Action.move(card, 1))

    assert state.cards[card].location == 1
    assert not [action for action in result.observation.get("available_moves", []) if action["eid"] == card]


def test_move_action_has_dynamic_candidate_index():
    registry = _registry()
    state = MatchState(registry=registry)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    state.turn = 3
    card = state.new_card("Mover", 0, "board", location=0)
    state.cards[card].revealed = True
    state.players[0].lanes[0].append(card)
    env = SnapEnv(MatchConfig(deck0=("Mover",) * 12, deck1=("Mover",) * 12, registry=registry))
    env.state = state
    observation = env.observation()
    encoded = encode_observation(observation)
    move = Action.move(card, 1)

    assert encoded["candidate_ids"].shape == (41,)
    assert action_index(observation, move) == 39
    assert index_to_action(observation, 39) == move
