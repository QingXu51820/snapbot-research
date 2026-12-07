from snapbot.agents import GreedyAgent
from snapbot.ml.evaluate import play_match
from snapbot.types import Action, ActionType


def test_greedy_retreats_from_snapped_game_with_large_deficit() -> None:
    agent = GreedyAgent()
    observation = {
        "turn": 5,
        "stake": 4,
        "opponent_snaps": 1,
        "lane_power": [[10, 10, 20], [14, 14, 0]],
        "hand": [],
    }
    legal = [Action.end_turn(), Action.retreat()]

    action = agent.act(observation, legal)

    assert action.type is ActionType.RETREAT


def test_greedy_does_not_retreat_for_small_deficit_without_snap_pressure() -> None:
    agent = GreedyAgent()
    observation = {
        "turn": 5,
        "stake": 1,
        "opponent_snaps": 0,
        "lane_power": [[10, 10, 20], [14, 14, 0]],
        "hand": [],
    }
    legal = [Action.end_turn(), Action.retreat()]

    action = agent.act(observation, legal)

    assert action.type is ActionType.END_TURN


def test_greedy_only_returns_an_action_from_the_legal_set() -> None:
    choice = Action(type=ActionType.CHOOSE, card_eid=7)
    observation = {
        "turn": 3,
        "energy": 0,
        "hand": [],
        "board": [[[], [], []], [[], [], []]],
        "lane_power": [[0, 0, 0], [0, 0, 0]],
        "locations": [],
    }

    action = GreedyAgent().act(observation, [choice])

    assert action == choice


class _AlwaysRetreat:
    def reset(self) -> None:
        return

    def act(self, observation, legal_actions):
        return next(
            action
            for action in legal_actions
            if action.type is ActionType.RETREAT
        )


class _AlwaysEndTurn:
    def reset(self) -> None:
        return

    def act(self, observation, legal_actions):
        return next(
            action
            for action in legal_actions
            if action.type is ActionType.END_TURN
        )


def test_match_result_records_retreating_player_and_cube_loss() -> None:
    result = play_match(
        _AlwaysRetreat(),
        _AlwaysEndTurn(),
        deck0=("Hulk",) * 12,
        deck1=("Hulk",) * 12,
        seed=7,
    )

    assert result["retreat_player"] == 0
    assert result["winner"] == 1
    assert result["cubes"] == 1
