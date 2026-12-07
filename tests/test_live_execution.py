from snapbot.live.execution import ActionExecutor
from snapbot.live.geometry import Rect
from snapbot.live.input import InputConfig, MouseController
from snapbot.live.observation import ActionRef, GameObservation, LivePhase


def test_rejects_stale_snapshot():
    mouse = MouseController(InputConfig(dry_run=True))
    executor = ActionExecutor(lambda: None, mouse, lambda: Rect(0, 0, 1000, 600))
    result = executor.execute("old", "end_turn")
    assert result.accepted is False
    assert "stale" in result.reason


def test_play_is_dry_run_and_verified():
    before = GameObservation(
        "s1",
        1,
        LivePhase.IN_MATCH,
        legal_actions=[ActionRef("play:0:1", "play", 0, "Hulk", 1)],
    )
    after = GameObservation("s2", 2, LivePhase.IN_MATCH)
    observations = iter([before, after])
    mouse = MouseController(InputConfig(dry_run=True))
    executor = ActionExecutor(
        lambda: next(observations, after), mouse, lambda: Rect(0, 0, 1000, 600)
    )
    result = executor.execute("s1", "play:0:1")
    assert result.accepted and result.executed and result.verified
    assert mouse.history[0]["gesture"] == "drag"


def test_action_budget_is_enforced():
    observation = GameObservation(
        "s1",
        1,
        LivePhase.IN_MATCH,
        legal_actions=[ActionRef("end_turn", "end_turn")],
    )
    observations = iter([observation, observation])
    mouse = MouseController(InputConfig(dry_run=True))
    executor = ActionExecutor(
        lambda: next(observations, observation),
        mouse,
        lambda: Rect(0, 0, 1000, 600),
        max_actions=1,
    )
    assert executor.execute("s1", "end_turn").executed
    blocked = executor.execute("s1", "end_turn")
    assert blocked.reason == "action budget exhausted"
