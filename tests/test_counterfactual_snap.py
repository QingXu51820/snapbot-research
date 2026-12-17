from snapbot.ml.counterfactual import (
    preferred_snap_branch,
    select_snap_threshold,
)


def test_preferred_snap_branch_uses_cube_advantage() -> None:
    assert preferred_snap_branch(1.5, 0.5) == "snap"
    assert preferred_snap_branch(-0.5, 0.5) == "continue"
    assert preferred_snap_branch(0.5, 0.5) == "continue"


def test_snap_threshold_maximizes_counterfactual_cube_gain() -> None:
    probabilities = [0.9, 0.8, 0.2]
    advantages = [2.0, -1.0, 0.5]

    threshold, score = select_snap_threshold(
        probabilities,
        advantages,
        thresholds=(0.5, 0.7, 0.85),
    )

    assert threshold == 0.85
    assert score == 2.0
