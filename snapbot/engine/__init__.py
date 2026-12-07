"""Self-contained Marvel Snap rules engine used for IL/self-play training."""

from snapbot.engine.env import MatchConfig, SnapEnv, StepResult
from snapbot.engine.rules import RuleSpec
from snapbot.engine.state import CardInstance, MatchState, PlayerState

__all__ = [
    "CardInstance",
    "MatchConfig",
    "MatchState",
    "PlayerState",
    "RuleSpec",
    "SnapEnv",
    "StepResult",
]
