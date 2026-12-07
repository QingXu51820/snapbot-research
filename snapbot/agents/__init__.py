"""Scripted baselines used for curriculum, evaluation and IL bootstrap."""

from snapbot.agents.combo import ComboAgent
from snapbot.agents.greedy import GreedyAgent
from snapbot.agents.random_agent import RandomAgent

__all__ = ["ComboAgent", "GreedyAgent", "RandomAgent"]
