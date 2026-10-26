import asyncio

from snapbot.agent.runner import MatchRunner
from snapbot.live.observation import GameObservation, LivePhase


class FakeRuntime:
    async def run_match(self, observation, max_decisions=120):
        return f"finished {observation.snapshot_id} after {max_decisions}"


def test_match_runner_returns_runtime_output():
    observation = GameObservation("s1", 1, LivePhase.IN_MATCH, turn=2)
    result = asyncio.run(MatchRunner(FakeRuntime()).run_match(observation))
    assert result.final_output.startswith("finished s1")
