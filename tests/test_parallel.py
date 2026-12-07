from snapbot.engine.parallel import parallel_selfplay


def test_parallel_selfplay_runs():
    result = parallel_selfplay(matches=8, workers=2, seed=0, agent0="greedy", agent1="random")
    assert result.matches == 8
    assert result.wins + result.losses + result.draws == 8
    assert result.games_per_second > 0
