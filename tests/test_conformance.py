from snapbot.collectors.parser import parse_episode
from snapbot.collectors.synthetic import build_game_state
from snapbot.engine.conformance import conformance_report, replay_episode

VANILLA_PLAYS = [
    {"player": 1, "card": "MistyKnight", "location": 1, "turn": 1, "cost": 1, "power": 2},
    {"player": 2, "card": "Shocker", "location": 0, "turn": 1, "cost": 2, "power": 3},
    {"player": 1, "card": "Cyclops", "location": 2, "turn": 3, "cost": 3, "power": 4},
    {"player": 2, "card": "TheThing", "location": 0, "turn": 4, "cost": 4, "power": 7},
    {"player": 1, "card": "Abomination", "location": 0, "turn": 5, "cost": 5, "power": 9},
    {"player": 2, "card": "Hulk", "location": 2, "turn": 6, "cost": 6, "power": 12},
]


def _vanilla_episode():
    payload = build_game_state(
        plays=VANILLA_PLAYS,
        locations=["Ruins", "Ruins", "Ruins"],
        local_wins=False,
        final_cube_value=1,
        turns_taken=6,
    )
    return parse_episode(payload, local_account_id="local-account")


def test_conformance_replays_vanilla_match():
    episode = _vanilla_episode()
    result = replay_episode(episode)
    assert result.lane_power_recorded == [[9, 2, 4], [10, 0, 12]]
    assert result.lane_power_engine == result.lane_power_recorded
    assert result.ok, result.mismatches


def test_conformance_report_aggregates():
    report = conformance_report([_vanilla_episode(), _vanilla_episode()])
    assert report["matches"] == 2
    assert report["passed"] == 2
    assert report["pass_rate"] == 1.0
