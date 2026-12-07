from snapbot.knowledge.attribution import ComboAttributor, MatchTraceEntry
from snapbot.knowledge.synergies import SynergyEdge, SynergyIndex
from snapbot.live.observation import ActionRef, GameObservation, LivePhase


def test_visible_power_change_confirms_destroy_payoff():
    before = GameObservation(
        "s1", 1, LivePhase.IN_MATCH, match_id="m1", turn=4, board=[[[], [], []], [[], [], []]]
    )
    before.board[0][1] = [{"def_id": "Knull", "hidden": False, "power": 2}]
    after = GameObservation(
        "s2", 2, LivePhase.IN_MATCH, match_id="m1", turn=4, board=[[[], [], []], [[], [], []]]
    )
    after.board[0][1] = [{"def_id": "Knull", "hidden": False, "power": 5}]
    entry = MatchTraceEntry(
        before,
        ActionRef("play:0:1", "play", 0, "Carnage", 1),
        after,
    )
    synergies = SynergyIndex(
        [
            SynergyEdge(
                "Carnage",
                "Knull",
                "destroy",
                "Destroy feeds Knull",
                "evidence",
            )
        ]
    )

    observations = ComboAttributor().attribute([entry], synergies, "v1", 100.0)

    assert observations[0].status == "confirmed"
    assert observations[0].target_def_id == "Knull"
