from snapbot.knowledge.abilities import AbilityIndex
from snapbot.knowledge.memory import ComboMemory
from snapbot.knowledge.synergies import SynergyEdge, SynergyIndex
from snapbot.live.execution import ExecutionResult
from snapbot.live.observation import ActionRef, GameObservation, LivePhase
from snapbot.mcp.service import SnapToolService


class Source:
    def __init__(self, value):
        self.values = list(value) if isinstance(value, list) else None
        self.value = value

    def observe(self):
        if self.values:
            return self.values.pop(0)
        return self.value


class Executor:
    def execute(self, snapshot_id, action_id):
        return ExecutionResult(True, True, True, True, "verified", "r1")


def test_get_card_returns_visible_catalogue_record():
    abilities = AbilityIndex.from_records(
        [
            {
                "defId": "Hulk",
                "name": "Hulk",
                "description": "Big.",
                "cost": 6,
                "power": 12,
                "series": 1,
            }
        ]
    )
    service = SnapToolService(Source(None), None, abilities, None, None, "v1")
    card = service.get_card("Hulk")
    assert card["name"] == "Hulk"
    assert card["cost"] == 6
    assert card["catalog_version"] == "v1"


def test_service_records_visible_combo_at_match_end(tmp_path):
    before = GameObservation(
        "s1",
        1,
        LivePhase.IN_MATCH,
        match_id="m1",
        turn=3,
        board=[[[], [], []], [[], [], []]],
        legal_actions=[ActionRef("play:0:1", "play", 0, "Carnage", 1)],
    )
    before.board[0][1] = [{"def_id": "Knull", "hidden": False, "power": 2}]
    after = GameObservation(
        "s2",
        2,
        LivePhase.IN_MATCH,
        match_id="m1",
        turn=3,
        board=[[[], [], []], [[], [], []]],
    )
    after.board[0][1] = [{"def_id": "Knull", "hidden": False, "power": 5}]
    result = GameObservation("s3", 3, LivePhase.MATCH_ENDED, match_id="m1")
    source = Source([before, after, result])
    abilities = AbilityIndex.from_records(
        [
            {
                "defId": "Carnage",
                "name": "Carnage",
                "description": "On Reveal: Destroy your other cards here.",
                "cost": 2,
                "power": 2,
                "series": 3,
            },
            {
                "defId": "Knull",
                "name": "Knull",
                "description": "Has Power of cards destroyed this game.",
                "cost": 6,
                "power": 0,
                "series": 5,
            },
        ]
    )
    synergies = SynergyIndex(
        [SynergyEdge("Carnage", "Knull", "destroy", "Destroy feeds Knull", "x")]
    )
    memory = ComboMemory(tmp_path / "combo.sqlite")
    service = SnapToolService(source, Executor(), abilities, synergies, memory, "v1")

    service.execute_action("s1", "play:0:1")
    service.observe_game()

    summary = memory.summarize(["Carnage", "Knull"])[0]
    assert summary.confirmed == 1
