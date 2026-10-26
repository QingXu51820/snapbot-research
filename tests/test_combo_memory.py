from snapbot.knowledge.memory import ComboMemory, ComboObservation


def test_combo_memory_aggregates_confirmed_evidence(tmp_path):
    memory = ComboMemory(tmp_path / "agent.sqlite")
    memory.record(
        ComboObservation(
            "m1", 3, "Carnage", "Knull", "destroy", "confirmed", {"lane": 1}, "v1", 10.0
        )
    )
    memory.record(
        ComboObservation(
            "m2", 4, "Carnage", "Knull", "destroy", "confirmed", {"lane": 2}, "v1", 11.0
        )
    )
    memory.record(
        ComboObservation(
            "m3", 4, "Carnage", "Knull", "destroy", "failed", {}, "v1", 12.0
        )
    )
    summary = memory.summarize(["Carnage", "Knull"])[0]
    assert summary.attempts == 3
    assert summary.confirmed == 2
    assert summary.failed == 1
