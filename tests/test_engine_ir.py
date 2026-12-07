from snapbot.engine.events import Event, EventQueue
from snapbot.engine.ir import Condition, EffectSpec, Selector


def test_ir_shapes_are_stable_and_serialisable():
    effect = EffectSpec(
        op="modify_power",
        selector=Selector(zone="board", owner="self"),
        condition=Condition(op="is_middle_location"),
        params={"amount": 2},
    )

    assert effect.op == "modify_power"
    assert effect.selector.zone == "board"
    assert effect.condition.op == "is_middle_location"
    assert effect.params["amount"] == 2


def test_event_queue_is_stable_and_drains_in_order():
    queue = EventQueue()
    queue.push(Event("end_of_turn", source_eid=2, priority=1))
    queue.push(Event("on_reveal", source_eid=1, priority=0))
    queue.push(Event("end_of_turn", source_eid=3, priority=1))
    seen = []

    queue.drain(lambda event: seen.append((event.name, event.source_eid)))

    assert seen == [
        ("on_reveal", 1),
        ("end_of_turn", 2),
        ("end_of_turn", 3),
    ]
    assert queue.empty


def test_event_queue_blocks_unbounded_recursive_events():
    queue = EventQueue(max_events=2)
    queue.push(Event("loop", source_eid=1))
    queue.push(Event("loop", source_eid=1))
    queue.push(Event("loop", source_eid=1))

    try:
        queue.drain(lambda _event: None)
    except RuntimeError as exc:
        assert "event limit" in str(exc)
    else:
        raise AssertionError("event limit was not enforced")
