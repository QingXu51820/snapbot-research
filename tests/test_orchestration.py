from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json

import pytest

from snapbot.orchestration import (
    AutoplayPlan,
    GameSnapshot,
    ObservedTask,
    PlanError,
    PlanScheduler,
    latest_check_slot,
    next_check_slot,
)
from snapbot.orchestration_runtime import (
    AutoplayMatchExecutor,
    BridgePlanObserver,
)


def stage(
    stage_id: str,
    *,
    goal: dict | None = None,
    mode: str = "ranked",
    refresh: bool = False,
) -> dict:
    task_strategy = (goal or {}).get("kind") == "task" and mode == "ai-test"
    return {
        "id": stage_id,
        "label": stage_id,
        "mode": mode,
        "goal": goal or {"kind": "matches", "count": 2},
        "strategy": (
            {
                "kind": "task",
                "model_id": "model",
                "deck_config": "deck.json",
                "auto_clan_bounties": True,
            }
            if task_strategy
            else {
                "kind": "model",
                "model_id": "model",
                "deck_config": "deck.json",
            }
        ),
        "deck": {
            "selection": "auto" if task_strategy else "fixed",
            "game_deck_slot": 2,
        },
        "refresh_check": refresh,
    }


def plan(*stages: dict) -> AutoplayPlan:
    return AutoplayPlan.from_json({"name": "test", "stages": list(stages)})


class Clock:
    def __init__(self, value: datetime):
        self.value = value

    def __call__(self) -> datetime:
        return self.value


def scheduler(
    value: AutoplayPlan,
    now: datetime,
    snapshots: list[GameSnapshot],
):
    clock = Clock(now)
    calls = iter(snapshots)
    result = PlanScheduler(
        value,
        clock=clock,
        observe=lambda: next(calls),
        enabled_modes={"ranked", "ai-test", "team-clash"},
    )
    return result, clock


def test_latest_check_uses_local_three_eleven_and_nineteen():
    zone = timezone(timedelta(hours=8))
    assert latest_check_slot(datetime(2026, 12, 16, 2, 59, tzinfo=zone)) == (
        datetime(2026, 12, 15, 19, tzinfo=zone)
    )
    assert latest_check_slot(datetime(2026, 12, 16, 11, 0, tzinfo=zone)) == (
        datetime(2026, 12, 16, 11, tzinfo=zone)
    )
    assert next_check_slot(datetime(2026, 12, 16, 19, tzinfo=zone)) == (
        datetime(2026, 12, 17, 3, tzinfo=zone)
    )


def test_plan_load_accepts_utf8_bom_from_windows_launcher(tmp_path):
    path = tmp_path / "launcher-plan.json"
    value = plan(stage("trial"))
    path.write_bytes(
        b"\xef\xbb\xbf" + json.dumps(value.to_json()).encode("utf-8")
    )
    assert AutoplayPlan.load(path).stages[0].stage_id == "trial"


def test_count_is_preserved_when_task_preempts_and_resumes():
    tz = timezone(timedelta(hours=8))
    now = datetime(2026, 12, 16, 18, 58, tzinfo=tz)
    value = plan(
        stage(
            "tasks",
            mode="ai-test",
            goal={"kind": "task", "scope": "any"},
            refresh=True,
        ),
        stage("gold", goal={"kind": "matches", "count": 2}),
    )
    running = GameSnapshot(
        tasks=(ObservedTask("t1", "clan_bounties"),),
    )
    done = GameSnapshot(
        tasks=(ObservedTask("t1", "clan_bounties", complete=True),),
    )
    refreshed = GameSnapshot(
        tasks=(ObservedTask("t2", "clan_bounties"),),
    )
    result, clock = scheduler(
        value,
        now,
        [running, done, done, refreshed, done, refreshed, refreshed],
    )
    result.last_check_slot = latest_check_slot(now)

    first = result.next_action()
    assert first.stage.stage_id == "tasks"
    result.record_match("tasks", completed=True, elapsed_seconds=30)

    second = result.next_action()
    assert second.stage.stage_id == "gold"
    result.record_match("gold", completed=True, elapsed_seconds=30)
    assert result.progress["gold"].matches == 1

    clock.value += timedelta(minutes=4)
    third = result.next_action()
    assert third.stage.stage_id == "tasks"
    assert result.progress["gold"].matches == 1
    result.record_match("tasks", completed=True, elapsed_seconds=20)

    fourth = result.next_action()
    assert fourth.stage.stage_id == "gold"
    assert result.progress["gold"].matches == 1
    result.record_match("gold", completed=True, elapsed_seconds=20)
    assert result.next_action().action == "complete"


def test_match_crossing_check_time_counts_for_starting_stage():
    tz = timezone(timedelta(hours=8))
    value = plan(stage("silver", goal={"kind": "duration", "seconds": 60}))
    result, clock = scheduler(
        value,
        datetime(2026, 12, 16, 2, 59, 30, tzinfo=tz),
        [GameSnapshot(), GameSnapshot()],
    )
    assert result.next_action().stage.stage_id == "silver"
    clock.value += timedelta(minutes=1)
    result.record_match("silver", completed=True, elapsed_seconds=65)
    assert result.next_action().action == "complete"


def test_last_ticket_match_finishes_before_ticket_stage_completes():
    tz = timezone(timedelta(hours=8))
    value = plan(
        stage(
            "tickets",
            mode="team-clash",
            goal={"kind": "consume_resource", "resource": "tickets"},
        ),
        stage("gold"),
    )
    result, _ = scheduler(
        value,
        datetime(2026, 12, 16, 12, tzinfo=tz),
        [
            GameSnapshot(resources={"tickets": 2}),
            GameSnapshot(resources={"tickets": 1}),
            GameSnapshot(resources={"tickets": 1}),
        ],
    )
    assert result.next_action().stage.stage_id == "tickets"
    result.record_match("tickets", completed=True, elapsed_seconds=20)
    # The remaining ticket is still visible, so another match is required.
    assert result.next_action().stage.stage_id == "tickets"
    result.record_match("tickets", completed=True, elapsed_seconds=20)
    # Reaching zero is observed before the next match can be launched.
    # The next two snapshots describe zero and then the next stage.
    result.observe = lambda: GameSnapshot(resources={"tickets": 0})
    assert result.next_action().stage.stage_id == "gold"


def test_no_ticket_boundary_does_not_count_as_played_match():
    tz = timezone(timedelta(hours=8))
    value = plan(
        stage(
            "tickets",
            mode="team-clash",
            goal={"kind": "consume_resource"},
        )
    )
    result, _ = scheduler(
        value,
        datetime(2026, 12, 16, 12, tzinfo=tz),
        [GameSnapshot(resources={"tickets": 1})],
    )
    assert result.next_action().stage.stage_id == "tickets"
    result.record_match(
        "tickets",
        completed=True,
        elapsed_seconds=0,
        counted=False,
    )
    result.observe = lambda: GameSnapshot(resources={"tickets": 0})
    assert result.next_action().action == "complete"
    assert result.progress["tickets"].matches == 0


def test_unreadable_team_clash_is_not_treated_as_all_tasks_complete():
    tz = timezone(timedelta(hours=8))
    value = plan(
        stage(
            "team",
            mode="team-clash",
            goal={"kind": "task", "scope": "all"},
        ),
        stage("gold", goal={"kind": "continuous"}),
    )
    result, _ = scheduler(
        value,
        datetime(2026, 12, 16, 19, tzinfo=tz),
        [
            GameSnapshot(available_providers=frozenset()),
            GameSnapshot(available_providers=frozenset()),
        ],
    )
    decision = result.next_action()
    assert decision.action == "stage"
    assert decision.stage.stage_id == "team"
    assert result.progress["team"].status == "running"

    # The Team Clash executor can confirm completion while leaving the event
    # screen. That explicit signal is evidence; an empty unread screen is not.
    result.record_match(
        "team",
        completed=True,
        elapsed_seconds=0,
        counted=False,
        goal_completed=True,
    )
    assert result.next_action().stage.stage_id == "gold"


def test_scheduled_check_enters_unreadable_task_mode_instead_of_skipping():
    tz = timezone(timedelta(hours=8))
    now = datetime(2026, 12, 16, 18, 59, tzinfo=tz)
    value = plan(
        stage(
            "team",
            mode="team-clash",
            goal={"kind": "task", "scope": "all"},
            refresh=True,
        ),
        stage("gold", goal={"kind": "continuous"}),
    )
    result, clock = scheduler(
        value,
        now,
        [
            GameSnapshot(
                tasks=(ObservedTask("t1", "team_clash"),),
                available_providers=frozenset({"team_clash"}),
            ),
            GameSnapshot(available_providers=frozenset({"team_clash"})),
            GameSnapshot(available_providers=frozenset({"team_clash"})),
            GameSnapshot(available_providers=frozenset()),
        ],
    )
    result.last_check_slot = latest_check_slot(now)
    assert result.next_action().stage.stage_id == "team"
    result.record_match("team", completed=True, elapsed_seconds=20)
    assert result.next_action().stage.stage_id == "gold"
    clock.value = datetime(2026, 12, 16, 19, 1, tzinfo=tz)
    assert result.next_action().stage.stage_id == "team"
    assert result.progress["team"].objective_ids == []


def test_quota_does_not_reopen_but_resource_does():
    tz = timezone(timedelta(hours=8))
    value = plan(
        stage(
            "tickets",
            mode="team-clash",
            goal={"kind": "consume_resource"},
            refresh=True,
        ),
        stage(
            "hour",
            goal={"kind": "duration", "seconds": 10},
        ),
    )
    result, clock = scheduler(
        value,
        datetime(2026, 12, 16, 2, 55, tzinfo=tz),
        [GameSnapshot(resources={"tickets": 0}), GameSnapshot(), GameSnapshot()],
    )
    assert result.next_action().stage.stage_id == "hour"
    result.record_match("hour", completed=True, elapsed_seconds=10)
    clock.value = datetime(2026, 12, 16, 3, 1, tzinfo=tz)
    result.observe = lambda: GameSnapshot(resources={"tickets": 2})
    assert result.next_action().stage.stage_id == "tickets"
    assert result.progress["hour"].status == "done"


def test_missed_checks_are_coalesced_and_unknown_state_blocks():
    tz = timezone(timedelta(hours=8))
    value = plan(
        stage(
            "tasks",
            mode="ai-test",
            goal={"kind": "task"},
            refresh=True,
        ),
        stage("run", goal={"kind": "continuous"}),
    )
    clock = Clock(datetime(2026, 12, 16, 10, tzinfo=tz))

    def unavailable():
        raise ConnectionError("bridge unavailable")

    result = PlanScheduler(
        value,
        clock=clock,
        observe=unavailable,
        enabled_modes={"ranked", "ai-test"},
    )
    decision = result.next_action()
    assert decision.action == "blocked"
    assert "无法检查" in decision.message
    assert result.last_check_slot is None


def test_continuous_must_be_last_and_trial_task_forces_auto_deck():
    with pytest.raises(PlanError, match="持续运行只能放在"):
        plan(
            stage("run", goal={"kind": "continuous"}),
            stage("after"),
        )
    invalid = stage(
        "trial",
        mode="ai-test",
        goal={"kind": "task"},
    )
    invalid["deck"] = {"selection": "fixed", "game_deck_slot": 2}
    with pytest.raises(PlanError, match="自动选卡"):
        plan(invalid)


def test_bridge_observer_reads_only_live_tasks_and_ticket_balance():
    class Bridge:
        def team_clash_state(self):
            return {
                "available": True,
                "tickets": 3,
                "ticket_cost": 2,
                "missions": [
                    {
                        "mission_id": "alive",
                        "def_id": "CustomGamePlayDecks",
                        "current_progress": 0,
                        "required_progress": 2,
                    },
                    {
                        "mission_id": "ready",
                        "def_id": "CustomGamePlayDecks",
                        "current_progress": 2,
                        "required_progress": 2,
                        "fulfilled": True,
                        "claimed": True,
                    },
                ],
            }

        def clan_bounty_state(self):
            return {
                "active": [
                    {
                        "mission_id": "bounty",
                        "def_id": "BountyDestroyCards",
                        "current_progress": 0,
                        "required_progress": 3,
                    }
                ]
            }

    snapshot = BridgePlanObserver(Bridge()).observe()
    assert {task.task_id for task in snapshot.active_tasks("team_clash")} == {
        "alive"
    }
    assert {task.task_id for task in snapshot.active_tasks("clan_bounties")} == {
        "bounty"
    }
    assert snapshot.resources["tickets"] == 1


def test_bridge_observer_enters_team_screen_to_read_missions(tmp_path):
    opened = False

    class Bridge:
        def team_clash_state(self):
            if not opened:
                return {"available": False}
            return {
                "available": True,
                "tickets": 1,
                "missions": [
                    {
                        "mission_id": "fresh",
                        "def_id": "CustomGamePlayDecks",
                        "current_progress": 0,
                        "required_progress": 2,
                    }
                ],
            }

        def clan_bounty_state(self):
            return {"active": []}

    def open_team():
        nonlocal opened
        opened = True

    snapshot = BridgePlanObserver(
        Bridge(),
        open_team_clash=open_team,
        stop_file=tmp_path / "missing-stop",
    ).observe()
    assert opened is True
    assert "team_clash" in snapshot.available_providers
    assert [task.task_id for task in snapshot.active_tasks("team_clash")] == [
        "fresh"
    ]


def test_bridge_observer_claims_final_completed_team_reward(tmp_path):
    class Bridge:
        def __init__(self):
            self.claimed = False

        def team_clash_state(self):
            return {
                "available": True,
                "tickets": 0,
                "missions": [
                    {
                        "mission_id": "final",
                        "def_id": "CustomWinMatches",
                        "current_progress": 10,
                        "required_progress": 10,
                        "fulfilled": True,
                        "can_claim": not self.claimed,
                        "claimed": self.claimed,
                    }
                ],
            }

        def claim_team_clash_mission(self, mission_id):
            assert mission_id == "final"
            self.claimed = True
            return "OK"

        def clan_bounty_state(self):
            return {"active": []}

    bridge = Bridge()
    snapshot = BridgePlanObserver(
        bridge,
        stop_file=tmp_path / "missing-stop",
    ).observe()
    assert bridge.claimed is True
    assert snapshot.active_tasks("team_clash") == []
    assert snapshot.resources["tickets"] == 0


def test_task_stage_uses_existing_auto_bounty_and_auto_deck_runtime(tmp_path):
    value = plan(
        stage(
            "trial",
            mode="ai-test",
            goal={"kind": "task"},
        )
    )
    executor = AutoplayMatchExecutor(
        value,
        project_root=tmp_path,
        output_root=tmp_path / "out",
        claim_mission_rewards=True,
        claim_gold_rewards=True,
    )
    arguments = executor._arguments(value.stages[0], tmp_path / "match")
    assert arguments[arguments.index("--mode") + 1] == "ai-test"
    assert "--auto-clan-bounties" in arguments
    assert arguments[arguments.index("--clan-bounty-config") + 1] == str(
        tmp_path / "runs" / "launcher-settings.json"
    )
    assert "--claim-mission-rewards" in arguments
    assert "--claim-gold-rewards" in arguments
    assert "--skip-startup-reward-check" not in arguments
    assert value.stages[0].deck.selection == "auto"

    executor.run_number = 2
    repeated = executor._arguments(value.stages[0], tmp_path / "match-2")
    assert "--skip-startup-reward-check" in repeated
