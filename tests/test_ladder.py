import asyncio

import pytest

from snapbot.agent.config import DeckConfig
from snapbot.agent.ladder import LadderSupervisor
from snapbot.agent.lock import InstanceLock, InstanceLockError
from snapbot.agent.runner import MatchRunner
from snapbot.live.geometry import LiveLayout, Rect
from snapbot.live.input import InputConfig, MouseController
from snapbot.live.ladder import LiveLadderController
from snapbot.live.observation import GameObservation, LivePhase


class Controller:
    def __init__(self):
        self.started = 0
        self.finished = 0

    async def prepare(self, deck):
        return True

    async def start_match(self):
        self.started += 1

    async def wait_for_match(self, timeout):
        return self.current_observation()

    def current_observation(self):
        return GameObservation(
            str(self.started),
            self.started,
            LivePhase.IN_MATCH,
            match_id=str(self.started),
        )

    async def wait_for_result(self, timeout):
        self.finished += 1
        return GameObservation(
            f"r{self.started}",
            self.started,
            LivePhase.MATCH_ENDED,
            match_id=str(self.started),
        )


class Runtime:
    async def run_match(self, observation, max_decisions=120):
        return "won"


def deck():
    return DeckConfig("test", tuple(f"Card{i}" for i in range(12)))


def test_supervisor_runs_sequential_matches(tmp_path):
    controller = Controller()
    supervisor = LadderSupervisor(
        controller,
        MatchRunner(Runtime()),
        deck(),
        stop_file=tmp_path / "STOP",
        cooldown=0,
        sleep=lambda _: asyncio.sleep(0),
    )

    result = asyncio.run(supervisor.run(max_matches=20))

    assert controller.started == 20
    assert controller.finished == 20
    assert result.completed == 20
    assert result.stopped_reason == "max_matches"


def test_supervisor_stops_when_stop_file_exists(tmp_path):
    stop = tmp_path / "STOP"
    stop.write_text("stop", encoding="utf-8")
    controller = Controller()
    supervisor = LadderSupervisor(
        controller,
        MatchRunner(Runtime()),
        deck(),
        stop_file=stop,
    )

    result = asyncio.run(supervisor.run(max_matches=3))

    assert result.stopped_reason == "stop_requested"
    assert controller.started == 0


class MenuSource:
    def observe(self):
        return GameObservation("menu", 1, LivePhase.MENU)


def test_live_controller_prepares_deck_and_starts_match(tmp_path):
    mouse = MouseController(InputConfig(dry_run=True))
    controller = LiveLadderController(
        source=MenuSource(),
        layout=LiveLayout(),
        mouse=mouse,
        window=lambda: Rect(0, 0, 1000, 600),
        poll_interval=0,
    )

    assert asyncio.run(controller.prepare(deck()))
    asyncio.run(controller.start_match())

    assert [entry["gesture"] for entry in mouse.history] == ["click", "click", "click"]


def test_instance_lock_rejects_second_process(tmp_path):
    path = tmp_path / "agent.lock"
    with InstanceLock(path):
        with pytest.raises(InstanceLockError):
            with InstanceLock(path):
                pass
