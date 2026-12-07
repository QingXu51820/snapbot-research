import random
from pathlib import Path

import pytest

from snapbot.agents import GreedyAgent
from snapbot.collectors.synthetic import build_game_state
from snapbot.live.agent import LiveAgent, LiveConfig, LiveMode
from snapbot.live.geometry import LiveLayout, Rect
from snapbot.live.input import InputConfig, MouseController
from snapbot.live.safety import SafetyConfig, SafetyEnvelope, SafetyStop
from snapbot.live.window import window_matches_target
from snapbot.types import Action


def test_layout_points_inside_window():
    layout = LiveLayout()
    rect = Rect(100, 50, 1600, 900)
    for slot in range(7):
        x, y = layout.hand_point(rect, slot)
        assert rect.x <= x <= rect.x + rect.width
        assert rect.y <= y <= rect.y + rect.height
    for location in range(3):
        x, y = layout.lane_point(rect, location)
        assert rect.x <= x <= rect.x + rect.width


def test_layout_roundtrip(tmp_path: Path):
    layout = LiveLayout()
    path = layout.save(tmp_path / "layout.json")
    loaded = LiveLayout.load(path)
    assert loaded.hand_slots == layout.hand_slots
    assert loaded.lane_centers == layout.lane_centers
    assert loaded.play_button == layout.play_button
    assert loaded.deck_button == layout.deck_button


def test_layout_exposes_ladder_navigation_buttons():
    layout = LiveLayout()
    assert 0 <= layout.play_button[0] <= 1
    assert 0 <= layout.deck_button[1] <= 1


def test_window_target_requires_snap_process_not_just_title():
    assert window_matches_target(
        "SNAP",
        r"C:\SteamLibrary\steamapps\common\MARVEL SNAP\SNAP.exe",
    )
    assert not window_matches_target(
        "MARVEL SNAP - 文件资源管理器",
        r"C:\Windows\explorer.exe",
    )


def test_dry_run_mouse_records_gestures():
    controller = MouseController(InputConfig(dry_run=True), rng=random.Random(0))
    rect = Rect(0, 0, 1000, 600)
    controller.drag((100, 500), (500, 300), rect)
    controller.click((900, 300), rect)
    assert [entry["gesture"] for entry in controller.history] == ["drag", "click"]


def test_safety_min_interval_blocks():
    envelope = SafetyEnvelope(SafetyConfig(min_action_interval=60.0))
    envelope.note_action()
    with pytest.raises(SafetyStop):
        envelope.check()


def test_safety_kill_switch_file(tmp_path: Path):
    stop_file = tmp_path / "STOP"
    stop_file.write_text("stop", encoding="utf-8")
    envelope = SafetyEnvelope(SafetyConfig(kill_switch_file=stop_file))
    with pytest.raises(SafetyStop):
        envelope.check()


def test_assist_mode_does_not_move_mouse(tmp_path: Path):
    client = tmp_path / "client"
    client.mkdir()
    (client / "GameState.json").write_text(__import__("json").dumps(build_game_state()), encoding="utf-8")
    mouse = MouseController(InputConfig(dry_run=True), rng=random.Random(0))
    agent = LiveAgent(
        GreedyAgent(),
        config=LiveConfig(mode=LiveMode.ASSIST, client_root=client, dry_run=True),
        safety=SafetyEnvelope(SafetyConfig(min_action_interval=0.0, think_time_range=(0.0, 0.0))),
        mouse=mouse,
    )
    current = agent.read_observation()
    assert current is not None
    _state, observation = current
    ack = agent.execute(Action.play(1, 1, "Hulk"), observation)
    assert ack.ok
    assert "assist" in ack.detail
    assert mouse.history == []
