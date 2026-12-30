import pytest

import snapbot.live.control as live_control
from snapbot.cards import default_registry
from snapbot.live.bepinex_backend import BridgeBattleState, BridgeError
from snapbot.live.control import (
    DirectActionExecutor,
    LIVE_MODES,
    LiveSourceUnavailable,
    LiveControlCenter,
    MatchmakingUnavailable,
    StopRequested,
    actions_from_observation,
    infer_board_events,
    observation_for_policy,
)
from snapbot.live.geometry import LiveLayout, Rect
from snapbot.live.observation import ActionRef, GameObservation, LivePhase
from snapbot.types import ActionType


class RecordingPointer:
    def __init__(self) -> None:
        self.history = []

    def drag(self, start, end, rect) -> None:
        self.history.append(("drag", start, end))

    def click(self, point, rect) -> None:
        self.history.append(("click", point))


class EndTurnPolicy:
    def act(self, observation, legal_actions):
        return next(
            (
                action
                for action in legal_actions
                if action.type is ActionType.END_TURN
            ),
            legal_actions[0],
        )


def _observation() -> GameObservation:
    return GameObservation(
        "snapshot",
        1,
        LivePhase.IN_MATCH,
        turn=3,
        energy=2,
        hand=[
            {
                "slot": 0,
                "def_id": "Hulk",
                "cost": 6,
                "entity_id": 10,
            },
            {
                "slot": 1,
                "def_id": "MistyKnight",
                "cost": 1,
                "entity_id": 11,
            },
        ],
        board=[
            [[], [], []],
            [[], [], []],
        ],
        locations=[
            {"def_id": "Ruins"},
            {"def_id": "Wakanda"},
            {"def_id": "Nexus"},
        ],
        legal_actions=[
            ActionRef(
                "play:1:2",
                "play",
                card_slot=1,
                card_def_id="MistyKnight",
                lane=2,
            ),
            ActionRef("end_turn", "end_turn"),
        ],
    )


def test_mode_menu_exposes_ai_test_mode() -> None:
    assert any(mode.key == "ai-test" for mode in LIVE_MODES)
    assert all(mode.ai_only for mode in LIVE_MODES)


def test_mode_menu_exposes_home_ranked_battle() -> None:
    ranked = next(mode for mode in LIVE_MODES if mode.key == "ranked")

    assert ranked.navigation == "ranked"
    assert ranked.accepts_league("RankedIntermediate")
    assert ranked.accepts_league("RankedAdvanced")
    assert not ranked.accepts_league("ConquestProvingGrounds")


def test_mode_menu_exposes_grand_arena() -> None:
    grand_arena = next(
        mode for mode in LIVE_MODES if mode.key == "grand-arena"
    )

    assert grand_arena.label == "大竞技场"
    assert grand_arena.navigation == "grand-arena"
    assert grand_arena.accepts_league("ChampionArena")
    assert grand_arena.accepts_league("ChampionArena_Dec26_BlackPanther")
    assert not grand_arena.accepts_league("RankedIntermediate")


def test_mode_menu_exposes_named_conquest_ticket_tiers() -> None:
    by_key = {mode.key: mode for mode in LIVE_MODES}

    assert {
        key: by_key[key].label
        for key in (
            "ranked",
            "ai-test",
            "conquest-silver",
            "conquest-gold",
            "conquest-infinite",
        )
    } == {
        "ranked": "天梯",
        "ai-test": "试炼之地",
        "conquest-silver": "白银场",
        "conquest-gold": "黄金场",
        "conquest-infinite": "无限场",
    }
    assert by_key["ai-test"].conquest_tier == 0
    assert by_key["conquest-silver"].conquest_tier == 1
    assert by_key["conquest-gold"].conquest_tier == 2
    assert by_key["conquest-infinite"].conquest_tier == 3
    assert by_key["conquest-silver"].league_def_id == "ConquestSilver"
    assert by_key["conquest-gold"].league_def_id == "ConquestGold"
    assert by_key["conquest-infinite"].league_def_id == "ConquestInfinity"


def test_trial_mode_forces_snap_at_the_start_of_every_match() -> None:
    class Source:
        def observe(self):
            return GameObservation(
                "ended",
                2,
                LivePhase.MATCH_ENDED,
            )

    class Executor:
        def __init__(self) -> None:
            self.actions = []

        def execute(self, action, _observation):
            self.actions.append(action)
            return "clicked snap"

    trial = next(mode for mode in LIVE_MODES if mode.key == "ai-test")
    center = LiveControlCenter(
        source=Source(),
        bridge=object(),
        policy=None,
        poll_interval=0,
        sleep=lambda _seconds: None,
    )
    center._target_mode = trial
    executor = Executor()
    center.executor = executor

    for match_index in range(2):
        center.begin_match()
        session = center.play_until_end(
            GameObservation(
                "match",
                match_index + 1,
                LivePhase.IN_MATCH,
                turn=1,
                energy=0,
            ),
            max_decisions=2,
        )

        assert session["ok"]
        assert session["log"][0]["forced"] is True
        assert session["log"][0]["decision_trace"]["rule"] == (
            "trial_opening_snap"
        )

    assert [action.type for action in executor.actions] == [
        ActionType.SNAP,
        ActionType.SNAP,
    ]


def test_clan_bounty_policy_snap_is_forced_once_per_match() -> None:
    class Source:
        def observe(self):
            return GameObservation(
                "ended",
                2,
                LivePhase.MATCH_ENDED,
            )

    class Executor:
        def __init__(self) -> None:
            self.actions = []

        def execute(self, action, _observation):
            self.actions.append(action)
            return "clicked snap"

    class Policy:
        wants_snap = True

        def __init__(self) -> None:
            self.marked = 0

        def act(self, _observation, legal):
            return legal[-1]

        def begin_match(self) -> None:
            self.wants_snap = True

        def mark_snap_issued(self) -> None:
            self.marked += 1
            self.wants_snap = False

    policy = Policy()
    ranked = next(mode for mode in LIVE_MODES if mode.key == "ranked")
    center = LiveControlCenter(
        source=Source(),
        bridge=object(),
        policy=policy,
        poll_interval=0,
        sleep=lambda _seconds: None,
    )
    center._target_mode = ranked
    executor = Executor()
    center.executor = executor
    center.begin_match()

    session = center.play_until_end(
        GameObservation(
            "match",
            2,
            LivePhase.IN_MATCH,
            turn=1,
            energy=0,
        ),
        max_decisions=2,
    )

    assert session["ok"]
    assert session["log"][0]["decision_trace"]["rule"] == "clan_bounty_snap"
    assert [action.type for action in executor.actions] == [ActionType.SNAP]
    assert policy.marked == 1


@pytest.mark.parametrize(
    "mode_key",
    [
        "ranked",
        "conquest-silver",
        "conquest-gold",
        "conquest-infinite",
    ],
)
def test_non_trial_mode_does_not_force_snap(mode_key: str) -> None:
    class Source:
        def observe(self):
            return GameObservation(
                "ended",
                2,
                LivePhase.MATCH_ENDED,
            )

    class Executor:
        def __init__(self) -> None:
            self.actions = []

        def execute(self, action, _observation):
            self.actions.append(action)
            return "submitted end turn"

    mode = next(mode for mode in LIVE_MODES if mode.key == mode_key)
    center = LiveControlCenter(
        source=Source(),
        bridge=object(),
        policy=EndTurnPolicy(),
        poll_interval=0,
        sleep=lambda _seconds: None,
    )
    center._target_mode = mode
    executor = Executor()
    center.executor = executor

    center.play_until_end(
        GameObservation(
            "match",
            1,
            LivePhase.IN_MATCH,
            turn=1,
            energy=1,
            legal_actions=[ActionRef("end_turn", "end_turn")],
        ),
        max_decisions=2,
    )

    assert ActionType.SNAP not in {
        action.type for action in executor.actions
    }


def test_bridge_control_starts_home_ranked_battle() -> None:
    class RankedBridge:
        def __init__(self) -> None:
            self.stage = 0
            self.clicks = []

        def ui(self):
            if self.stage == 0:
                return [
                    {
                        "instance_id": 10,
                        "path": "Canvas-Navigator/Button_Play",
                        "label": "对战",
                        "interactable": True,
                    }
                ]
            if self.stage == 1:
                return [
                    {
                        "instance_id": 20,
                        "path": (
                            "PlayScreen/MainCanvas/SafeArea Bottom/"
                            "PlayScreen_Bottom/btn_start"
                        ),
                        "label": "开战",
                        "interactable": True,
                    }
                ]
            if self.stage == 2:
                return [
                    {
                        "instance_id": 21,
                        "path": (
                            "ConfirmDeckDialog(Clone)/Contents/"
                            "MessageAnchor/ButtonContainer/"
                            "BasicButton(Clone)"
                        ),
                        "label": "确认",
                        "interactable": True,
                    }
                ]
            return []

        def click(self, instance_id):
            self.clicks.append(instance_id)
            if instance_id == 20:
                self.stage = 2

        def click_path(self, fragment):
            self.clicks.append(fragment)
            if "ConfirmDeckDialog" in fragment:
                self.stage = 3

        def click_matching(self, fragment):
            self.clicks.append(fragment)
            if fragment == "Button_Play":
                self.stage = 1

        def battle(self):
            return BridgeBattleState(
                1,
                1,
                False,
                1,
                "RankedIntermediate",
                [],
                [],
            )

    class Source:
        def __init__(self) -> None:
            self.items = [
                GameObservation("menu", 1, LivePhase.MENU),
                GameObservation("menu", 2, LivePhase.MENU),
                GameObservation("match", 3, LivePhase.IN_MATCH),
            ]

        def observe(self):
            return self.items.pop(0)

    bridge = RankedBridge()
    center = LiveControlCenter(
        source=Source(),
        bridge=bridge,
        policy=None,
        poll_interval=0,
        sleep=lambda _seconds: None,
    )
    ranked = next(mode for mode in LIVE_MODES if mode.key == "ranked")

    observation = center.start_mode(ranked)

    assert observation.phase == LivePhase.IN_MATCH
    assert bridge.clicks[0] == "Button_Play"
    assert bridge.clicks[1] == 20
    assert any(
        "ConfirmDeckDialog" in click
        for click in bridge.clicks
        if isinstance(click, str)
    )


def test_bridge_control_confirms_infinity_conquest_final_battle() -> None:
    confirm_deck_path = (
        "Canvas-Dialogs/DialogPanel/WidgetContainer(Clone)/"
        "ConfirmDeckDialog(Clone)/Contents/MessageAnchor/"
        "ButtonContainer/BasicButton(Clone)"
    )
    final_battle_root = (
        "Canvas-Dialogs/DialogPanel/WidgetContainer(Clone)/"
        "FinalBattleDialog(Clone)/Contents/MessageAnchor/ButtonContainer/"
    )

    class FinalBattleBridge:
        def __init__(self) -> None:
            self.stage = 0
            self.clicks = []

        def ui(self):
            if self.stage == 0:
                return [
                    {
                        "instance_id": 10,
                        "path": (
                            "ConquestMode/Root/container_Bottom/"
                            "PlayConquest/btn_start"
                        ),
                        "label": "Play",
                        "interactable": True,
                    }
                ]
            if self.stage == 1:
                return [
                    {
                        "instance_id": 20,
                        "path": confirm_deck_path,
                        "label": "Confirm",
                        "interactable": True,
                    }
                ]
            if self.stage == 2:
                return [
                    {
                        "instance_id": 31,
                        "path": final_battle_root
                        + "BasicButton_Red(Clone)",
                        "label": "Not Ready",
                        "interactable": True,
                    },
                    {
                        "instance_id": 30,
                        "path": final_battle_root + "BasicButton(Clone)",
                        "label": "Enter",
                        "interactable": True,
                    },
                ]
            return []

        def click_matching(self, fragment):
            self.clicks.append(fragment)
            if fragment == "PlayConquest/btn_start":
                self.stage = 1

        def click_path(self, fragment):
            self.clicks.append(fragment)
            if "ConfirmDeckDialog" in fragment:
                self.stage = 2

        def click(self, instance_id):
            self.clicks.append(instance_id)
            if instance_id == 30:
                self.stage = 3

        def inspect(self):
            return {"controller": self.stage == 3}

        def battle(self):
            return BridgeBattleState(
                1,
                1,
                False,
                1,
                "ConquestInfinity",
                [],
                [],
            )

    class Source:
        def __init__(self, bridge) -> None:
            self.bridge = bridge

        def observe(self):
            if self.bridge.stage == 3:
                return _observation()
            return GameObservation("menu", 1, LivePhase.MENU)

    bridge = FinalBattleBridge()
    center = LiveControlCenter(
        source=Source(bridge),
        bridge=bridge,
        policy=None,
        poll_interval=0,
        sleep=lambda _seconds: None,
    )
    infinite = next(
        mode for mode in LIVE_MODES if mode.key == "conquest-infinite"
    )

    observation = center.start_mode(infinite)

    assert observation.phase == LivePhase.IN_MATCH
    assert bridge.clicks == [
        "PlayConquest/btn_start",
        (
            "ConfirmDeckDialog(Clone)/Contents/MessageAnchor/"
            "ButtonContainer/BasicButton(Clone)"
        ),
        30,
    ]


def test_bridge_control_starts_grand_arena_from_game_modes() -> None:
    class GrandArenaBridge:
        def __init__(self) -> None:
            self.stage = 0
            self.clicks = []

        def ui(self):
            if self.stage == 0:
                return [
                    {
                        "instance_id": 10,
                        "path": "Canvas-Navigator/Button_GameModes",
                        "label": "Game Modes",
                        "interactable": True,
                    }
                ]
            if self.stage == 1:
                return [
                    {
                        "instance_id": 20,
                        "path": (
                            "GameModeScreen/ModesScrollView/Root/Content/"
                            "ChampionArena_GameModeButtonRoot(Clone)"
                        ),
                        "label": "Grand Arena",
                        "interactable": True,
                    }
                ]
            if self.stage == 2:
                return [
                    {
                        "instance_id": 21,
                        "path": (
                            "GameModeScreen/ChampionArenaModeView(Clone)/"
                            "Root/container_PlayMatchPanelAnchor/"
                            "container_matchStart/btn_start"
                        ),
                        "label": "Play",
                        "interactable": True,
                    }
                ]
            return []

        def click(self, instance_id):
            self.clicks.append(instance_id)
            if instance_id == 21:
                self.stage = 3

        def click_matching(self, fragment):
            self.clicks.append(fragment)
            if fragment == "Button_GameModes":
                self.stage = 1
            elif "ChampionArena_GameModeButtonRoot" in fragment:
                self.stage = 2

        def battle(self):
            return BridgeBattleState(
                1,
                1,
                False,
                1,
                "ChampionArena_Dec26_BlackPanther",
                [],
                [],
            )

    class Source:
        def __init__(self) -> None:
            self.items = [
                GameObservation("menu", 1, LivePhase.MENU),
                GameObservation("match", 2, LivePhase.IN_MATCH),
            ]

        def observe(self):
            return self.items.pop(0)

    bridge = GrandArenaBridge()
    center = LiveControlCenter(
        source=Source(),
        bridge=bridge,
        policy=None,
        poll_interval=0,
        sleep=lambda _seconds: None,
    )
    grand_arena = next(
        mode for mode in LIVE_MODES if mode.key == "grand-arena"
    )

    observation = center.start_mode(grand_arena)

    assert observation.phase == LivePhase.IN_MATCH
    assert bridge.clicks == [
        "Button_GameModes",
        "ChampionArena_GameModeButtonRoot",
        21,
    ]


def test_observation_conversion_preserves_hand_and_locations() -> None:
    observation = _observation()
    observation.special_state = {
        "nico": {"source_eid": 7, "spell": 4},
        "thanos": {"quickdraw": True, "loaded_shots": ["TimeShot"]},
    }

    converted = observation_for_policy(
        observation,
        registry=default_registry(),
    )
    actions = actions_from_observation(observation)

    assert [card["def_id"] for card in converted["hand"]] == [
        "Hulk",
        "MistyKnight",
    ]
    assert converted["locations"][1]["def_id"] == "Wakanda"
    assert converted["special_state"]["nico"]["spell"] == 4
    assert converted["special_state"]["thanos"]["loaded_shots"] == [
        "TimeShot"
    ]
    assert [action.type for action in actions] == [
        ActionType.PLAY,
        ActionType.END_TURN,
    ]


def test_observation_conversion_preserves_turn_start_lane_counts() -> None:
    converted = observation_for_policy(
        _observation(),
        registry=default_registry(),
        turn_start_lane_counts=[[1, 0, 0], [4, 2, 0]],
    )

    assert converted["turn_start_lane_counts"] == [
        [1, 0, 0],
        [4, 2, 0],
    ]
    assert converted["locations"][0]["first_fill_available"] is False
    assert converted["locations"][1]["first_fill_available"] is True


def test_control_center_passes_turn_start_lane_counts_to_policy() -> None:
    before = _observation()
    before.locations[0] = {
        "def_id": "Raft",
        "player1_power": 6,
        "player2_power": 48,
    }
    before.board = [
        [[{"def_id": "MistyKnight", "power": 2}] * 3, [], []],
        [[{"def_id": "Hulk", "power": 12}] * 4, [], []],
    ]

    class Source:
        def observe(self):
            return GameObservation("ended", 2, LivePhase.MATCH_ENDED)

    class CapturingPolicy:
        observation = None

        def act(self, observation, legal_actions):
            self.observation = observation
            return next(
                action
                for action in legal_actions
                if action.type is ActionType.PLAY
            )

    policy = CapturingPolicy()
    center = LiveControlCenter(
        source=Source(),
        pointer=RecordingPointer(),
        bridge=object(),
        policy=policy,
        window=lambda: Rect(0, 0, 1000, 800),
        sleep=lambda _seconds: None,
    )

    result = center.play_until_end(before, max_decisions=2)

    assert result["ok"] is True
    assert policy.observation["turn_start_lane_counts"] == [
        [3, 0, 0],
        [4, 0, 0],
    ]
    assert policy.observation["locations"][0]["first_fill_available"] is False


def test_play_until_end_stops_from_control_file(tmp_path) -> None:
    class NeverCalledPolicy:
        def act(self, _observation, _legal_actions):
            raise AssertionError("policy must not run after stop is requested")

    stop_file = tmp_path / "STOP"
    stop_file.write_text("stop", encoding="utf-8")
    center = LiveControlCenter(
        source=object(),
        bridge=object(),
        policy=NeverCalledPolicy(),
        poll_interval=0,
        stop_file=stop_file,
    )

    result = center.play_until_end(_observation(), max_decisions=20)

    assert result["ok"] is False
    assert result["reason"] == "stop_requested"
    assert result["decisions"] == 0


def test_wait_for_in_match_does_not_restart_after_stop(tmp_path) -> None:
    class Bridge:
        def __init__(self) -> None:
            self.clicks = []

        def ui(self):
            return [
                {
                    "instance_id": 20,
                    "path": (
                        "PlayScreen/MainCanvas/SafeArea Bottom/"
                        "PlayScreen_Bottom/btn_start"
                    ),
                    "label": "开战",
                    "interactable": True,
                }
            ]

        def click(self, instance_id):
            self.clicks.append(instance_id)

    stop_file = tmp_path / "STOP"
    stop_file.write_text("stop", encoding="utf-8")
    bridge = Bridge()
    center = LiveControlCenter(
        source=type("Source", (), {"observe": lambda self: None})(),
        bridge=bridge,
        policy=object(),
        poll_interval=0,
        stop_file=stop_file,
        sleep=lambda _seconds: None,
    )

    with pytest.raises(StopRequested):
        center.wait_for_in_match(LIVE_MODES[1], timeout=10.0)

    assert bridge.clicks == []


def test_pause_file_blocks_until_resumed_or_stopped(tmp_path) -> None:
    pause_file = tmp_path / "PAUSE"
    stop_file = tmp_path / "STOP"
    pause_file.write_text("pause", encoding="utf-8")
    sleeps = []

    def sleep(_seconds: float) -> None:
        sleeps.append(True)
        if len(sleeps) == 1:
            pause_file.unlink()
        elif len(sleeps) == 2:
            pause_file.write_text("pause", encoding="utf-8")
        elif len(sleeps) == 3:
            stop_file.write_text("stop", encoding="utf-8")

    center = LiveControlCenter(
        source=object(),
        bridge=object(),
        policy=object(),
        poll_interval=0,
        stop_file=stop_file,
        pause_file=pause_file,
        sleep=sleep,
    )

    assert center._wait_for_control() is None
    pause_file.write_text("pause", encoding="utf-8")
    assert center._wait_for_control() == "stop_requested"
    assert len(sleeps) == 3


def test_wait_for_turn_change_exits_on_stop_file(tmp_path) -> None:
    class Source:
        def __init__(self):
            self.calls = 0

        def observe(self):
            self.calls += 1
            return _observation()

    stop_file = tmp_path / "STOP"
    stop_file.write_text("stop", encoding="utf-8")
    source = Source()
    center = LiveControlCenter(
        source=source,
        bridge=object(),
        policy=object(),
        poll_interval=0,
        stop_file=stop_file,
    )

    assert center.wait_for_turn_change(3, timeout=10) is None
    assert source.calls == 0


def test_turn_transition_timeout_allows_slow_conquest_resolution() -> None:
    assert live_control.TURN_TRANSITION_TIMEOUT >= 180.0


def test_wait_for_turn_change_retries_ignored_end_turn() -> None:
    class Source:
        def __init__(self):
            self.calls = 0
            self.turn = 3

        def observe(self):
            self.calls += 1
            if self.calls >= 3:
                self.turn = 4
            observation = _observation()
            observation.turn = self.turn
            return observation

    class Executor:
        def __init__(self):
            self.calls = []
            self.source = None

        def execute(self, action, _observation):
            self.calls.append(action)
            if len(self.calls) == 1:
                self.source.calls = 2
            return "clicked end turn"

    source = Source()
    executor = Executor()
    executor.source = source

    class Bridge:
        def ui(self):
            return [
                {
                    "instance_id": 90,
                    "path": (
                        "GameView/GameCanvases/GameCanvas/GameUI/"
                        "BottomHudContainer/EndTurnButton/"
                        "Root/Button/EndTurnSDButton"
                    ),
                    "label": "End Turn",
                    "interactable": True,
                }
            ]

    center = LiveControlCenter(
        source=source,
        bridge=Bridge(),
        policy=object(),
        poll_interval=0,
        sleep=lambda _seconds: None,
    )
    center.executor = executor

    observation = center.wait_for_turn_change(
        3,
        timeout=10,
        retry_end_turn=True,
        retry_interval=0,
    )

    assert observation is not None
    assert observation.turn == 4
    assert [action.type for action in executor.calls] == [
        ActionType.END_TURN
    ]


def test_wait_for_turn_change_does_not_retry_while_playing_label() -> None:
    class Source:
        def observe(self):
            return _observation()

    class Bridge:
        def ui(self):
            return [
                {
                    "instance_id": 90,
                    "path": (
                        "GameView/GameCanvases/GameCanvas/GameUI/"
                        "BottomHudContainer/EndTurnButton/"
                        "Root/Button/EndTurnSDButton"
                    ),
                    "label": "Playing...",
                    "interactable": True,
                }
            ]

    class Executor:
        def __init__(self):
            self.calls = []

        def execute(self, action, _observation):
            self.calls.append(action)
            return "clicked end turn"

    executor = Executor()
    center = LiveControlCenter(
        source=Source(),
        bridge=Bridge(),
        policy=object(),
        poll_interval=0,
        sleep=lambda _seconds: None,
    )
    center.executor = executor

    observation = center.wait_for_turn_change(
        3,
        timeout=0.01,
        retry_end_turn=True,
        retry_interval=0,
    )

    assert observation is None
    assert executor.calls == []


def test_wait_for_turn_change_does_not_retry_pending_end_turn() -> None:
    class Source:
        def __init__(self):
            self.calls = 0

        def observe(self):
            self.calls += 1
            observation = _observation()
            observation.turn = 3 if self.calls == 1 else 4
            observation.visible_warnings = (
                ["end_turn_pending"] if self.calls == 1 else []
            )
            return observation

    class Executor:
        def __init__(self):
            self.calls = []

        def execute(self, action, _observation):
            self.calls.append(action)
            return "clicked end turn"

    executor = Executor()
    center = LiveControlCenter(
        source=Source(),
        bridge=object(),
        policy=object(),
        poll_interval=0,
        sleep=lambda _seconds: None,
    )
    center.executor = executor

    observation = center.wait_for_turn_change(
        3,
        timeout=10,
        retry_end_turn=True,
        retry_interval=0,
    )

    assert observation is not None
    assert observation.turn == 4
    assert executor.calls == []


def test_control_center_clicks_undo_end_turn() -> None:
    class Bridge:
        def __init__(self):
            self.clicks = []

        def ui(self):
            return [
                {
                    "instance_id": 81,
                    "path": (
                        "GameView/GameCanvases/GameCanvas/GameUI/"
                        "BottomHudContainer/EndTurnButton/Root/"
                        "Button/EndTurnSDButton"
                    ),
                    "label": "Undo End Turn",
                    "interactable": True,
                }
            ]

        def click(self, instance_id):
            self.clicks.append(instance_id)

    bridge = Bridge()
    center = LiveControlCenter(
        source=object(),
        bridge=bridge,
        policy=object(),
        poll_interval=0,
        sleep=lambda _seconds: None,
    )

    assert center._undo_end_turn()
    assert bridge.clicks == [81]


def test_control_center_dismisses_never_seen_overlay() -> None:
    class Bridge:
        def __init__(self):
            self.clicks = []

        def ui(self):
            return [
                {
                    "instance_id": 91,
                    "path": "CardRevealOverlay/Root",
                    "label": "NEVER SEEN BEFORE!",
                    "interactable": True,
                }
            ]

        def click(self, instance_id):
            self.clicks.append(instance_id)

    bridge = Bridge()
    center = LiveControlCenter(
        source=object(),
        bridge=bridge,
        policy=object(),
        poll_interval=0,
        sleep=lambda _seconds: None,
    )

    assert center._dismiss_blocking_overlay()
    assert bridge.clicks == [91]


def test_control_center_dismisses_connection_status_error() -> None:
    class Bridge:
        def __init__(self):
            self.clicks = []

        def inspect(self):
            return {"controller": False}

        def battle(self):
            return BridgeBattleState(
                1,
                1,
                False,
                1,
                "ConquestSilver",
                [],
                [],
            )

        def ui(self):
            return [
                {
                    "instance_id": 93,
                    "path": (
                        "GameView/GameCanvases/ConnectionStatusCanvas/"
                        "ConnectionBackground/BackButtonGroup/"
                        "Footer_BackButton/btn_hex_red"
                    ),
                    "label": "PLAY",
                    "interactable": True,
                },
                {
                    "instance_id": 94,
                    "path": (
                        "PlayScreen/MainCanvas/SafeArea Bottom/"
                        "PlayScreen_Bottom/btn_start"
                    ),
                    "label": "Reconnect to Game",
                    "interactable": True,
                },
            ]

        def click(self, instance_id):
            self.clicks.append(instance_id)

    bridge = Bridge()
    center = LiveControlCenter(
        source=object(),
        bridge=bridge,
        policy=object(),
        poll_interval=0,
        sleep=lambda _seconds: None,
    )

    assert center._dismiss_blocking_overlay()
    assert bridge.clicks == [93]


def test_control_center_keeps_transient_connection_status_during_match() -> None:
    class Bridge:
        def __init__(self):
            self.clicks = []

        def inspect(self):
            return {"controller": True}

        def ui(self):
            return [
                {
                    "instance_id": 93,
                    "path": (
                        "GameView/GameCanvases/ConnectionStatusCanvas/"
                        "ConnectionBackground/BackButtonGroup/"
                        "Footer_BackButton/btn_hex_red"
                    ),
                    "label": "PLAY",
                    "interactable": True,
                },
                {
                    "instance_id": 94,
                    "path": (
                        "PlayScreen/MainCanvas/SafeArea Bottom/"
                        "PlayScreen_Bottom/btn_start"
                    ),
                    "label": "Reconnect to Game",
                    "interactable": True,
                },
            ]

        def click(self, instance_id):
            self.clicks.append(instance_id)

    bridge = Bridge()
    center = LiveControlCenter(
        source=object(),
        bridge=bridge,
        policy=object(),
        poll_interval=0,
        sleep=lambda _seconds: None,
    )

    assert not center._dismiss_blocking_overlay()
    assert bridge.clicks == []


def test_control_center_reconnects_interrupted_game() -> None:
    class Bridge:
        def __init__(self):
            self.clicks = []

        def ui(self):
            return [
                {
                    "instance_id": 94,
                    "path": (
                        "PlayScreen/MainCanvas/SafeArea Bottom/"
                        "PlayScreen_Bottom/btn_start"
                    ),
                    "label": "Reconnect to Game",
                    "interactable": True,
                }
            ]

        def click(self, instance_id):
            self.clicks.append(instance_id)

    bridge = Bridge()
    center = LiveControlCenter(
        source=object(),
        bridge=bridge,
        policy=object(),
        poll_interval=0,
        sleep=lambda _seconds: None,
    )

    assert center._dismiss_blocking_overlay()
    assert bridge.clicks == [94]


def test_control_center_retries_reconnect_after_stale_button() -> None:
    class Bridge:
        def __init__(self):
            self.ui_calls = 0
            self.clicks = []

        def ui(self):
            self.ui_calls += 1
            return [
                {
                    "instance_id": (
                        95 if self.ui_calls == 1 else 96
                    ),
                    "path": (
                        "PlayScreen/MainCanvas/SafeArea Bottom/"
                        "PlayScreen_Bottom/btn_start"
                    ),
                    "label": "Reconnect to Game",
                    "interactable": True,
                }
            ]

        def click(self, instance_id):
            self.clicks.append(instance_id)
            if instance_id == 95:
                raise BridgeError("button 95 not found")

    bridge = Bridge()
    center = LiveControlCenter(
        source=object(),
        bridge=bridge,
        policy=object(),
        poll_interval=0,
        sleep=lambda _seconds: None,
    )

    assert center._dismiss_blocking_overlay()
    assert bridge.clicks == [95, 96]


def test_control_center_uses_bridge_overlay_dismissal_first() -> None:
    class Bridge:
        def __init__(self):
            self.dismissed = 0
            self.ui_called = False

        def dismiss_overlays(self):
            self.dismissed += 1
            return True

        def ui(self):
            self.ui_called = True
            return []

    bridge = Bridge()
    center = LiveControlCenter(
        source=object(),
        bridge=bridge,
        policy=object(),
        poll_interval=0,
        sleep=lambda _seconds: None,
    )

    assert center._dismiss_blocking_overlay()
    assert bridge.dismissed == 1
    assert bridge.ui_called is False


def test_control_center_dismisses_new_card_background_close_button() -> None:
    class Bridge:
        def __init__(self):
            self.clicks = []

        def ui(self):
            return [
                {
                    "instance_id": 92,
                    "path": (
                        "GameView/GameCanvases/GameCanvas/"
                        "VfxDefaultNewCardEncountered(Clone)/"
                        "Root/BackgroundCloseButton"
                    ),
                    "label": "",
                    "interactable": True,
                }
            ]

        def click(self, instance_id):
            self.clicks.append(instance_id)

    bridge = Bridge()
    center = LiveControlCenter(
        source=object(),
        bridge=bridge,
        policy=object(),
        poll_interval=0,
        sleep=lambda _seconds: None,
    )

    assert center._dismiss_blocking_overlay()
    assert bridge.clicks == [92]


def test_inferred_events_distinguish_return_to_hand_from_destroy() -> None:
    before = GameObservation(
        "before",
        1,
        LivePhase.IN_MATCH,
        board=[
            [
                [
                    {
                        "entity_id": 77,
                        "def_id": "KittyPryde",
                        "power": 1,
                    }
                ],
                [],
                [],
            ],
            [[], [], []],
        ],
    )
    after = GameObservation(
        "after",
        2,
        LivePhase.IN_MATCH,
        hand=[
            {
                "entity_id": 77,
                "def_id": "KittyPryde",
                "power": 2,
            }
        ],
    )

    events = infer_board_events(before, after, owner=0)

    assert events == [
        {
            "event": "return_to_hand",
            "owner": 0,
            "eid": 77,
            "def_id": "KittyPryde",
            "location": 0,
            "power": 1,
            "turn": 0,
        }
    ]


def test_direct_executor_maps_play_to_touch_drag() -> None:
    observation = _observation()
    pointer = RecordingPointer()
    executor = DirectActionExecutor(
        pointer=pointer,
        layout=LiveLayout(),
        window=lambda: Rect(0, 0, 1000, 800),
    )

    result = executor.execute(actions_from_observation(observation)[0], observation)

    assert result.startswith("dragged")
    assert pointer.history[0][0] == "drag"


def test_control_center_executes_model_decision_until_match_end() -> None:
    before = _observation()
    after = GameObservation("after", 2, LivePhase.MATCH_ENDED)
    recorded = []

    class FirstPlayPolicy:
        def act(self, observation, legal_actions):
            return next(
                action
                for action in legal_actions
                if action.type is ActionType.PLAY
            )

    class Source:
        def __init__(self):
            self.observations = [after]

        def observe(self):
            return self.observations.pop(0) if self.observations else after

    pointer = RecordingPointer()
    center = LiveControlCenter(
        source=Source(),
        pointer=pointer,
        policy=FirstPlayPolicy(),
        window=lambda: Rect(0, 0, 1000, 800),
        sleep=lambda _seconds: None,
        on_decision=lambda observation, legal, action: recorded.append(
            (observation, legal, action)
        ),
    )

    result = center.play_until_end(before)

    assert result["ok"]
    assert result["decisions"] == 1
    assert pointer.history[0][0] == "drag"
    assert len(recorded) == 1
    assert recorded[0][2].card_def_id == "MistyKnight"


def test_control_center_allows_intentional_end_turn_with_affordable_play() -> None:
    before = _observation()
    after = GameObservation("after", 2, LivePhase.MATCH_ENDED)

    class Source:
        def observe(self):
            return after

    class RecordingExecutor:
        def __init__(self):
            self.actions = []

        def execute(self, action, observation):
            self.actions.append(action.type)
            return "submitted end turn"

    center = LiveControlCenter(
        source=Source(),
        pointer=RecordingPointer(),
        policy=EndTurnPolicy(),
        window=lambda: Rect(0, 0, 1000, 800),
        sleep=lambda _seconds: None,
    )
    center.executor = RecordingExecutor()

    result = center.play_until_end(before, max_decisions=2)

    assert result["ok"]
    assert center.executor.actions == [ActionType.END_TURN]


def test_control_center_submits_retreat_once_before_waiting_for_result() -> None:
    before = _observation()
    before.legal_actions = [ActionRef("retreat", "retreat")]
    same_match = GameObservation(
        "retreating",
        2,
        LivePhase.IN_MATCH,
        turn=before.turn,
        energy=before.energy,
        hand=before.hand,
        board=before.board,
        locations=before.locations,
        legal_actions=[ActionRef("retreat", "retreat")],
    )
    ended = GameObservation("ended", 3, LivePhase.MATCH_ENDED)

    class Source:
        def __init__(self):
            self.calls = 0

        def observe(self):
            self.calls += 1
            return same_match if self.calls == 1 else ended

    class RetreatPolicy:
        def act(self, _observation, legal_actions):
            return next(
                action
                for action in legal_actions
                if action.type is ActionType.RETREAT
            )

    class RetreatExecutor:
        def __init__(self):
            self.calls = 0

        def execute(self, action, _observation):
            assert action.type is ActionType.RETREAT
            self.calls += 1
            return "clicked retreat and confirmed"

    center = LiveControlCenter(
        source=Source(),
        bridge=object(),
        policy=RetreatPolicy(),
        window=lambda: Rect(0, 0, 1000, 800),
        sleep=lambda _seconds: None,
    )
    center.executor = RetreatExecutor()

    result = center.play_until_end(before, max_decisions=5)

    assert result["ok"] is True
    assert center.executor.calls == 1


def test_control_center_records_policy_decision_trace() -> None:
    before = _observation()
    after = GameObservation("after", 2, LivePhase.MATCH_ENDED)

    class Source:
        def observe(self):
            return after

    class TracedPolicy:
        def act(self, observation, legal_actions):
            action = next(
                action
                for action in legal_actions
                if action.type is ActionType.PLAY
            )
            self.last_decision_trace = {
                "raw_model_action": action.to_json(),
                "expert_action": action.to_json(),
                "strategy_action": action.to_json(),
                "guard_action": action.to_json(),
                "final_action": action.to_json(),
            }
            return action

    center = LiveControlCenter(
        source=Source(),
        pointer=RecordingPointer(),
        policy=TracedPolicy(),
        window=lambda: Rect(0, 0, 1000, 800),
        sleep=lambda _seconds: None,
    )

    result = center.play_until_end(before)

    trace = result["log"][0]["decision_trace"]
    assert trace["raw_model_action"]["card_def_id"] == "MistyKnight"
    assert trace["final_action"]["card_def_id"] == "MistyKnight"


def test_wait_for_match_advances_a_continue_result_screen(
    monkeypatch,
) -> None:
    class Source:
        def __init__(self):
            self.observations = [
                GameObservation(
                    "continue",
                    1,
                    LivePhase.MATCH_ENDED,
                ),
                _observation(),
            ]

        def observe(self):
            return (
                self.observations.pop(0)
                if self.observations
                else _observation()
            )

    class Bridge:
        def ui(self):
            return []

        def battle(self):
            return BridgeBattleState(
                turn=3,
                energy=2,
                finished=False,
                local_player=2,
                league_def_id="ConquestProvingGrounds",
                hand=[],
                locations=[],
            )

    advanced = []

    def advance(bridge, *, timeout, settle_grace, sleep):
        advanced.append((bridge, timeout))

    monkeypatch.setattr(
        "snapbot.live.bepinex_backend.advance_match_result",
        advance,
    )
    center = LiveControlCenter(
        source=Source(),
        bridge=Bridge(),
        policy=EndTurnPolicy(),
        sleep=lambda _seconds: None,
    )

    observation = center.wait_for_in_match(
        LIVE_MODES[0],
        timeout=1.0,
    )

    assert observation.phase == LivePhase.IN_MATCH
    assert len(advanced) == 1


def test_control_center_reports_when_snap_disappears_mid_match() -> None:
    before = _observation()

    class MissingSource:
        def observe(self):
            return None

    center = LiveControlCenter(
        source=MissingSource(),
        pointer=RecordingPointer(),
        policy=EndTurnPolicy(),
        window=lambda: Rect(0, 0, 1000, 800),
        sleep=lambda _seconds: None,
    )

    with pytest.raises(LiveSourceUnavailable):
        center.play_until_end(before)


@pytest.mark.parametrize(
    ("location_id", "expected_turns"),
    [
        ("Limbo", 7),
        ("Tva", 4),
        ("Sandcastle", 5),
    ],
)
def test_policy_observation_reports_effective_final_turn(
    location_id: str,
    expected_turns: int,
) -> None:
    observation = GameObservation(
        location_id,
        1,
        LivePhase.IN_MATCH,
        turn=4,
        energy=4,
        hand=[],
        board=[[[], [], []], [[], [], []]],
        locations=[
            {"def_id": "Knowhere", "entity_id": 15},
            {"def_id": location_id, "entity_id": 16},
            {"def_id": "KunLun", "entity_id": 17},
        ],
        legal_actions=[ActionRef("end_turn", "end_turn")],
    )

    policy_observation = observation_for_policy(
        observation,
        registry=default_registry(),
    )

    assert policy_observation["total_turns"] == expected_turns


def test_early_location_end_overrides_limbo_extra_turn() -> None:
    observation = GameObservation(
        "sandcastle-limbo",
        1,
        LivePhase.IN_MATCH,
        turn=5,
        energy=5,
        hand=[],
        board=[[[], [], []], [[], [], []]],
        locations=[
            {"def_id": "Sandcastle", "entity_id": 15},
            {"def_id": "Limbo", "entity_id": 16},
            {"def_id": "Limbo", "entity_id": 17},
        ],
        legal_actions=[ActionRef("end_turn", "end_turn")],
    )

    policy_observation = observation_for_policy(
        observation,
        registry=default_registry(),
    )

    assert policy_observation["total_turns"] == 5


def test_control_center_waits_for_settlement_after_no_legal_actions() -> None:
    before = GameObservation(
        "empty",
        1,
        LivePhase.IN_MATCH,
        turn=1,
        energy=1,
        hand=[
            {
                "slot": 0,
                "def_id": "Hulk",
                "cost": 6,
                "entity_id": 10,
            }
        ],
        board=[[[], [], []], [[], [], []]],
        locations=[{"def_id": "Ruins"}, {"def_id": "Wakanda"}, {"def_id": "Nexus"}],
        legal_actions=[],
    )

    class EmptyThenEndedSource:
        def __init__(self):
            self.calls = 0

        def observe(self):
            self.calls += 1
            if self.calls >= 45:
                return GameObservation(
                    "ended",
                    self.calls,
                    LivePhase.MATCH_ENDED,
                )
            return GameObservation(
                f"empty-{self.calls}",
                self.calls,
                LivePhase.IN_MATCH,
                turn=1,
                energy=1,
                hand=before.hand,
                board=before.board,
                locations=before.locations,
                legal_actions=[],
            )

    class NeverCalledPolicy:
        def act(self, observation, legal_actions):
            raise AssertionError("policy should not run without legal actions")

    source = EmptyThenEndedSource()
    center = LiveControlCenter(
        source=source,
        pointer=RecordingPointer(),
        policy=NeverCalledPolicy(),
        window=lambda: Rect(0, 0, 1000, 800),
        sleep=lambda _seconds: None,
    )

    result = center.play_until_end(before, max_decisions=10)

    assert result["ok"] is True
    assert result["reason"] == "match ended"
    assert source.calls >= 45


def test_control_center_uses_finished_bridge_when_observation_stalls() -> None:
    stalled = GameObservation(
        "stalled",
        1,
        LivePhase.IN_MATCH,
        turn=1,
        energy=1,
        hand=[
            {
                "slot": 0,
                "def_id": "SquirrelGirl",
                "cost": 1,
                "entity_id": 39,
            }
        ],
        board=[[[], [], []], [[], [], []]],
        locations=[
            {"def_id": "Superflow"},
            {"def_id": "KamarTaj"},
            {"def_id": "AstralPlane"},
        ],
        legal_actions=[],
    )

    class StalledSource:
        def observe(self):
            return stalled

    class FinishedBridge:
        def battle(self):
            return BridgeBattleState(
                turn=3,
                energy=0,
                finished=True,
                local_player=8,
                league_def_id="Ranked",
                hand=[],
                locations=[
                    {
                        "player1_power": 4,
                        "player2_power": 4,
                    }
                ],
                winner_entity_id=8,
                cube_value=2,
            )

    center = LiveControlCenter(
        source=StalledSource(),
        pointer=RecordingPointer(),
        bridge=FinishedBridge(),
        policy=EndTurnPolicy(),
        window=lambda: Rect(0, 0, 1000, 800),
        sleep=lambda _seconds: None,
    )

    result = center.play_until_end(stalled, max_decisions=10)

    assert result["ok"] is True
    assert result["reason"] == "match ended"
    assert result["winner"] == 0
    assert result["cubes"] == 2


def test_control_center_does_not_infer_winner_from_power_without_entity() -> None:
    class FinishedBridge:
        def battle(self):
            return BridgeBattleState(
                turn=5,
                energy=0,
                finished=True,
                local_player=8,
                league_def_id="ConquestProvingGrounds",
                hand=[],
                locations=[
                    {"player1_power": 1, "player2_power": 12},
                    {"player1_power": 2, "player2_power": 10},
                    {"player1_power": 8, "player2_power": 3},
                ],
                winner_entity_id=0,
                cube_value=2,
            )

    center = type("Center", (), {"bridge": FinishedBridge()})()

    assert LiveControlCenter._finished_bridge_result(center) is None


def test_end_turn_finishing_match_uses_finished_bridge_result(
    monkeypatch,
) -> None:
    observation = _observation()

    class EndsAfterEndTurnSource:
        def __init__(self):
            self.calls = 0

        def observe(self):
            self.calls += 1
            if self.calls == 1:
                return observation
            return None

    class FinishedBridge:
        def end_turn(self):
            return "end turn submitted"

        def battle(self):
            return BridgeBattleState(
                turn=6,
                energy=0,
                finished=True,
                local_player=8,
                league_def_id="Ranked",
                hand=[],
                locations=[
                    {
                        "player1_power": 8,
                        "player2_power": 4,
                    }
                ],
                winner_entity_id=8,
                cube_value=2,
            )

    monkeypatch.setattr(
        live_control,
        "TURN_TRANSITION_TIMEOUT",
        0.0,
    )
    center = LiveControlCenter(
        source=EndsAfterEndTurnSource(),
        pointer=RecordingPointer(),
        bridge=FinishedBridge(),
        policy=EndTurnPolicy(),
        window=lambda: Rect(0, 0, 1000, 800),
        sleep=lambda _seconds: None,
    )

    result = center.play_until_end(observation, max_decisions=2)

    assert result["ok"] is True
    assert result["reason"] == "match ended"
    assert result["winner"] == 0
    assert result["cubes"] == 2


def test_control_center_retries_rejected_play_without_ending_turn() -> None:
    before = GameObservation(
        "before",
        1,
        LivePhase.IN_MATCH,
        turn=3,
        energy=2,
        hand=[
            {
                "slot": 0,
                "def_id": "MistyKnight",
                "cost": 1,
                "entity_id": 10,
            }
        ],
        board=[[[], [], []], [[], [], []]],
        locations=[{"def_id": "Ruins"}, {"def_id": "Wakanda"}, {"def_id": "Nexus"}],
        legal_actions=[
            ActionRef(
                "play:0:0",
                "play",
                card_slot=0,
                card_def_id="MistyKnight",
                lane=0,
            ),
            ActionRef("end_turn", "end_turn"),
        ],
    )
    unchanged = GameObservation(
        "unchanged",
        2,
        LivePhase.IN_MATCH,
        turn=before.turn,
        energy=before.energy,
        hand=before.hand,
        board=before.board,
        locations=before.locations,
        legal_actions=before.legal_actions,
    )

    class Source:
        def __init__(self):
            self.items = [
                unchanged,
                GameObservation("ended", 3, LivePhase.MATCH_ENDED),
            ]

        def observe(self):
            return self.items.pop(0) if self.items else GameObservation(
                "ended",
                3,
                LivePhase.MATCH_ENDED,
            )

    class RejectingExecutor:
        def __init__(self):
            self.actions = []

        def execute(self, action, observation):
            self.actions.append(action.type)
            if action.type is ActionType.PLAY:
                return "action rejected: StageCard rejected"
            return "submitted end turn: end turn submitted"

    class PlayThenEndTurnPolicy:
        def __init__(self):
            self.calls = []

        def act(self, observation, legal_actions):
            self.calls.append(legal_actions)
            if not any(
                action.type is ActionType.PLAY for action in legal_actions
            ):
                return next(
                    action
                    for action in legal_actions
                    if action.type is ActionType.END_TURN
                )
            return next(
                action
                for action in legal_actions
                if action.type is ActionType.PLAY
            )

    policy = PlayThenEndTurnPolicy()
    executor = RejectingExecutor()
    center = LiveControlCenter(
        source=Source(),
        pointer=RecordingPointer(),
        policy=policy,
        window=lambda: Rect(0, 0, 1000, 800),
        sleep=lambda _seconds: None,
    )
    center.executor = executor

    result = center.play_until_end(before, max_decisions=10)

    assert result["ok"]
    assert executor.actions == [ActionType.PLAY, ActionType.END_TURN]
    assert len(policy.calls) >= 1
    event = result["log"][0]
    assert event["attempt_id"] == 1
    assert event["accepted"] is False
    assert event["failure_reason"] == "StageCard rejected"
    assert event["state_advanced"] is True


def test_control_center_recovers_when_observation_has_no_actions(
    monkeypatch,
) -> None:
    import snapbot.live.control as control_module

    monkeypatch.setattr(
        control_module,
        "EMPTY_TURN_RECOVERY_SECONDS",
        0.0,
    )

    class Source:
        def observe(self):
            return GameObservation(
                "ended",
                2,
                LivePhase.MATCH_ENDED,
            )

    class Executor:
        def __init__(self):
            self.actions = []

        def execute(self, action, observation):
            self.actions.append(action.type)
            return "submitted end turn: end turn submitted"

    class NoDecisionPolicy:
        def act(self, observation, available):
            raise AssertionError("model must not be called for a forced pass")

    for legal_actions in (
        [ActionRef("end_turn", "end_turn")],
        [],
    ):
        observation = GameObservation(
            "final",
            1,
            LivePhase.IN_MATCH,
            turn=6,
            energy=1,
            hand=[],
            board=[[[], [], []], [[], [], []]],
            locations=[{"def_id": "Ruins"}] * 3,
            legal_actions=legal_actions,
        )
        executor = Executor()
        center = LiveControlCenter(
            source=Source(),
            pointer=RecordingPointer(),
            policy=NoDecisionPolicy(),
            window=lambda: Rect(0, 0, 1000, 800),
            sleep=lambda _seconds: None,
        )
        center.executor = executor

        result = center.play_until_end(observation, max_decisions=2)

        assert result["ok"] is True
        assert executor.actions == [ActionType.END_TURN]


def test_control_center_blacklists_definitive_rejected_play_for_turn() -> None:
    legal_actions = [
        ActionRef(
            f"play:{slot}:0",
            "play",
            card_slot=slot,
            card_def_id=f"Card{slot}",
            lane=0,
        )
        for slot in range(8)
    ] + [ActionRef("end_turn", "end_turn")]
    unchanged = GameObservation(
        "unchanged",
        1,
        LivePhase.IN_MATCH,
        turn=6,
        energy=5,
        hand=[
            {
                "slot": slot,
                "def_id": f"Card{slot}",
                "cost": 1,
                "entity_id": 10 + slot,
            }
            for slot in range(8)
        ],
        board=[[[], [], []], [[], [], []]],
        locations=[{"def_id": "Ruins"}, {"def_id": "Wakanda"}, {"def_id": "Nexus"}],
        legal_actions=legal_actions,
    )

    class Source:
        def __init__(self):
            self.calls = 0

        def observe(self):
            self.calls += 1
            if self.calls >= 9:
                return GameObservation(
                    "ended",
                    self.calls,
                    LivePhase.MATCH_ENDED,
                )
            return unchanged

    class RejectingExecutor:
        def __init__(self):
            self.actions = []

        def execute(self, action, observation):
            self.actions.append(action.type)
            return "action rejected: StageCard rejected"

    class FirstPlayPolicy:
        def act(self, observation, available):
            return next(
                (
                    action
                    for action in available
                    if action.type is ActionType.PLAY
                ),
                next(
                    action
                    for action in available
                    if action.type is ActionType.END_TURN
                ),
            )

    center = LiveControlCenter(
        source=Source(),
        pointer=RecordingPointer(),
        policy=FirstPlayPolicy(),
        window=lambda: Rect(0, 0, 1000, 800),
        sleep=lambda _seconds: None,
    )
    executor = RejectingExecutor()
    center.executor = executor

    result = center.play_until_end(unchanged, max_decisions=20)

    assert result["ok"] is True
    assert result["reason"] == "match ended"
    assert executor.actions == [ActionType.PLAY]


def test_control_center_transient_zone_failures_do_not_exhaust_budget() -> None:
    legal_actions = [
        ActionRef(
            "play:0:0",
            "play",
            card_slot=0,
            card_def_id="AmericaChavez",
            lane=0,
        ),
        ActionRef("end_turn", "end_turn"),
    ]
    stale = GameObservation(
        "stale",
        1,
        LivePhase.IN_MATCH,
        turn=1,
        energy=1,
        hand=[
            {
                "slot": 0,
                "def_id": "AmericaChavez",
                "cost": 1,
                "entity_id": 32,
            }
        ],
        board=[[[], [], []], [[], [], []]],
        locations=[{"def_id": "Ruins"}] * 3,
        legal_actions=legal_actions,
    )

    class Source:
        def __init__(self):
            self.calls = 0

        def observe(self):
            self.calls += 1
            if self.calls >= 10:
                return GameObservation(
                    "ended",
                    self.calls,
                    LivePhase.MATCH_ENDED,
                )
            return GameObservation(
                f"stale-{self.calls}",
                self.calls,
                LivePhase.IN_MATCH,
                turn=1,
                energy=1,
                hand=stale.hand,
                board=stale.board,
                locations=stale.locations,
                legal_actions=legal_actions,
            )

    class RejectingExecutor:
        def __init__(self):
            self.actions = []

        def execute(self, action, observation):
            self.actions.append(action.type)
            return "action rejected: ZoneView not found for 15"

    class FirstPlayPolicy:
        def act(self, observation, available):
            return next(
                (
                    action
                    for action in available
                    if action.type is ActionType.PLAY
                ),
                next(
                    action
                    for action in available
                    if action.type is ActionType.END_TURN
                ),
            )

    source = Source()
    executor = RejectingExecutor()
    center = LiveControlCenter(
        source=source,
        pointer=RecordingPointer(),
        policy=FirstPlayPolicy(),
        window=lambda: Rect(0, 0, 1000, 800),
        sleep=lambda _seconds: None,
    )
    center.executor = executor

    result = center.play_until_end(stale, max_decisions=2)

    assert result["ok"] is True
    assert result["reason"] == "match ended"
    assert result["decisions"] <= 1
    assert executor.actions
    assert 0 < executor.actions.count(ActionType.PLAY) <= 8


def test_control_center_does_not_end_turn_when_bridge_late_shows_play() -> None:
    before = GameObservation(
        "stale",
        1,
        LivePhase.IN_MATCH,
        turn=3,
        energy=0,
        max_energy=3,
        hand=[
            {
                "slot": 0,
                "def_id": "AntMan",
                "cost": 1,
                "entity_id": 10,
            }
        ],
        board=[[[], [], []], [[], [], []]],
        locations=[{"def_id": "Ruins"}] * 3,
        legal_actions=[ActionRef("end_turn", "end_turn")],
    )
    refreshed = GameObservation(
        "fresh",
        2,
        LivePhase.IN_MATCH,
        turn=3,
        energy=3,
        max_energy=3,
        hand=before.hand,
        board=before.board,
        locations=before.locations,
        legal_actions=[
            ActionRef(
                "play:0:0",
                "play",
                card_slot=0,
                card_def_id="AntMan",
                lane=0,
            )
        ],
    )
    ended = GameObservation("ended", 3, LivePhase.MATCH_ENDED)

    class Source:
        def __init__(self):
            self.items = [refreshed, ended]

        def observe(self):
            return self.items.pop(0) if self.items else ended

    class RecordingExecutor:
        def __init__(self):
            self.actions = []

        def execute(self, action, observation):
            self.actions.append(action.type)
            return "submitted"

    class EndThenPlayPolicy:
        def act(self, observation, legal_actions):
            return legal_actions[0]

    center = LiveControlCenter(
        source=Source(),
        pointer=RecordingPointer(),
        policy=EndThenPlayPolicy(),
        window=lambda: Rect(0, 0, 1000, 800),
        sleep=lambda _seconds: None,
    )
    executor = RecordingExecutor()
    center.executor = executor

    result = center.play_until_end(before, max_decisions=10)

    assert result["ok"]
    assert executor.actions == [ActionType.PLAY]


def test_control_center_ends_turn_after_dynamic_energy_reaches_zero() -> None:
    before = GameObservation(
        "spent",
        1,
        LivePhase.IN_MATCH,
        turn=2,
        energy=0,
        max_energy=2,
        hand=[
            {
                "slot": 0,
                "def_id": "AntMan",
                "cost": 1,
                "entity_id": 10,
            }
        ],
        board=[[[], [], []], [[], [], []]],
        locations=[{"def_id": "Ruins"}] * 3,
        legal_actions=[ActionRef("end_turn", "end_turn")],
    )
    ended = GameObservation("ended", 2, LivePhase.MATCH_ENDED)

    class Source:
        def __init__(self):
            self.items = [before, ended]

        def observe(self):
            return self.items.pop(0) if self.items else ended

    class EndTurnPolicy:
        def act(self, observation, legal_actions):
            return legal_actions[0]

    class Executor:
        def __init__(self):
            self.actions = []

        def execute(self, action, observation):
            self.actions.append(action.type)
            return "submitted"

    center = LiveControlCenter(
        source=Source(),
        pointer=RecordingPointer(),
        policy=EndTurnPolicy(),
        window=lambda: Rect(0, 0, 1000, 800),
        sleep=lambda _seconds: None,
    )
    center.executor = Executor()

    result = center.play_until_end(before, max_decisions=10)

    assert result["ok"]
    assert center.executor.actions == [ActionType.END_TURN]


def test_wait_for_turn_change_does_not_cancel_intentional_end_turn() -> None:
    pending = GameObservation(
        "pending",
        1,
        LivePhase.IN_MATCH,
        turn=5,
        energy=0,
        max_energy=5,
        hand=[
            {
                "slot": 0,
                "def_id": "KaZar",
                "cost": 3,
                "entity_id": 10,
            }
        ],
        board=[[[], [], []], [[], [], []]],
        locations=[{"def_id": "Ruins"}] * 3,
        visible_warnings=["end_turn_pending"],
    )
    next_turn = GameObservation(
        "next",
        2,
        LivePhase.IN_MATCH,
        turn=6,
        energy=6,
        max_energy=6,
    )

    class Source:
        def __init__(self):
            self.items = [pending, next_turn]

        def observe(self):
            return self.items.pop(0) if self.items else next_turn

    class Bridge:
        def __init__(self):
            self.clicks = []

        def ui(self):
            return [
                {
                    "instance_id": 90,
                    "path": (
                        "GameView/GameCanvases/GameCanvas/GameUI/"
                        "BottomHudContainer/EndTurnButton/"
                        "Root/Button/EndTurnSDButton"
                    ),
                    "label": "Undo End Turn",
                    "interactable": True,
                }
            ]

        def click(self, instance_id):
            self.clicks.append(instance_id)

    bridge = Bridge()
    center = LiveControlCenter(
        source=Source(),
        bridge=bridge,
        policy=EndTurnPolicy(),
        poll_interval=0,
        sleep=lambda _seconds: None,
    )

    result = center.wait_for_turn_change(
        5,
        timeout=0.1,
        retry_end_turn=True,
    )

    assert result == next_turn
    assert bridge.clicks == []


def test_control_center_recovers_from_transient_menu_phase() -> None:
    before = GameObservation("menu", 1, LivePhase.MENU)
    ended = GameObservation("ended", 3, LivePhase.MATCH_ENDED)

    class Source:
        def __init__(self):
            self.items = [
                GameObservation("menu", 2, LivePhase.MENU),
                ended,
            ]

        def observe(self):
            return self.items.pop(0) if self.items else ended

    class NeverCalledPolicy:
        def act(self, observation, legal_actions):
            raise AssertionError("policy must not run during menu recovery")

    center = LiveControlCenter(
        source=Source(),
        pointer=RecordingPointer(),
        policy=NeverCalledPolicy(),
        window=lambda: Rect(0, 0, 1000, 800),
        sleep=lambda _seconds: None,
    )

    result = center.play_until_end(before, max_decisions=10)

    assert result["ok"]
    assert result["reason"] == "match ended"


def test_control_center_enforces_turn_energy_budget_when_bridge_is_stale() -> None:
    play = ActionRef(
        "play:0:0",
        "play",
        card_slot=0,
        card_def_id="Hulkbuster",
        lane=0,
    )
    end_turn = ActionRef("end_turn", "end_turn")
    before = GameObservation(
        "before",
        1,
        LivePhase.IN_MATCH,
        turn=4,
        energy=3,
        hand=[
            {
                "slot": 0,
                "def_id": "Hulkbuster",
                "cost": 3,
                "entity_id": 10,
            }
        ],
        board=[[[], [], []], [[], [], []]],
        locations=[{"def_id": "Ruins"}, {"def_id": "Wakanda"}, {"def_id": "Nexus"}],
        legal_actions=[play, end_turn],
    )
    stale_after = GameObservation(
        "stale-after",
        2,
        LivePhase.IN_MATCH,
        turn=4,
        energy=3,
        hand=before.hand,
        board=before.board,
        locations=before.locations,
        legal_actions=[play, end_turn],
    )
    ended = GameObservation("ended", 3, LivePhase.MATCH_ENDED)

    class Source:
        def __init__(self):
            self.items = [stale_after, ended]

        def observe(self):
            return self.items.pop(0) if self.items else ended

    class AcceptingExecutor:
        def __init__(self):
            self.actions = []

        def execute(self, action, observation):
            self.actions.append(action.type)
            if action.type is ActionType.PLAY:
                return "staged card without a new energy snapshot"
            return "submitted end turn: end turn submitted"

    class PlayThenEndTurnPolicy:
        def act(self, observation, legal_actions):
            plays = [
                action
                for action in legal_actions
                if action.type is ActionType.PLAY
            ]
            if plays:
                return plays[0]
            return next(
                action
                for action in legal_actions
                if action.type is ActionType.END_TURN
            )

    center = LiveControlCenter(
        source=Source(),
        pointer=RecordingPointer(),
        policy=PlayThenEndTurnPolicy(),
        window=lambda: Rect(0, 0, 1000, 800),
        sleep=lambda _seconds: None,
    )
    executor = AcceptingExecutor()
    center.executor = executor

    result = center.play_until_end(before, max_decisions=10)

    assert result["ok"]
    assert executor.actions == [ActionType.PLAY, ActionType.END_TURN]


def test_policy_observation_uses_dynamic_energy_maximum() -> None:
    observation = GameObservation(
        "dynamic",
        1,
        LivePhase.IN_MATCH,
        turn=3,
        energy=5,
        max_energy=7,
        hand=[],
        board=[[[], [], []], [[], [], []]],
        locations=[{"def_id": "Ruins"}, {"def_id": "Wakanda"}, {"def_id": "Nexus"}],
    )

    rendered = observation_for_policy(observation)

    assert rendered["energy"] == 5
    assert rendered["max_energy"] == 7


def test_control_center_marks_persistent_menu_during_match_as_recoverable(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "snapbot.live.control.TRANSIENT_MENU_TIMEOUT",
        -1.0,
    )

    class MenuSource:
        def observe(self):
            return GameObservation("menu", 2, LivePhase.MENU)

    center = LiveControlCenter(
        source=MenuSource(),
        pointer=RecordingPointer(),
        policy=EndTurnPolicy(),
        window=lambda: Rect(0, 0, 1000, 800),
        sleep=lambda _seconds: None,
    )

    with pytest.raises(
        LiveSourceUnavailable,
        match="returned to the menu during an active match",
    ):
        center.play_until_end(
            GameObservation("menu", 1, LivePhase.MENU),
            max_decisions=10,
        )


def test_control_center_keeps_end_turn_alongside_optional_actions() -> None:
    class Source:
        def observe(self):
            return GameObservation("after", 2, LivePhase.MATCH_ENDED)

    class RecordingPolicy:
        def __init__(self):
            self.legal_types = []

        def act(self, observation, legal_actions):
            self.legal_types = [action.type for action in legal_actions]
            return next(
                action
                for action in legal_actions
                if action.type is ActionType.END_TURN
            )

    before = GameObservation(
        "before",
        1,
        LivePhase.IN_MATCH,
        turn=3,
        energy=2,
        legal_actions=[
            ActionRef(
                "move:201:1",
                "move",
                card_eid=201,
                lane=1,
            ),
            ActionRef(
                "activate:202",
                "activate",
                card_eid=202,
                card_def_id="Fantomex",
            ),
        ],
    )
    policy = RecordingPolicy()
    center = LiveControlCenter(
        source=Source(),
        bridge=object(),
        policy=policy,
        sleep=lambda _seconds: None,
    )

    result = center.play_until_end(before)

    assert result["ok"]
    assert policy.legal_types == [
        ActionType.MOVE,
        ActionType.ACTIVATE,
        ActionType.END_TURN,
    ]


def test_bridge_control_waits_for_match_loading_without_starting_again() -> None:
    class LoadingBridge:
        def __init__(self):
            self.clicks = []

        def ui(self):
            return [
                {
                    "path": (
                        "MatchLoadViewController/Canvas-MatchLoad/"
                        "MatchLoadOverlay_ConquestMode_ProvingGrounds(Clone)"
                    ),
                    "interactable": False,
                },
                {
                    "path": "ConquestMode/Root/PlayConquest/btn_start",
                    "interactable": True,
                },
            ]

        def click_path(self, fragment):
            self.clicks.append(fragment)

        def click_matching(self, fragment):
            return self.click_path(fragment)

        def battle(self):
            return BridgeBattleState(
                1,
                1,
                False,
                1,
                "ConquestProvingGrounds",
                [],
                [],
            )

    class Source:
        def __init__(self):
            self.items = [
                GameObservation("menu", 1, LivePhase.MENU),
                GameObservation("match", 2, LivePhase.IN_MATCH),
            ]

        def observe(self):
            return self.items.pop(0)

    bridge = LoadingBridge()
    center = LiveControlCenter(
        source=Source(),
        bridge=bridge,
        policy=None,
        poll_interval=0,
        sleep=lambda _seconds: None,
    )

    observation = center.start_mode(LIVE_MODES[0])

    assert observation.phase == LivePhase.IN_MATCH
    assert bridge.clicks == []


def test_bridge_control_reports_matchmaking_reconnect_prompt() -> None:
    assert LiveControlCenter._matchmaking_unavailable(
        [
            {
                "path": (
                    "PlayScreen/MainCanvas/SafeArea Bottom/"
                    "PlayScreen_Bottom/btn_start"
                ),
                "label": "重新连接",
                "interactable": True,
            }
        ]
    )
    assert LiveControlCenter._matchmaking_unavailable(
        [
            {
                "path": (
                    "PlayScreen/MainCanvas/SafeArea Bottom/"
                    "PlayScreen_Bottom/btn_start"
                ),
                "label": "Reconnect to Game",
                "interactable": True,
            }
        ]
    )


def test_bridge_control_reports_connection_status_error() -> None:
    assert LiveControlCenter._matchmaking_unavailable(
        [
            {
                "instance_id": 93,
                "path": (
                    "GameView/GameCanvases/ConnectionStatusCanvas/"
                    "ConnectionBackground/BackButtonGroup/"
                    "Footer_BackButton/btn_hex_red"
                ),
                "label": "PLAY",
                "interactable": True,
            }
        ]
    )


def test_bridge_control_ignores_transient_connection_status_in_match() -> None:
    class Bridge:
        def __init__(self):
            self.clicks = []

        def inspect(self):
            return {"controller": True}

        def ui(self):
            return [
                {
                    "instance_id": 93,
                    "path": (
                        "GameView/GameCanvases/ConnectionStatusCanvas/"
                        "ConnectionBackground/BackButtonGroup/"
                        "Footer_BackButton/btn_hex_red"
                    ),
                    "label": "PLAY",
                    "interactable": True,
                }
            ]

        def click(self, instance_id):
            self.clicks.append(instance_id)

        def battle(self):
            return BridgeBattleState(
                1,
                1,
                False,
                1,
                "RankedIntermediate",
                [],
                [],
            )

    class Source:
        def observe(self):
            return _observation()

    bridge = Bridge()
    center = LiveControlCenter(
        source=Source(),
        bridge=bridge,
        policy=object(),
        poll_interval=0,
        sleep=lambda _seconds: None,
    )

    observation = center.wait_for_in_match(LIVE_MODES[1], timeout=1.0)

    assert observation.phase == LivePhase.IN_MATCH
    assert bridge.clicks == []


def test_bridge_control_responds_to_reconnect_during_startup() -> None:
    class StartupBridge:
        def __init__(self):
            self.ui_calls = 0
            self.clicks = []

        def ui(self):
            self.ui_calls += 1
            if self.ui_calls == 1:
                return [
                    {
                        "instance_id": 20,
                        "path": (
                            "ConquestMode/Root/container_Bottom/"
                            "PlayConquest/btn_start"
                        ),
                        "label": "重新连接",
                        "interactable": True,
                    }
                ]
            if "Button_GameModes" not in self.clicks:
                return [
                    {
                        "instance_id": 21,
                        "path": "Canvas-Navigator/Button_GameModes",
                        "label": "游戏模式",
                        "interactable": True,
                    }
                ]
            if "btn_conquestbattle" not in self.clicks:
                return [
                    {
                        "instance_id": 22,
                        "path": "GameModeScreen/btn_conquestbattle",
                        "label": "征服模式",
                        "interactable": True,
                    }
                ]
            return [
                {
                    "instance_id": 23,
                    "path": "ConquestMode/Root/PlayConquest/btn_start",
                    "label": "开战",
                    "interactable": True,
                }
            ]

        def click_matching(self, fragment):
            self.clicks.append(fragment)

        def click(self, instance_id):
            self.clicks.append("reconnect")

        def battle(self):
            return BridgeBattleState(
                1,
                1,
                False,
                1,
                "ConquestProvingGrounds",
                [],
                [],
            )

    class Source:
        def __init__(self):
            self.items = [
                GameObservation("menu", 1, LivePhase.MENU),
                GameObservation("match", 2, LivePhase.IN_MATCH),
            ]

        def observe(self):
            return self.items.pop(0)

    bridge = StartupBridge()
    center = LiveControlCenter(
        source=Source(),
        bridge=bridge,
        policy=None,
        poll_interval=0,
        sleep=lambda _seconds: None,
    )

    observation = center.start_mode(LIVE_MODES[0])

    assert observation.phase == LivePhase.IN_MATCH
    assert bridge.clicks == [
        "reconnect",
        "Button_GameModes",
        "btn_conquestbattle",
        "PlayConquest/btn_start",
    ]


def test_bridge_start_responds_to_reconnect_within_three_seconds(
    monkeypatch,
) -> None:
    now = 0.0

    def monotonic() -> float:
        return now

    def sleep(seconds: float) -> None:
        nonlocal now
        now += seconds

    monkeypatch.setattr(live_control.time, "monotonic", monotonic)

    class ReconnectBridge:
        def __init__(self):
            self.connected = False
            self.reconnect_clicked_at = None
            self.clicks = []

        def ui(self):
            if self.connected:
                return [
                    {
                        "instance_id": 41,
                        "path": (
                            "PlayScreen/MainCanvas/SafeArea Bottom/"
                            "PlayScreen_Bottom/btn_start"
                        ),
                        "label": "Play",
                        "interactable": True,
                    }
                ]
            return [
                {
                    "instance_id": 40,
                    "path": (
                        "PlayScreen/MainCanvas/SafeArea Bottom/"
                        "PlayScreen_Bottom/btn_start"
                    ),
                    "label": "Reconnect to Game",
                    "interactable": True,
                }
            ]

        def click(self, instance_id):
            self.clicks.append(instance_id)
            if instance_id == 40:
                self.connected = True
                self.reconnect_clicked_at = now

        def battle(self):
            return BridgeBattleState(
                1,
                1,
                False,
                1,
                "RankedIntermediate",
                [],
                [],
            )

    class Source:
        def __init__(self, bridge):
            self.bridge = bridge

        def observe(self):
            if self.bridge.connected:
                return _observation()
            return GameObservation("menu", 1, LivePhase.MENU)

    bridge = ReconnectBridge()
    center = LiveControlCenter(
        source=Source(bridge),
        bridge=bridge,
        policy=None,
        poll_interval=0.5,
        sleep=sleep,
    )

    error = None
    try:
        observation = center.start_mode(LIVE_MODES[1])
    except MatchmakingUnavailable as exc:
        error = exc
        observation = None

    assert bridge.reconnect_clicked_at is not None
    assert bridge.reconnect_clicked_at <= 3.0
    assert error is None
    assert observation is not None
    assert observation.phase == LivePhase.IN_MATCH


def test_wait_for_in_match_recovers_from_stuck_load_overlay(monkeypatch):
    import snapbot.live.control as control_module

    monkeypatch.setattr(control_module, "MATCH_LOAD_STUCK_SECONDS", 0.0)

    class Bridge:
        def __init__(self):
            self.cancelled = False
            self.loading = False
            self.clicks = []

        def ui(self):
            if not self.cancelled:
                return [
                    {
                        "instance_id": 70,
                        "path": (
                            "MatchLoadViewController/Canvas-MatchLoad/"
                            "ViewAnchor/"
                            "MatchLoadOverlay_ConquestMode_Silver(Clone)/"
                            "FooterAnchor/Footer_BackButton/btn_hex_red"
                        ),
                        "label": "Cancel",
                        "interactable": True,
                    }
                ]
            return [
                {
                    "instance_id": 71,
                    "path": (
                        "SubSceneController/BaseScreenContainer/"
                        "GameModeScreen/ConquestMode/Root/"
                        "container_Bottom/PlayConquest/btn_start"
                    ),
                    "label": "Play",
                    "interactable": True,
                }
            ]

        def click(self, instance_id):
            self.clicks.append(instance_id)
            self.cancelled = True
            return "OK"

        def inspect(self):
            return {"controller": self.loading}

        def click_matching(self, fragment):
            self.clicks.append(fragment)
            if fragment == "PlayConquest/btn_start":
                self.loading = True
            return "OK"

        def battle(self):
            return BridgeBattleState(
                1,
                1,
                False,
                1,
                "ConquestSilver",
                [],
                [],
            )

    class Source:
        def observe(self):
            if not bridge.loading:
                return GameObservation(
                    "menu",
                    1,
                    LivePhase.MENU,
                )
            return GameObservation(
                "silver",
                2,
                LivePhase.IN_MATCH,
            )

    bridge = Bridge()
    center = LiveControlCenter(
        source=Source(),
        bridge=bridge,
        policy=None,
        poll_interval=0,
        sleep=lambda _seconds: None,
    )
    gold = next(item for item in LIVE_MODES if item.key == "conquest-gold")

    observation = center.wait_for_in_match(
        gold,
        timeout=1.0,
        cancel_stale_overlay=True,
    )

    assert observation.phase == LivePhase.IN_MATCH
    assert bridge.clicks == [70, "PlayConquest/btn_start"]

    # A load overlay created by pressing Play is normal matchmaking and
    # must not be cancelled by the stale-overlay guard.
    bridge = Bridge()
    center.source = Source()
    center.bridge = bridge
    with pytest.raises(TimeoutError):
        center.wait_for_in_match(gold, timeout=0.01)
    assert bridge.clicks == []


def test_wait_for_in_match_clicks_reconnect_button() -> None:
    class ReconnectBridge:
        def __init__(self):
            self.connected = False
            self.clicks = []

        def ui(self):
            if self.connected:
                return []
            return [
                {
                    "instance_id": 24,
                    "path": (
                        "PlayScreen/MainCanvas/SafeArea Bottom/"
                        "PlayScreen_Bottom/btn_start"
                    ),
                    "label": "Reconnect to Game",
                    "interactable": True,
                }
            ]

        def click(self, instance_id):
            self.clicks.append(instance_id)
            self.connected = True

        def battle(self):
            return BridgeBattleState(
                1,
                1,
                False,
                1,
                "RankedIntermediate",
                [],
                [],
            )

    class Source:
        def __init__(self, bridge):
            self.bridge = bridge

        def observe(self):
            if self.bridge.connected:
                return _observation()
            return None

    bridge = ReconnectBridge()
    center = LiveControlCenter(
        source=Source(bridge),
        bridge=bridge,
        policy=None,
        poll_interval=0,
        sleep=lambda _seconds: None,
    )

    observation = center.wait_for_in_match(LIVE_MODES[1], timeout=1.0)

    assert observation.phase == LivePhase.IN_MATCH
    assert bridge.clicks == [24]


def test_bridge_control_recovers_navigation_before_restarting() -> None:
    class NavigationBridge:
        def __init__(self):
            self.clicks = []

        def ui(self):
            if "Button_Play" not in self.clicks:
                return [
                    {
                        "instance_id": 1,
                        "path": (
                            "GameModeScreen/ConquestTowerFooter_ProvingGround"
                        ),
                        "label": "YOU DEFEATED",
                        "interactable": True,
                    },
                    {
                        "instance_id": 2,
                        "path": "Canvas-Navigator/Button_Play",
                        "label": "Home",
                        "interactable": True,
                    },
                ]
            if "Button_GameModes" not in self.clicks:
                return [
                    {
                        "instance_id": 3,
                        "path": "Canvas-Navigator/Button_GameModes",
                        "label": "Game Modes",
                        "interactable": True,
                    }
                ]
            return [
                {
                    "instance_id": 4,
                    "path": "GameModeScreen/btn_conquestbattle",
                    "label": "Conquest",
                    "interactable": True,
                }
            ]

        def click_matching(self, fragment):
            self.clicks.append(fragment)

        def click(self, instance_id):
            self.clicks.append(instance_id)

    bridge = NavigationBridge()
    center = LiveControlCenter(
        source=object(),
        bridge=bridge,
        policy=None,
        poll_interval=0,
        sleep=lambda _seconds: None,
    )

    assert center._navigation_stalled(bridge.ui())
    assert center.recover_mode_navigation()
    assert bridge.clicks == [
        "Button_Play",
        "Button_GameModes",
        "btn_conquestbattle",
    ]


def test_bridge_control_navigates_home_after_reconnect_attempt() -> None:
    class RecoveryBridge:
        def __init__(self):
            self.stage = 0
            self.clicks = []

        def ui(self):
            if self.stage == 0:
                return [
                    {
                        "instance_id": 1,
                        "path": (
                            "Canvas-Dialogs/ErrorPanel/MessageAnchor/"
                            "ButtonContainer/btn_hex_red"
                        ),
                        "label": "OK",
                        "interactable": True,
                    },
                    {
                        "instance_id": 2,
                        "path": "PlayScreen/Bottom/btn_start",
                        "label": "重新连接",
                        "interactable": True,
                    },
                    {
                        "instance_id": 3,
                        "path": "Canvas-Navigator/Button_Play",
                        "label": "Home",
                        "interactable": True,
                    },
                ]
            if self.stage == 1:
                return [
                    {
                        "instance_id": 3,
                        "path": "Canvas-Navigator/Button_Play",
                        "label": "Home",
                        "interactable": True,
                    }
                ]
            if self.stage == 2:
                return [
                    {
                        "instance_id": 4,
                        "path": "Canvas-Navigator/Button_GameModes",
                        "label": "Game Modes",
                        "interactable": True,
                    }
                ]
            return [
                {
                    "instance_id": 5,
                    "path": "GameModeScreen/btn_conquestbattle",
                    "label": "Conquest",
                    "interactable": True,
                }
            ]

        def click(self, instance_id):
            self.clicks.append(instance_id)
            if instance_id == 2:
                self.stage = 1

        def click_matching(self, fragment):
            self.clicks.append(fragment)
            self.stage += 1

    bridge = RecoveryBridge()
    center = LiveControlCenter(
        source=object(),
        bridge=bridge,
        policy=None,
        poll_interval=0,
        sleep=lambda _seconds: None,
    )

    assert center.recover_mode_navigation()
    assert bridge.clicks == [
        1,
        2,
        "Button_Play",
        "Button_GameModes",
        "btn_conquestbattle",
    ]


def test_recovery_tries_all_duplicate_reconnect_buttons() -> None:
    class DuplicateReconnectBridge:
        def __init__(self):
            self.connected = False
            self.clicks = []

        def ui(self):
            if not self.connected:
                return [
                    {
                        "instance_id": instance_id,
                        "path": "PlayScreen/Bottom/btn_start",
                        "label": "重新连接",
                        "interactable": True,
                    }
                    for instance_id in (1, 2, 3)
                ]
            return [
                {
                    "instance_id": 4,
                    "path": "Canvas-Navigator/Button_GameModes",
                    "label": "游戏模式",
                    "interactable": True,
                }
            ]

        def click(self, instance_id):
            self.clicks.append(instance_id)
            if instance_id == 2:
                self.connected = True

        def click_matching(self, fragment):
            self.clicks.append(fragment)

    bridge = DuplicateReconnectBridge()
    center = LiveControlCenter(
        source=object(),
        bridge=bridge,
        policy=None,
        poll_interval=0,
        sleep=lambda _seconds: None,
    )

    assert center.recover_mode_navigation()
    assert bridge.connected
    assert bridge.clicks[:2] == [1, 2]


def test_recovery_cancels_stuck_match_loading() -> None:
    class LoadingBridge:
        def __init__(self):
            self.cancelled = False
            self.clicks = []

        def ui(self):
            if not self.cancelled:
                return [
                    {
                        "instance_id": 10,
                        "path": (
                            "MatchLoadViewController/Canvas-MatchLoad/"
                            "MatchLoadOverlay/FooterAnchor/"
                            "Footer_BackButton/btn_hex_red"
                        ),
                        "label": "Cancel",
                        "interactable": True,
                    }
                ]
            return [
                {
                    "instance_id": 20,
                    "path": "Canvas-Navigator/Button_GameModes",
                    "label": "Game Modes",
                    "interactable": True,
                }
            ]

        def click(self, instance_id):
            self.clicks.append(instance_id)
            if instance_id == 10:
                self.cancelled = True

        def click_matching(self, fragment):
            self.clicks.append(fragment)

    bridge = LoadingBridge()
    center = LiveControlCenter(
        source=object(),
        bridge=bridge,
        policy=None,
        poll_interval=0,
        sleep=lambda _seconds: None,
    )

    assert center.recover_mode_navigation()
    assert bridge.clicks == [10, "Button_GameModes"]


def test_recovery_closes_connection_status_error() -> None:
    class ConnectionErrorBridge:
        def __init__(self):
            self.closed = False
            self.clicks = []

        def ui(self):
            if self.closed:
                return []
            return [
                {
                    "instance_id": 11,
                    "path": (
                        "GameView/GameCanvases/ConnectionStatusCanvas/"
                        "ConnectionBackground/BackButtonGroup/"
                        "Footer_BackButton/btn_hex_red"
                    ),
                    "label": "PLAY",
                    "interactable": True,
                }
            ]

        def click(self, instance_id):
            self.clicks.append(instance_id)
            if instance_id == 11:
                self.closed = True

        def click_matching(self, fragment):
            self.clicks.append(fragment)

    bridge = ConnectionErrorBridge()
    center = LiveControlCenter(
        source=object(),
        bridge=bridge,
        policy=None,
        poll_interval=0,
        sleep=lambda _seconds: None,
    )

    assert center.recover_mode_navigation()
    assert bridge.clicks == [11]


def test_recovery_retries_reconnect_after_stale_button() -> None:
    class ReconnectBridge:
        def __init__(self):
            self.ui_calls = 0
            self.connected = False
            self.clicks = []

        def ui(self):
            if self.connected:
                return []
            self.ui_calls += 1
            return [
                {
                    "instance_id": (
                        12 if self.ui_calls == 1 else 13
                    ),
                    "path": (
                        "PlayScreen/MainCanvas/SafeArea Bottom/"
                        "PlayScreen_Bottom/btn_start"
                    ),
                    "label": "Reconnect to Game",
                    "interactable": True,
                }
            ]

        def click(self, instance_id):
            self.clicks.append(instance_id)
            if instance_id == 12:
                raise BridgeError("button 12 not found")
            self.connected = True

        def click_matching(self, fragment):
            self.clicks.append(fragment)

    bridge = ReconnectBridge()
    center = LiveControlCenter(
        source=object(),
        bridge=bridge,
        policy=None,
        poll_interval=0,
        sleep=lambda _seconds: None,
    )

    assert center.recover_mode_navigation()
    assert bridge.clicks == [12, 13]


def test_recovery_clicks_continue_on_result_screen() -> None:
    class ResultBridge:
        def __init__(self):
            self.continued = False
            self.clicks = []

        def ui(self):
            if not self.continued:
                return [
                    {
                        "instance_id": 30,
                        "path": (
                            "GameView/GameCanvases/GameCanvas/GameUI/"
                            "BottomHudContainer/EndTurnButton/Root/Button/"
                            "EndTurnSDButton"
                        ),
                        "label": "继续",
                        "interactable": True,
                    }
                ]
            return [
                {
                    "instance_id": 31,
                    "path": "Canvas-Navigator/Button_GameModes",
                    "label": "游戏模式",
                    "interactable": True,
                }
            ]

        def click(self, instance_id):
            self.clicks.append(instance_id)
            if instance_id == 30:
                self.continued = True

        def click_matching(self, fragment):
            self.clicks.append(fragment)

    bridge = ResultBridge()
    center = LiveControlCenter(
        source=object(),
        bridge=bridge,
        policy=None,
        poll_interval=0,
        sleep=lambda _seconds: None,
    )

    assert center.recover_mode_navigation()
    assert bridge.clicks == [30, "Button_GameModes"]


def test_recovery_selects_proving_grounds_from_other_conquest_tier() -> None:
    class TierBridge:
        def __init__(self):
            self.tier = None

        def ui(self):
            if self.tier is None:
                return [
                    {
                        "instance_id": 40,
                        "path": (
                            "ConquestMode(Clone)/Root/container_ConquestCarousel"
                            "/Container/Cell/ConquestMiniTowerView_Silver(Clone)"
                        ),
                        "label": "",
                        "interactable": True,
                    }
                ]
            return [
                {
                    "instance_id": 41,
                    "path": (
                        "ConquestMode(Clone)/Root/container_Bottom/"
                        "EnterConquest/ActionButtonsAnchor/btn_enter"
                    ),
                    "label": "进入",
                    "interactable": True,
                }
            ]

        def conquest_tier(self, tier_index):
            self.tier = tier_index
            return "OK selected conquest tier 0 of 4"

        def click(self, instance_id):
            return None

    bridge = TierBridge()
    center = LiveControlCenter(
        source=object(),
        bridge=bridge,
        policy=None,
        poll_interval=0,
        sleep=lambda _seconds: None,
    )

    assert center.recover_mode_navigation()
    assert bridge.tier == 0


def test_recovery_navigates_to_grand_arena_without_entering_conquest() -> None:
    class GrandArenaBridge:
        def __init__(self) -> None:
            self.stage = 0
            self.clicks = []

        def ui(self):
            if self.stage == 0:
                return [
                    {
                        "instance_id": 50,
                        "path": "Canvas-Navigator/Button_GameModes",
                        "label": "Game Modes",
                        "interactable": True,
                    }
                ]
            if self.stage == 1:
                return [
                    {
                        "instance_id": 51,
                        "path": (
                            "GameModeScreen/ChampionArena_GameModeButtonRoot"
                            "(Clone)"
                        ),
                        "label": "Grand Arena",
                        "interactable": True,
                    }
                ]
            return [
                {
                    "instance_id": 52,
                    "path": (
                        "GameModeScreen/ChampionArenaModeView(Clone)/Root/"
                        "container_PlayMatchPanelAnchor/"
                        "container_matchStart/btn_start"
                    ),
                    "label": "Play",
                    "interactable": True,
                }
            ]

        def click_matching(self, fragment):
            self.clicks.append(fragment)
            if fragment == "Button_GameModes":
                self.stage = 1
            elif "ChampionArena_GameModeButtonRoot" in fragment:
                self.stage = 2

    bridge = GrandArenaBridge()
    center = LiveControlCenter(
        source=object(),
        bridge=bridge,
        policy=None,
        poll_interval=0,
        sleep=lambda _seconds: None,
    )
    center._target_mode = next(
        mode for mode in LIVE_MODES if mode.key == "grand-arena"
    )

    assert center.recover_mode_navigation()
    assert bridge.clicks == [
        "Button_GameModes",
        "ChampionArena_GameModeButtonRoot",
    ]
