from __future__ import annotations

import json
import copy

import pytest

from snapbot.live.bepinex_backend import BepInExBridgeClient
from snapbot.live.control import LIVE_MODES


class FakeBridge(BepInExBridgeClient):
    def __init__(self, state: dict, *, states: list[dict] | None = None):
        super().__init__()
        self.state = state
        self.states = list(states or [])
        self.calls: list[str] = []
        self.dialog_open = False
        self.track_open = False

    def command(self, command: str) -> str:
        self.calls.append(command)
        if command == "TEAMUPSTATE":
            state = copy.deepcopy(
                self.states.pop(0) if self.states else self.state
            )
            state["reward_track_open"] = self.track_open
            return "OK " + json.dumps(state)
        if command.startswith("TEAMUPSELECT "):
            group_id = command.split(" ", 1)[1]
            return f"OK selected {group_id}"
        if command.startswith("TEAMUPSELECTDECK "):
            group_id = command.split(" ", 1)[1]
            return f"OK selected deck for {group_id}"
        if command.startswith("TEAMUPCLAIM "):
            mission_id = command.split(" ", 1)[1]
            return f"OK claimed {mission_id}"
        if command.startswith("TEAMUPCLAIMREWARD "):
            index = command.split(" ", 1)[1]
            return f"OK claimed reward {index}"
        if command == "TEAMUPCLOSETRACK":
            self.track_open = False
            return "OK closed track"
        raise AssertionError(f"unexpected bridge command: {command}")

    def click_path(self, fragment: str) -> str:
        self.calls.append(f"CLICKPATH {fragment}")
        if "btn_OpenDeckGroupSelection" in fragment:
            self.dialog_open = True
        if "TeamUp_EventPassProgressView" in fragment:
            self.track_open = True
        return f"OK clicked {fragment}"

    def ui(self):
        if not self.dialog_open:
            return []
        return [
            {
                "instance_id": 1,
                "path": (
                    "Canvas-Dialogs/DialogPanel/WidgetContainer(Clone)/"
                    "TeamUp_FactionSelect(Clone)/Foreground/Contents/"
                    "ConfirmButton/btn_confirm"
                ),
                "label": "Confirm",
                "interactable": True,
            }
        ]


def _mission(
    mission_id: str,
    def_id: str,
    *,
    reward: int,
    progress: int = 0,
    required: int = 1,
    fulfilled: bool = False,
    can_claim: bool = False,
    deck_group: str = "TeamUp_Guardians",
    faction: str = "Guardians",
) -> dict:
    return {
        "mission_id": mission_id,
        "def_id": def_id,
        "current_progress": progress,
        "required_progress": required,
        "fulfilled": fulfilled,
        "claimed": False,
        "can_claim": can_claim,
        "reward_custom_game_currency": reward,
        "deck_group_id": deck_group,
        "faction_id": faction,
    }


def _milestone(
    index: int,
    *,
    claimable: bool = False,
    claimed: bool = False,
) -> dict:
    return {
        "index": index,
        "reward_id": f"TeamUpReward_{index}",
        "claimable": claimable,
        "claimed": claimed,
        "requirement_amount": index * 125,
        "milestone_level": index,
    }


def _state(
    *,
    tickets: int = 2,
    missions=None,
    milestones=None,
    equipped_group: str = "",
) -> dict:
    return {
        "available": True,
        "event_name": "TeamUp_Dec25",
        "tickets": tickets,
        "ticket_cost": 1,
        "has_enough_tickets": tickets > 0,
        "equipped_deck_group": equipped_group,
        "equipped_deck_id": "",
        "missions": missions or [],
        "milestones": milestones or [],
        "deck_groups": [
            {
                "def_id": "TeamUp_Guardians",
                "faction_id": "Guardians",
                "equipped_deck_id": "",
                "slots": [
                    {
                        "deck_slot_id": "Prebuilt",
                        "deck_id": "guardians-prebuilt",
                        "selected": True,
                        "is_prebuilt": True,
                    }
                ],
            },
            {
                "def_id": "TeamUp_Avengers",
                "faction_id": "Avengers",
                "equipped_deck_id": "",
                "slots": [
                    {
                        "deck_slot_id": "Prebuilt",
                        "deck_id": "avengers-prebuilt",
                        "selected": True,
                        "is_prebuilt": True,
                    }
                ],
            },
        ],
    }


def test_bridge_parses_team_clash_state() -> None:
    bridge = FakeBridge(_state(tickets=2))

    state = bridge.team_clash_state()

    assert state["available"] is True
    assert state["tickets"] == 2
    assert state["missions"] == []
    assert bridge.calls == ["TEAMUPSTATE"]


def test_mission_def_id_resolves_team_clash_deck_group() -> None:
    from snapbot.live.team_clash import TeamClashMission

    mission = TeamClashMission.from_payload(
        _mission(
            "live-avengers",
            "CustomGamePlayAvengersDecksTeamUpMissionNormal_NoScalar",
            reward=40,
            deck_group="",
            faction="",
        )
    )

    assert mission.deck_group_id == "TeamUp_Avengers"
    assert mission.faction_id == "Avengers"
    assert mission.action_kind == "play_match"


def test_team_clash_priority_uses_deck_group_reward_total() -> None:
    from snapbot.live.team_clash import (
        TeamClashState,
        select_team_clash_mission,
    )

    state = TeamClashState.from_payload(
        _state(
            missions=[
                _mission(
                    "cards-high",
                    "CustomGamePlayGuardiansCards",
                    reward=60,
                ),
                _mission(
                    "match-low",
                    "CustomGamePlayGuardiansDecks",
                    reward=40,
                ),
                _mission(
                    "match-high",
                    "CustomGamePlayAvengersDecks",
                    reward=60,
                    deck_group="TeamUp_Avengers",
                    faction="Avengers",
                ),
                _mission(
                    "match-done",
                    "CustomGamePlayThunderboltsDecks",
                    reward=99,
                    fulfilled=True,
                ),
            ]
        )
    )

    selected = select_team_clash_mission(state.missions)

    assert selected is not None
    # Guardians has 40 + 60 = 100 unfinished reward in one deck group,
    # ahead of the single 60-point Avengers match task.
    assert selected.deck_group_id == "TeamUp_Guardians"
    assert selected.mission_id == "match-low"


def test_mission_priority_within_group_prefers_higher_reward_match() -> None:
    from snapbot.live.team_clash import (
        TeamClashState,
        select_team_clash_mission,
    )

    state = TeamClashState.from_payload(
        _state(
            missions=[
                _mission(
                    "match-low",
                    "CustomGamePlayGuardiansDecks",
                    reward=20,
                ),
                _mission(
                    "match-high",
                    "CustomGameWinGuardiansDecks",
                    reward=60,
                ),
                _mission(
                    "cards",
                    "CustomGamePlayGuardiansCards",
                    reward=100,
                ),
            ]
        )
    )

    selected = select_team_clash_mission(state.missions)

    assert selected is not None
    assert selected.mission_id == "match-low"


def test_generic_mission_does_not_steal_deck_group_priority() -> None:
    from snapbot.live.team_clash import (
        TeamClashState,
        select_team_clash_mission,
    )

    state = TeamClashState.from_payload(
        _state(
            missions=[
                _mission(
                    "generic",
                    "CustomGameWinLocationsTeamUpMissionNormal_NoScalar",
                    reward=999,
                    deck_group="",
                    faction="",
                ),
                _mission(
                    "match-avengers",
                    "CustomGamePlayAvengersDecksTeamUpMissionNormal_NoScalar",
                    reward=40,
                    deck_group="TeamUp_Avengers",
                    faction="Avengers",
                ),
            ]
        )
    )

    selected = select_team_clash_mission(state.missions)

    assert selected is not None
    assert selected.mission_id == "match-avengers"


def test_team_clash_manager_stops_without_spending_gold_when_no_tickets() -> None:
    from snapbot.live.team_clash import TeamClashManager, TeamClashStop

    bridge = FakeBridge(
        _state(
            tickets=0,
            missions=[
                _mission(
                    "match-high",
                    "CustomGamePlayGuardiansDecks",
                    reward=60,
                )
            ],
        )
    )
    manager = TeamClashManager(bridge, sleep=lambda _seconds: None)

    with pytest.raises(TeamClashStop) as raised:
        manager.prepare()

    assert raised.value.reason == "team_clash_no_tickets"
    assert not any(call.startswith("TEAMUPSELECT ") for call in bridge.calls)


def test_team_clash_manager_claims_completed_rewards_before_ticket_stop() -> None:
    from snapbot.live.team_clash import TeamClashManager, TeamClashStop

    initial = _state(
        tickets=0,
        missions=[
            _mission(
                "done",
                "CustomGamePlayAvengersCardsTeamUpMissionNormal_NoScalar",
                reward=40,
                progress=12,
                required=12,
                fulfilled=True,
                can_claim=True,
                deck_group="TeamUp_Avengers",
                faction="Avengers",
            )
        ],
    )
    claimed = json.loads(json.dumps(initial))
    claimed["missions"][0]["can_claim"] = False
    claimed["missions"][0]["claimed"] = True
    bridge = FakeBridge(initial, states=[initial, claimed, claimed])
    manager = TeamClashManager(
        bridge,
        sleep=lambda _seconds: None,
        operation_timeout=0.1,
        poll_interval=0.001,
    )

    with pytest.raises(TeamClashStop) as raised:
        manager.prepare()

    assert "TEAMUPCLAIM done" in bridge.calls
    assert raised.value.reason == "team_clash_no_tickets"


def test_team_clash_manager_claims_event_pass_rewards_before_ticket_stop() -> None:
    from snapbot.live.team_clash import TeamClashManager, TeamClashStop

    initial = _state(
        tickets=0,
        milestones=[
            _milestone(1, claimable=True),
            _milestone(2, claimable=False),
            _milestone(3, claimable=False, claimed=True),
        ],
    )
    claimed = json.loads(json.dumps(initial))
    claimed["milestones"][0]["claimable"] = False
    claimed["milestones"][0]["claimed"] = True
    bridge = FakeBridge(
        initial,
        states=[initial, initial, claimed, claimed],
    )
    manager = TeamClashManager(
        bridge,
        sleep=lambda _seconds: None,
        operation_timeout=0.1,
        poll_interval=0.001,
    )

    with pytest.raises(TeamClashStop) as raised:
        manager.prepare()

    assert "TEAMUPCLAIMREWARD 1" in bridge.calls
    assert "TEAMUPCLAIMREWARD 2" not in bridge.calls
    assert "TEAMUPCLAIMREWARD 3" not in bridge.calls
    assert raised.value.reason == "team_clash_no_tickets"


def test_team_clash_manager_selects_matching_prebuilt_deck() -> None:
    from snapbot.live.team_clash import TeamClashManager

    initial = _state(
        tickets=2,
        missions=[
            _mission(
                "cards",
                "CustomGamePlayGuardiansCards",
                    reward=20,
            ),
            _mission(
                "match",
                "CustomGamePlayAvengersDecks",
                reward=40,
                deck_group="TeamUp_Avengers",
                faction="Avengers",
            ),
        ],
    )
    selected = json.loads(json.dumps(initial))
    selected["equipped_deck_group"] = "TeamUp_Avengers"
    selected["equipped_deck_id"] = "avengers-prebuilt"
    bridge = FakeBridge(initial, states=[initial, selected])
    manager = TeamClashManager(
        bridge,
        sleep=lambda _seconds: None,
        operation_timeout=0.1,
        poll_interval=0.001,
    )

    mission = manager.prepare()

    assert mission.mission_id == "match"
    assert "TEAMUPSELECT TeamUp_Avengers" in bridge.calls
    assert "TEAMUPSELECTDECK TeamUp_Avengers" in bridge.calls
    assert any(
        "btn_OpenDeckGroupSelection" in call
        for call in bridge.calls
    )
    assert any(
        "ConfirmButton/btn_confirm" in call
        for call in bridge.calls
    )
    assert bridge.calls.count("TEAMUPSTATE") >= 2


def test_generic_team_clash_mission_uses_current_prebuilt_deck() -> None:
    from snapbot.live.team_clash import TeamClashManager

    state = _state(
        tickets=2,
        missions=[
            _mission(
                "generic",
                "CustomGameWinLocationsTeamUpMissionNormal_NoScalar",
                reward=40,
                deck_group="",
                faction="",
            )
        ],
        equipped_group="TeamUp_Avengers",
    )
    state["equipped_deck_id"] = "avengers-prebuilt"
    bridge = FakeBridge(state)
    manager = TeamClashManager(
        bridge,
        sleep=lambda _seconds: None,
        operation_timeout=0.1,
        poll_interval=0.001,
    )

    mission = manager.prepare()

    assert mission.mission_id == "generic"
    assert not any(call.startswith("TEAMUPSELECT ") for call in bridge.calls)


def test_team_clash_manager_stops_when_missions_are_complete() -> None:
    from snapbot.live.team_clash import TeamClashManager, TeamClashStop

    bridge = FakeBridge(
        _state(
            tickets=3,
            missions=[
                _mission(
                    "done",
                    "CustomGamePlayGuardiansDecks",
                    reward=60,
                    fulfilled=True,
                )
            ],
        )
    )
    manager = TeamClashManager(bridge, sleep=lambda _seconds: None)

    with pytest.raises(TeamClashStop) as raised:
        manager.prepare()

    assert raised.value.reason == "team_clash_missions_complete"


def test_team_clash_placeholder_is_not_an_unfinished_mission() -> None:
    from snapbot.live.team_clash import (
        TeamClashState,
        select_team_clash_mission,
    )

    state = TeamClashState.from_payload(
        _state(
            missions=[
                _mission(
                    "wrapper",
                    "CustomGameWrapperPlaceholder",
                    reward=0,
                    deck_group="",
                    faction="",
                )
            ]
        )
    )

    assert select_team_clash_mission(state.missions) is None


def test_team_clash_is_a_registered_live_mode() -> None:
    mode = next(item for item in LIVE_MODES if item.key == "team-clash")

    assert mode.navigation == "team-clash"
    assert mode.accepts_league("TeamUp_WeekendDec26")
    assert mode.accepts_league("CustomGameTeamUp")
    assert not mode.accepts_league("RankedIntermediate")


class _Source:
    def __init__(self, observations):
        self.observations = list(observations)

    def observe(self):
        return self.observations.pop(0)


def _observation(location_id: str, phase_name: str):
    from snapbot.live.observation import GameObservation, LivePhase

    return GameObservation(
        location_id,
        1,
        getattr(LivePhase, phase_name),
    )


class _TeamClashNavBridge:
    def __init__(self, *, stop=None):
        self.stage = 0
        self.clicks = []
        self.stop = stop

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
                        "TeamUp_GameModeButtonRoot(Clone)"
                    ),
                    "label": "TEAM CLASH",
                    "interactable": True,
                }
            ]
        if self.stage == 2:
            return [
                {
                    "instance_id": 21,
                    "path": (
                        "GameModeScreen/TeamUpModeView(Clone)/Root/"
                        "container_FooterUI/TeamUp_MatchStart/btn_start"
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
        elif "TeamUp_GameModeButtonRoot" in fragment:
            self.stage = 2

    def inspect(self):
        return {"provider": False, "controller": False}

    def battle(self):
        from snapbot.live.bepinex_backend import BridgeBattleState

        return BridgeBattleState(
            1,
            1,
            False,
            1,
            "TeamUp_WeekendDec26",
            [],
            [],
        )


def test_team_clash_center_prepares_deck_before_play() -> None:
    from snapbot.live.control import LiveControlCenter

    class Manager:
        def __init__(self, bridge):
            self.bridge = bridge
            self.events = []

        def prepare(self):
            self.events.append(tuple(self.bridge.clicks))
            return object()

    bridge = _TeamClashNavBridge()
    manager = Manager(bridge)
    center = LiveControlCenter(
        source=_Source(
            [
                _observation("menu", "MENU"),
                _observation("match", "IN_MATCH"),
            ]
        ),
        bridge=bridge,
        policy=None,
        team_clash_manager=manager,
        poll_interval=0,
        sleep=lambda _seconds: None,
    )
    mode = next(item for item in LIVE_MODES if item.key == "team-clash")

    center.start_mode(mode)

    assert bridge.clicks == [
        "Button_GameModes",
        "TeamUp_GameModeButtonRoot",
        21,
    ]
    assert manager.events == [("Button_GameModes", "TeamUp_GameModeButtonRoot")]


def test_team_clash_center_reenters_after_deck_confirmation_returns_home() -> None:
    from snapbot.live.control import LiveControlCenter

    class Manager:
        def prepare(self):
            # Confirming the mission deck closes Team Clash and returns to
            # the mode carousel, where the Team entry must be clicked again.
            bridge.stage = 1
            return object()

    bridge = _TeamClashNavBridge()
    center = LiveControlCenter(
        source=_Source(
            [
                _observation("menu", "MENU"),
                _observation("match", "IN_MATCH"),
            ]
        ),
        bridge=bridge,
        policy=None,
        team_clash_manager=Manager(),
        poll_interval=0,
        sleep=lambda _seconds: None,
    )
    mode = next(item for item in LIVE_MODES if item.key == "team-clash")

    center.start_mode(mode)

    assert bridge.clicks == [
        "Button_GameModes",
        "TeamUp_GameModeButtonRoot",
        "TeamUp_GameModeButtonRoot",
        21,
    ]


def test_team_clash_center_does_not_click_play_without_ticket() -> None:
    from snapbot.live.control import LiveControlCenter

    class Manager:
        def __init__(self):
            self.events = []

        def prepare(self):
            from snapbot.live.team_clash import TeamClashStop

            raise TeamClashStop("team_clash_no_tickets")

    bridge = _TeamClashNavBridge()
    center = LiveControlCenter(
        source=_Source([_observation("menu", "MENU")]),
        bridge=bridge,
        policy=None,
        team_clash_manager=Manager(),
        poll_interval=0,
        sleep=lambda _seconds: None,
    )
    mode = next(item for item in LIVE_MODES if item.key == "team-clash")

    with pytest.raises(Exception) as raised:
        center.start_mode(mode)

    assert getattr(raised.value, "reason", "") == "team_clash_no_tickets"
    assert 21 not in bridge.clicks


def test_autoplay_stops_on_team_clash_no_tickets(tmp_path) -> None:
    from snapbot.live.autoplay import AutoplaySupervisor
    from snapbot.live.team_clash import TeamClashStop

    class Center:
        def start_mode(self, _mode):
            raise TeamClashStop("team_clash_no_tickets")

        def recover_mode_navigation(self):
            raise AssertionError("no-ticket stop must not recover")

    supervisor = AutoplaySupervisor(
        center=Center(),
        mode=object(),
        source=object(),
        bridge=object(),
        restart_game=lambda: None,
        output_dir=tmp_path,
        sleep=lambda _seconds: None,
    )

    result = supervisor.run(max_matches=0)

    assert result.matches == 0
    assert result.stopped_reason == "team_clash_no_tickets"


def test_recovery_enters_team_clash_without_entering_conquest() -> None:
    from snapbot.live.control import LiveControlCenter

    bridge = _TeamClashNavBridge()
    center = LiveControlCenter(
        source=object(),
        bridge=bridge,
        policy=None,
        poll_interval=0,
        sleep=lambda _seconds: None,
    )
    center._target_mode = next(
        item for item in LIVE_MODES if item.key == "team-clash"
    )

    assert center.recover_mode_navigation()
    assert bridge.clicks == [
        "Button_GameModes",
        "TeamUp_GameModeButtonRoot",
    ]
