import json

import pytest

from snapbot.live.bepinex_backend import (
    BepInExBridgeClient,
    BepInExObservationSource,
    BridgeBattleState,
    BridgeError,
    advance_match_result,
)
from snapbot.live.control import (
    LIVE_MODES,
    DirectActionExecutor,
    LiveControlCenter,
    actions_from_observation,
    observation_for_policy,
)
from snapbot.live.observation import GameObservation, LivePhase
from snapbot.types import Action, ActionType
from snapbot.cards import Registry, default_registry


@pytest.fixture(autouse=True)
def _disable_turn_start_delay(monkeypatch):
    monkeypatch.setattr(
        BepInExObservationSource,
        "TURN_START_GRACE_SECONDS",
        0.0,
    )


class FakeBridge(BepInExBridgeClient):
    def __init__(self, responses):
        super().__init__()
        self.responses = responses
        self.calls = []

    def command(self, command: str) -> str:
        self.calls.append(command)
        return self.responses[command]

    def stage(self, card_entity_id: int, location_entity_id: int) -> str:
        self.calls.append(("stage", card_entity_id, location_entity_id))
        return "OK staged"


def _bridge_responses():
    return {
        "PING": "OK pong",
        "INSPECT": "OK provider=True controller=True",
        "LOCATIONS": "OK 0:15,1:16,2:17",
        "BATTLE": (
            "OK turn=2;energy=2;finished=False;localPlayer=1;league=ConquestProvingGrounds;"
            "hand0=101:MistyKnight:defcost1:defpower2:draggableTrue;"
            "hand1=102:Hulk:defcost6:defpower12:draggableTrue;"
            "loc0=15:Ruins:p1=2:p2=0:winner=0;"
            "loc0card0=0:201:MistyKnight:2;"
            "loc1=16:Wakanda:p1=0:p2=5:winner=2;"
            "loc1card0=1:202:BlackPanther:5;"
            "loc2=17:Nexus:p1=0:p2=0:winner=0"
        ),
        "UI": (
            "OK 1|Canvas/Button_GameModes|Game Modes|True;"
            "2|Canvas/btn_conquestbattle|Conquest|True;"
            "3|GameUI/BottomHudContainer/EndTurnButton/EndTurnSDButton|End Turn|True"
        ),
        "OVERLAYS": (
            "OK 77|GameView/VfxDefaultNewCardEncountered(Clone)"
        ),
        "DISMISSOVERLAYS": (
            "OK hidden:GameView/VfxDefaultNewCardEncountered(Clone)"
        ),
        "ACTIVATE 201": "OK activated 201",
        "CLICK 9001": "OK clicked 9001 CardDetail/ActivateButton",
        "ENDTURN": "OK end turn submitted",
        "SPECIAL": "OK nico_eid=0;nico_spell=0;thanos_shots_mask=0",
    }


def test_bridge_parses_hand_locations_and_ui():
    bridge = FakeBridge(_bridge_responses())

    battle = bridge.battle()
    ui = bridge.ui()

    assert battle.league_def_id == "ConquestProvingGrounds"
    assert battle.hand[0]["entity_id"] == 101
    assert battle.locations[0]["friendly"][0]["def_id"] == "MistyKnight"
    assert battle.locations[1]["opponent"][0]["def_id"] == "BlackPanther"
    assert ui[1]["path"] == "Canvas/btn_conquestbattle"


def test_bridge_preserves_current_and_initial_hand_cost():
    responses = _bridge_responses()
    responses["BATTLE"] = (
        "OK turn=2;energy=4;finished=False;localPlayer=1;"
        "league=RankedIntermediate;"
        "hand0=101:Hulk:cost2:defcost6:power12:defpower12:"
        "quickdrawTrue:abilitytextHulk:draggableTrue;"
        "loc0=15:Ruins:p1=0:p2=0:winner=0;"
        "loc1=16:Wakanda:p1=0:p2=0:winner=0;"
        "loc2=17:Nexus:p1=0:p2=0:winner=0"
    )
    bridge = FakeBridge(responses)

    battle = bridge.battle()
    observation = BepInExObservationSource(
        bridge,
        empty_turn_grace=0,
        turn_start_grace=0,
    ).observe()

    assert battle.hand[0]["cost"] == 2
    assert battle.hand[0]["initial_cost"] == 6
    assert battle.hand[0]["quickdraw"] is True
    assert battle.hand[0]["ability_text_def_id"] == "Hulk"
    assert observation is not None
    assert observation.hand[0]["cost"] == 2
    assert observation.hand[0]["initial_cost"] == 6
    assert observation.hand[0]["quickdraw"] is True


def test_bridge_preserves_board_card_current_cost():
    responses = _bridge_responses()
    responses["BATTLE"] = (
        "OK turn=2;energy=2;finished=False;localPlayer=1;"
        "league=RankedIntermediate;"
        "hand0=101:ArthurPendragon:cost4:defcost4:power4:defpower4:draggableTrue;"
        "loc0=15:Genosha:p1=4:p2=0:winner=1;"
        "loc0card0=0:201:ArthurPendragon:4:"
        "draggableFalse:activatableFalse:revealedTrue:"
        "textremovedTrue:cost4:defcost5:abilitytextIronMan:resolution11;"
        "loc1=16:Ruins:p1=0:p2=0:winner=0;"
        "loc2=17:Ruins:p1=0:p2=0:winner=0"
    )
    bridge = FakeBridge(responses)

    battle = bridge.battle()
    observation = BepInExObservationSource(
        bridge,
        empty_turn_grace=0,
        turn_start_grace=0,
    ).observe()

    assert battle.locations[0]["friendly"][0]["cost"] == 4
    assert battle.locations[0]["friendly"][0]["initial_cost"] == 5
    assert battle.locations[0]["friendly"][0]["revealed"] is True
    assert battle.locations[0]["friendly"][0]["ability_removed"] is True
    assert battle.locations[0]["friendly"][0]["slot_index"] == 0
    assert battle.locations[0]["friendly"][0]["resolution_order"] == 11
    assert observation is not None
    assert observation.board[0][0][0]["cost"] == 4
    policy_observation = observation_for_policy(observation)
    assert policy_observation["board"][0][0][0]["slot_index"] == 0
    assert policy_observation["board"][0][0][0]["ability_removed"] is True
    assert policy_observation["board"][0][0][0]["resolution_order"] == 11
    assert policy_observation["board"][0][0][0]["copied_def_id"] == "IronMan"
    assert policy_observation["hand"][0]["quickdraw"] is False


def test_bridge_preserves_remaining_deck_and_opponent_counts():
    responses = _bridge_responses()
    responses["BATTLE"] = (
        "OK turn=2;energy=2;finished=False;localPlayer=1;"
        "league=RankedIntermediate;"
        "deckCount=3;deck=Hulk,IronMan,MistyKnight;"
        "opponentHandCount=4;opponentDeckCount=5;"
        "hand0=101:MistyKnight:cost1:defcost1:power2:defpower2:draggableTrue;"
        "loc0=15:Ruins:p1=0:p2=0:winner=0;"
        "loc1=16:Ruins:p1=0:p2=0:winner=0;"
        "loc2=17:Ruins:p1=0:p2=0:winner=0"
    )
    bridge = FakeBridge(responses)

    observation = BepInExObservationSource(
        bridge,
        empty_turn_grace=0,
        turn_start_grace=0,
    ).observe()

    assert observation is not None
    assert observation.deck == ["Hulk", "IronMan", "MistyKnight"]
    assert observation.opponent_hand_count == 4
    assert observation.opponent_deck_count == 5
    policy_observation = observation_for_policy(observation)
    assert policy_observation["deck_count"] == 3
    assert policy_observation["deck"] == ["Hulk", "IronMan", "MistyKnight"]
    assert policy_observation["opponent_hand_count"] == 4
    assert policy_observation["opponent_deck_count"] == 5


def test_bepinex_observation_infers_hidden_deck_identities_from_known_deck():
    responses = _bridge_responses()
    responses["BATTLE"] = (
        "OK turn=1;energy=1;finished=False;localPlayer=1;"
        "league=ConquestProvingGrounds;"
        "deckCount=2;deck=None,None;deckEntities=901,902;"
        "opponentHandCount=3;opponentDeckCount=8;"
        "hand0=101:MistyKnight:cost1:defcost1:power2:defpower2:draggableTrue;"
        "loc0=15:Ruins:p1=0:p2=0:winner=0;"
        "loc1=16:Ruins:p1=0:p2=0:winner=0;"
        "loc2=17:Ruins:p1=0:p2=0:winner=0"
    )
    bridge = FakeBridge(responses)
    observation = BepInExObservationSource(
        bridge,
        deck_def_ids=["Hulk", "IronMan", "MistyKnight"],
        empty_turn_grace=0,
        turn_start_grace=0,
    ).observe()

    assert observation is not None
    assert observation.deck == ["Hulk", "IronMan"]


def test_bepinex_observation_tracks_next_galactus_herald():
    responses = _bridge_responses()
    responses["BATTLE"] = (
        "OK turn=1;energy=1;finished=False;localPlayer=1;"
        "league=ConquestProvingGrounds;"
        "deckCount=2;deck=Hulk,IronMan;deckEntities=901,902;"
        "opponentHandCount=3;opponentDeckCount=8;"
        "hand0=50:GalactusFirstSteps:cost6:defcost6:"
        "power11:defpower11:draggableFalse;"
        "loc0=15:Ruins:p1=0:p2=0:winner=0;"
        "loc1=16:Ruins:p1=0:p2=0:winner=0;"
        "loc2=17:Ruins:p1=0:p2=0:winner=0"
    )
    bridge = FakeBridge(responses)
    source = BepInExObservationSource(
        bridge,
        registry=default_registry(),
        deck_def_ids=["GalactusFirstSteps", "Hulk", "IronMan"],
        empty_turn_grace=0,
        turn_start_grace=0,
    )
    first = source.observe()
    assert first is not None
    assert first.hand[0]["herald_eid"] is None

    responses["BATTLE"] = (
        "OK turn=2;energy=2;finished=False;localPlayer=1;"
        "league=ConquestProvingGrounds;"
        "deckCount=1;deck=IronMan;deckEntities=902;"
        "opponentHandCount=3;opponentDeckCount=7;"
        "hand0=50:GalactusFirstSteps:cost6:defcost6:"
        "power11:defpower11:draggableFalse;"
        "loc0=15:Ruins:p1=0:p2=0:winner=0;"
        "loc1=16:Ruins:p1=0:p2=12:winner=2;"
        "loc1card0=0:70:Hulk:12:draggableFalse:"
        "activatableFalse:revealedTrue:textremovedFalse:"
        "cost6:defcost6:resolution1;"
        "loc2=17:Ruins:p1=0:p2=0:winner=0"
    )
    second = source.observe()
    assert second is not None
    assert second.hand[0]["herald_eid"] == 70
    policy_observation = observation_for_policy(
        second,
        registry=default_registry(),
    )
    assert policy_observation["hand"][0]["herald_eid"] == 70


def test_bridge_detects_and_dismisses_non_button_card_overlay():
    bridge = FakeBridge(_bridge_responses())

    assert bridge.overlays() == [
        {
            "instance_id": 77,
            "path": "GameView/VfxDefaultNewCardEncountered(Clone)",
        }
    ]
    assert bridge.dismiss_overlays()


def test_bridge_click_ui_supports_toggle_navigation() -> None:
    responses = _bridge_responses()
    responses[
        "CLICKUI ShopSubSceneTabGroup/ViewPanel/CardsTab"
    ] = "OK toggled CardsTab"
    bridge = FakeBridge(responses)

    response = bridge.click_ui(
        "ShopSubSceneTabGroup/ViewPanel/CardsTab"
    )

    assert response == "toggled CardsTab"
    assert bridge.calls[-1] == (
        "CLICKUI ShopSubSceneTabGroup/ViewPanel/CardsTab"
    )


def test_bridge_click_pointer_uses_button_instance() -> None:
    responses = _bridge_responses()
    responses["CLICKPOINTER 42"] = "OK pointer 42"
    bridge = FakeBridge(responses)

    response = bridge.click_pointer(42)

    assert response == "pointer 42"
    assert bridge.calls[-1] == "CLICKPOINTER 42"


def test_bridge_parses_clan_bounty_state_and_decks() -> None:
    responses = _bridge_responses()
    responses["BOUNTYSTATE"] = "OK " + json.dumps(
        {
            "offers": [
                {
                    "mission_id": "offer-1",
                    "def_id": "BountyDestroySixCards",
                    "reward_points": 30,
                }
            ],
            "active": [
                {
                    "mission_id": "active-1",
                    "def_id": "BountyMoveFiveCards",
                    "current_progress": 2,
                    "required_progress": 5,
                    "can_claim": False,
                }
            ],
            "can_accept": True,
        }
    )
    responses["DECKS"] = "OK " + json.dumps(
        [
            {
                "slot": 1,
                "name": "destroy",
                "deck_id": "deck-1",
                "selected": True,
            }
        ]
    )
    responses["GRABBOUNTY offer-1"] = "OK grabbing offer-1"
    responses["CLAIMBOUNTY active-1"] = "OK claiming active-1"
    responses["SELECTDECK 1"] = "OK selected deck slot 1"
    bridge = FakeBridge(responses)

    assert bridge.clan_bounty_state()["active"][0]["mission_id"] == "active-1"
    assert bridge.decks()[0]["slot"] == 1
    assert bridge.grab_clan_bounty("offer-1") == "grabbing offer-1"
    assert bridge.claim_clan_bounty("active-1") == "claiming active-1"
    assert bridge.select_deck(1) == "selected deck slot 1"


def test_bridge_reads_button_screen_center() -> None:
    responses = _bridge_responses()
    responses["BUTTONSCREEN 42"] = "OK 123.5|456.25|1080|1920"
    bridge = FakeBridge(responses)

    point = bridge.button_screen(42)

    assert point == {
        "x": 123.5,
        "y": 456.25,
        "screen_width": 1080,
        "screen_height": 1920,
    }


def test_bridge_scrolls_button_into_view() -> None:
    responses = _bridge_responses()
    responses["SCROLLTO 42"] = "OK scrolled 42"
    bridge = FakeBridge(responses)

    response = bridge.scroll_to(42)

    assert response == "scrolled 42"
    assert bridge.calls[-1] == "SCROLLTO 42"


def test_bridge_parses_claimable_mission_buttons() -> None:
    responses = _bridge_responses()
    responses["MISSIONCLAIMS"] = (
        "OK 10|MissionScreen/tile_mission_battlepass|true;"
        "11|MissionScreen/ReactiveWeeklyMissionGroupView/"
        "MissionsRewardContainer/container_rewardView/RewardsAnchor|true"
    )
    bridge = FakeBridge(responses)

    claims = bridge.mission_claims()

    assert [claim["instance_id"] for claim in claims] == [10, 11]
    assert claims[1]["claimable"] is True


def test_bridge_parses_collection_reward_state() -> None:
    responses = _bridge_responses()
    responses["COLLECTIONCLAIMS"] = (
        "OK 10|7|False|True|CSTR-Overlay/CollectionScoreOverlay/"
        "CollectionScoreRewardView/RewardsAnchor;"
        "11|8|False|False|CSTR-Overlay/CollectionScoreOverlay/"
        "CollectionScoreRewardView/RewardsAnchor"
    )
    bridge = FakeBridge(responses)

    claims = bridge.collection_claims()

    assert claims == [
        {
            "instance_id": 10,
            "index": 7,
            "claimed": False,
            "claimable": True,
            "path": (
                "CSTR-Overlay/CollectionScoreOverlay/"
                "CollectionScoreRewardView/RewardsAnchor"
            ),
        },
        {
            "instance_id": 11,
            "index": 8,
            "claimed": False,
            "claimable": False,
            "path": (
                "CSTR-Overlay/CollectionScoreOverlay/"
                "CollectionScoreRewardView/RewardsAnchor"
            ),
        },
    ]


def test_bridge_parses_and_scrolls_collection_tree() -> None:
    responses = _bridge_responses()
    responses["COLLECTIONTARGETS"] = (
        "OK 199768|232|False|True;"
        "199767|233|False|True"
    )
    responses["COLLECTIONSCROLL 300"] = (
        "OK scrolled collection to 300 of 741"
    )
    bridge = FakeBridge(responses)

    targets = bridge.collection_targets()
    result = bridge.collection_scroll(300)

    assert targets == [
        {
            "data_index": 199768,
            "index": 232,
            "claimed": False,
            "claimable": True,
        },
        {
            "data_index": 199767,
            "index": 233,
            "claimed": False,
            "claimable": True,
        },
    ]
    assert result == "scrolled collection to 300 of 741"
    assert bridge.calls[-2:] == [
        "COLLECTIONTARGETS",
        "COLLECTIONSCROLL 300",
    ]


def test_bridge_parses_mission_control_details() -> None:
    responses = _bridge_responses()
    responses["MISSIONINFO"] = (
        "OK 10|MissionScreen/tile_base|Draw Cards|true|"
        "Draw Cards~25~25~100|tile_base~img_check_completed~text_progress;;"
        "11|MissionScreen/ReactiveWeeklyMissionGroupView/"
        "RewardsAnchor| |true|~25~|RewardsAnchor~img_completed"
    )
    bridge = FakeBridge(responses)

    controls = bridge.mission_info()

    assert controls[0]["instance_id"] == 10
    assert controls[0]["texts"] == ["Draw Cards", "25", "25", "100"]
    assert "img_check_completed" in controls[0]["nodes"]
    assert controls[1]["interactable"] is True


def test_bridge_falls_back_to_mission_progress_texts() -> None:
    responses = _bridge_responses()
    responses["MISSIONCLAIMS"] = "OK"
    responses["MISSIONINFO"] = (
        "OK 10|MissionScreen/tile_base|Draw Cards|true|"
        "Draw Cards~50~25~25~25|tile_base;;"
        "11|MissionScreen/tile_base|Draw Cards|true|"
        "Draw Cards~100~50~19~50|tile_base"
    )
    bridge = FakeBridge(responses)

    claims = bridge.mission_claims()

    assert [claim["instance_id"] for claim in claims] == [10]
    assert claims[0]["claimable"] is True


def test_bepinex_observation_builds_legal_actions_without_state_files():
    bridge = FakeBridge(_bridge_responses())
    source = BepInExObservationSource(bridge)

    observation = source.observe()

    assert observation is not None
    assert observation.phase == LivePhase.IN_MATCH
    assert observation.turn == 2
    assert observation.energy == 2
    assert observation.hand[0]["cost"] == 1
    assert observation.hand[0]["entity_id"] == 101
    assert observation.locations[1]["entity_id"] == 16
    plays = [item for item in observation.legal_actions if item.kind == "play"]
    assert len(plays) == 3
    assert all(item.card_slot == 0 for item in plays)
    rendered = observation_for_policy(observation)
    assert rendered["hand"][0]["cost"] == 1


def test_bepinex_observation_respects_location_capacity_for_play_actions():
    registry = Registry.from_json(
        [{"card_def_id": "MistyKnight", "name": "Misty Knight", "cost": 1, "power": 2}],
        [
            {
                "def_id": "SpaceThrone",
                "name": "Space Throne",
                "effects": [{"op": "location_capacity", "amount": 1}],
            },
            {"def_id": "Ruins", "name": "Ruins"},
        ],
    )
    responses = _bridge_responses()
    responses["BATTLE"] = (
        "OK turn=2;energy=2;finished=False;localPlayer=1;"
        "league=ConquestProvingGrounds;"
        "hand0=101:MistyKnight:cost1:defcost1:power2:defpower2:draggableTrue;"
        "loc0=15:SpaceThrone:p1=2:p2=0:winner=1;"
        "loc0card0=0:201:MistyKnight:2:draggableFalse:activatableFalse:cost1;"
        "loc1=16:Ruins:p1=0:p2=0:winner=0;"
        "loc2=17:Ruins:p1=0:p2=0:winner=0"
    )
    bridge = FakeBridge(responses)

    observation = BepInExObservationSource(
        bridge,
        registry=registry,
    ).observe()

    assert observation is not None
    plays = [item for item in observation.legal_actions if item.kind == "play"]
    assert {item.lane for item in plays} == {1, 2}


def test_bepinex_observation_normalizes_power_for_local_player_two():
    responses = _bridge_responses()
    responses["BATTLE"] = responses["BATTLE"].replace(
        "localPlayer=1",
        "localPlayer=2",
    ).replace(
        "loc0=15:Ruins:p1=2:p2=0:winner=0",
        "loc0=15:Ruins:p1=0:p2=2:winner=2",
    ).replace(
        "loc1=16:Wakanda:p1=0:p2=5:winner=2",
        "loc1=16:Wakanda:p1=5:p2=0:winner=1",
    )
    responses["UI"] += (
        ";4|GameUI/BottomHudContainer/RetreatButton/"
        "Root/Button/RetreatSDButton|Retreat|True"
    )
    bridge = FakeBridge(responses)
    source = BepInExObservationSource(bridge)

    observation = source.observe()

    assert observation is not None
    assert observation.locations[0]["player1_power"] == 2
    assert observation.locations[0]["player2_power"] == 0
    assert observation.locations[1]["player1_power"] == 0
    assert observation.locations[1]["player2_power"] == 5
    assert observation.retreat_available is True
    rendered = observation_for_policy(observation)
    assert rendered["lane_power"][0][:2] == [2, 0]
    assert rendered["lane_power"][1][:2] == [0, 5]
    assert rendered["retreat_available"] is True


def test_bepinex_location_power_uses_explicit_friendly_fields():
    responses = _bridge_responses()
    responses["BATTLE"] = (
        "OK turn=6;energy=6;finished=False;localPlayer=1;"
        "localIsPlayer1=False;"
        "loc0=15:CelestialCircuit:friendly=0:opponent=3:"
        "p1=3:p2=0:winner=3;"
        "loc0card0=1:38:Rogue:3;"
        "loc1=16:CelestialCircuit:friendly=9:opponent=0:"
        "p1=0:p2=9:winner=1;"
        "loc1card0=0:22:KaZar:6:draggableFalse:activatableFalse;"
        "loc1card1=0:19:Angela:3:draggableFalse:activatableFalse;"
        "loc2=17:Boardwalk:friendly=0:opponent=12:"
        "p1=12:p2=0:winner=3;"
        "loc2card0=1:37:Killmonger:5;"
        "loc2card1=1:39:SwordMaster:7"
    )

    observation = BepInExObservationSource(
        FakeBridge(responses)
    ).observe()

    assert observation is not None
    assert [
        location["player1_power"]
        for location in observation.locations
    ] == [0, 9, 0]
    assert [
        location["player2_power"]
        for location in observation.locations
    ] == [3, 0, 12]
    assert observation_for_policy(observation)["lane_power"] == [
        [0, 9, 0],
        [3, 0, 12],
    ]


def test_bepinex_legacy_location_power_infers_local_side_from_cards():
    responses = _bridge_responses()
    responses["BATTLE"] = (
        "OK turn=6;energy=6;finished=False;localPlayer=1;"
        "loc0=15:CelestialCircuit:p1=3:p2=0:winner=3;"
        "loc0card0=1:38:Rogue:3;"
        "loc1=16:CelestialCircuit:p1=0:p2=9:winner=1;"
        "loc1card0=0:22:KaZar:6:draggableFalse:activatableFalse;"
        "loc1card1=0:19:Angela:3:draggableFalse:activatableFalse;"
        "loc2=17:Boardwalk:p1=12:p2=0:winner=3;"
        "loc2card0=1:37:Killmonger:5;"
        "loc2card1=1:39:SwordMaster:7"
    )

    observation = BepInExObservationSource(
        FakeBridge(responses)
    ).observe()

    assert observation is not None
    assert [
        location["player1_power"]
        for location in observation.locations
    ] == [0, 9, 0]
    assert [
        location["player2_power"]
        for location in observation.locations
    ] == [3, 0, 12]
    assert observation_for_policy(observation)["lane_power"] == [
        [0, 9, 0],
        [3, 0, 12],
    ]


def test_bepinex_observation_waits_for_turn_start_energy_after_grace():
    responses = _bridge_responses()
    responses["BATTLE"] = responses["BATTLE"].replace(
        "energy=2",
        "energy=0",
    )
    responses["UI"] = responses["UI"].replace(
        "3|GameUI/BottomHudContainer/EndTurnButton/EndTurnSDButton|"
        "End Turn|True",
        "3|GameUI/BottomHudContainer/EndTurnButton/EndTurnSDButton|"
        "End Turn|True;"
        "4|GameUI/Energy/SDButton|0|True",
    )
    bridge = FakeBridge(responses)
    source = BepInExObservationSource(bridge)

    stale = source.observe()

    assert stale is not None
    assert stale.energy == 0
    assert not any(
        item.kind == "play" for item in stale.legal_actions
    )

    responses["BATTLE"] = responses["BATTLE"].replace(
        "energy=0",
        "energy=2",
    )
    responses["UI"] = responses["UI"].replace(
        "4|GameUI/Energy/SDButton|0|True",
        "4|GameUI/Energy/SDButton|2|True",
    )
    source._turn_started_at -= 5.1

    ready = source.observe()

    assert ready is not None
    assert ready.energy == 2
    assert ready.max_energy == 2
    assert any(item.kind == "play" for item in ready.legal_actions)


def test_bepinex_observation_includes_nico_spell_and_loaded_shots():
    responses = _bridge_responses()
    responses["SPECIAL"] = (
        "OK nico_eid=101;nico_spell=4;thanos_shots_mask=34"
    )
    bridge = FakeBridge(responses)
    source = BepInExObservationSource(bridge)

    observation = source.observe()

    assert observation is not None
    assert observation.special_state["nico"] == {
        "source_eid": 101,
        "spell": 4,
    }
    assert observation.special_state["thanos"]["loaded_shots"] == [
        "RealityShot",
        "SoulShot",
    ]


def test_bepinex_observation_ignores_stale_end_turn_while_match_loads():
    responses = _bridge_responses()
    responses["BATTLE"] = (
        "OK turn=0;energy=0;finished=False;localPlayer=1;"
        "league=ConquestProvingGrounds;"
        "hand0=101:MistyKnight:defcost1:defpower2:draggableFalse"
    )
    responses["UI"] = (
        "OK 3|GameUI/BottomHudContainer/EndTurnButton/EndTurnSDButton|"
        "End Turn|True"
    )
    bridge = FakeBridge(responses)
    source = BepInExObservationSource(bridge)

    observation = source.observe()

    assert observation is not None
    assert observation.phase == LivePhase.MENU
    assert observation.legal_actions == []


def test_bepinex_observation_does_not_stage_during_playing_transition():
    responses = _bridge_responses()
    responses["UI"] = (
        "OK 3|GameView/GameCanvases/GameCanvas/GameUI/"
        "BottomHudContainer/EndTurnButton/Root/Button/"
        "EndTurnSDButton|Playing...|True"
    )
    bridge = FakeBridge(responses)
    source = BepInExObservationSource(
        bridge,
        turn_start_grace=5.0,
    )

    observation = source.observe()

    assert observation is not None
    assert observation.phase == LivePhase.IN_MATCH
    assert observation.legal_actions == []

    expired = BepInExObservationSource(
        bridge,
        turn_start_grace=0.0,
    ).observe()
    assert expired is not None
    assert any(action.kind == "play" for action in expired.legal_actions)


def test_bepinex_observation_waits_for_first_turn_energy():
    responses = _bridge_responses()
    responses["BATTLE"] = (
        "OK turn=1;energy=0;finished=False;localPlayer=1;"
        "league=ConquestProvingGrounds;"
        "hand0=101:Hood:defcost1:defpower-3:draggableTrue;"
        "loc0=15:Ruins:p1=0:p2=0:winner=0;"
        "loc1=16:Wakanda:p1=0:p2=0:winner=0;"
        "loc2=17:Nexus:p1=0:p2=0:winner=0"
    )
    bridge = FakeBridge(responses)
    source = BepInExObservationSource(bridge, empty_turn_grace=0)

    observation = source.observe()

    assert observation is not None
    assert observation.phase == LivePhase.IN_MATCH
    assert observation.legal_actions == []

    responses["BATTLE"] = responses["BATTLE"].replace(
        "energy=0",
        "energy=1",
    )
    observation = source.observe()

    assert observation is not None
    assert [action.kind for action in observation.legal_actions] == [
        "play",
        "play",
        "play",
    ]


def test_bepinex_observation_uses_ui_energy_when_battle_energy_is_stale():
    responses = _bridge_responses()
    responses["BATTLE"] = (
        "OK turn=2;energy=0;finished=False;localPlayer=1;"
        "league=RankedIntermediate;"
        "hand0=101:AntMan:defcost1:defpower1:draggableFalse;"
        "loc0=15:Ruins:p1=0:p2=0:winner=0;"
        "loc1=16:Wakanda:p1=0:p2=0:winner=0;"
        "loc2=17:Nexus:p1=0:p2=0:winner=0"
    )
    responses["UI"] = (
        "OK 3|GameUI/BottomHudContainer/EndTurnButton/"
        "EndTurnSDButton|End Turn|True;"
        "4|GameUI/Energy/SDButton|2|True"
    )
    bridge = FakeBridge(responses)
    source = BepInExObservationSource(bridge, empty_turn_grace=0)

    observation = source.observe()

    assert observation is not None
    assert observation.energy == 2
    assert [action.kind for action in observation.legal_actions] == [
        "play",
        "play",
        "play",
    ]


def test_observation_ignores_previous_turn_ui_energy_at_new_turn_start():
    responses = _bridge_responses()
    responses["BATTLE"] = (
        "OK turn=6;energy=6;finished=False;localPlayer=1;"
        "league=ConquestGold;"
        "hand0=101:AntMan:cost1:defcost1:power1:defpower1:draggableTrue;"
        "loc0=15:Ruins:p1=0:p2=0:winner=0;"
        "loc1=16:Wakanda:p1=0:p2=0:winner=0;"
        "loc2=17:Nexus:p1=0:p2=0:winner=0"
    )
    responses["UI"] = (
        "OK 3|GameUI/BottomHudContainer/EndTurnButton/"
        "EndTurnSDButton|End Turn|True;"
        "4|GameUI/Energy/SDButton|6|True"
    )
    bridge = FakeBridge(responses)
    source = BepInExObservationSource(
        bridge,
        empty_turn_grace=0,
        turn_start_grace=0,
    )

    previous = source.observe()
    assert previous is not None
    assert previous.energy == 6

    # The new round's bridge says 1, while the UI label still shows the last
    # turn's 6 for a few frames. Do not make Hulk appear playable.
    responses["BATTLE"] = (
        "OK turn=1;energy=1;finished=False;localPlayer=1;"
        "league=ConquestGold;"
        "hand0=102:Hulk:cost6:defcost6:power12:defpower12:draggableTrue;"
        "loc0=15:Ruins:p1=0:p2=0:winner=0;"
        "loc1=16:Wakanda:p1=0:p2=0:winner=0;"
        "loc2=17:Nexus:p1=0:p2=0:winner=0"
    )
    fresh = source.observe()
    assert fresh is not None
    assert fresh.energy == 1
    assert not any(action.kind == "play" for action in fresh.legal_actions)


def test_bepinex_observation_plays_affordable_card_with_stale_draggable_flag():
    responses = _bridge_responses()
    responses["BATTLE"] = (
        "OK turn=1;energy=1;finished=False;localPlayer=1;"
        "league=ConquestProvingGrounds;"
        "hand0=101:Blade:defcost1:defpower3:draggableFalse;"
        "loc0=15:Ruins:p1=0:p2=0:winner=0;"
        "loc1=16:Wakanda:p1=0:p2=0:winner=0;"
        "loc2=17:Nexus:p1=0:p2=0:winner=0"
    )
    bridge = FakeBridge(responses)
    source = BepInExObservationSource(bridge, empty_turn_grace=0)

    observation = source.observe()

    assert observation is not None
    assert [action.kind for action in observation.legal_actions] == [
        "play",
        "play",
        "play",
    ]

    responses["BATTLE"] = responses["BATTLE"].replace(
        "draggableFalse",
        "draggableTrue",
    )
    observation = source.observe()

    assert observation is not None
    assert [action.kind for action in observation.legal_actions] == [
        "play",
        "play",
        "play",
    ]


def test_bepinex_observation_ends_turn_with_mojibake_button_label():
    responses = _bridge_responses()
    responses["UI"] = (
        "OK 3|GameView/GameCanvases/GameCanvas/GameUI/"
        "BottomHudContainer/EndTurnButton/Root/Button/"
        "EndTurnSDButton|�����غ�|True"
    )
    responses["BATTLE"] = (
        "OK turn=3;energy=3;finished=False;localPlayer=1;"
        "league=RankedIntermediate;"
        "hand0=27:Hulk:defcost6:defpower12:draggableFalse;"
        "loc0=15:PitOfExile:p1=0:p2=0:winner=0;"
        "loc1=16:WakandanThroneRoom:p1=0:p2=10:winner=2;"
        "loc2=17:Sakaar:p1=0:p2=0:winner=0"
    )
    bridge = FakeBridge(responses)
    source = BepInExObservationSource(bridge, empty_turn_grace=0)

    observation = source.observe()

    assert observation is not None
    assert [action.kind for action in observation.legal_actions] == [
        "end_turn"
    ]


def test_bepinex_observation_reports_undo_end_turn_state():
    responses = _bridge_responses()
    responses["UI"] = (
        "OK 3|GameView/GameCanvases/GameCanvas/GameUI/"
        "BottomHudContainer/EndTurnButton/Root/Button/"
        "EndTurnSDButton|Undo End Turn|True"
    )
    responses["BATTLE"] = (
        "OK turn=5;energy=5;finished=False;localPlayer=1;"
        "league=RankedIntermediate;"
        "hand0=19:AntMan:defcost1:defpower1:draggableTrue;"
        "loc0=15:SakaarGrandPrix:p1=4:p2=4:winner=0;"
        "loc1=16:Sandcastle:p1=0:p2=0:winner=0;"
        "loc2=17:TheDeadlands:p1=0:p2=0:winner=0"
    )
    bridge = FakeBridge(responses)
    source = BepInExObservationSource(bridge, empty_turn_grace=0)

    observation = source.observe()

    assert observation is not None
    assert "end_turn_pending" in observation.visible_warnings
    assert observation.legal_actions == []


def test_bepinex_observation_ends_turn_when_no_card_can_be_played():
    responses = _bridge_responses()
    responses["BATTLE"] = (
        "OK turn=2;energy=1;finished=False;localPlayer=1;"
        "league=ConquestProvingGrounds;"
        "hand0=101:Hulk:defcost6:defpower12:draggableTrue"
    )
    bridge = FakeBridge(responses)
    source = BepInExObservationSource(bridge, empty_turn_grace=0)

    observation = source.observe()

    assert observation is not None
    assert [item.kind for item in observation.legal_actions] == ["end_turn"]


def test_bepinex_observation_ends_turn_at_parker_industries_play_limit():
    responses = _bridge_responses()
    responses["BATTLE"] = (
        "OK turn=3;energy=3;finished=False;localPlayer=1;playedThisTurn=0;"
        "league=RankedIntermediate;"
        "hand0=20:AntMan:defcost1:defpower1:draggableTrue;"
        "loc0=15:Ruins:p1=6:p2=0:winner=1;"
        "loc1=16:BaxterBuilding:p1=1:p2=0:winner=1;"
        "loc2=17:ParkerIndustries:p1=2:p2=0:winner=1"
    )
    bridge = FakeBridge(responses)
    source = BepInExObservationSource(bridge, empty_turn_grace=0)

    before_limit = source.observe()

    assert before_limit is not None
    assert [item.kind for item in before_limit.legal_actions] == [
        "play",
        "play",
        "play",
    ]

    responses["BATTLE"] = responses["BATTLE"].replace(
        "playedThisTurn=0",
        "playedThisTurn=1",
    )
    at_limit = source.observe()

    assert at_limit is not None
    assert [item.kind for item in at_limit.legal_actions] == ["end_turn"]


def test_bepinex_observation_ends_turn_immediately_without_affordable_card():
    responses = _bridge_responses()
    responses["UI"] = (
        "OK 3|GameUI/BottomHudContainer/EndTurnButton/"
        "EndTurnSDButton|结束回合 1/6|True"
    )
    responses["BATTLE"] = (
        "OK turn=2;energy=1;finished=False;localPlayer=1;"
        "league=ConquestProvingGrounds;"
        "hand0=101:Hulk:defcost6:defpower12:draggableTrue"
    )
    bridge = FakeBridge(responses)
    source = BepInExObservationSource(
        bridge,
        empty_turn_grace=30.0,
    )

    observation = source.observe()

    assert observation is not None
    assert [item.kind for item in observation.legal_actions] == ["end_turn"]


def test_bepinex_observation_uses_only_surviving_location_after_galactus():
    responses = _bridge_responses()
    responses["BATTLE"] = (
        "OK turn=6;energy=6;finished=False;localPlayer=1;"
        "league=ConquestProvingGrounds;"
        "hand0=101:MistyKnight:defcost1:defpower2:draggableTrue;"
        "loc0=15:Ruins:p1=3:p2=2:winner=1"
    )
    responses["LOCATIONS"] = "OK 0:15"
    bridge = FakeBridge(responses)
    source = BepInExObservationSource(bridge, empty_turn_grace=0)

    observation = source.observe()

    assert observation is not None
    play_lanes = {
        action.lane
        for action in observation.legal_actions
        if action.kind == "play"
    }
    assert play_lanes == {0}
    assert observation.locations[1]["blocked"] is True
    assert observation.locations[2]["blocked"] is True


def test_bridge_executor_submits_end_turn_directly():
    bridge = FakeBridge(_bridge_responses())
    observation = BepInExObservationSource(bridge).observe()
    assert observation is not None
    executor = DirectActionExecutor(bridge=bridge)

    result = executor.execute(Action.end_turn(), observation)

    assert result.startswith("submitted end turn")


def test_bridge_executor_falls_back_to_end_turn_instance_click():
    class EndTurnBridge:
        def __init__(self):
            self.calls = []

        def ui(self):
            return [
                {
                    "instance_id": 77,
                    "path": (
                        "GameUI/BottomHudContainer/"
                        "EndTurnButton/EndTurnSDButton"
                    ),
                    "label": "结束回合",
                    "interactable": True,
                }
            ]

        def click_path(self, fragment):
            raise AssertionError(
                f"expected instance click, got path {fragment}"
            )

        def click(self, instance_id):
            self.calls.append(("click", instance_id))
            return "OK clicked"

        def end_turn(self):
            self.calls.append(("submit",))
            raise RuntimeError("staging still locked")

    bridge = EndTurnBridge()
    executor = DirectActionExecutor(bridge=bridge)

    result = executor.execute(Action.end_turn(), object())

    assert result.startswith("clicked end turn")
    assert bridge.calls == [("submit",), ("click", 77)]


def test_bepinex_observation_exposes_board_moves_and_activates():
    responses = _bridge_responses()
    responses["BATTLE"] = responses["BATTLE"].replace(
        "loc0card0=0:201:MistyKnight:2;",
        "loc0card0=0:201:MistyKnight:2:draggableTrue:activatableTrue;",
    )
    bridge = FakeBridge(responses)
    source = BepInExObservationSource(bridge)

    observation = source.observe()

    assert observation is not None
    assert observation.board[0][0][0]["draggable"] is True
    assert observation.board[0][0][0]["activatable"] is True
    assert {action.kind for action in observation.legal_actions} >= {
        "play",
        "move",
        "activate",
    }
    policy_observation = observation_for_policy(observation)
    assert policy_observation["available_moves"]
    assert policy_observation["available_activates"] == [
        {"eid": 201, "def_id": "MistyKnight"}
    ]


def test_bridge_executor_moves_and_activates_board_cards():
    responses = _bridge_responses()
    responses["BATTLE"] = responses["BATTLE"].replace(
        "loc0card0=0:201:MistyKnight:2;",
        "loc0card0=0:201:MistyKnight:2:draggableTrue:activatableTrue;",
    )
    bridge = FakeBridge(responses)
    observation = BepInExObservationSource(bridge).observe()
    assert observation is not None
    actions = actions_from_observation(observation)
    executor = DirectActionExecutor(bridge=bridge)

    move = next(action for action in actions if action.type is ActionType.MOVE)
    activate = next(
        action for action in actions if action.type is ActionType.ACTIVATE
    )

    assert executor.execute(move, observation).startswith("moved card 201")
    assert ("stage", 201, 16) in bridge.calls
    assert executor.execute(activate, observation).startswith(
        "activated card 201"
    )
    assert "ACTIVATE 201" in bridge.calls


def test_bridge_executor_stages_by_entity_ids():
    bridge = FakeBridge(_bridge_responses())
    observation = BepInExObservationSource(bridge).observe()
    assert observation is not None
    action = next(
        action
        for action in actions_from_observation(observation)
        if action.type is ActionType.PLAY
    )
    executor = DirectActionExecutor(bridge=bridge)

    result = executor.execute(action, observation)

    assert result.startswith("staged slot 0 at lane 0")
    assert ("stage", 101, 15) in bridge.calls


def test_bridge_control_selects_conquest_proving_grounds():
    class NavigationBridge:
        def __init__(self):
            self.clicks = []
            self.tier = None
            self.confirmed = False

        def ui(self):
            if "btn_conquestbattle" not in self.clicks:
                fragment = (
                    "Button_GameModes"
                    if "Button_GameModes" not in self.clicks
                    else "btn_conquestbattle"
                )
                return [{"path": f"Canvas-Navigator/{fragment}", "interactable": True}]
            if self.tier is None:
                return [
                    {
                        "path": (
                            "ConquestMode/Root/ConquestMiniTowerView_ProvingGrounds"
                        ),
                        "interactable": True,
                    }
                ]
            if "btn_enter" not in self.clicks:
                return [
                    {
                        "path": "ConquestMode/Root/EnterConquest/btn_enter",
                        "interactable": True,
                    }
                ]
            if "PlayConquest/btn_start" in self.clicks and not self.confirmed:
                return [
                    {
                        "path": (
                            "Canvas-Dialogs/ConfirmDeckDialog(Clone)/Contents/"
                            "MessageAnchor/ButtonContainer/BasicButton(Clone)"
                        ),
                        "interactable": True,
                    }
                ]
            return [
                {
                    "path": "ConquestMode/Root/PlayConquest/btn_start",
                    "interactable": True,
                }
            ]

        def click_path(self, fragment):
            self.clicks.append(fragment)
            if "BasicButton(Clone)" in fragment:
                self.confirmed = True

        def click_matching(self, fragment):
            return self.click_path(fragment)

        def conquest_tier(self, index):
            self.tier = index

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

    bridge = NavigationBridge()
    source = Source()
    center = LiveControlCenter(
        source=source,
        bridge=bridge,
        policy=None,
        poll_interval=0,
        sleep=lambda _seconds: None,
    )

    observation = center.start_mode(LIVE_MODES[0])

    assert observation.phase == LivePhase.IN_MATCH
    assert bridge.tier == 0
    assert bridge.clicks == [
        "Button_GameModes",
        "btn_conquestbattle",
        "btn_enter",
        "PlayConquest/btn_start",
        (
            "ConfirmDeckDialog(Clone)/Contents/MessageAnchor/"
            "ButtonContainer/BasicButton(Clone)"
        ),
    ]


def test_bridge_control_falls_back_to_highest_ticket_without_buying_gold():
    class TicketBridge:
        def __init__(self):
            self.tier = None
            self.tickets = {2}
            self.entered = False
            self.started = False
            self.clicks = []

        def ui(self):
            if "Button_GameModes" not in self.clicks:
                return [
                    {
                        "path": "Canvas-Navigator/Button_GameModes",
                        "interactable": True,
                    }
                ]
            if "btn_conquestbattle" not in self.clicks:
                return [
                    {
                        "path": "GameModeScreen/btn_conquestbattle",
                        "interactable": True,
                    }
                ]
            if not self.entered:
                rows = [
                    {
                        "instance_id": 10,
                        "path": (
                            "ConquestMode/Root/container_ConquestCarousel"
                        ),
                        "interactable": True,
                    }
                ]
                if self.tier == 0:
                    rows.append(
                        {
                            "instance_id": 11,
                            "path": (
                                "ConquestMode/Root/container_Bottom/"
                                "EnterConquest/ActionButtonsAnchor/btn_enter"
                            ),
                            "interactable": True,
                        }
                    )
                elif self.tier in self.tickets:
                    rows.append(
                        {
                            "instance_id": 12,
                            "path": (
                                "ConquestMode/Root/container_Bottom/"
                                "EnterConquest/ActionButtonsAnchor/"
                                "BasicButton_Tickets"
                            ),
                            "interactable": True,
                        }
                    )
                else:
                    rows.append(
                        {
                            "instance_id": 13,
                            "path": (
                                "ConquestMode/Root/container_Bottom/"
                                "EnterConquest/ActionButtonsAnchor/"
                                "BasicButton_Gold"
                            ),
                            "interactable": True,
                        }
                    )
                return rows
            return [
                {
                    "instance_id": 14,
                    "path": "ConquestMode/Root/PlayConquest/btn_start",
                    "interactable": True,
                }
            ]

        def click(self, instance_id):
            self.clicks.append(instance_id)
            if instance_id in {11, 12}:
                self.entered = True

        def click_path(self, fragment):
            self.clicks.append(fragment)
            if fragment == "btn_enter" or "BasicButton_Tickets" in fragment:
                self.entered = True

        def click_matching(self, fragment):
            self.click_path(fragment)
            if fragment == "PlayConquest/btn_start":
                self.started = True

        def conquest_tier(self, index):
            self.tier = index

        def battle(self):
            league = {
                0: "ConquestProvingGrounds",
                1: "ConquestSilver",
                2: "ConquestGold",
                3: "ConquestInfinity",
            }[self.tier]
            return BridgeBattleState(
                1,
                1,
                False,
                1,
                league,
                [],
                [],
            )

    class Source:
        def observe(self):
            if not bridge.started:
                return GameObservation("menu", 1, LivePhase.MENU)
            return GameObservation("match", 2, LivePhase.IN_MATCH)

    bridge = TicketBridge()
    center = LiveControlCenter(
        source=Source(),
        bridge=bridge,
        policy=None,
        poll_interval=0,
        sleep=lambda _seconds: None,
    )
    mode = next(
        item
        for item in LIVE_MODES
        if item.key == "conquest-infinite"
    )

    observation = center.start_mode(mode)

    assert observation.phase == LivePhase.IN_MATCH
    assert bridge.tier == 2
    assert all(
        "BasicButton_Gold" not in str(click)
        for click in bridge.clicks
    )


def test_bridge_control_waits_for_selected_tier_before_ticket_fallback():
    class DelayedTierBridge:
        def __init__(self):
            self.tier = None
            self.ui_reads = 0
            self.entered = False
            self.started = False
            self.clicks = []

        def ui(self):
            if "Button_GameModes" not in self.clicks:
                return [
                    {
                        "path": "Canvas-Navigator/Button_GameModes",
                        "interactable": True,
                    }
                ]
            if "btn_conquestbattle" not in self.clicks:
                return [
                    {
                        "path": "GameModeScreen/btn_conquestbattle",
                        "interactable": True,
                    }
                ]
            if self.entered:
                return [
                    {
                        "path": "ConquestMode/Root/PlayConquest/btn_start",
                        "interactable": True,
                    },
                    {
                        "path": "GameModeScreen/btn_conquestbattle",
                        "interactable": True,
                    },
                ]
            self.ui_reads += 1
            if self.tier == 1 and self.ui_reads == 1:
                return [
                    {
                        "path": (
                            "ConquestMode/Root/container_ConquestCarousel"
                        ),
                        "interactable": True,
                    },
                    {
                        "path": (
                            "ConquestMode/Root/EnterConquest/"
                            "ActionButtonsAnchor/btn_enter"
                        ),
                        "interactable": True,
                    },
                    {
                        "path": "GameModeScreen/btn_conquestbattle",
                        "interactable": True,
                    },
                ]
            if self.tier == 1:
                return [
                    {
                        "path": (
                            "ConquestMode/Root/EnterConquest/"
                            "ActionButtonsAnchor/BasicButton_Tickets"
                        ),
                        "interactable": True,
                    },
                    {
                        "path": "GameModeScreen/btn_conquestbattle",
                        "interactable": True,
                    },
                ]
            return [
                {
                    "path": "ConquestMode/Root/container_ConquestCarousel",
                    "interactable": True,
                },
                {
                    "path": (
                        "ConquestMode/Root/EnterConquest/"
                        "ActionButtonsAnchor/btn_enter"
                    ),
                    "interactable": True,
                },
                {
                    "path": "GameModeScreen/btn_conquestbattle",
                    "interactable": True,
                },
            ]

        def conquest_tier(self, index):
            self.tier = index
            self.ui_reads = 0

        def click_matching(self, fragment):
            self.clicks.append(fragment)
            if fragment in {"btn_enter", "BasicButton_Tickets"}:
                self.entered = True
            elif fragment == "PlayConquest/btn_start":
                self.started = True

        def click_path(self, fragment):
            self.click_matching(fragment)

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

        @property
        def entered_via_ticket(self):
            return "BasicButton_Tickets" in self.clicks

    class Source:
        def observe(self):
            if not bridge.started:
                return GameObservation("menu", 1, LivePhase.MENU)
            return GameObservation("match", 2, LivePhase.IN_MATCH)

    bridge = DelayedTierBridge()
    center = LiveControlCenter(
        source=Source(),
        bridge=bridge,
        policy=None,
        poll_interval=0,
        sleep=lambda _seconds: None,
    )
    silver = next(
        item for item in LIVE_MODES if item.key == "conquest-silver"
    )

    observation = center.start_mode(silver)

    assert observation.phase == LivePhase.IN_MATCH
    assert bridge.tier == 1
    assert bridge.entered_via_ticket
    assert "btn_enter" not in bridge.clicks


def test_bridge_control_advances_reward_before_starting_next_match():
    class RewardBridge:
        def __init__(self):
            self.claimed = False
            self.clicks = []

        def inspect(self):
            return {"provider": True, "controller": False}

        def battle(self):
            return BridgeBattleState(
                6,
                0,
                True,
                1,
                "ConquestProvingGrounds",
                [],
                [],
            )

        def ui(self):
            if not self.claimed:
                return [
                    {
                        "instance_id": 50,
                        "path": (
                            "ConquestEndOverlay/Root/"
                            "ClaimRewardsCell_Won(Clone)/"
                            "ClaimContainer/btn_claim"
                        ),
                        "label": "下一步",
                        "interactable": True,
                    }
                ]
            return [
                {
                    "instance_id": 51,
                    "path": "ConquestMode/Root/PlayConquest/btn_start",
                    "label": "开战",
                    "interactable": True,
                }
            ]

        def click(self, instance_id):
            self.clicks.append(instance_id)
            if instance_id == 50:
                self.claimed = True

        def click_path(self, fragment):
            self.clicks.append(fragment)

        def click_matching(self, fragment):
            self.clicks.append(fragment)

    class Source:
        def __init__(self):
            self.items = [
                GameObservation("menu", 1, LivePhase.MENU),
                GameObservation("menu", 2, LivePhase.MENU),
                GameObservation("match", 3, LivePhase.IN_MATCH),
            ]

        def observe(self):
            return self.items.pop(0)

    bridge = RewardBridge()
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
        50,
        "PlayConquest/btn_start",
    ]


def test_advance_match_result_claims_conquest_rewards() -> None:
    class ResultBridge:
        def __init__(self):
            self.clicked = False
            self.calls = []

        def inspect(self):
            return {"controller": False}

        def battle(self):
            return BridgeBattleState(
                6,
                0,
                True,
                1,
                "ConquestProvingGrounds",
                [],
                [],
            )

        def ui(self):
            if self.clicked:
                return [
                    {
                        "instance_id": 11,
                        "path": "PlayConquest/btn_start",
                        "label": "开战",
                        "interactable": True,
                    }
                ]
            return [
                {
                    "instance_id": 10,
                    "path": (
                        "SubSceneController/GameModeScreen/ConquestEndOverlay/"
                        "ClaimRewardsCell_Won/ClaimContainer/btn_claim"
                    ),
                    "label": "Next",
                    "interactable": True,
                }
            ]

        def click_path(self, fragment):
            self.calls.append(fragment)

        def click(self, instance_id):
            self.calls.append(instance_id)
            if instance_id == 10:
                self.clicked = True

    bridge = ResultBridge()

    advance_match_result(bridge, timeout=1, sleep=lambda _seconds: None)

    assert bridge.calls == [10]


def test_advance_match_result_waits_for_next_conquest_turn() -> None:
    class ConsecutiveConquestBridge:
        def __init__(self):
            self.battle_calls = 0

        def inspect(self):
            return {"controller": True}

        def battle(self):
            self.battle_calls += 1
            return BridgeBattleState(
                turn=0 if self.battle_calls == 1 else 1,
                energy=0,
                finished=False,
                local_player=1,
                league_def_id="ConquestGold",
                hand=[],
                locations=[],
            )

        def ui(self):
            return []

    bridge = ConsecutiveConquestBridge()

    advance_match_result(
        bridge,
        timeout=1,
        settle_grace=0,
        sleep=lambda _seconds: None,
    )

    assert bridge.battle_calls >= 2


def test_advance_match_result_reports_complete_conquest_run_with_stale_battle() -> None:
    class CompletedRunBridge:
        def inspect(self):
            return {"controller": True}

        def battle(self):
            return BridgeBattleState(
                turn=2,
                energy=0,
                finished=False,
                local_player=1,
                league_def_id="ConquestGold",
                hand=[],
                locations=[],
            )

        def ui(self):
            return [
                {
                    "instance_id": 90,
                    "path": (
                        "ConquestMode/Root/container_Bottom/"
                        "PlayConquest/btn_start"
                    ),
                    "label": "开战",
                    "interactable": True,
                }
            ]

    result = advance_match_result(
        CompletedRunBridge(),
        timeout=1,
        settle_grace=0,
        sleep=lambda _seconds: None,
    )

    assert result is True


def test_advance_match_result_reports_next_conquest_battle() -> None:
    class NextBattleBridge:
        def inspect(self):
            return {"controller": True}

        def battle(self):
            return BridgeBattleState(
                turn=1,
                energy=0,
                finished=False,
                local_player=1,
                league_def_id="ConquestGold",
                hand=[],
                locations=[],
            )

        def ui(self):
            return []

    result = advance_match_result(
        NextBattleBridge(),
        timeout=1,
        settle_grace=0,
        sleep=lambda _seconds: None,
    )

    assert result is False


def test_early_retreat_result_uses_stable_conquest_buttons_without_labels() -> None:
    class EarlyRetreatResultBridge:
        def __init__(self):
            self.step = 0
            self.calls = []
            self.states = [
                [
                    {
                        "instance_id": 81,
                        "path": (
                            "GameView/GameCanvases/EndGameCanvas/SafePanel/"
                            "GameResultsFlowView_Conquest/RootBone/"
                            "ButtonPanel/btn_continue"
                        ),
                        "label": "",
                        "interactable": True,
                    }
                ],
                [
                    {
                        "instance_id": 82,
                        "path": (
                            "GameView/GameCanvases/EndGameCanvas/SafePanel/"
                            "GameResultsFlowView_Conquest/RootBone/"
                            "ButtonPanel/btn_mainMenu"
                        ),
                        "label": "",
                        "interactable": True,
                    }
                ],
                [
                    {
                        "instance_id": 83,
                        "path": (
                            "SubSceneController/BaseScreenContainer/"
                            "GameModeScreen(Clone)/ConquestShopOverlay/"
                            "ConquestEndOverlay/ClaimRewardsCell_Won/"
                            "ClaimContainer/btn_claim"
                        ),
                        "label": "Next",
                        "interactable": True,
                    }
                ],
                [
                    {
                        "instance_id": 84,
                        "path": (
                            "SubSceneController/BaseScreenContainer/"
                            "GameModeScreen(Clone)/MainCanvas/SafePanel/"
                            "ConquestMode(Clone)/Root/container_Bottom/"
                            "PlayConquest/btn_start"
                        ),
                        "label": "Play",
                        "interactable": True,
                    }
                ],
            ]

        def inspect(self):
            return {"controller": self.step == 0}

        def battle(self):
            return BridgeBattleState(
                4,
                1,
                False,
                2,
                "ConquestInfinite",
                [],
                [],
            )

        def ui(self):
            return self.states[min(self.step, len(self.states) - 1)]

        def click(self, instance_id):
            self.calls.append(instance_id)
            self.step += 1

    bridge = EarlyRetreatResultBridge()

    advance_match_result(
        bridge,
        timeout=1,
        settle_grace=0,
        sleep=lambda _seconds: None,
    )

    assert bridge.calls == [81, 82, 83]


def test_advance_match_result_claims_ranked_reward_by_button_path() -> None:
    class RankedRewardBridge:
        def __init__(self):
            self.claimed = False
            self.clicks = []

        def inspect(self):
            return {"controller": not self.claimed}

        def battle(self):
            from snapbot.live.bepinex_backend import BridgeError

            if not self.claimed:
                return BridgeBattleState(
                    6,
                    0,
                    True,
                    1,
                    "Ranked",
                    [],
                    [],
                )
            raise BridgeError("no active battle")

        def ui(self):
            if not self.claimed:
                return [
                    {
                        "instance_id": 71,
                        "path": (
                            "GameView/GameCanvases/GameCanvas/GameUI/"
                            "BottomHudContainer/EndTurnButton/Root/"
                            "Button/EndTurnSDButton"
                        ),
                        "label": "领取奖励",
                        "interactable": True,
                    }
                ]
            return [
                {
                    "instance_id": 72,
                    "path": (
                        "SubSceneController/BaseScreenContainer/"
                        "PlayScreen(Clone)/MainCanvas/SafeArea Bottom/"
                        "PlayScreen_Bottom/btn_start"
                    ),
                    "label": "开战",
                    "interactable": True,
                }
            ]

        def click(self, instance_id):
            self.clicks.append(instance_id)
            if instance_id == 71:
                self.claimed = True

        def click_path(self, _fragment):
            raise AssertionError("ranked reward must use its instance id")

    bridge = RankedRewardBridge()

    advance_match_result(
        bridge,
        timeout=1,
        settle_grace=0,
        sleep=lambda _seconds: None,
    )

    assert bridge.clicks == [71]


def test_advance_match_result_tries_duplicate_claim_buttons() -> None:
    class RewardBridge:
        def __init__(self):
            self.claimed = False
            self.clicks = []

        def inspect(self):
            return {"controller": False}

        def battle(self):
            return BridgeBattleState(
                6,
                0,
                True,
                1,
                "ConquestProvingGrounds",
                [],
                [],
            )

        def ui(self):
            if self.claimed:
                return [
                    {
                        "instance_id": 4,
                        "path": "PlayConquest/btn_start",
                        "label": "开战",
                        "interactable": True,
                    }
                ]
            return [
                {
                    "instance_id": instance_id,
                    "path": "ConquestEndOverlay/ClaimRewardsCell_Won/btn_claim",
                    "label": "下一步",
                    "interactable": True,
                }
                for instance_id in (1, 2, 3)
            ]

        def click(self, instance_id):
            self.clicks.append(instance_id)
            if instance_id == 2:
                self.claimed = True

        def click_path(self, fragment):
            self.clicks.append(fragment)

    bridge = RewardBridge()

    advance_match_result(bridge, timeout=0.05, sleep=lambda _seconds: None)

    assert bridge.claimed
    assert bridge.clicks[:2] == [1, 2]


def test_advance_match_result_clicks_continue_by_instance_id() -> None:
    class ContinueBridge:
        def __init__(self):
            self.clicked = False
            self.calls = []

        def inspect(self):
            return {"controller": not self.clicked}

        def battle(self):
            from snapbot.live.bepinex_backend import BridgeError

            raise BridgeError("battle unavailable on result screen")

        def ui(self):
            if self.clicked:
                return [
                    {
                        "instance_id": 2244393,
                        "path": "PlayConquest/btn_start",
                        "label": "开战",
                        "interactable": True,
                    }
                ]
            return [
                {
                    "instance_id": 2244392,
                    "path": (
                        "GameView/GameCanvases/GameCanvas/GameUI/"
                        "BottomHudContainer/EndTurnButton/Root/Button/"
                        "EndTurnSDButton"
                    ),
                    "label": "继续",
                    "interactable": True,
                }
            ]

        def click_path(self, fragment):
            raise AssertionError(
                f"expected instance click, got path click {fragment}"
            )

        def click(self, instance_id):
            self.calls.append(instance_id)
            if instance_id == 2244392:
                self.clicked = True

    bridge = ContinueBridge()

    advance_match_result(bridge, timeout=1, sleep=lambda _seconds: None)

    assert bridge.calls == [2244392]


def test_advance_match_result_walks_continue_next_claim_and_return() -> None:
    class SettlementBridge:
        def __init__(self):
            self.step = 0
            self.calls = []
            self.states = [
                [
                    {
                        "instance_id": 1,
                        "path": "GameUI/BottomHudContainer/EndTurnButton/EndTurnSDButton",
                        "label": "继续",
                        "interactable": True,
                    }
                ],
                [
                    {
                        "instance_id": 2,
                        "path": "ConquestEndOverlay/ClaimRewardsCell_Won/btn_claim",
                        "label": "下一步",
                        "interactable": True,
                    }
                ],
                [
                    {
                        "instance_id": 3,
                        "path": (
                            "Canvas-Rewards/RewardPanel/"
                            "RewardReceivedView/btn_collect"
                        ),
                        "label": "领取",
                        "interactable": True,
                    }
                ],
                [
                    {
                        "instance_id": 5,
                        "path": "PlayConquest/btn_start",
                        "label": "开战",
                        "interactable": True,
                    }
                ],
                [
                    {
                        "instance_id": 5,
                        "path": "PlayConquest/btn_start",
                        "label": "开战",
                        "interactable": True,
                    }
                ],
            ]

        def inspect(self):
            return {"controller": self.step == 0}

        def battle(self):
            from snapbot.live.bepinex_backend import BridgeError

            raise BridgeError("no battle")

        def ui(self):
            return self.states[min(self.step, len(self.states) - 1)]

        def click_path(self, fragment):
            self.calls.append(fragment)
            self.step += 1

        def click(self, instance_id):
            self.calls.append(instance_id)
            self.step += 1

    bridge = SettlementBridge()

    advance_match_result(bridge, timeout=2, sleep=lambda _seconds: None)

    assert bridge.calls == [
        1,
        2,
        3,
    ]


def test_advance_match_result_accepts_daily_season_xp_cap_prompt() -> None:
    class CapBridge:
        def __init__(self):
            self.confirmed = False
            self.calls = []

        def inspect(self):
            return {"controller": False}

        def battle(self):
            return BridgeBattleState(
                6,
                0,
                True,
                1,
                "Ranked",
                [],
                [],
            )

        def ui(self):
            return [
                {
                    "instance_id": 11,
                    "path": (
                        "SubSceneController/BaseScreenContainer/"
                        "PlayScreen(Clone)/MainCanvas/SafeArea Bottom/"
                        "PlayScreen_Bottom/btn_start"
                    ),
                    "label": "Play",
                    "interactable": True,
                }
            ]

        def dialogs(self):
            if self.confirmed:
                return []
            return [
                {
                    "instance_id": 10,
                    "path": "Canvas-Dialogs/DefaultDialog",
                    "title": "Daily Season XP Limit Reached",
                    "body": (
                        "1000/1000\\nYou will not receive Season XP "
                        "for this game.\\n\\nPlay anyway?"
                    ),
                    "buttons": [
                        {
                            "instance_id": 20,
                            "label": "Yes",
                            "interactable": True,
                        }
                    ],
                }
            ]

        def click(self, instance_id):
            self.calls.append(instance_id)
            self.confirmed = True

    bridge = CapBridge()

    advance_match_result(
        bridge,
        timeout=1,
        settle_grace=0,
        sleep=lambda _seconds: None,
    )

    assert bridge.calls == [20]


def test_bepinex_observation_keeps_terminal_cube_result_on_results_screen() -> None:
    class ResultBridge:
        def __init__(self):
            self.controller = True

        def inspect(self):
            return {"provider": True, "controller": self.controller}

        def ui(self):
            return [
                {
                    "path": "GameResultsFlowView/Result",
                    "interactable": True,
                }
            ]

        def battle(self):
            return BridgeBattleState(
                6,
                0,
                True,
                1,
                "ConquestProvingGrounds",
                [],
                [],
                winner_entity_id=1,
                cube_value=4,
            )

        def locations(self):
            return {}

        def special(self):
            return {}

    bridge = ResultBridge()
    source = BepInExObservationSource(bridge)

    finished = source.observe()
    assert finished is not None
    assert finished.phase == LivePhase.MATCH_ENDED
    assert finished.winner == 0
    assert finished.cubes == 4

    bridge.controller = False
    results = source.observe()

    assert results is not None
    assert results.phase == LivePhase.MATCH_ENDED
    assert results.winner == 0
    assert results.cubes == 4


def test_terminal_winner_never_uses_board_power_as_retreat_result() -> None:
    battle = BridgeBattleState(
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

    assert BepInExObservationSource._terminal_winner(battle) is None


def test_bepinex_observation_recognizes_continue_result_screen() -> None:
    responses = _bridge_responses()
    responses["UI"] = (
        "OK 2244392|GameView/GameCanvases/GameCanvas/GameUI/"
        "BottomHudContainer/EndTurnButton/Root/Button/EndTurnSDButton|"
        "继续|True"
    )
    responses.pop("BATTLE")

    class ResultScreenBridge(FakeBridge):
        def battle(self):
            raise BridgeError("Il2CppException: result screen has no battle state")

    bridge = ResultScreenBridge(responses)
    source = BepInExObservationSource(bridge)

    observation = source.observe()

    assert observation is not None
    assert observation.phase == LivePhase.MATCH_ENDED


def test_bepinex_observation_recognizes_collect_rewards_with_active_controller() -> None:
    responses = _bridge_responses()
    responses["UI"] = (
        "OK 11842986|GameView/GameCanvases/GameCanvas/GameUI/"
        "BottomHudContainer/EndTurnButton/Root/Button/EndTurnSDButton|"
        "Collect Rewards|True"
    )

    class ResultScreenBridge(FakeBridge):
        def battle(self):
            self.calls.append("BATTLE")
            raise BridgeError(
                "Il2CppException: result screen has no battle state"
            )

    bridge = ResultScreenBridge(responses)
    source = BepInExObservationSource(bridge)

    observation = source.observe()

    assert observation is not None
    assert observation.phase == LivePhase.MATCH_ENDED
    assert "BATTLE" in bridge.calls


def test_bridge_control_advances_collect_rewards_after_battle_error() -> None:
    class CollectRewardsBridge:
        def __init__(self):
            self.state = "result"
            self.calls = []
            self.clicks = []

        def inspect(self):
            return {
                "provider": True,
                "controller": self.state in {"result", "match"},
            }

        def battle(self):
            self.calls.append("BATTLE")
            if self.state == "result":
                raise BridgeError(
                    "Il2CppException: result screen has no battle state"
                )
            if self.state == "ready":
                raise BridgeError("no active battle")
            return BridgeBattleState(
                1,
                1,
                False,
                1,
                "RankedIntermediate",
                [],
                [],
            )

        def ui(self):
            if self.state == "result":
                return [
                    {
                        "instance_id": 50,
                        "path": (
                            "GameView/GameCanvases/GameCanvas/GameUI/"
                            "BottomHudContainer/EndTurnButton/Root/Button/"
                            "EndTurnSDButton"
                        ),
                        "label": "Collect Rewards",
                        "interactable": True,
                    }
                ]
            if self.state == "ready":
                return [
                    {
                        "instance_id": 51,
                        "path": (
                            "PlayScreen/MainCanvas/SafeArea Bottom/"
                            "PlayScreen_Bottom/btn_start"
                        ),
                        "label": "Play",
                        "interactable": True,
                    }
                ]
            return []

        def click(self, instance_id):
            self.clicks.append(instance_id)
            if instance_id == 50:
                self.state = "ready"
            elif instance_id == 51:
                self.state = "match"

        def click_matching(self, fragment):
            self.clicks.append(fragment)

        def locations(self):
            return {0: 1, 1: 2, 2: 3}

        def special(self):
            return {}

    bridge = CollectRewardsBridge()
    center = LiveControlCenter(
        source=BepInExObservationSource(bridge),
        bridge=bridge,
        policy=None,
        poll_interval=0,
        sleep=lambda _seconds: None,
    )

    observation = center.start_mode(LIVE_MODES[1])

    assert observation.phase == LivePhase.IN_MATCH
    assert bridge.clicks == [50, 51]


def test_bepinex_battle_error_does_not_treat_end_turn_as_result() -> None:
    responses = _bridge_responses()
    responses["UI"] = (
        "OK 11842987|GameView/GameCanvases/GameCanvas/GameUI/"
        "BottomHudContainer/EndTurnButton/Root/Button/EndTurnSDButton|"
        "End Turn|True"
    )

    class BattleErrorBridge(FakeBridge):
        def battle(self):
            raise BridgeError("Il2CppException: transient battle read failure")

    source = BepInExObservationSource(BattleErrorBridge(responses))

    assert source.observe() is None


def test_bepinex_observation_recognizes_continue_button_outside_end_turn_widget() -> None:
    responses = _bridge_responses()
    responses["UI"] = (
        "OK 2245000|GameView/ReconnectOverlay/BasicButton(Clone)|"
        "继续|True"
    )
    responses.pop("BATTLE")

    class ResultScreenBridge(FakeBridge):
        def battle(self):
            raise BridgeError("Il2CppException: result overlay has no battle state")

    bridge = ResultScreenBridge(responses)
    source = BepInExObservationSource(bridge)

    observation = source.observe()

    assert observation is not None
    assert observation.phase == LivePhase.MATCH_ENDED


def test_bepinex_observation_recognizes_early_retreat_conquest_result_by_path() -> None:
    responses = _bridge_responses()
    responses["INSPECT"] = "OK provider=True controller=True"
    responses["UI"] = (
        "OK 81|GameView/GameCanvases/EndGameCanvas/SafePanel/"
        "GameResultsFlowView_Conquest/RootBone/ButtonPanel/btn_continue||True"
    )
    responses["BATTLE"] = (
        "OK turn=4;energy=1;finished=False;localPlayer=2;"
        "league=ConquestInfinite;cubeValue=1;winnerEntityId=2"
    )

    source = BepInExObservationSource(FakeBridge(responses))
    observation = source.observe()

    assert observation is not None
    assert observation.phase == LivePhase.MATCH_ENDED


def test_bepinex_observation_infers_winner_when_game_winner_is_delayed() -> None:
    bridge = FakeBridge(_bridge_responses())
    bridge.responses["BATTLE"] = (
        "OK turn=6;energy=0;finished=True;localPlayer=2;"
        "cubeValue=4;league=ConquestProvingGrounds;"
        "loc0=15:Ruins:p1=2:p2=8:winner=8;"
        "loc1=16:Wakanda:p1=8:p2=0:winner=2;"
        "loc2=17:Nexus:p1=1:p2=5:winner=8"
    )
    source = BepInExObservationSource(bridge)

    observation = source.observe()

    assert observation is not None
    assert observation.phase == LivePhase.MATCH_ENDED
    assert observation.winner == 1
    assert observation.cubes == 4


def test_bepinex_observation_waits_out_incomplete_finished_state(
    monkeypatch,
) -> None:
    responses = _bridge_responses()
    responses["BATTLE"] = (
        "OK turn=0;energy=0;finished=True;localPlayer=1;"
        "localIsPlayer1=True;cubeValue=0"
    )
    responses["UI"] = (
        "OK 3|GameView/GameCanvases/GameCanvas/GameUI/"
        "BottomHudContainer/EndTurnButton/Root/Button/"
        "EndTurnSDButton|End Turn|True"
    )
    clock = [100.0]
    monkeypatch.setattr(
        "snapbot.live.bepinex_backend.time.monotonic",
        lambda: clock[0],
    )
    bridge = FakeBridge(responses)
    source = BepInExObservationSource(bridge)

    assert source.observe() is None

    clock[0] += 6.0
    assert source.observe() is None

    responses["BATTLE"] = (
        "OK turn=6;energy=2;finished=False;localPlayer=1;"
        "localIsPlayer1=True;"
        "loc1=16:GammaLab:friendly=39:opponent=29:winner=1;"
        "loc1card0=0:35:Hulk:16"
    )

    observation = source.observe()

    assert observation is not None
    assert observation.phase == LivePhase.IN_MATCH
    assert observation.turn == 6
    assert sum(not location["blocked"] for location in observation.locations) == 1
    assert observation.locations[1]["def_id"] == "GammaLab"


def test_bepinex_observation_prefers_live_battle_over_continue_label() -> None:
    responses = _bridge_responses()
    responses["UI"] += (
        ";2|GameView/ReconnectOverlay/BasicButton(Clone)|Continue|True"
    )
    bridge = FakeBridge(responses)

    observation = BepInExObservationSource(bridge).observe()

    assert observation is not None
    assert observation.phase == LivePhase.IN_MATCH
    assert observation.turn == 2
