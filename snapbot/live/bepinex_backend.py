"""TCP bridge and live observations backed by the in-process BepInEx plugin."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import re
import socket
import time
from typing import Any

from snapbot.cards import location_lane_capacity
from snapbot.live.observation import (
    ActionRef,
    GameObservation,
    LivePhase,
)


class BridgeError(RuntimeError):
    pass


INFINITY_SHOT_ORDER = (
    (1, "SpaceShot"),
    (2, "RealityShot"),
    (4, "TimeShot"),
    (8, "MindShot"),
    (16, "PowerShot"),
    (32, "SoulShot"),
)

LOCATION_TURN_PLAY_LIMITS = {
    "ParkerIndustries": 1,
}


RESULT_ADVANCE_LABELS = frozenset(
    {
        "继续",
        "下一步",
        "领取",
        "主菜单",
        "准备战斗？",
        "Continue",
        "Next",
        "Collect",
        "Main Menu",
        "Ready for battle?",
    }
)

RESULT_SCREEN_MARKERS = (
    "GameResultsFlowView",
    "ConquestEndOverlay",
    "Canvas-Rewards/RewardPanel",
    "ClaimRewardsCell_Won",
    "ButtonPanel/btn_continue",
    "Btn_Continue",
)

RESULT_UI_MARKERS = RESULT_SCREEN_MARKERS + (
    "BottomHudContainer/EndTurnButton",
)

RESULT_CONTINUE_PATHS = (
    "ButtonPanel/btn_continue",
    "ButtonPanel/btn_mainMenu",
)

DAILY_SEASON_XP_CAP_TITLE = "daily season xp limit reached"
DAILY_SEASON_XP_CAP_BODY = "you will not receive season xp for this game"
DAILY_SEASON_XP_CAP_CONFIRM_LABELS = frozenset({"yes", "play anyway"})

MODE_READY_MARKERS = (
    "PlayConquest/btn_start",
    "EnterConquest/ActionButtonsAnchor/btn_enter",
    "btn_conquestbattle",
    (
        "ChampionArenaModeView(Clone)/Root/"
        "container_PlayMatchPanelAnchor/container_matchStart/btn_start"
    ),
    "PlayScreen_Bottom/btn_start",
)


@dataclass(frozen=True)
class BridgeBattleState:
    turn: int
    energy: int
    finished: bool
    local_player: int
    league_def_id: str
    hand: list[dict[str, Any]]
    locations: list[dict[str, Any]]
    played_this_turn: int = 0
    winner_entity_id: int = 0
    cube_value: int = 1
    starting_cube_value: int = 1
    max_cube_value: int = 8
    stakes_multiplier_end: int = 1
    local_is_player1: bool | None = None
    deck: list[str] = field(default_factory=list)
    opponent_hand_count: int = 0
    opponent_deck_count: int = 0
    deck_entities: list[int] = field(default_factory=list)


class BepInExBridgeClient:
    """One-command-per-connection client for the Unity plugin."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 51888,
        timeout: float = 3.0,
    ):
        self.host = host
        self.port = int(port)
        self.timeout = float(timeout)

    def command(self, command: str) -> str:
        if "\r" in command or "\n" in command:
            raise ValueError("bridge command must be a single line")
        try:
            with socket.create_connection(
                (self.host, self.port),
                timeout=self.timeout,
            ) as connection:
                connection.settimeout(self.timeout)
                stream = connection.makefile(
                    mode="rw",
                    encoding="utf-8",
                    newline="\n",
                )
                stream.write(command + "\n")
                stream.flush()
                response = stream.readline().strip()
        except OSError as exc:
            raise BridgeError(f"SNAP BepInEx bridge unavailable: {exc}") from exc
        if not response:
            raise BridgeError(f"empty response for {command!r}")
        return response

    def ok(self, command: str) -> str:
        response = self.command(command)
        if response.startswith("OK"):
            return response[2:].strip()
        if response.startswith("ERR "):
            raise BridgeError(response[4:])
        raise BridgeError(f"unexpected bridge response: {response}")

    def ping(self) -> bool:
        return self.ok("PING") == "pong"

    def inspect(self) -> dict[str, bool]:
        values: dict[str, bool] = {}
        for item in self.ok("INSPECT").split():
            if "=" in item:
                key, value = item.split("=", 1)
                values[key] = value.lower() == "true"
        return values

    def locations(self) -> dict[int, int]:
        result: dict[int, int] = {}
        body = self.ok("LOCATIONS")
        for item in body.split(",") if body else ():
            slot, entity_id = item.split(":", 1)
            result[int(slot)] = int(entity_id)
        return result

    def battle(self) -> BridgeBattleState:
        return self._battle_from_command("BATTLE")

    def match_result(self) -> BridgeBattleState:
        return self._battle_from_command("MATCHRESULT")

    def _battle_from_command(self, command: str) -> BridgeBattleState:
        values: dict[str, str] = {}
        for item in self.ok(command).split(";"):
            if "=" in item:
                key, value = item.split("=", 1)
                values[key] = value

        hand: list[dict[str, Any]] = []
        for slot in range(7):
            raw = values.get(f"hand{slot}")
            if raw is None:
                continue
            parts = raw.split(":")
            entity_id, def_id = parts[:2]
            fields: dict[str, str] = {}
            for part in parts[2:]:
                for prefix in (
                    "quickdraw",
                    "abilitytext",
                    "defcost",
                    "cost",
                    "defpower",
                    "power",
                ):
                    if part.startswith(prefix):
                        fields[prefix] = part.removeprefix(prefix)
                        break
                else:
                    if part.startswith("draggable"):
                        fields["draggable"] = part.removeprefix("draggable")
            current_cost = int(fields.get("cost", fields.get("defcost", 0)))
            initial_cost = int(fields.get("defcost", current_cost))
            current_power = int(fields.get("power", fields.get("defpower", 0)))
            hand.append(
                {
                    "slot": len(hand),
                    "entity_id": int(entity_id),
                    "def_id": def_id,
                    "cost": current_cost,
                    "initial_cost": initial_cost,
                    "power": current_power,
                    "quickdraw": (
                        fields.get("quickdraw", "false").lower() == "true"
                    ),
                    "ability_text_def_id": (
                        fields.get("abilitytext", def_id) or def_id
                    ),
                    "draggable": (
                        fields.get("draggable", "true").lower() == "true"
                    ),
                }
            )

        locations_by_slot: dict[int, dict[str, Any]] = {}
        for slot in range(3):
            raw = values.get(f"loc{slot}")
            if raw is None:
                continue
            parts = raw.split(":")
            if len(parts) < 3:
                continue
            fields = {}
            for item in parts[2:]:
                if "=" in item:
                    key, value = item.split("=", 1)
                    fields[key] = value
            has_relative_power = (
                "friendly" in fields and "opponent" in fields
            )
            player1 = (
                int(fields["friendly"])
                if has_relative_power
                else int(fields.get("p1", "0"))
            )
            player2 = (
                int(fields["opponent"])
                if has_relative_power
                else int(fields.get("p2", "0"))
            )
            locations_by_slot[slot] = {
                "slot": slot,
                "entity_id": int(parts[0]),
                "def_id": parts[1],
                "player1_power": player1,
                "player2_power": player2,
                "winner": int(fields.get("winner", "0")),
                "_relative_power": has_relative_power,
                "friendly": [],
                "opponent": [],
            }

        for slot in range(3):
            location = locations_by_slot.get(slot)
            if location is None:
                continue
            for card_index in range(8):
                raw = values.get(f"loc{slot}card{card_index}")
                if raw is None:
                    continue
                parts = raw.split(":")
                owner, entity_id, def_id, power = parts[:4]
                side = "friendly" if owner == "0" else "opponent"
                card_state: dict[str, Any] = {
                    "entity_id": int(entity_id),
                    "def_id": def_id,
                    "power": int(power),
                    "draggable": False,
                    "activatable": False,
                    "revealed": True,
                    "ability_removed": False,
                    "slot_index": card_index,
                    "resolution_order": 0,
                }
                for part in parts[4:]:
                    lowered = part.lower()
                    if lowered.startswith("draggable"):
                        card_state["draggable"] = lowered.removeprefix(
                            "draggable"
                        ) == "true"
                    elif lowered.startswith("activatable"):
                        card_state["activatable"] = lowered.removeprefix(
                            "activatable"
                        ) == "true"
                    elif lowered.startswith("revealed"):
                        card_state["revealed"] = lowered.removeprefix(
                            "revealed"
                        ) == "true"
                    elif lowered.startswith("textremoved"):
                        card_state["ability_removed"] = (
                            lowered.removeprefix("textremoved") == "true"
                        )
                    elif lowered.startswith("resolution"):
                        try:
                            card_state["resolution_order"] = int(
                                part.removeprefix("resolution")
                            )
                        except ValueError:
                            pass
                    elif lowered.startswith("abilitytext"):
                        ability_text = part.removeprefix("abilitytext")
                        card_state["ability_text_def_id"] = (
                            ability_text or def_id
                        )
                    elif lowered.startswith("quickdraw"):
                        card_state["quickdraw"] = (
                            lowered.removeprefix("quickdraw") == "true"
                        )
                    elif lowered.startswith("defcost"):
                        try:
                            card_state["initial_cost"] = int(
                                part.removeprefix("defcost")
                            )
                        except ValueError:
                            pass
                    elif lowered.startswith("cost"):
                        try:
                            card_state["cost"] = int(
                                part.removeprefix("cost")
                            )
                        except ValueError:
                            pass
                location[side].append(card_state)

        explicit_local_is_player1 = values.get("localIsPlayer1")
        local_is_player1 = (
            explicit_local_is_player1.lower() == "true"
            if explicit_local_is_player1 is not None
            else None
        )
        legacy_locations = [
            location
            for location in locations_by_slot.values()
            if not location.pop("_relative_power", True)
        ]
        if legacy_locations:
            if local_is_player1 is None:
                keep_error = swap_error = 0
                for location in legacy_locations:
                    friendly_sum = sum(
                        int(card.get("power", 0))
                        for card in location["friendly"]
                    )
                    opponent_sum = sum(
                        int(card.get("power", 0))
                        for card in location["opponent"]
                    )
                    p1_power = int(location["player1_power"])
                    p2_power = int(location["player2_power"])
                    keep_error += abs(p1_power - friendly_sum) + abs(
                        p2_power - opponent_sum
                    )
                    swap_error += abs(p2_power - friendly_sum) + abs(
                        p1_power - opponent_sum
                    )
                if keep_error != swap_error:
                    local_is_player1 = keep_error < swap_error
                else:
                    # Legacy responses already encoded a usable pair order.
                    local_is_player1 = True
            if not local_is_player1:
                for location in legacy_locations:
                    location["player1_power"], location["player2_power"] = (
                        location["player2_power"],
                        location["player1_power"],
                    )

        return BridgeBattleState(
            turn=int(values.get("turn", "0")),
            energy=int(values.get("energy", "0")),
            finished=values.get("finished", "False").lower() == "true",
            local_player=int(values.get("localPlayer", "0")),
            local_is_player1=local_is_player1,
            league_def_id=values.get("league", ""),
            hand=hand,
            locations=[
                locations_by_slot[slot]
                for slot in range(3)
                if slot in locations_by_slot
            ],
            played_this_turn=int(values.get("playedThisTurn", "0")),
            winner_entity_id=int(values.get("winnerEntityId", "0")),
            cube_value=int(values.get("cubeValue", "1")),
            starting_cube_value=int(values.get("startingCubeValue", "1")),
            max_cube_value=int(values.get("maxCubeValue", "8")),
            stakes_multiplier_end=int(
                values.get("stakesEnd", "1").removesuffix(".0")
            ),
            deck=[
                item
                for item in values.get("deck", "").split(",")
                if item
            ],
            opponent_hand_count=int(values.get("opponentHandCount", "0")),
            opponent_deck_count=int(values.get("opponentDeckCount", "0")),
            deck_entities=[
                int(item)
                for item in values.get("deckEntities", "").split(",")
                if item
            ],
        )

    def special(self) -> dict[str, Any]:
        values: dict[str, str] = {}
        for item in self.ok("SPECIAL").split(";"):
            if "=" in item:
                key, value = item.split("=", 1)
                values[key] = value
        nico_eid = int(values.get("nico_eid", "0") or 0)
        nico_spell = int(values.get("nico_spell", "0") or 0)
        mask = int(values.get("thanos_shots_mask", "0") or 0)
        return {
            "nico": (
                {
                    "source_eid": nico_eid,
                    "spell": nico_spell,
                }
                if nico_eid > 0 and nico_spell > 0
                else None
            ),
            "thanos": {
                "quickdraw": mask != 0,
                "loaded_shots": [
                    shot
                    for bit, shot in INFINITY_SHOT_ORDER
                    if mask & bit
                ],
            },
        }

    def ui(self) -> list[dict[str, Any]]:
        body = self.ok("UI")
        rows: list[dict[str, Any]] = []
        for entry in body.split(";") if body else ():
            fields = entry.split("|", 3)
            if len(fields) != 4:
                continue
            instance_id, path, label, interactable = fields
            rows.append(
                {
                    "instance_id": int(instance_id),
                    "path": path,
                    "label": label,
                    "interactable": interactable.lower() == "true",
                }
            )
        return rows

    def dialogs(self) -> list[dict[str, Any]]:
        body = self.ok("DIALOGS")
        dialogs: list[dict[str, Any]] = []
        for entry in body.split(";;") if body else ():
            fields = entry.split("|", 4)
            if len(fields) != 5:
                continue
            instance_id, path, title, dialog_body, raw_buttons = fields
            buttons: list[dict[str, Any]] = []
            for raw_button in raw_buttons.split(",") if raw_buttons else ():
                parts = raw_button.split("^", 2)
                if len(parts) != 3:
                    continue
                buttons.append(
                    {
                        "instance_id": int(parts[0]),
                        "label": parts[1],
                        "interactable": parts[2].lower() == "true",
                    }
                )
            dialogs.append(
                {
                    "instance_id": int(instance_id),
                    "path": path,
                    "title": title,
                    "body": dialog_body,
                    "buttons": buttons,
                }
            )
        return dialogs

    def overlays(self) -> list[dict[str, Any]]:
        body = self.ok("OVERLAYS")
        rows: list[dict[str, Any]] = []
        for entry in body.split(";") if body else ():
            fields = entry.split("|", 1)
            if len(fields) != 2:
                continue
            rows.append(
                {
                    "instance_id": int(fields[0]),
                    "path": fields[1],
                }
            )
        return rows

    def dismiss_overlays(self) -> bool:
        result = self.ok("DISMISSOVERLAYS")
        return bool(result and result != "none")

    def click(self, instance_id: int) -> str:
        return self.ok(f"CLICK {int(instance_id)}")

    def click_pointer(self, instance_id: int) -> str:
        return self.ok(f"CLICKPOINTER {int(instance_id)}")

    def button_screen(self, instance_id: int) -> dict[str, float]:
        result = self.ok(f"BUTTONSCREEN {int(instance_id)}")
        fields = result.split("|")
        if len(fields) != 4:
            raise BridgeError(f"invalid BUTTONSCREEN response: {result!r}")
        return {
            "x": float(fields[0]),
            "y": float(fields[1]),
            "screen_width": int(fields[2]),
            "screen_height": int(fields[3]),
        }

    def scroll_to(self, instance_id: int) -> str:
        return self.ok(f"SCROLLTO {int(instance_id)}")

    def click_path(self, fragment: str) -> str:
        return self.ok(f"CLICKPATH {fragment}")

    def click_ui(self, fragment: str) -> str:
        return self.ok(f"CLICKUI {fragment}")

    def click_matching(self, fragment: str) -> str:
        matches = [
            row
            for row in self.ui()
            if fragment in row["path"] and row["interactable"]
        ]
        if not matches:
            raise BridgeError(f"button path not found: {fragment}")
        if len(matches) > 1:
            visible: list[dict[str, Any]] = []
            for row in matches:
                try:
                    point = self.button_screen(int(row["instance_id"]))
                except (BridgeError, KeyError, TypeError, ValueError):
                    continue
                if (
                    0 <= point["x"] <= point["screen_width"]
                    and 0 <= point["y"] <= point["screen_height"]
                ):
                    visible.append(row)
            if visible:
                matches = visible
        # Unity instance IDs for newer scene objects are normally lower.
        return self.click(int(min(matches, key=lambda row: row["instance_id"])["instance_id"]))

    def mission_claims(self) -> list[dict[str, Any]]:
        result = self.ok("MISSIONCLAIMS")
        body = result.removeprefix("OK").strip()
        claims: list[dict[str, Any]] = []
        for entry in body.split(";") if body else ():
            fields = entry.split("|", 2)
            if len(fields) != 3:
                continue
            claims.append(
                {
                    "instance_id": int(fields[0]),
                    "path": fields[1],
                    "claimable": fields[2].casefold() == "true",
                }
            )
        if claims:
            return claims

        try:
            controls = self.mission_info()
        except BridgeError:
            return claims
        seen = {int(claim["instance_id"]) for claim in claims}
        for control in controls:
            path = str(control.get("path", ""))
            if not (
                "tile_mission_battlepass" in path
                or "tile_base" in path
            ):
                continue
            if not _mission_progress_complete(control.get("texts", ())):
                continue
            instance_id = int(control["instance_id"])
            if instance_id in seen:
                continue
            seen.add(instance_id)
            claims.append(
                {
                    "instance_id": instance_id,
                    "path": path,
                    "claimable": True,
                }
            )
        return claims

    def mission_info(self) -> list[dict[str, Any]]:
        body = self.ok("MISSIONINFO")
        controls: list[dict[str, Any]] = []
        for entry in body.split(";;") if body else ():
            fields = entry.split("|", 5)
            if len(fields) != 6:
                continue
            instance_id, path, label, interactable, texts, nodes = fields
            controls.append(
                {
                    "instance_id": int(instance_id),
                    "path": path,
                    "label": label,
                    "interactable": interactable.casefold() == "true",
                    "texts": [
                        text
                        for text in texts.split("~")
                        if text
                    ],
                    "nodes": [
                        node
                        for node in nodes.split("~")
                        if node
                    ],
                }
            )
        return controls

    def collection_claims(self) -> list[dict[str, Any]]:
        body = self.ok("COLLECTIONCLAIMS")
        claims: list[dict[str, Any]] = []
        for entry in body.split(";") if body else ():
            fields = entry.split("|", 4)
            if len(fields) != 5:
                continue
            claims.append(
                {
                    "instance_id": int(fields[0]),
                    "index": int(fields[1]),
                    "claimed": fields[2].casefold() == "true",
                    "claimable": fields[3].casefold() == "true",
                    "path": fields[4],
                }
            )
        return claims

    def collection_targets(self) -> list[dict[str, Any]]:
        targets: list[dict[str, Any]] = []
        for entry in self.ok("COLLECTIONTARGETS").split(";"):
            fields = entry.split("|", 3)
            if len(fields) != 4:
                continue
            targets.append(
                {
                    "data_index": int(fields[0]),
                    "index": int(fields[1]),
                    "claimed": fields[2].casefold() == "true",
                    "claimable": fields[3].casefold() == "true",
                }
            )
        return targets

    def collection_scroll(self, data_index: int) -> str:
        return self.ok(f"COLLECTIONSCROLL {int(data_index)}")

    def clan_bounty_state(self) -> dict[str, Any]:
        body = self.ok("BOUNTYSTATE")
        try:
            payload = json.loads(body)
        except json.JSONDecodeError as exc:
            raise BridgeError(
                f"invalid BOUNTYSTATE response: {body[:200]!r}"
            ) from exc
        if not isinstance(payload, dict):
            raise BridgeError("BOUNTYSTATE response must be an object")
        payload.setdefault("offers", [])
        payload.setdefault("active", [])
        return payload

    def team_clash_state(self) -> dict[str, Any]:
        body = self.ok("TEAMUPSTATE")
        try:
            payload = json.loads(body)
        except json.JSONDecodeError as exc:
            raise BridgeError(
                f"invalid TEAMUPSTATE response: {body[:200]!r}"
            ) from exc
        if not isinstance(payload, dict):
            raise BridgeError("TEAMUPSTATE response must be an object")
        return payload

    def select_team_clash_group(self, deck_group_id: str) -> str:
        return self.ok(f"TEAMUPSELECT {deck_group_id}")

    def select_team_clash_prebuilt_deck(self, deck_group_id: str) -> str:
        return self.ok(f"TEAMUPSELECTDECK {deck_group_id}")

    def claim_team_clash_mission(self, mission_id: str) -> str:
        return self.ok(f"TEAMUPCLAIM {mission_id}")

    def claim_team_clash_reward(self, milestone_index: int) -> str:
        return self.ok(f"TEAMUPCLAIMREWARD {int(milestone_index)}")

    def close_team_clash_reward_track(self) -> str:
        return self.ok("TEAMUPCLOSETRACK")

    def grab_clan_bounty(self, mission_id: str) -> str:
        return self.ok(f"GRABBOUNTY {mission_id}")

    def claim_clan_bounty(self, mission_id: str) -> str:
        return self.ok(f"CLAIMBOUNTY {mission_id}")

    def decks(self) -> list[dict[str, Any]]:
        body = self.ok("DECKS")
        try:
            payload = json.loads(body)
        except json.JSONDecodeError as exc:
            raise BridgeError(
                f"invalid DECKS response: {body[:200]!r}"
            ) from exc
        if not isinstance(payload, list):
            raise BridgeError("DECKS response must be a list")
        return [
            dict(item)
            for item in payload
            if isinstance(item, dict)
        ]

    def card_shop_offers(self) -> list[dict[str, Any]]:
        body = self.ok("CARDSHOP")
        try:
            payload = json.loads(body)
        except json.JSONDecodeError as exc:
            raise BridgeError(
                f"invalid CARDSHOP response: {body[:200]!r}"
            ) from exc
        if not isinstance(payload, list):
            raise BridgeError("CARDSHOP response must be an array")
        return [
            dict(item)
            for item in payload
            if isinstance(item, dict)
        ]

    def battlepass_caches(self) -> list[dict[str, Any]]:
        body = self.ok("BATTLEPASSCACHES")
        try:
            payload = json.loads(body)
        except json.JSONDecodeError as exc:
            raise BridgeError(
                f"invalid BATTLEPASSCACHES response: {body[:200]!r}"
            ) from exc
        if not isinstance(payload, list):
            raise BridgeError("BATTLEPASSCACHES response must be an array")
        return [
            dict(item)
            for item in payload
            if isinstance(item, dict) and int(item.get("button_id") or 0) != 0
        ]

    def select_deck(self, slot: int) -> str:
        return self.ok(f"SELECTDECK {int(slot)}")

    def conquest_tier(self, tier_index: int) -> str:
        return self.ok(f"CONQUEST {int(tier_index)}")

    def stage(self, card_entity_id: int, location_entity_id: int) -> str:
        return self.ok(f"STAGE {int(card_entity_id)} {int(location_entity_id)}")

    def zoom(self, card_entity_id: int) -> str:
        return self.ok(f"ZOOM {int(card_entity_id)}")

    def unzoom(self, card_entity_id: int) -> str:
        return self.ok(f"UNZOOM {int(card_entity_id)}")

    def activate(self, card_entity_id: int) -> str:
        return self.ok(f"ACTIVATE {int(card_entity_id)}")

    def end_turn(self) -> str:
        return self.ok("ENDTURN")


def end_conquest_match(
    bridge: BepInExBridgeClient,
    *,
    timeout: float = 45.0,
    sleep=time.sleep,
) -> None:
    """End a Conquest battle using retreat, direct retreat, then concede."""

    deadline = time.monotonic() + timeout
    while time.monotonic() <= deadline:
        if not bridge.inspect().get("controller"):
            return
        try:
            battle = bridge.battle()
        except BridgeError:
            battle = None
        if battle is not None and not battle.finished:
            return
        rows = bridge.ui()
        paths = "\n".join(row["path"] for row in rows)
        try:
            direct_retreat = next(
                (
                    row
                    for row in rows
                    if "Prompt_Base_Retreat" in row["path"]
                    and "btn_blue_RetreatNow" in row["path"]
                    and row["interactable"]
                ),
                None,
            )
            if direct_retreat is not None:
                bridge.click(int(direct_retreat["instance_id"]))
            else:
                concede = next(
                    (
                        row
                        for row in rows
                        if "Prompt_ConcedeBattle" in row["path"]
                        and "Contents/MessageAnchor/ButtonContainer/btn_hex_red"
                        in row["path"]
                        and row["interactable"]
                    ),
                    None,
                )
                if concede is not None:
                    bridge.click(int(concede["instance_id"]))
                elif "ConcedeBattleButton" in paths:
                    bridge.click_path("ConcedeBattleButton")
                elif any(
                    "BottomHudContainer/EndTurnButton" in row["path"]
                    and row["label"] == "主菜单"
                    and row["interactable"]
                    for row in rows
                ):
                    bridge.click_path("EndTurnSDButton")
                elif "BottomHudContainer/RetreatButton" in paths:
                    bridge.click_path(
                        "BottomHudContainer/RetreatButton/"
                        "Root/Button/RetreatSDButton"
                    )
        except BridgeError:
            pass
        sleep(0.25)
    raise TimeoutError("timed out ending Conquest match")


def advance_match_result(
    bridge: BepInExBridgeClient,
    *,
    timeout: float = 30.0,
    settle_grace: float = 0.0,
    sleep=time.sleep,
) -> bool:
    """Advance result pages and report whether a Conquest run is complete."""

    deadline = time.monotonic() + timeout
    ready_polls = 0
    ready_since: float | None = None
    while time.monotonic() <= deadline:
        controller_active = bridge.inspect().get("controller", False)
        try:
            battle = bridge.battle()
        except BridgeError:
            battle = None
        rows = bridge.ui()
        paths = "\n".join(row["path"] for row in rows)
        result_button = _result_advance_button(
            rows,
            include_end_turn_button=(
                not controller_active
                or battle is None
                or battle.finished
            ),
        )
        result_screen_visible = (
            result_button is not None
            or any(marker in paths for marker in RESULT_SCREEN_MARKERS)
        )
        mode_ready = any(
            marker in paths for marker in MODE_READY_MARKERS
        )
        if (
            controller_active
            and battle is not None
            and battle.turn > 0
            and not battle.finished
            and not result_screen_visible
            and not mode_ready
        ):
            return False
        handled = False
        try:
            if confirm_daily_season_xp_cap(bridge, sleep=sleep):
                handled = True
                continue
            error_close = next(
                (
                    row
                    for row in rows
                    if "Canvas-Dialogs/ErrorPanel/" in row["path"]
                    and "btn_hex_red" in row["path"]
                    and row["interactable"]
                ),
                None,
            )
            if error_close is not None:
                bridge.click(int(error_close["instance_id"]))
                handled = True
            elif any(
                "TapToSkipButton" in row["path"] and row["interactable"]
                for row in rows
            ):
                bridge.click_path("TapToSkipButton")
                handled = True
            elif "ClaimRewardsCell_Won" in paths and "btn_claim" in paths:
                claim_buttons = [
                    row
                    for row in rows
                    if "ClaimRewardsCell_Won" in row["path"]
                    and "btn_claim" in row["path"]
                    and row["interactable"]
                ]
                for claim_button in claim_buttons:
                    bridge.click(int(claim_button["instance_id"]))
                    sleep(0.25)
                    rows = bridge.ui()
                    if not any(
                        "ClaimRewardsCell_Won" in row["path"]
                        and "btn_claim" in row["path"]
                        and row["interactable"]
                        for row in rows
                    ):
                        break
                handled = True
            elif any(
                "Canvas-Rewards/RewardPanel" in row["path"]
                and "btn_collect" in row["path"]
                and row["interactable"]
                for row in rows
            ):
                collect = next(
                    row
                    for row in rows
                    if "Canvas-Rewards/RewardPanel" in row["path"]
                    and "btn_collect" in row["path"]
                    and row["interactable"]
                )
                bridge.click(int(collect["instance_id"]))
                handled = True
            elif (
                web_reward := next(
                    (
                        row
                        for row in rows
                        if row.get("interactable")
                        and "WebPurchaseRewardPreviewView" in row["path"]
                        and "ClaimButton" in row["path"]
                    ),
                    None,
                )
            ) is not None:
                bridge.click(int(web_reward["instance_id"]))
                handled = True
            elif result_button is not None:
                bridge.click(int(result_button["instance_id"]))
                handled = True
        except BridgeError:
            pass
        if not handled:
            paths = "\n".join(row["path"] for row in rows)
            result_ui_visible = any(
                marker in paths for marker in RESULT_UI_MARKERS
            )
            mode_ready = any(
                marker in paths for marker in MODE_READY_MARKERS
            )
            ready_polls = ready_polls + 1 if mode_ready else 0
            if mode_ready and not result_ui_visible:
                now = time.monotonic()
                ready_since = now if ready_since is None else ready_since
                if ready_polls >= 2 and now - ready_since >= settle_grace:
                    return True
            else:
                ready_since = None
        sleep(0.25)
    raise TimeoutError("timed out advancing match result")


def _normalized_text(value: str) -> str:
    text = re.sub(r"<[^>]+>", " ", value)
    return " ".join(text.replace("\\n", " ").split()).casefold()


def daily_season_xp_cap_dialog(
    dialogs: list[dict[str, Any]],
) -> dict[str, Any] | None:
    for dialog in dialogs:
        title = _normalized_text(str(dialog.get("title", "")))
        body = _normalized_text(str(dialog.get("body", "")))
        if (
            DAILY_SEASON_XP_CAP_TITLE in title
            or DAILY_SEASON_XP_CAP_BODY in body
        ):
            return dialog
    return None


def confirm_daily_season_xp_cap(bridge, *, sleep=time.sleep) -> bool:
    """Choose "play anyway" on SNAP's daily Season Pass XP cap dialog."""

    dialogs = getattr(bridge, "dialogs", None)
    if dialogs is None:
        return False
    try:
        active = daily_season_xp_cap_dialog(dialogs())
    except BridgeError:
        return False
    if active is None:
        return False
    button = next(
        (
            item
            for item in active.get("buttons", ())
            if item.get("interactable")
            and _normalized_text(str(item.get("label", "")))
            in DAILY_SEASON_XP_CAP_CONFIRM_LABELS
        ),
        None,
    )
    if button is None:
        return False
    bridge.click(int(button["instance_id"]))
    sleep(0.25)
    return True


class BepInExObservationSource:
    """Read the live match directly from the Unity object graph."""

    AFFORDABLE_CARD_GRACE = 12.0
    TURN_START_GRACE_SECONDS = 5.0

    def __init__(
        self,
        bridge: BepInExBridgeClient,
        *,
        registry: Any | None = None,
        deck_def_ids: list[str] | None = None,
        empty_turn_grace: float = 3.0,
        turn_start_grace: float | None = None,
    ):
        self.bridge = bridge
        self.registry = registry
        self._initial_deck_defs = list(deck_def_ids or [])
        self._original_deck_eids: set[int] = set()
        self._deck_identity_by_eid: dict[int, str] = {}
        self._revision = 0
        self._turn_started_at = 0.0
        self._active_turn = -1
        self._galactus_match_started = False
        self._galactus_active_eids: set[int] = set()
        self._galactus_herald_eid: int | None = None
        self._galactus_initial_board_eids: set[int] = set()
        self._turn_ready = False
        self._turn_energy_limit = 0
        self._last_ui_energy = 0
        self._stale_ui_energy: int | None = None
        self._last_terminal_result: tuple[int | None, int] | None = None
        self._terminal_result_pending_since: float | None = None
        self.empty_turn_grace = float(empty_turn_grace)
        self.turn_start_grace = (
            self.TURN_START_GRACE_SECONDS
            if turn_start_grace is None
            else float(turn_start_grace)
        )

    def observe(self) -> GameObservation | None:
        try:
            inspect = self.bridge.inspect()
            ui = self.bridge.ui()
            if not inspect.get("controller"):
                self._reset_turn_tracking()
                phase = (
                    LivePhase.MATCH_ENDED
                    if any(
                        "GameResultsFlowView" in row["path"] for row in ui
                    )
                    else LivePhase.MENU
                )
                if (
                    phase == LivePhase.MATCH_ENDED
                    and not self._terminal_result_complete()
                ):
                    self._capture_terminal_result()
                    if self._terminal_result_still_pending():
                        return None
                winner, cubes = (
                    self._last_terminal_result
                    if phase == LivePhase.MATCH_ENDED
                    and self._last_terminal_result is not None
                    else (None, 0)
                )
                if phase == LivePhase.MENU:
                    self._last_terminal_result = None
                    self._terminal_result_pending_since = None
                digest = self._digest(inspect, ui)
                self._revision += 1
                return GameObservation(
                    digest,
                    self._revision,
                    phase,
                    visible_warnings=[] if phase != LivePhase.MATCH_ENDED else [],
                    winner=winner,
                    cubes=cubes,
                )

            if self._is_explicit_result_screen(ui):
                self._reset_turn_tracking()
                if not self._terminal_result_complete():
                    self._capture_terminal_result()
                    if self._terminal_result_still_pending():
                        return None
                winner, cubes = (
                    self._last_terminal_result
                    if self._last_terminal_result is not None
                    else (None, 0)
                )
                digest = self._digest(inspect, ui)
                self._revision += 1
                return GameObservation(
                    digest,
                    self._revision,
                    LivePhase.MATCH_ENDED,
                    stake=max(1, cubes),
                    winner=winner,
                    cubes=cubes,
                )

            try:
                battle = self.bridge.battle()
            except BridgeError:
                result_button = _result_button_after_battle_error(ui)
                if result_button is None and not self._is_result_screen(ui):
                    return None
                self._reset_turn_tracking()
                winner, cubes = (
                    self._last_terminal_result
                    if self._last_terminal_result is not None
                    else (None, 0)
                )
                digest = self._digest(inspect, ui)
                self._revision += 1
                return GameObservation(
                    digest,
                    self._revision,
                    LivePhase.MATCH_ENDED,
                    stake=max(1, cubes),
                    winner=winner,
                    cubes=cubes,
                )
            bridge_energy = max(0, battle.energy)
            ui_energy = max(0, _ui_energy(ui))
            if not battle.finished and battle.turn > 0:
                self._last_terminal_result = None
                self._terminal_result_pending_since = None
            now = time.monotonic()
            turn_changed = (
                battle.turn > 0
                and (
                    self._active_turn < 0
                    or battle.turn > self._active_turn
                    or (
                        battle.turn == 1
                        and self._active_turn != 1
                    )
                )
            )
            if turn_changed and self._last_ui_energy > bridge_energy:
                # The Energy/SDButton text often stays on the previous turn's
                # value for a few frames. Ignore that exact value until the
                # UI changes or the bridge catches up.
                self._stale_ui_energy = self._last_ui_energy
            if (
                self._active_turn < 0
                and battle.turn == 1
                and bridge_energy > 0
                and ui_energy > max(2, bridge_energy)
            ):
                # A fresh observation source can first see an old turn/match
                # energy label. Turn one cannot start above two without a
                # bridge-confirmed bonus.
                self._stale_ui_energy = ui_energy
            effective_ui_energy = ui_energy
            if self._stale_ui_energy is not None:
                if (
                    ui_energy == self._stale_ui_energy
                    and ui_energy > bridge_energy
                ):
                    effective_ui_energy = 0
                else:
                    self._stale_ui_energy = None
            energy = max(bridge_energy, effective_ui_energy)
            if turn_changed:
                self._active_turn = battle.turn
                self._turn_started_at = now
                self._turn_ready = False
            if (
                battle.turn > 0
                and energy > 0
                and now - self._turn_started_at >= self.turn_start_grace
            ):
                self._turn_ready = True
                self._turn_energy_limit = max(
                    self._turn_energy_limit,
                    energy,
                )
            locations = self.bridge.locations()
            try:
                special_state = self.bridge.special()
            except BridgeError:
                special_state = {}
            digest = self._digest(inspect, ui, battle, locations)
            self._revision += 1
            if battle.finished:
                if ui_energy > 0:
                    self._stale_ui_energy = ui_energy
                winner = self._terminal_winner(battle)
                self._remember_terminal_result(
                    winner,
                    battle.cube_value,
                )
                if not self._terminal_result_complete():
                    if self._terminal_result_pending_since is None:
                        self._terminal_result_pending_since = time.monotonic()
                    # Location-changing reveals such as Galactus can briefly
                    # expose a finished flag with no winner/cube result while
                    # the controller is still alive. An incomplete flag is not
                    # a match result; wait for the real result or for play to
                    # resume on the next turn.
                    return None
                self._reset_turn_tracking()
                return GameObservation(
                    digest,
                    self._revision,
                    LivePhase.MATCH_ENDED,
                    stake=max(1, battle.cube_value),
                    winner=winner,
                    cubes=battle.cube_value,
                )
            if battle.turn <= 0:
                self._galactus_match_started = False
                self._galactus_active_eids.clear()
                self._galactus_herald_eid = None
                self._galactus_initial_board_eids.clear()
                if ui_energy > 0:
                    self._stale_ui_energy = ui_energy
                self._reset_turn_tracking()
                return GameObservation(
                    digest,
                    self._revision,
                    LivePhase.MENU,
                )

            hand = [
                {
                    "slot": card["slot"],
                    "def_id": card["def_id"],
                    "cost": card["cost"],
                    "initial_cost": card.get(
                        "initial_cost",
                        card["cost"],
                    ),
                    "power": card["power"],
                    "quickdraw": bool(card.get("quickdraw", False)),
                    "ability_text_def_id": card.get(
                        "ability_text_def_id",
                        card["def_id"],
                    ),
                    "entity_id": card["entity_id"],
                    "draggable": card["draggable"],
                }
                for card in battle.hand
            ]
            for card in battle.hand:
                self._deck_identity_by_eid[int(card["entity_id"])] = str(
                    card["def_id"]
                )
            for location in battle.locations:
                for card in location.get("friendly", ()):
                    self._deck_identity_by_eid[int(card["entity_id"])] = str(
                        card["def_id"]
                    )
            if not self._original_deck_eids:
                self._original_deck_eids = set(battle.deck_entities)
                self._original_deck_eids.update(
                    int(card["entity_id"]) for card in battle.hand
                )
                self._original_deck_eids.update(
                    int(card["entity_id"])
                    for location in battle.locations
                    for card in location.get("friendly", ())
                )
            remaining_deck: list[str] = []
            unknown_deck_slots = 0
            for entity_id in battle.deck_entities:
                known_def = self._deck_identity_by_eid.get(entity_id)
                if known_def is None:
                    unknown_deck_slots += 1
                else:
                    remaining_deck.append(known_def)
            unseen_pool = list(self._initial_deck_defs)
            for entity_id in sorted(self._original_deck_eids):
                known_def = self._deck_identity_by_eid.get(entity_id)
                if known_def in unseen_pool:
                    unseen_pool.remove(known_def)
            remaining_deck.extend(sorted(unseen_pool)[:unknown_deck_slots])
            if not self._initial_deck_defs:
                remaining_deck = [
                    str(def_id)
                    for def_id in battle.deck
                    if def_id and str(def_id) != "None"
                ]
            board: list[list[list[dict[str, Any]]]] = [
                [[], [], []],
                [[], [], []],
            ]
            rendered_locations: list[dict[str, Any]] = []
            by_slot = {int(location["slot"]): location for location in battle.locations}
            active_slots = sorted(by_slot)
            lane_capacities: dict[int, int] = {}
            for slot in range(3):
                location = by_slot.get(slot, {})
                board[0][slot] = list(location.get("friendly", []))
                board[1][slot] = list(location.get("opponent", []))
                location_def_id = str(location.get("def_id", ""))
                lane_capacities[slot] = location_lane_capacity(
                    self.registry,
                    location_def_id,
                    default=4,
                )
                rendered_locations.append(
                    {
                        "def_id": location_def_id,
                        "entity_id": locations.get(
                            slot,
                            location.get("entity_id"),
                        ),
                        "player1_power": location.get("player1_power", 0),
                        "player2_power": location.get("player2_power", 0),
                        "blocked": slot not in by_slot,
                    }
                )
            if battle.turn == 1 and not self._galactus_match_started:
                self._galactus_match_started = True
                self._galactus_active_eids.clear()
                self._galactus_herald_eid = None
                self._galactus_initial_board_eids = {
                    int(card["entity_id"])
                    for lane in board[0]
                    for card in lane
                }
            friendly_board_cards = [
                card for lane in board[0] for card in lane
            ]
            for card in list(hand) + friendly_board_cards:
                if str(card.get("def_id", "")) == "GalactusFirstSteps":
                    entity_id = int(card["entity_id"])
                    if entity_id not in self._galactus_active_eids:
                        self._galactus_active_eids.add(entity_id)
                        self._galactus_initial_board_eids.update(
                            int(item["entity_id"])
                            for item in friendly_board_cards
                        )
            galactus_in_zone = bool(self._galactus_active_eids)
            if galactus_in_zone and self._galactus_herald_eid is None:
                revealed_characters = sorted(
                    (
                        card
                        for card in friendly_board_cards
                        if card.get("revealed", True)
                        and int(card["entity_id"])
                        not in self._galactus_initial_board_eids
                        and (
                            self.registry is None
                            or (
                                (spec := self.registry.try_card(
                                    str(card.get("def_id", ""))
                                ))
                                is not None
                                and spec.kind == "character"
                            )
                        )
                    ),
                    key=lambda card: (
                        int(card.get("resolution_order", 0) or 0),
                        int(card.get("slot_index", 99) or 99),
                    ),
                )
                if revealed_characters:
                    self._galactus_herald_eid = int(
                        revealed_characters[0]["entity_id"]
                    )
            for card in list(hand) + friendly_board_cards:
                if str(card.get("def_id", "")) == "GalactusFirstSteps":
                    card["herald_eid"] = self._galactus_herald_eid
                    spec = (
                        self.registry.try_card("GalactusFirstSteps")
                        if self.registry is not None
                        else None
                    )
                    base_power = int(
                        spec.power if spec is not None else 11
                    )
                    card["galactus_bonus_power"] = max(
                        0,
                        int(card.get("power", base_power) or base_power)
                        - base_power,
                    )

            end_turn_buttons = [
                row
                for row in ui
                if "BottomHudContainer/EndTurnButton" in row["path"]
                and row["interactable"]
            ]
            end_turn_pending = any(
                _is_undo_end_turn_label(str(row.get("label", "")))
                for row in end_turn_buttons
            )
            retreat_available = any(
                "BottomHudContainer/RetreatButton" in row["path"]
                and row["interactable"]
                for row in ui
            )
            end_turn_ready = any(
                not _is_transitional_end_turn_label(
                    str(row.get("label", ""))
                )
                for row in end_turn_buttons
            )
            # "Playing..." can remain on screen after a completed reveal or
            # turn transition. It blocks input during the start grace, but a
            # stuck transitional label must not suppress every action forever
            # while the bridge already reports an active, energized turn.
            staging_ready = (
                (end_turn_ready or self._turn_ready)
                and not end_turn_pending
            )
            actions: list[ActionRef] = []
            if staging_ready and self._turn_ready:
                location_play_limits = [
                    LOCATION_TURN_PLAY_LIMITS[def_id]
                    for location in rendered_locations
                    if (
                        def_id := str(location.get("def_id", ""))
                    )
                    in LOCATION_TURN_PLAY_LIMITS
                ]
                turn_play_limit = min(
                    location_play_limits,
                    default=None,
                )
                play_limit_reached = (
                    turn_play_limit is not None
                    and battle.played_this_turn >= turn_play_limit
                )
                turn_elapsed = (
                    now - self._turn_started_at
                )
                if not play_limit_reached:
                    for card in hand:
                        if (
                            not card.get("draggable")
                            and turn_elapsed < self.empty_turn_grace
                        ):
                            continue
                        for lane in active_slots:
                            if (
                                card["cost"] > energy
                                or len(board[0][lane])
                                >= lane_capacities.get(lane, 4)
                            ):
                                continue
                            actions.append(
                                ActionRef(
                                    f"play:{card['slot']}:{lane}",
                                    "play",
                                    card["slot"],
                                    card["def_id"],
                                    lane,
                                )
                            )
                for source_lane, lane_cards in enumerate(board[0]):
                    if source_lane not in by_slot:
                        continue
                    for card in lane_cards:
                        entity_id = int(card["entity_id"])
                        def_id = str(card["def_id"])
                        if card.get("draggable"):
                            for lane in active_slots:
                                if lane == source_lane:
                                    continue
                                if len(board[0][lane]) >= lane_capacities.get(
                                    lane,
                                    4,
                                ):
                                    continue
                                actions.append(
                                    ActionRef(
                                        f"move:{entity_id}:{lane}",
                                        "move",
                                        card_eid=entity_id,
                                        card_def_id=def_id,
                                        lane=lane,
                                    )
                                )
                        if card.get("activatable"):
                            actions.append(
                                ActionRef(
                                    f"activate:{entity_id}",
                                    "activate",
                                    card_eid=entity_id,
                                    card_def_id=def_id,
                                )
                            )
                affordable_card_exists = (
                    not play_limit_reached
                    and any(
                        card["cost"] <= energy
                        and any(
                            len(board[0][lane])
                            < lane_capacities.get(lane, 4)
                            for lane in active_slots
                        )
                        for card in hand
                    )
                )
                end_turn_grace = (
                    0.0
                    if play_limit_reached
                    else (
                        max(self.empty_turn_grace, self.AFFORDABLE_CARD_GRACE)
                        if affordable_card_exists
                        else 0.0
                    )
                )
                if (
                    not actions
                    and self._turn_ready
                    and now - self._turn_started_at >= end_turn_grace
                ):
                    actions.append(ActionRef("end_turn", "end_turn"))
            self._last_ui_energy = ui_energy
            return GameObservation(
                digest,
                self._revision,
                LivePhase.IN_MATCH,
                turn=battle.turn,
                energy=energy,
                max_energy=self._turn_energy_limit,
                hand=hand,
                deck=sorted(remaining_deck),
                board=board,
                locations=rendered_locations,
                legal_actions=actions,
                stake=max(1, battle.cube_value),
                special_state=special_state,
                retreat_available=retreat_available,
                opponent_hand_count=battle.opponent_hand_count,
                opponent_deck_count=battle.opponent_deck_count,
                visible_warnings=(
                    ["end_turn_pending"]
                    if end_turn_pending
                    else []
                ),
            )
        except BridgeError:
            return None

    def _reset_turn_tracking(self) -> None:
        self._active_turn = -1
        self._turn_started_at = 0.0
        self._turn_ready = False
        self._turn_energy_limit = 0

    def _terminal_result_complete(self) -> bool:
        return (
            self._last_terminal_result is not None
            and self._last_terminal_result[0] in {0, 1}
            and self._last_terminal_result[1] > 0
        )

    def _remember_terminal_result(
        self,
        winner: int | None,
        cubes: int,
    ) -> None:
        previous_winner = None
        previous_cubes = 0
        if self._last_terminal_result is not None:
            previous_winner, previous_cubes = self._last_terminal_result
        if winner not in {0, 1} and previous_winner in {0, 1}:
            winner = previous_winner
        if cubes <= 0 and previous_cubes > 0:
            cubes = previous_cubes
        self._last_terminal_result = (winner, int(cubes))
        if winner in {0, 1}:
            self._terminal_result_pending_since = None

    def _terminal_result_still_pending(self) -> bool:
        if self._terminal_result_complete():
            self._terminal_result_pending_since = None
            return False
        if self._terminal_result_pending_since is None:
            return False
        return (
            time.monotonic() - self._terminal_result_pending_since
            < 5.0
        )

    def _capture_terminal_result(self) -> None:
        reader = getattr(self.bridge, "match_result", None)
        battle: BridgeBattleState | None = None
        if reader is not None:
            try:
                battle = reader()
            except KeyError:
                return
            except BridgeError:
                try:
                    battle = self.bridge.battle()
                except BridgeError:
                    return
        else:
            try:
                battle = self.bridge.battle()
            except BridgeError:
                return
        if battle is None:
            return
        if not battle.finished and not battle.winner_entity_id:
            return
        self._remember_terminal_result(
            self._terminal_winner(battle),
            battle.cube_value,
        )
        if (
            battle.finished
            and not self._terminal_result_complete()
            and self._terminal_result_pending_since is None
        ):
            self._terminal_result_pending_since = time.monotonic()

    @staticmethod
    def _terminal_winner(battle: BridgeBattleState) -> int | None:
        if not battle.winner_entity_id:
            # An early retreat can finish the game while the opponent still
            # leads on board Power. Fall back only after the game has scored
            # all three locations; unscored retreats have no lane winners.
            lane_winners = [
                int(location.get("winner", 0))
                for location in battle.locations
            ]
            if len(lane_winners) != 3 or any(
                winner_entity_id <= 0
                for winner_entity_id in lane_winners
            ):
                return None
            local_wins = sum(
                winner_entity_id == battle.local_player
                for winner_entity_id in lane_winners
            )
            opponent_wins = 3 - local_wins
            if local_wins == opponent_wins:
                return None
            return 0 if local_wins > opponent_wins else 1
        return (
            0
            if battle.winner_entity_id == battle.local_player
            else 1
        )

    @staticmethod
    def _is_result_screen(ui: list[dict[str, Any]]) -> bool:
        return _result_advance_button(ui) is not None

    @staticmethod
    def _is_explicit_result_screen(ui: list[dict[str, Any]]) -> bool:
        return _result_flow_button(ui) is not None

    @staticmethod
    def _digest(*parts: Any) -> str:
        return hashlib.sha256(repr(parts).encode("utf-8")).hexdigest()


def _result_advance_button(
    rows: list[dict[str, Any]],
    *,
    include_end_turn_button: bool = False,
) -> dict[str, Any] | None:
    path_button = _result_flow_button(rows)
    if path_button is not None:
        return path_button
    interactable = [row for row in rows if row.get("interactable")]
    return next(
        (
            row
            for row in interactable
            if row.get("label") in RESULT_ADVANCE_LABELS
            or (
                include_end_turn_button
                and "BottomHudContainer/EndTurnButton" in row["path"]
            )
        ),
        None,
    )


def _result_flow_button(
    rows: list[dict[str, Any]],
) -> dict[str, Any] | None:
    return next(
        (
            row
            for row in rows
            if row.get("interactable")
            and (
                "GameResultsFlowView" in row["path"]
                or "ConquestEndOverlay" in row["path"]
            )
            and any(marker in row["path"] for marker in RESULT_CONTINUE_PATHS)
        ),
        None,
    )


def _result_button_after_battle_error(
    rows: list[dict[str, Any]],
) -> dict[str, Any] | None:
    for row in rows:
        if not row.get("interactable"):
            continue
        if "BottomHudContainer/EndTurnButton" not in row["path"]:
            continue
        label = str(row.get("label", "")).strip()
        if (
            label
            and not _is_end_turn_label(label)
            and not _is_undo_end_turn_label(label)
        ):
            return row
    return None


def _is_end_turn_label(label: str) -> bool:
    text = " ".join(label.replace("\\n", " ").split())
    return text.startswith("结束回合") or text.startswith("End Turn")


def _is_undo_end_turn_label(label: str) -> bool:
    text = " ".join(label.replace("\\n", " ").split()).casefold()
    return text.startswith("undo") or text.startswith("撤销")


def _is_transitional_end_turn_label(label: str) -> bool:
    text = " ".join(label.replace("\\n", " ").split()).casefold()
    return (
        text.startswith("playing")
        or text.startswith("waiting")
        or _is_undo_end_turn_label(label)
    )


def _mission_progress_complete(texts) -> bool:
    values: list[int] = []
    for raw in texts:
        cleaned = re.sub(r"<[^>]+>", "", str(raw)).strip()
        if re.fullmatch(r"\d[\d,]*", cleaned):
            values.append(int(cleaned.replace(",", "")))
    if len(values) < 2:
        return False
    current, target = values[-2:]
    return target > 0 and current >= target


def _ui_energy(rows: list[dict[str, Any]]) -> int:
    for row in rows:
        if "GameUI/Energy/SDButton" not in row["path"]:
            continue
        text = str(row.get("label", ""))
        match = re.search(r"-?\d+", text)
        if match is not None:
            return int(match.group())
    return 0
