"""Automatic collection of missions and refresh-based shop rewards."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from datetime import datetime, time, timedelta
import json
from pathlib import Path
import sys
import time as time_module
from typing import Any, Callable

from snapbot.live.bepinex_backend import (
    BridgeError,
    _result_button_after_battle_error,
    _result_flow_button,
    advance_match_result,
)
from snapbot.live.direct_input import WindowPointerController
from snapbot.live.input import InputConfig
from snapbot.live.window import find_snap_window


CREDITS_REFRESH_GRACE = timedelta(minutes=1)
TOKEN_REFRESH_GRACE = timedelta(minutes=5)
GOLD_REFRESH_GRACE = timedelta(minutes=5)
BATTLEPASS_SETTLEMENT_TIMEOUT = 30.0
REWARD_STATE_VERSION = 2
SHOP_REFRESH_HOURS = (3, 11, 19)
TOKEN_REFRESH_HOURS = (3,)
GOLD_REFRESH_HOURS = (3,)


@dataclass(frozen=True)
class RewardWindow:
    shop_slot: datetime | None
    token_slot: datetime | None
    gold_slot: datetime | None


@dataclass(frozen=True)
class RewardClaimOptions:
    missions: bool = False
    shop: bool = False
    token: bool = False
    gold: bool = False
    collection: bool = False
    login_bonus: bool = False
    card_wishlist: bool = False
    battlepass: bool = False

    @property
    def any(self) -> bool:
        return (
            self.missions
            or self.shop
            or self.token
            or self.gold
            or self.collection
            or self.login_bonus
            or self.card_wishlist
            or self.battlepass
        )


@dataclass
class RewardCollectionReport:
    events: list[dict[str, Any]]


def reward_schedule(
    now: datetime,
    *,
    credits_grace: timedelta = CREDITS_REFRESH_GRACE,
    token_grace: timedelta = TOKEN_REFRESH_GRACE,
    gold_grace: timedelta = GOLD_REFRESH_GRACE,
) -> RewardWindow:
    """Return the latest refresh slots that have cleared the grace period."""

    local_now = now.astimezone() if now.tzinfo is None else now
    return RewardWindow(
        shop_slot=_active_slot(
            local_now,
            SHOP_REFRESH_HOURS,
            grace=credits_grace,
        ),
        token_slot=_active_slot(
            local_now,
            TOKEN_REFRESH_HOURS,
            grace=token_grace,
        ),
        gold_slot=_active_slot(
            local_now,
            GOLD_REFRESH_HOURS,
            grace=gold_grace,
        ),
    )


def _active_slot(
    now: datetime,
    hours: tuple[int, ...],
    *,
    grace: timedelta,
) -> datetime | None:
    ordered = tuple(sorted(hours))
    for days_back in (0, 1):
        day = now.date() - timedelta(days=days_back)
        for index, hour in enumerate(ordered):
            slot = datetime.combine(day, time(hour), tzinfo=now.tzinfo)
            if index + 1 < len(ordered):
                next_start = datetime.combine(
                    day,
                    time(ordered[index + 1]),
                    tzinfo=now.tzinfo,
                )
            else:
                next_start = datetime.combine(
                    day + timedelta(days=1),
                    time(ordered[0]),
                    tzinfo=now.tzinfo,
                )
            if slot + grace <= now < next_start:
                return slot
    return None


class RewardCollector:
    """Claim enabled rewards only while SNAP is outside an active match."""

    HOME_BUTTON = (
        "Canvas-Navigator/Navigator/BottomHUD Container/Button_Play"
    )
    SHOP_BUTTON = (
        "Canvas-Navigator/Navigator/BottomHUD Container/Button_Shop"
    )
    COLLECTION_BUTTON = (
        "PlayScreen_Header/CollectionScoreTrophyRoad/container_collectionscore"
    )
    COLLECTION_ROW = (
        "CollectionScoreRewardView/RewardContainer/RewardsAnchor"
    )
    COLLECTION_PREVIEW = "CollectionScoreRewardPreviewView"
    RECEIVED_REWARD = "RewardReceivedView"
    CREDITS_TAB = "shop-tab-Credits"
    CARDS_TAB = "ShopSubSceneTabGroup/ViewPanel/CardsTab"
    TOKEN_TAB = "cards-shop-tab-TokenPackCardShopModule"
    GOLD_TAB = "shop-tab-Gold"
    MISSION_BACK_BUTTONS = (
        "MissionScreen",
        "Footer_BackButton/btn_hex_red",
    )
    MISSION_BUTTONS = (
        "PlayScreen_Header/Missions/btn_mission",
        "PlayScreen_Header/Missions/btn_missionMini",
    )

    def __init__(
        self,
        bridge,
        options: RewardClaimOptions,
        *,
        stop_file: Path | None = None,
        pause_file: Path | None = None,
        now: Callable[[], datetime] | None = None,
        sleep: Callable[[float], None] = time_module.sleep,
        poll_interval: float = 0.5,
        timeout: float = 20.0,
        on_status: Callable[[str], None] | None = None,
        click_control: Callable[[int], None] | None = None,
        state_file: Path | None = None,
        wishlist_file: Path | None = None,
    ):
        self.bridge = bridge
        self.options = options
        self.stop_file = stop_file
        self.pause_file = pause_file
        self.now = now or (lambda: datetime.now().astimezone())
        self.sleep = sleep
        self.poll_interval = float(poll_interval)
        self.timeout = float(timeout)
        self.on_status = on_status or (lambda _message: None)
        self.click_control = click_control or self._click_bridge_control
        self.state_file = state_file
        self.wishlist_file = wishlist_file
        self._handled_shop_slot: str | None = None
        self._handled_token_slot: str | None = None
        self._handled_gold_slot: str | None = None
        self._handled_login_bonus_date: str | None = None
        self._handled_card_wishlist_slot: str | None = None
        self._load_refresh_state()

    def _load_refresh_state(self) -> None:
        if self.state_file is None or not self.state_file.exists():
            return
        try:
            payload = json.loads(
                self.state_file.read_text(encoding="utf-8-sig")
            )
        except (OSError, json.JSONDecodeError):
            return
        # Version 1 reserved refresh slots before attempting the claim and
        # kept them marked even when navigation failed. Rechecking those old
        # slots is safe: collectors only accept still-actionable rewards.
        if (
            isinstance(payload.get("version"), int)
            and payload["version"] >= REWARD_STATE_VERSION
        ):
            if isinstance(payload.get("shop_slot"), str):
                self._handled_shop_slot = payload["shop_slot"]
            if isinstance(payload.get("token_slot"), str):
                self._handled_token_slot = payload["token_slot"]
            if isinstance(payload.get("gold_slot"), str):
                self._handled_gold_slot = payload["gold_slot"]
        if isinstance(payload.get("login_bonus_date"), str):
            self._handled_login_bonus_date = payload[
                "login_bonus_date"
            ]
        if isinstance(payload.get("card_wishlist_slot"), str):
            self._handled_card_wishlist_slot = payload[
                "card_wishlist_slot"
            ]

    def _save_refresh_state(self) -> None:
        if self.state_file is None:
            return
        try:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.state_file.with_suffix(
                self.state_file.suffix + ".tmp"
            )
            temporary.write_text(
                json.dumps(
                    {
                        "version": REWARD_STATE_VERSION,
                        "shop_slot": self._handled_shop_slot,
                        "token_slot": self._handled_token_slot,
                        "gold_slot": self._handled_gold_slot,
                        "login_bonus_date": (
                            self._handled_login_bonus_date
                        ),
                        "card_wishlist_slot": (
                            self._handled_card_wishlist_slot
                        ),
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            temporary.replace(self.state_file)
        except OSError:
            pass

    def collect(self) -> RewardCollectionReport:
        report = RewardCollectionReport(events=[])
        if not self.options.any:
            return report
        if self._control_requested() == "stop_requested":
            self._event(
                report,
                "rewards",
                "stopped",
                "stop requested",
            )
            return report

        if self.options.login_bonus:
            self._collect_login_bonus_rewards(report)
        if self.options.battlepass:
            self._collect_battlepass_rewards(report)

        if self.options.missions:
            self._collect_mission_rewards(report)

        if self._control_requested() == "stop_requested":
            self._event(
                report,
                "rewards",
                "stopped",
                "stop requested",
            )
            return report
        if self.options.collection:
            self._collect_collection_rewards(report)
        window = reward_schedule(self.now())
        if (
            self.options.card_wishlist
            and window.shop_slot is not None
            and window.shop_slot.isoformat()
            != self._handled_card_wishlist_slot
        ):
            self._handled_card_wishlist_slot = (
                window.shop_slot.isoformat()
            )
            self._save_refresh_state()
            self._collect_card_wishlist(report)
        if (
            self.options.shop
            and window.shop_slot is not None
            and window.shop_slot.isoformat() != self._handled_shop_slot
        ):
            self._handled_shop_slot = window.shop_slot.isoformat()
            self._save_refresh_state()
            self._collect_shop_rewards(report, window)
        if self._control_requested() == "stop_requested":
            self._event(
                report,
                "rewards",
                "stopped",
                "stop requested",
            )
            return report
        if (
            self.options.token
            and window.token_slot is not None
            and window.token_slot.isoformat() != self._handled_token_slot
        ):
            self._handled_token_slot = window.token_slot.isoformat()
            self._save_refresh_state()
            self._collect_token_reward(report, window)
        if (
            self.options.gold
            and window.gold_slot is not None
            and window.gold_slot.isoformat() != self._handled_gold_slot
        ):
            self._handled_gold_slot = window.gold_slot.isoformat()
            self._save_refresh_state()
            self._collect_gold_reward(report, window)
        return report

    @staticmethod
    def _login_bonus_rows(
        rows: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        return [
            row
            for row in rows
            if row.get("interactable")
            and "LoginBonusSubSceneContainer" in row["path"]
            and "LoginRewardsPrompt" in row["path"]
        ]

    def _collect_login_bonus_rewards(
        self,
        report: RewardCollectionReport,
    ) -> None:
        """Claim a visible event login reward, then close only that event.

        Matching is deliberately limited to the game's LoginBonus scene and
        its ClaimButton controls. Generic dialogs and unrelated overlays are
        never closed by this path.
        """

        date_key = self.now().astimezone().date().isoformat()
        if self._handled_login_bonus_date == date_key:
            return
        try:
            rows = self.bridge.ui()
            prompt = self._login_bonus_rows(rows)
            if not prompt:
                return
            buttons = [
                row
                for row in prompt
                if "ClaimButton" in row["path"]
            ]
            claimed = 0
            for button in buttons:
                instance_id = int(button["instance_id"])
                try:
                    self.bridge.click(instance_id)
                except (BridgeError, OSError):
                    continue
                self.sleep(self.poll_interval)
                self._settle_reward_overlays()
                refreshed = self._login_bonus_rows(self.bridge.ui())
                still_present = any(
                    int(row["instance_id"]) == instance_id
                    for row in refreshed
                )
                if not still_present:
                    claimed += 1
                    break
            self._close_login_bonus_prompt()
            if claimed:
                self._handled_login_bonus_date = date_key
                self._save_refresh_state()
                self._event(
                    report,
                    "login_bonus",
                    "claimed",
                    f"claimed {claimed} event login rewards",
                    count=claimed,
                )
            else:
                self._event(
                    report,
                    "login_bonus",
                    "closed",
                    "event login prompt had no claimable reward",
                )
        except (BridgeError, TimeoutError, OSError) as exc:
            self._event(
                report,
                "login_bonus",
                "failed",
                f"{type(exc).__name__}: {exc}",
            )

    def _collect_card_wishlist(
        self,
        report: RewardCollectionReport,
    ) -> None:
        from snapbot.live.card_shop import (
            CardNameDictionary,
            pin_requested_cards,
        )

        if self.wishlist_file is None or not self.wishlist_file.exists():
            return
        payload = json.loads(
            self.wishlist_file.read_text(encoding="utf-8-sig")
        )
        wanted = [
            str(item.get("card_def_id") or "")
            for item in payload.get("desired_cards", ())
            if isinstance(item, dict) and item.get("card_def_id")
        ]
        if not wanted:
            return
        try:
            self._ensure_home()
            if not self._click_ui(self.SHOP_BUTTON):
                raise TimeoutError("shop navigation button not found")
            self._wait_for_path("ShopScreenWithCardShop")
            self._click_ui(self.CARDS_TAB)
            self.sleep(self.poll_interval)
            dictionary = CardNameDictionary({})
            result = pin_requested_cards(
                self.bridge,
                dictionary,
                wanted,
                sleep=self.sleep,
            )
            detail = (
                f"locked={len(result.locked)} "
                f"already={len(result.already_pinned)} "
                f"problems={len(result.problems)}"
            )
            self._event(
                report,
                "card_wishlist",
                "claimed" if result.locked else "checked",
                detail,
                locked=list(result.locked),
                problems=list(result.problems),
            )
        except (BridgeError, TimeoutError, OSError) as exc:
            self._event(
                report,
                "card_wishlist",
                "failed",
                f"{type(exc).__name__}: {exc}",
            )
        finally:
            self._return_home()

    def _close_login_bonus_prompt(self) -> None:
        rows = self.bridge.ui()
        close = next(
            (
                row
                for row in rows
                if row.get("interactable")
                and "LoginBonusSubSceneContainer" in row["path"]
                and "Footer_BackButton/btn_hex_red" in row["path"]
            ),
            None,
        )
        if close is None:
            return
        self.bridge.click(int(close["instance_id"]))
        self._wait_until(
            lambda: not any(
                "LoginBonusSubSceneContainer" in row["path"]
                for row in self.bridge.ui()
            ),
            timeout=5.0,
        )

    def _collect_mission_rewards(
        self,
        report: RewardCollectionReport,
    ) -> None:
        try:
            self._ensure_home()
            if not self._click_first(self.MISSION_BUTTONS):
                self._event(
                    report,
                    "missions",
                    "unavailable",
                    "mission button not found",
                )
                return
            self._wait_for_path("MissionScreen")
            claimed = 0
            unconfirmed = 0
            attempted: set[int] = set()
            for _ in range(50):
                if self._control_requested() == "stop_requested":
                    self._event(
                        report,
                        "missions",
                        "stopped",
                        "stop requested",
                    )
                    return
                claims = [
                    claim
                    for claim in self.bridge.mission_claims()
                    if claim.get("claimable", True)
                    and int(claim["instance_id"]) not in attempted
                ]
                claims.sort(
                    key=lambda claim: (
                        "ReactiveWeeklyMissionGroupView"
                        in str(claim.get("path", "")),
                        str(claim.get("path", "")),
                    )
                )
                if not claims:
                    break
                instance_id = int(claims[0]["instance_id"])
                claim = self._mission_claim(instance_id)
                if claim is None:
                    break
                self._activate_until_gone(
                    instance_id,
                    lambda: self._mission_claim(instance_id),
                )
                attempted.add(instance_id)
                if self._wait_until(
                    lambda: not self._mission_claim_visible(instance_id)
                ):
                    claimed += 1
                else:
                    unconfirmed += 1
            if claimed:
                detail = f"claimed {claimed} rewards"
                if unconfirmed:
                    detail += f", {unconfirmed} unconfirmed"
                self._event(
                    report,
                    "missions",
                    "claimed",
                    detail,
                    count=claimed,
                    unconfirmed=unconfirmed,
                )
            elif unconfirmed:
                self._event(
                    report,
                    "missions",
                    "unconfirmed",
                    f"{unconfirmed} claim clicks were not confirmed",
                    count=0,
                    unconfirmed=unconfirmed,
                )
            else:
                self._event(
                    report,
                    "missions",
                    "unavailable",
                    "no claimable mission rewards",
                    count=0,
                )
        except (BridgeError, TimeoutError, OSError) as exc:
            self._event(
                report,
                "missions",
                "failed",
                f"{type(exc).__name__}: {exc}",
            )
        finally:
            self._return_home()

    def _collect_collection_rewards(
        self,
        report: RewardCollectionReport,
    ) -> None:
        claimed = 0
        previews = 0
        unconfirmed = 0
        try:
            self._ensure_home()
            if not self._click_ui(self.COLLECTION_BUTTON):
                raise TimeoutError("collection score button not found")
            self._wait_for_any(
                (
                    self.COLLECTION_ROW,
                    "CollectionScoreOverlay",
                )
            )

            attempted: set[int] = set()
            targets = getattr(self.bridge, "collection_targets", None)
            scroll = getattr(self.bridge, "collection_scroll", None)
            if targets is not None and scroll is not None:
                available = sorted(
                    (
                        target
                        for target in targets()
                        if target.get("claimable")
                        and not target.get("claimed")
                    ),
                    key=lambda target: int(target.get("index", 0)),
                )
                for target in available:
                    if self._control_requested() == "stop_requested":
                        break
                    index = int(target.get("index", 0))
                    scroll(int(target["data_index"]))
                    self.sleep(0.35)
                    claim = next(
                        (
                            item
                            for item in self._collection_claims()
                            if int(item.get("index", 0)) == index
                            and item.get("claimable")
                            and not item.get("claimed")
                        ),
                        None,
                    )
                    if claim is None:
                        continue
                    attempted.add(index)
                    outcome = self._claim_collection_node(
                        claim,
                        ensure_visible=False,
                    )
                    if outcome == "stale":
                        refreshed = next(
                            (
                                item
                                for item in self._collection_claims()
                                if int(item.get("index", 0)) == index
                                and item.get("claimable")
                                and not item.get("claimed")
                            ),
                            None,
                        )
                        if refreshed is not None:
                            outcome = self._claim_collection_node(
                                refreshed,
                                ensure_visible=False,
                            )
                    if outcome == "claimed":
                        claimed += 1
                    elif outcome == "preview":
                        previews += 1
                    else:
                        unconfirmed += 1
            else:
                window_claimed, window_previews, window_unconfirmed = (
                    self._claim_collection_window(attempted)
                )
                claimed += window_claimed
                previews += window_previews
                unconfirmed += window_unconfirmed

            if self._control_requested() == "stop_requested":
                self._event(
                    report,
                    "collection",
                    "stopped",
                    "stop requested",
                    count=claimed,
                )
                return

            self._drain_collection_reward_popups()

            if claimed:
                detail = f"claimed {claimed} collection rewards"
                if previews:
                    detail += f", closed {previews} reward previews"
                if unconfirmed:
                    detail += f", {unconfirmed} no-op reward nodes"
                self._event(
                    report,
                    "collection",
                    "claimed",
                    detail,
                    count=claimed,
                    previews=previews,
                    unconfirmed=unconfirmed,
                )
            else:
                self._event(
                    report,
                    "collection",
                    "unavailable",
                    "no unlocked collection rewards",
                    count=0,
                    previews=previews,
                )
        except (BridgeError, TimeoutError, OSError) as exc:
            self._event(
                report,
                "collection",
                "failed",
                f"{type(exc).__name__}: {exc}",
                count=claimed,
            )
        finally:
            self._close_collection_reward_popup()
            self._close_collection_screen()
            self._return_home()

    def _collect_battlepass_rewards(
        self,
        report: RewardCollectionReport,
    ) -> None:
        """Claim all currently available Season Pass cache nodes.

        Reward popups are settled before the next cache is considered.
        """

        try:
            self._ensure_home()
            if not self._click_ui(
                "PlayScreen_Header/Battlepass/btn_battlepass"
            ):
                raise TimeoutError("season pass navigation button not found")
            self._wait_for_path("BattlePassScreen")
            self.sleep(self.poll_interval)
            claimed = 0
            attempted: set[int] = set()
            if not self._wait_for_battlepass_settlement():
                raise TimeoutError("season pass screen did not settle")
            for _ in range(80):
                if self._control_requested() == "stop_requested":
                    raise TimeoutError("stop requested")
                caches = [
                    item
                    for item in self.bridge.battlepass_caches()
                    if int(item["button_id"]) not in attempted
                ]
                if not caches:
                    break
                instance_id = int(caches[0]["button_id"])
                attempted.add(instance_id)
                self.bridge.click(instance_id)
                self.sleep(self.poll_interval)
                if not self._wait_for_battlepass_settlement():
                    raise TimeoutError(
                        "season pass reward settlement timed out"
                    )
                remaining = {
                    int(item["button_id"])
                    for item in self.bridge.battlepass_caches()
                }
                if instance_id not in remaining:
                    claimed += 1
            self._event(
                report,
                "battlepass",
                "claimed" if claimed else "unavailable",
                f"claimed {claimed} season pass caches",
                count=claimed,
            )
        except (BridgeError, TimeoutError, OSError) as exc:
            self._event(
                report,
                "battlepass",
                "failed",
                f"{type(exc).__name__}: {exc}",
            )
        finally:
            self._return_home()

    def _wait_for_battlepass_settlement(self) -> bool:
        """Wait for cache rewards, reveals, and upgrade animations to finish."""

        poll = max(0.05, self.poll_interval)
        startup_polls = max(1, int(round(0.5 / poll)))
        quiet_polls = max(2, int(round(1.0 / poll)))
        deadline = (
            time_module.monotonic() + BATTLEPASS_SETTLEMENT_TIMEOUT
        )
        polls = 0
        quiet = 0
        while time_module.monotonic() <= deadline:
            if self._control_requested() == "stop_requested":
                raise TimeoutError("stop requested")
            settled = self._settle_reward_overlays()
            rows = self.bridge.ui()
            busy = self._battlepass_settlement_busy(rows)
            polls += 1
            if settled or busy or polls <= startup_polls:
                quiet = 0
            else:
                quiet += 1
                if quiet >= quiet_polls:
                    return True
            self.sleep(poll)
        return False

    @staticmethod
    def _battlepass_settlement_busy(rows: list[dict[str, Any]]) -> bool:
        for row in rows:
            path = str(row.get("path", ""))
            if path == "Canvas-Dialogs/BackgroundPanel":
                return True
            if "Canvas-Rewards/RewardPanel" in path:
                return True
            if (
                "BattlePassScreen" in path
                and "Footer_BackButton/btn_hex_red" in path
                and not row.get("interactable")
            ):
                return True
        return False

    def _drain_collection_reward_popups(
        self,
        *,
        timeout: float = 10.0,
    ) -> None:
        deadline = time_module.monotonic() + timeout
        quiet_since: float | None = None
        while time_module.monotonic() < deadline:
            if self._control_requested() == "stop_requested":
                return
            outcome = self._settle_collection_reward_popup()
            if outcome is not None:
                quiet_since = None
                continue
            now = time_module.monotonic()
            if quiet_since is None:
                quiet_since = now
            elif now - quiet_since >= 2.0:
                return
            self.sleep(self.poll_interval)

    def _claim_collection_window(
        self,
        attempted: set[int],
    ) -> tuple[int, int, int]:
        claimed = 0
        previews = 0
        unconfirmed = 0
        while True:
            if self._control_requested() == "stop_requested":
                return claimed, previews, unconfirmed
            claims = sorted(
                (
                    claim
                    for claim in self._collection_claims()
                    if claim.get("claimable") and not claim.get("claimed")
                ),
                key=lambda claim: int(claim.get("index", 0)),
            )
            claim = next(
                (
                    item
                    for item in claims
                    if int(item.get("index", 0)) not in attempted
                ),
                None,
            )
            if claim is None:
                return claimed, previews, unconfirmed
            attempted.add(int(claim.get("index", 0)))
            outcome = self._claim_collection_node(claim)
            if outcome == "claimed":
                claimed += 1
                continue
            if outcome == "preview":
                previews += 1
                continue
            unconfirmed += 1

    def _claim_collection_node(
        self,
        claim: dict[str, Any],
        *,
        ensure_visible: bool = True,
    ) -> str:
        index = int(claim.get("index", 0))
        try:
            instance_id = int(claim["instance_id"])
            if ensure_visible:
                self._activate(instance_id)
            else:
                self.bridge.click(instance_id)
        except BridgeError:
            return "stale"
        self.sleep(self.poll_interval)
        outcome = self._settle_collection_reward_popup()
        if outcome is not None:
            return outcome
        if self._wait_until(
            lambda: self._collection_claim_confirmed(index),
            timeout=2.0,
        ):
            return "claimed"
        return "unconfirmed"

    def _collection_claims(self) -> list[dict[str, Any]]:
        read_claims = getattr(self.bridge, "collection_claims", None)
        if read_claims is None:
            raise BridgeError(
                "collection reward state is unavailable; restart SNAP "
                "to load the updated bridge"
            )
        return list(read_claims())

    def _collection_claim_confirmed(self, index: int) -> bool:
        return any(
            int(claim.get("index", 0)) == index
            and bool(claim.get("claimed"))
            for claim in self._collection_claims()
        )

    def _settle_collection_reward_popup(self) -> str | None:
        received_claim = False
        for _ in range(6):
            if self._control_requested() == "stop_requested":
                return None
            rows = self.bridge.ui()
            received = next(
                (
                    row
                    for row in rows
                    if row.get("interactable")
                    and "Canvas-Rewards/RewardPanel" in row["path"]
                    and self.RECEIVED_REWARD in row["path"]
                    and "btn_collect" in row["path"]
                ),
                None,
            )
            if received is not None:
                self.bridge.click(int(received["instance_id"]))
                received_claim = True
                self.sleep(self.poll_interval)
                continue

            preview = next(
                (
                    row
                    for row in rows
                    if row.get("interactable")
                    and "Canvas-Rewards/RewardPanel" in row["path"]
                    and self.COLLECTION_PREVIEW in row["path"]
                ),
                None,
            )
            if preview is not None:
                self._close_collection_reward_popup(rows)
                return "preview"

            if self._has_blocking_reward_overlay(rows):
                if not self._close_reward_overlay(rows):
                    self._dismiss_overlays()
                self.sleep(self.poll_interval)
                return "claimed"

            return "claimed" if received_claim else None
        return None

    @staticmethod
    def _has_blocking_reward_overlay(
        rows: list[dict[str, Any]],
    ) -> bool:
        markers = (
            "newcardpopup",
            "newcardencountered",
            "cardunlock",
            "cardrevealoverlay",
            "vfxdefaultnewcardencountered",
        )
        return any(
            any(marker in str(row.get("path", "")).casefold() for marker in markers)
            for row in rows
        )

    def _close_reward_overlay(
        self,
        rows: list[dict[str, Any]],
    ) -> bool:
        close_markers = (
            "btn_hex_red",
            "btn_close",
            "closebutton",
            "btn_cancel",
        )
        overlay_markers = (
            "newcardpopup",
            "newcardencountered",
            "cardunlock",
            "cardrevealoverlay",
            "vfxdefaultnewcardencountered",
        )
        target = next(
            (
                row
                for row in rows
                if row.get("interactable")
                and any(
                    marker in str(row.get("path", "")).casefold()
                    for marker in overlay_markers
                )
                and any(
                    marker in str(row.get("path", "")).casefold()
                    for marker in close_markers
                )
            ),
            None,
        )
        if target is None:
            return False
        self.bridge.click(int(target["instance_id"]))
        return True

    def _close_collection_reward_popup(
        self,
        rows: list[dict[str, Any]] | None = None,
    ) -> bool:
        for _ in range(4):
            candidate_rows = rows if rows is not None else self.bridge.ui()
            rows = None
            close = next(
                (
                    row
                    for row in candidate_rows
                    if row.get("interactable")
                    and "Canvas-Rewards/RewardPanel" in row["path"]
                    and (
                        self.COLLECTION_PREVIEW in row["path"]
                        or self.RECEIVED_REWARD in row["path"]
                    )
                    and (
                        "btn_hex_red" in row["path"]
                        or "btn_close" in row["path"]
                    )
                ),
                None,
            )
            if close is None:
                return False
            self.bridge.click(int(close["instance_id"]))
            self.sleep(self.poll_interval)
            if self._wait_until(
                lambda: not any(
                    "Canvas-Rewards/RewardPanel" in row["path"]
                    and self.COLLECTION_PREVIEW in row["path"]
                    for row in self.bridge.ui()
                ),
                timeout=2.0,
            ):
                return True
        return False

    def _close_collection_screen(self) -> bool:
        try:
            rows = self.bridge.ui()
        except BridgeError:
            return False
        close = next(
            (
                row
                for row in rows
                if row.get("interactable")
                and "CollectionScoreOverlay" in row["path"]
                and "Footer_BackButton/btn_hex_red" in row["path"]
            ),
            None,
        )
        if close is None:
            return False
        try:
            self.bridge.click(int(close["instance_id"]))
            self.sleep(self.poll_interval)
            return True
        except BridgeError:
            return False

    def _collect_shop_rewards(
        self,
        report: RewardCollectionReport,
        window: RewardWindow,
    ) -> None:
        assert window.shop_slot is not None
        slot = window.shop_slot.isoformat()
        try:
            self._ensure_home()
            if not self._click_ui(self.SHOP_BUTTON):
                raise TimeoutError("shop navigation button not found")
            self._wait_for_path("ShopScreenWithCardShop")
            if not self._click_ui(self.CREDITS_TAB):
                raise TimeoutError("credits shop tab not found")
            self._wait_for_path("shop_section_credits")
            credit = self._free_credit_row()
            if credit is None:
                status = "unavailable"
                detail = "no free daily credit button"
            else:
                balance_before = self._credits_balance()
                try:
                    self.bridge.click(int(credit["instance_id"]))
                except BridgeError:
                    pass
                self.sleep(self.poll_interval)
                self._settle_reward_overlays()
                confirmed = self._wait_until(
                    lambda: self._credit_claim_confirmed(balance_before)
                )
                if not confirmed:
                    current = self._free_credit_row()
                    if current is not None:
                        self.click_control(int(current["instance_id"]))
                        self.sleep(self.poll_interval)
                        self._settle_reward_overlays()
                        confirmed = self._wait_until(
                            lambda: self._credit_claim_confirmed(balance_before)
                        )
                if confirmed:
                    status = "claimed"
                    detail = "free daily credit balance increased"
                else:
                    status = "unconfirmed"
                    detail = "free daily credit balance did not change"
            if status != "unconfirmed":
                self._handled_shop_slot = slot
            self._event(
                report,
                "shop",
                status,
                detail,
                slot=slot,
            )
        except (BridgeError, TimeoutError, OSError) as exc:
            # The slot was reserved before navigation so parallel workers do
            # not double-claim. A failed attempt did not claim it, so release
            # it for the next startup/post-match check.
            if self._handled_shop_slot == slot:
                self._handled_shop_slot = None
                self._save_refresh_state()
            self._event(
                report,
                "shop",
                "failed",
                f"{type(exc).__name__}: {exc}",
                slot=slot,
            )
        finally:
            self._return_home()

    def _collect_token_reward(
        self,
        report: RewardCollectionReport,
        window: RewardWindow,
    ) -> None:
        assert window.token_slot is not None
        slot = window.token_slot.isoformat()
        try:
            self._ensure_home()
            if not self._click_ui(self.SHOP_BUTTON):
                raise TimeoutError("shop navigation button not found")
            self._wait_for_path("ShopScreenWithCardShop")
            self._click_ui(self.CARDS_TAB)
            self._click_first((self.TOKEN_TAB,))
            self._wait_for_path("TokenPackShopModuleView")
            self._dismiss_overlays()
            claim = self._token_claim_row()
            if claim is None:
                status = "unavailable"
                detail = "no free token claim button"
            else:
                if self._activate_until_gone(
                    int(claim["instance_id"]),
                    self._token_claim_row,
                ):
                    status = "claimed"
                    detail = "free token claim removed"
                else:
                    status = "unconfirmed"
                    detail = "free token claim still visible"
            if status != "unconfirmed":
                self._handled_token_slot = slot
                self._save_refresh_state()
            self._event(
                report,
                "token",
                status,
                detail,
                slot=slot,
            )
        except (BridgeError, TimeoutError, OSError) as exc:
            if self._handled_token_slot == slot:
                self._handled_token_slot = None
                self._save_refresh_state()
            self._event(
                report,
                "token",
                "failed",
                f"{type(exc).__name__}: {exc}",
                slot=slot,
            )
        finally:
            self._return_home()

    def _collect_gold_reward(
        self,
        report: RewardCollectionReport,
        window: RewardWindow,
    ) -> None:
        assert window.gold_slot is not None
        slot = window.gold_slot.isoformat()
        settled_pending_confirmation = False
        try:
            if self._gold_reward_confirmation_row() is not None:
                settled_pending_confirmation = (
                    self._settle_gold_reward_confirmation()
                )
            self._ensure_home()
            if not self._click_ui(self.SHOP_BUTTON):
                raise TimeoutError("shop navigation button not found")
            self._wait_for_path("ShopScreenWithCardShop")
            if not self._click_ui(self.GOLD_TAB):
                raise TimeoutError("gold shop tab not found")
            self._wait_for_path("shop_section_gold_pass")
            self._dismiss_overlays()
            claim = self._gold_claim_row()
            confirmation = self._gold_reward_confirmation_row()
            if claim is None:
                if settled_pending_confirmation and confirmation is None:
                    status = "claimed"
                    detail = "free daily gold confirmation settled"
                elif confirmation is None:
                    status = "unavailable"
                    detail = "no free daily gold claim button"
                elif self._settle_gold_reward_confirmation():
                    status = "claimed"
                    detail = "free daily gold confirmation settled"
                else:
                    status = "unconfirmed"
                    detail = "free daily gold confirmation still visible"
            elif self._claim_gold_pass_button(int(claim["instance_id"])):
                status = "claimed"
                detail = "free daily gold and confirmation claimed"
            else:
                status = "unconfirmed"
                detail = "free daily gold claim was not fully confirmed"
            if status != "unconfirmed":
                self._handled_gold_slot = slot
                self._save_refresh_state()
            self._event(
                report,
                "gold",
                status,
                detail,
                slot=slot,
            )
        except (BridgeError, TimeoutError, OSError) as exc:
            if self._handled_gold_slot == slot:
                self._handled_gold_slot = None
                self._save_refresh_state()
            self._event(
                report,
                "gold",
                "failed",
                f"{type(exc).__name__}: {exc}",
                slot=slot,
            )
        finally:
            self._return_home()

    def _ensure_home(self) -> None:
        if self._control_requested() == "stop_requested":
            raise TimeoutError("stop requested")
        try:
            battle = self.bridge.battle()
        except BridgeError:
            battle = None
        if battle is not None and not battle.finished:
            raise TimeoutError("match is still active")
        if battle is not None and battle.finished:
            advance_match_result(
                self.bridge,
                timeout=self.timeout,
                settle_grace=3.0,
                sleep=self.sleep,
            )
        else:
            rows = self.bridge.ui()
            if (
                _result_button_after_battle_error(rows) is not None
                or _result_flow_button(rows) is not None
            ):
                # The result screen often has no readable GameState. Its
                # Collect Rewards / Continue control is still the transition
                # back to the menu, so advance it before looking for navigation.
                advance_match_result(
                    self.bridge,
                    timeout=self.timeout,
                    settle_grace=3.0,
                    sleep=self.sleep,
                )
        self._settle_reward_overlays()
        self._close_collection_reward_popup()
        self._close_collection_screen()
        rows = self.bridge.ui()
        if any(
            any(fragment in row["path"] for fragment in self.MISSION_BUTTONS)
            for row in rows
        ):
            return
        if self._click_all(self.MISSION_BACK_BUTTONS):
            self._wait_for_ui(
                self.MISSION_BUTTONS,
                settle_rewards=True,
            )
            return
        if not self._click_ui(self.HOME_BUTTON):
            raise TimeoutError("home navigation button not found")
        self._wait_for_ui(
            self.MISSION_BUTTONS,
            settle_rewards=True,
        )

    def _return_home(self) -> None:
        try:
            if self.stop_file is not None and self.stop_file.exists():
                return
            self._close_collection_reward_popup()
            if self._close_collection_screen():
                self.sleep(self.poll_interval)
            if self._click_all(self.MISSION_BACK_BUTTONS):
                self._wait_for_any(self.MISSION_BUTTONS)
                return
            if not self._click_ui(self.HOME_BUTTON):
                return
            self._wait_for_any(self.MISSION_BUTTONS)
        except (BridgeError, TimeoutError, OSError):
            return

    def _click_first(self, fragments: tuple[str, ...]) -> bool:
        row = next(
            (
                candidate
                for candidate in self.bridge.ui()
                if candidate.get("interactable")
                and any(
                    fragment in str(candidate.get("path", ""))
                    for fragment in fragments
                )
            ),
            None,
        )
        if row is None:
            return False
        self.bridge.click(int(row["instance_id"]))
        return True

    def _click_all(self, fragments: tuple[str, ...]) -> bool:
        row = self._find_row(fragments)
        if row is None:
            return False
        self.bridge.click(int(row["instance_id"]))
        return True

    def _activate(self, instance_id: int) -> str:
        scroll_to = getattr(self.bridge, "scroll_to", None)
        if scroll_to is not None:
            try:
                scroll_to(int(instance_id))
                self.sleep(0.2)
            except BridgeError:
                pass
        click_pointer = getattr(self.bridge, "click_pointer", None)
        if click_pointer is not None:
            return click_pointer(int(instance_id))
        return self.bridge.click(int(instance_id))

    def _click_bridge_control(self, instance_id: int) -> None:
        button_screen = getattr(self.bridge, "button_screen", None)
        if button_screen is None:
            raise OSError("bridge cannot locate shop controls")
        point = button_screen(int(instance_id))
        window = find_snap_window()
        if window is None:
            raise OSError("SNAP window not found")
        client_width, client_height = _client_size(
            window.hwnd
        )
        screen_width = float(point["screen_width"])
        screen_height = float(point["screen_height"])
        x = round(float(point["x"]) * client_width / screen_width)
        y = round(
            (screen_height - float(point["y"]))
            * client_height
            / screen_height
        )
        pointer = WindowPointerController(
            hwnd=window.hwnd,
            config=InputConfig(
                steps=4,
                duration_range=(0.08, 0.12),
                settle_range=(0.25, 0.35),
                jitter=0.0,
            )
        )
        pointer.click_client(
            (x, y),
            client_size=(client_width, client_height),
        )

    def _activate_until_gone(
        self,
        instance_id: int,
        finder: Callable[[], dict[str, Any] | None],
    ) -> bool:
        self._activate(int(instance_id))
        self.sleep(self.poll_interval)
        self._settle_reward_overlays()
        if self._wait_until(lambda: finder() is None, timeout=2.0):
            return True

        self._dismiss_overlays()
        current = finder()
        if current is None:
            return True
        self.bridge.click(int(current["instance_id"]))
        self.sleep(self.poll_interval)
        self._settle_reward_overlays()
        return self._wait_until(lambda: finder() is None, timeout=4.0)

    def _find_row(
        self,
        fragments: tuple[str, ...],
    ) -> dict[str, Any] | None:
        return next(
            (
                row
                for row in self.bridge.ui()
                if row.get("interactable")
                and all(
                    fragment in str(row.get("path", ""))
                    for fragment in fragments
                )
            ),
            None,
        )

    def _free_credit_row(self) -> dict[str, Any] | None:
        return next(
            (
                row
                for row in self.bridge.ui()
                if row.get("interactable")
                and "shop_section_credits" in row["path"]
                and "shop_cell_credits" in row["path"]
                and _free_label(str(row.get("label", "")))
            ),
            None,
        )

    def _credits_balance(self) -> int | None:
        try:
            row = next(
                (
                    row
                    for row in self.bridge.ui()
                    if "container_credits" in row["path"]
                ),
                None,
            )
        except BridgeError:
            return None
        if row is None:
            return None
        label = str(row.get("label", "")).replace(",", "").strip()
        try:
            return int(label)
        except ValueError:
            return None

    def _credit_claim_confirmed(self, balance_before: int | None) -> bool:
        if self._free_credit_row() is None:
            return True
        balance_after = self._credits_balance()
        return (
            balance_before is not None
            and balance_after is not None
            and balance_after > balance_before
        )

    def _token_claim_row(self) -> dict[str, Any] | None:
        return next(
            (
                row
                for row in self.bridge.ui()
                if row.get("interactable")
                and "TokenPackShopModuleItemView" in row["path"]
                and "CurrencyButtonContainer" in row["path"]
                and _claim_label(str(row.get("label", "")))
            ),
            None,
        )

    def _gold_claim_row(self) -> dict[str, Any] | None:
        return next(
            (
                row
                for row in self.bridge.ui()
                if row.get("interactable")
                and "shop_section_gold" in row["path"]
                and "shop_cell_gold_pass" in row["path"]
                and row["path"].endswith("/btn_claim")
                and _claim_label(str(row.get("label", "")))
            ),
            None,
        )

    def _gold_reward_confirmation_row(self) -> dict[str, Any] | None:
        return next(
            (
                row
                for row in self.bridge.ui()
                if row.get("interactable")
                and "Canvas-Rewards/RewardPanel" in row["path"]
                and self.RECEIVED_REWARD in row["path"]
                and row["path"].endswith("/btn_collect")
                and _claim_label(str(row.get("label", "")))
            ),
            None,
        )

    def _claim_gold_pass_button(self, instance_id: int) -> bool:
        self._activate(instance_id)
        self.sleep(self.poll_interval)
        if not self._wait_until(
            lambda: self._gold_claim_row() is None,
            timeout=2.0,
        ):
            current = self._gold_claim_row()
            if current is not None:
                self.bridge.click(int(current["instance_id"]))
                self.sleep(self.poll_interval)
            if not self._wait_until(
                lambda: self._gold_claim_row() is None,
                timeout=4.0,
            ):
                return False
        return self._settle_gold_reward_confirmation()

    def _settle_gold_reward_confirmation(self) -> bool:
        deadline = time_module.monotonic() + min(5.0, self.timeout)
        confirmation = self._gold_reward_confirmation_row()
        while confirmation is None and time_module.monotonic() <= deadline:
            if self._control_requested() == "stop_requested":
                return False
            self.sleep(self.poll_interval)
            confirmation = self._gold_reward_confirmation_row()
        if confirmation is None:
            return False
        self._activate(int(confirmation["instance_id"]))
        self.sleep(self.poll_interval)
        if self._wait_until(
            lambda: self._gold_reward_confirmation_row() is None,
            timeout=2.0,
        ):
            return True
        current = self._gold_reward_confirmation_row()
        if current is not None:
            self.bridge.click(int(current["instance_id"]))
            self.sleep(self.poll_interval)
        return self._wait_until(
            lambda: self._gold_reward_confirmation_row() is None,
            timeout=4.0,
        )

    def _mission_claim_visible(self, instance_id: int) -> bool:
        return self._mission_claim(instance_id) is not None

    def _mission_claim(self, instance_id: int) -> dict[str, Any] | None:
        try:
            return next(
                (
                    claim
                    for claim in self.bridge.mission_claims()
                    if int(claim["instance_id"]) == instance_id
                    and claim.get("claimable", True)
                ),
                None,
            )
        except BridgeError:
            return {
                "instance_id": instance_id,
                "claimable": True,
            }

    def _click_ui(self, fragment: str) -> bool:
        click_ui = getattr(self.bridge, "click_ui", None)
        if click_ui is None:
            return self._click_first((fragment,))
        try:
            click_ui(fragment)
            return True
        except BridgeError:
            return self._click_first((fragment,))

    def _wait_for_path(self, fragment: str) -> None:
        self._wait_for_any((fragment,))

    def _wait_for_any(self, fragments: tuple[str, ...]) -> None:
        self._wait_for_ui(fragments)

    def _wait_for_ui(
        self,
        fragments: tuple[str, ...],
        *,
        settle_rewards: bool = False,
    ) -> None:
        deadline = time_module.monotonic() + self.timeout
        while time_module.monotonic() <= deadline:
            if self._control_requested() == "stop_requested":
                raise TimeoutError("stop requested")
            rows = self.bridge.ui()
            if settle_rewards and self._settle_reward_overlays():
                continue
            if any(
                any(fragment in str(row.get("path", "")) for fragment in fragments)
                for row in rows
            ):
                return
            self.sleep(self.poll_interval)
        raise TimeoutError(
            "timed out waiting for UI " + ", ".join(fragments)
        )

    def _wait_until(
        self,
        predicate: Callable[[], bool],
        *,
        timeout: float = 5.0,
    ) -> bool:
        deadline = time_module.monotonic() + min(timeout, self.timeout)
        while time_module.monotonic() <= deadline:
            if predicate():
                return True
            if self._control_requested() == "stop_requested":
                return False
            self.sleep(self.poll_interval)
        return predicate()

    def _settle_reward_overlays(self) -> bool:
        settled = False
        for _ in range(8):
            if self._control_requested() == "stop_requested":
                return settled
            rows = self.bridge.ui()
            target = next(
                (
                    row
                    for row in rows
                    if row.get("interactable")
                    and (
                        (
                            "Canvas-Rewards/RewardPanel" in row["path"]
                            and "btn_collect" in row["path"]
                        )
                        or (
                            "ClaimRewardsCell_Won" in row["path"]
                            and "btn_claim" in row["path"]
                        )
                        or (
                            "Canvas-Rewards/RewardPanel"
                            in row["path"]
                            and "RewardReceivedView_CharacterMasteryLevelUp"
                            in row["path"]
                            and "btn_hex_claimall" in row["path"]
                        )
                        or "TapToSkipButton" in row["path"]
                    )
                ),
                None,
            )
            if target is None:
                return settled
            self.bridge.click(int(target["instance_id"]))
            settled = True
            self.sleep(self.poll_interval)
        return settled

    def _dismiss_overlays(self) -> None:
        dismiss = getattr(self.bridge, "dismiss_overlays", None)
        if dismiss is None:
            return
        try:
            dismiss()
        except BridgeError:
            return

    def _control_requested(self) -> str | None:
        if self.stop_file is not None and self.stop_file.exists():
            return "stop_requested"
        if self.pause_file is not None:
            while self.pause_file.exists():
                if self.stop_file is not None and self.stop_file.exists():
                    return "stop_requested"
                self.sleep(self.poll_interval)
        return None

    def _event(
        self,
        report: RewardCollectionReport,
        kind: str,
        status: str,
        detail: str,
        **extra: Any,
    ) -> None:
        event = {
            "kind": kind,
            "status": status,
            "detail": detail,
            **extra,
        }
        report.events.append(event)
        self.on_status(
            f"reward {kind}: {status} ({detail})"
        )


def _claim_label(value: str) -> bool:
    return _normalized_label(value).rstrip("!！") in {
        "claim",
        "领取",
    }


def _free_label(value: str) -> bool:
    return _normalized_label(value) in {
        "free",
        "claim",
        "免费",
        "领取",
    }


def _normalized_label(value: str) -> str:
    return " ".join(value.replace("\\n", " ").split()).casefold()


def _client_size(hwnd: int) -> tuple[int, int]:
    if sys.platform != "win32":
        raise OSError("SNAP window pointer requires Windows")
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    rect = wintypes.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        raise OSError("could not read SNAP client bounds")
    return (
        int(rect.right - rect.left),
        int(rect.bottom - rect.top),
    )
