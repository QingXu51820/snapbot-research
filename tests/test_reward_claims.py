from datetime import datetime, timedelta, timezone
import json

from snapbot.live.bepinex_backend import BridgeError
from snapbot.live.rewards import (
    RewardClaimOptions,
    RewardCollector,
    reward_schedule,
)
from snapbot.cli import build_parser


SHANGHAI = timezone(timedelta(hours=8))


def test_reward_schedule_uses_credits_window_after_one_minute() -> None:
    before = reward_schedule(
        datetime(2026, 11, 23, 11, 0, 59, tzinfo=SHANGHAI)
    )
    ready = reward_schedule(
        datetime(2026, 11, 23, 11, 1, tzinfo=SHANGHAI)
    )

    assert before.shop_slot is None
    assert ready.shop_slot.hour == 11
    assert before.token_slot.hour == 3
    assert ready.token_slot.hour == 3
    assert before.gold_slot.hour == 3
    assert ready.gold_slot.hour == 3


def test_reward_schedule_keeps_previous_evening_slot_after_midnight() -> None:
    schedule = reward_schedule(
        datetime(2026, 11, 24, 2, 59, tzinfo=SHANGHAI)
    )

    assert schedule.shop_slot.day == 23
    assert schedule.shop_slot.hour == 19
    assert schedule.token_slot.day == 23
    assert schedule.token_slot.hour == 3
    assert schedule.gold_slot.day == 23
    assert schedule.gold_slot.hour == 3


def test_reward_schedule_covers_all_refresh_boundaries() -> None:
    cases = [
        ((2, 59), 19, 3),
        ((3, 1), 3, None),
        ((3, 5), 3, 3),
        ((10, 59), 3, 3),
        ((11, 0), None, 3),
        ((11, 1), 11, 3),
        ((18, 59), 11, 3),
        ((19, 0), None, 3),
        ((19, 1), 19, 3),
    ]

    for (hour, minute), shop_hour, token_hour in cases:
        schedule = reward_schedule(
            datetime(
                2026,
                11,
                23,
                hour,
                minute,
                tzinfo=SHANGHAI,
            )
        )
        assert (
            None if schedule.shop_slot is None else schedule.shop_slot.hour
        ) == shop_hour
        assert (
            None if schedule.token_slot is None else schedule.token_slot.hour
        ) == token_hour
        assert (
            None if schedule.gold_slot is None else schedule.gold_slot.hour
        ) == token_hour


def test_reward_collector_does_nothing_when_all_options_are_disabled() -> None:
    class Bridge:
        def __init__(self) -> None:
            self.calls = 0

        def ui(self):
            self.calls += 1
            return []

    bridge = Bridge()
    collector = RewardCollector(
        bridge,
        RewardClaimOptions(),
        sleep=lambda _seconds: None,
    )

    report = collector.collect()

    assert report.events == []
    assert bridge.calls == 0


def test_reward_collector_obeys_stop_before_navigation(
    tmp_path,
) -> None:
    stop_file = tmp_path / "STOP"
    stop_file.write_text("stop", encoding="utf-8")

    class Bridge:
        def __init__(self) -> None:
            self.clicks = 0

        def ui(self):
            return []

    bridge = Bridge()
    collector = RewardCollector(
        bridge,
        RewardClaimOptions(missions=True),
        stop_file=stop_file,
        sleep=lambda _seconds: None,
    )

    report = collector.collect()

    assert report.events[0]["status"] == "stopped"
    assert bridge.clicks == 0


def test_reward_collector_refuses_to_navigate_during_active_match() -> None:
    class Bridge:
        def __init__(self) -> None:
            self.clicks = 0

        def battle(self):
            return type("Battle", (), {"finished": False})()

        def ui(self):
            return [
                {
                    "instance_id": 1,
                    "path": "PlayScreen_Header/Missions/btn_mission",
                    "interactable": True,
                }
            ]

        def click(self, instance_id):
            self.clicks += 1

    bridge = Bridge()
    collector = RewardCollector(
        bridge,
        RewardClaimOptions(missions=True),
        sleep=lambda _seconds: None,
    )

    report = collector.collect()

    assert report.events[0]["status"] == "failed"
    assert bridge.clicks == 0


def test_reward_navigation_advances_collect_rewards_result() -> None:
    class Bridge:
        def __init__(self) -> None:
            self.state = "result"
            self.web_reward = True
            self.clicks: list[int] = []

        def inspect(self):
            return {"controller": True}

        def battle(self):
            raise BridgeError("result screen has no battle state")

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
            rows = [
                {
                    "instance_id": 51,
                    "path": "PlayScreen_Header/Missions/btn_mission",
                    "label": "Missions",
                    "interactable": True,
                },
                {
                    "instance_id": 52,
                    "path": (
                        "PlayScreen/MainCanvas/SafeArea Bottom/"
                        "PlayScreen_Bottom/btn_start"
                    ),
                    "label": "Play",
                    "interactable": True,
                },
            ]
            if self.web_reward:
                rows.append(
                    {
                        "instance_id": 53,
                        "path": (
                            "Canvas-Rewards/RewardPanel/"
                            "WebPurchaseRewardPreviewView(Clone)/"
                            "SafeAreaPanel/DefaultContainer/ButtonBone/"
                            "ClaimButton"
                        ),
                        "label": "Claim!",
                        "interactable": True,
                    }
                )
            return rows

        def click(self, instance_id):
            self.clicks.append(instance_id)
            if instance_id == 50:
                self.state = "home"
            elif instance_id == 53:
                self.web_reward = False

    bridge = Bridge()
    collector = RewardCollector(
        bridge,
        RewardClaimOptions(missions=True),
        sleep=lambda _seconds: None,
    )

    collector._ensure_home()

    assert bridge.state == "home"
    assert bridge.web_reward is False
    assert bridge.clicks == [50, 53]


def test_reward_collector_waits_for_pause_before_navigation(
    tmp_path,
) -> None:
    pause_file = tmp_path / "PAUSE"
    pause_file.write_text("pause", encoding="utf-8")
    sleeps: list[bool] = []

    class Bridge:
        def battle(self):
            raise BridgeError("no battle")

        def ui(self):
            return [
                {
                    "instance_id": 1,
                    "path": "PlayScreen_Header/Missions/btn_mission",
                    "interactable": True,
                },
                {
                    "instance_id": 2,
                    "path": "MissionScreen",
                    "interactable": False,
                },
            ]

        def click(self, instance_id):
            return None

        def click_ui(self, fragment):
            return None

        def mission_claims(self):
            return []

    def sleep(_seconds: float) -> None:
        sleeps.append(True)
        pause_file.unlink()

    collector = RewardCollector(
        Bridge(),
        RewardClaimOptions(missions=True),
        pause_file=pause_file,
        sleep=sleep,
    )

    report = collector.collect()

    assert sleeps == [True]
    assert report.events[0]["status"] == "unavailable"


def test_mission_collector_claims_only_when_enabled() -> None:
    class Bridge:
        def __init__(self) -> None:
            self.screen = "home"
            self.claimable = True
            self.clicks: list[str] = []

        def inspect(self):
            return {"controller": False}

        def battle(self):
            raise BridgeError("no battle")

        def ui(self):
            rows = [
                {
                    "instance_id": 1,
                    "path": (
                        "PlayScreen_Header/Missions/btn_mission"
                    ),
                    "label": "Missions",
                    "interactable": True,
                },
                {
                    "instance_id": 2,
                    "path": (
                        "Canvas-Navigator/Navigator/BottomHUD Container/"
                        "Button_Play"
                    ),
                    "label": "Main",
                    "interactable": self.screen != "missions",
                },
            ]
            if self.screen == "missions":
                rows.extend(
                    [
                        {
                            "instance_id": 3,
                            "path": "MissionScreen",
                            "label": "",
                            "interactable": False,
                        },
                        {
                            "instance_id": 4,
                            "path": (
                                "MissionScreen/TopCanvas/SafePanel/"
                                "FooterAnchor/Footer_BackButton/"
                                "btn_hex_red"
                            ),
                            "label": "PLAY",
                            "interactable": True,
                        },
                    ]
                )
            return rows

        def click(self, instance_id):
            self.clicks.append(f"button:{instance_id}")
            if instance_id == 1:
                self.screen = "missions"
            if instance_id == 4:
                self.screen = "home"
            if instance_id == 10:
                self.claimable = False

        def click_ui(self, fragment):
            self.clicks.append(f"ui:{fragment}")
            if "Button_Play" in fragment:
                if self.screen == "missions":
                    raise BridgeError("button is not interactable")
                self.screen = "home"

        def mission_claims(self):
            if self.screen == "missions" and self.claimable:
                return [
                    {
                        "instance_id": 10,
                        "path": "MissionScreen/tile_mission_battlepass",
                    }
                ]
            return []

        def dismiss_overlays(self):
            return False

    bridge = Bridge()
    collector = RewardCollector(
        bridge,
        RewardClaimOptions(missions=True),
        now=lambda: datetime(2026, 11, 23, 12, 0, tzinfo=SHANGHAI),
        sleep=lambda _seconds: None,
    )

    report = collector.collect()

    assert report.events[0]["status"] == "claimed", report.events
    assert "button:10" in bridge.clicks
    assert "button:1" in bridge.clicks
    assert "button:4" in bridge.clicks
    assert not any("Button_Shop" in click for click in bridge.clicks)
    assert report.events[0]["kind"] == "missions"
    assert report.events[0]["status"] == "claimed"


def test_mission_collector_claims_daily_before_weekly() -> None:
    class Bridge:
        def __init__(self) -> None:
            self.claimed: set[int] = set()
            self.clicks: list[int] = []

        def ui(self):
            return []

        def mission_claims(self):
            claims = [
                {
                    "instance_id": 20,
                    "path": (
                        "MissionScreen/ReactiveWeeklyMissionGroupView/"
                        "Milestone 0/RewardsAnchor"
                    ),
                    "claimable": True,
                },
                {
                    "instance_id": 10,
                    "path": "MissionScreen/tile_base",
                    "claimable": True,
                },
            ]
            return [
                claim
                for claim in claims
                if claim["instance_id"] not in self.claimed
            ]

        def click(self, instance_id):
            self.clicks.append(instance_id)
            self.claimed.add(instance_id)

        def dismiss_overlays(self):
            return False

    bridge = Bridge()
    collector = RewardCollector(
        bridge,
        RewardClaimOptions(missions=True),
        sleep=lambda _seconds: None,
    )
    attempted: set[int] = set()
    claims = [
        claim
        for claim in bridge.mission_claims()
        if claim["claimable"] and claim["instance_id"] not in attempted
    ]
    claims.sort(
        key=lambda claim: (
            "ReactiveWeeklyMissionGroupView" in claim["path"],
            claim["path"],
        )
    )

    assert [claim["instance_id"] for claim in claims] == [10, 20]


def test_shop_collector_claims_free_daily_credits_once_per_slot() -> None:
    class Bridge:
        def __init__(self) -> None:
            self.screen = "home"
            self.collected = False
            self.credits_selected = False
            self.credits = 325
            self.clicks: list[str] = []

        def inspect(self):
            return {"controller": False}

        def battle(self):
            raise BridgeError("no battle")

        def ui(self):
            rows = [
                {
                    "instance_id": 1,
                    "path": (
                        "Canvas-Navigator/Navigator/BottomHUD Container/"
                        "Button_Play"
                    ),
                    "interactable": True,
                },
                {
                    "instance_id": 2,
                    "path": (
                        "Canvas-Navigator/Navigator/BottomHUD Container/"
                        "Button_Shop"
                    ),
                    "interactable": True,
                },
            ]
            if self.screen == "home":
                rows.append(
                    {
                        "instance_id": 3,
                        "path": "PlayScreen_Header/Missions/btn_mission",
                        "interactable": True,
                    }
                )
            if self.screen != "home":
                rows.extend(
                    [
                        {
                            "instance_id": 4,
                            "path": (
                                "ShopScreenWithCardShop(Clone)/TopContainer/"
                                "TopCanvas/SafePanel/Header/offershop_menu_tabs/"
                                "img_mask/tabs_container/layout/"
                                "shop-tab-FeaturedBundles/TooltipViewContainer"
                            ),
                            "interactable": True,
                        },
                        {
                            "instance_id": 5,
                            "path": (
                                "ShopScreenWithCardShop(Clone)/TopContainer/"
                                "TopCanvas/SafePanel/Header/offershop_menu_tabs/"
                                "img_mask/tabs_container/layout/"
                                "shop-tab-Credits/TooltipViewContainer"
                            ),
                            "interactable": True,
                        },
                    ]
                )
            if (
                self.screen == "shop"
                and self.credits_selected
                and not self.collected
            ):
                rows.extend(
                    [
                        {
                            "instance_id": 6,
                            "path": (
                                "shop_section_credits(Clone)/contents/"
                                "shop_cell_credits(Clone)/Contents/"
                                "BasicButton_Gold"
                            ),
                            "label": "FREE",
                            "interactable": True,
                        },
                        {
                            "instance_id": 7,
                            "path": (
                                "shop_section_credits(Clone)/contents/"
                                "shop_cell_credits(Clone)/Contents/"
                                "BasicButton_Gold"
                            ),
                            "label": "Buy",
                            "interactable": True,
                        },
                    ]
                )
            if self.screen == "shop":
                rows.append(
                    {
                        "instance_id": 8,
                        "path": "TopContainer/CurrencyHeaderView/container_credits",
                        "label": str(self.credits),
                        "interactable": True,
                    }
                )
            return rows

        def click(self, instance_id):
            self.clicks.append(f"button:{instance_id}")
            if instance_id == 6:
                self.collected = True

        def click_ui(self, fragment):
            self.clicks.append(f"ui:{fragment}")
            if "Button_Play" in fragment:
                self.screen = "home"
            elif "Button_Shop" in fragment:
                self.screen = "shop"
            elif "shop-tab-Credits" in fragment:
                self.credits_selected = True

        def click_control(self, instance_id):
            self.clicks.append(f"tap:{instance_id}")
            if instance_id == 6:
                self.credits += 25

        def mission_claims(self):
            return []

    bridge = Bridge()
    collector = RewardCollector(
        bridge,
        RewardClaimOptions(shop=True),
        now=lambda: datetime(2026, 11, 23, 11, 10, tzinfo=SHANGHAI),
        sleep=lambda _seconds: None,
        click_control=bridge.click_control,
    )

    first = collector.collect()
    collector.collect()

    assert bridge.clicks.count("button:6") == 1
    assert "tap:6" not in bridge.clicks
    assert "ui:shop-tab-Credits" in bridge.clicks
    assert "button:7" not in bridge.clicks
    assert first.events[-1]["kind"] == "shop"
    assert first.events[-1]["status"] == "claimed"


def test_refresh_slots_are_shared_across_one_match_worker_processes(
    tmp_path,
) -> None:
    state_file = tmp_path / "reward-collection-state.json"

    def collector(hour: int):
        now = datetime(2026, 12, 17, hour, 20, tzinfo=SHANGHAI)
        value = RewardCollector(
            object(),
            RewardClaimOptions(shop=True),
            now=lambda: now,
            state_file=state_file,
            sleep=lambda _seconds: None,
        )
        calls = []
        value._collect_shop_rewards = (
            lambda report, window: calls.append(window.shop_slot)
        )
        value.collect()
        return calls

    assert len(collector(12)) == 1
    assert len(collector(12)) == 0
    assert len(collector(19)) == 1
    assert len(collector(19)) == 0

    def token_collector(day: int, hour: int):
        now = datetime(2026, 12, day, hour, 10, tzinfo=SHANGHAI)
        value = RewardCollector(
            object(),
            RewardClaimOptions(token=True),
            now=lambda: now,
            state_file=state_file,
            sleep=lambda _seconds: None,
        )
        calls = []
        value._collect_token_reward = (
            lambda report, window: calls.append(window.token_slot)
        )
        value.collect()
        return calls

    assert len(token_collector(17, 3)) == 1
    assert len(token_collector(17, 3)) == 0
    # The 11:00/19:00 credits refreshes do not recheck the 03:00 token.
    assert len(token_collector(17, 12)) == 0
    assert len(token_collector(18, 3)) == 1

    def gold_collector(day: int, hour: int):
        now = datetime(2026, 12, day, hour, 10, tzinfo=SHANGHAI)
        value = RewardCollector(
            object(),
            RewardClaimOptions(gold=True),
            now=lambda: now,
            state_file=state_file,
            sleep=lambda _seconds: None,
        )
        calls = []
        value._collect_gold_reward = (
            lambda report, window: calls.append(window.gold_slot)
        )
        value.collect()
        return calls

    assert len(gold_collector(17, 3)) == 1
    assert len(gold_collector(17, 3)) == 0
    # The 11:00/19:00 shop refreshes do not recheck the daily Gold Pass claim.
    assert len(gold_collector(17, 12)) == 0
    assert len(gold_collector(17, 19)) == 0
    assert len(gold_collector(18, 3)) == 1


def test_login_event_reward_is_claimed_then_only_its_prompt_is_closed(
    tmp_path,
) -> None:
    class Bridge:
        def __init__(self):
            self.open = True
            self.claimed = False
            self.clicks = []

        def ui(self):
            if not self.open:
                return []
            buttons = [
                {
                    "instance_id": 1,
                    "path": (
                        "LoginBonusSubSceneContainer/Canvas/"
                        "LoginRewardsPrompt/Cell0/ClaimButton"
                    ),
                    "label": "Future Reward",
                    "interactable": True,
                }
            ]
            if not self.claimed:
                buttons.append(
                    {
                        "instance_id": 2,
                        "path": (
                            "LoginBonusSubSceneContainer/Canvas/"
                            "LoginRewardsPrompt/Cell1/ClaimButton"
                        ),
                        "label": "Daily Reward",
                        "interactable": True,
                    }
                )
            buttons.append(
                {
                    "instance_id": 3,
                    "path": (
                        "LoginBonusSubSceneContainer/Canvas/"
                        "LoginRewardsPrompt/Footer_BackButton/"
                        "btn_hex_red"
                    ),
                    "label": "",
                    "interactable": True,
                }
            )
            return buttons

        def click(self, instance_id):
            self.clicks.append(instance_id)
            if instance_id == 2:
                self.claimed = True
            if instance_id == 3:
                self.open = False
            return "OK"

        def dismiss_overlays(self):
            return False

    bridge = Bridge()
    state = tmp_path / "reward-state.json"
    collector = RewardCollector(
        bridge,
        RewardClaimOptions(login_bonus=True),
        now=lambda: datetime(2026, 12, 17, 9, 0, tzinfo=SHANGHAI),
        state_file=state,
        sleep=lambda _seconds: None,
    )

    report = collector.collect()

    assert report.events[-1]["kind"] == "login_bonus"
    assert report.events[-1]["status"] == "claimed"
    assert bridge.clicks == [1, 2, 3]
    assert bridge.open is False


def test_shop_collector_does_not_retry_an_unconfirmed_slot() -> None:
    class Bridge:
        pass

    collector = RewardCollector(
        Bridge(),
        RewardClaimOptions(shop=True),
        now=lambda: datetime(2026, 11, 23, 11, 10, tzinfo=SHANGHAI),
    )
    attempts = []
    collector._collect_shop_rewards = (
        lambda report, window: attempts.append(window.shop_slot)
    )

    collector.collect()
    collector.collect()

    assert attempts == [
        datetime(2026, 11, 23, 11, 0, tzinfo=SHANGHAI)
    ]


def test_failed_reward_slot_is_released_for_the_next_check(
    tmp_path,
) -> None:
    class Bridge:
        def __init__(self) -> None:
            self.ui_calls = 0

        def battle(self):
            raise BridgeError("no battle")

        def ui(self):
            self.ui_calls += 1
            return []

    state_file = tmp_path / "reward-state.json"
    state_file.write_text(
        json.dumps(
            {
                "shop_slot": "2026-12-29T03:00:00+08:00",
                "token_slot": "2026-12-29T03:00:00+08:00",
                "gold_slot": "2026-12-29T03:00:00+08:00",
            }
        ),
        encoding="utf-8",
    )
    bridge = Bridge()
    collector = RewardCollector(
        bridge,
        RewardClaimOptions(shop=True),
        now=lambda: datetime(2026, 12, 29, 3, 10, tzinfo=SHANGHAI),
        state_file=state_file,
        sleep=lambda _seconds: None,
    )

    first = collector.collect()
    second = collector.collect()

    assert first.events[-1]["kind"] == "shop"
    assert first.events[-1]["status"] == "failed"
    assert second.events[-1]["kind"] == "shop"
    assert second.events[-1]["status"] == "failed"
    assert bridge.ui_calls >= 4
    saved = json.loads(state_file.read_text(encoding="utf-8"))
    assert saved["version"] == 2
    assert saved["shop_slot"] is None


def test_shop_collector_does_not_claim_paid_credits() -> None:
    class Bridge:
        def __init__(self) -> None:
            self.screen = "home"
            self.clicks: list[str] = []

        def inspect(self):
            return {"controller": False}

        def battle(self):
            raise BridgeError("no battle")

        def ui(self):
            rows = [
                {
                    "instance_id": 1,
                    "path": (
                        "Canvas-Navigator/Navigator/BottomHUD Container/"
                        "Button_Play"
                    ),
                    "interactable": True,
                },
                {
                    "instance_id": 2,
                    "path": (
                        "Canvas-Navigator/Navigator/BottomHUD Container/"
                        "Button_Shop"
                    ),
                    "interactable": True,
                },
            ]
            if self.screen == "home":
                rows.append(
                    {
                        "instance_id": 3,
                        "path": "PlayScreen_Header/Missions/btn_mission",
                        "interactable": True,
                    }
                )
            if self.screen == "shop":
                rows.extend(
                    [
                        {
                            "instance_id": 4,
                            "path": (
                                "ShopScreenWithCardShop(Clone)/TopContainer/"
                                "TopCanvas/SafePanel/Header/offershop_menu_tabs/"
                                "img_mask/tabs_container/layout/"
                                "shop-tab-Credits/TooltipViewContainer"
                            ),
                            "interactable": True,
                        },
                        {
                            "instance_id": 5,
                            "path": (
                                "ShopScreenWithCardShop/OffersShopView/"
                                "shop_section_credits/contents/"
                                "shop_cell_credits/Contents/BasicButton_Gold"
                            ),
                            "label": "Buy",
                            "interactable": True,
                        },
                    ]
                )
            return rows

        def click(self, instance_id):
            self.clicks.append(f"button:{instance_id}")

        def click_ui(self, fragment):
            if "Button_Shop" in fragment:
                self.screen = "shop"
            elif "Button_Play" in fragment:
                self.screen = "home"

    bridge = Bridge()
    collector = RewardCollector(
        bridge,
        RewardClaimOptions(shop=True),
        now=lambda: datetime(2026, 11, 23, 11, 10, tzinfo=SHANGHAI),
        sleep=lambda _seconds: None,
    )

    report = collector.collect()

    assert "button:5" not in bridge.clicks
    assert report.events[-1]["status"] == "unavailable"


def test_shop_collector_uses_background_fallback_when_bridge_click_fails() -> None:
    class Bridge:
        def __init__(self) -> None:
            self.screen = "home"
            self.credits = 325
            self.clicks: list[str] = []

        def inspect(self):
            return {"controller": False}

        def battle(self):
            raise BridgeError("no battle")

        def ui(self):
            rows = [
                {
                    "instance_id": 1,
                    "path": (
                        "Canvas-Navigator/Navigator/BottomHUD Container/"
                        "Button_Play"
                    ),
                    "interactable": True,
                },
                {
                    "instance_id": 2,
                    "path": (
                        "Canvas-Navigator/Navigator/BottomHUD Container/"
                        "Button_Shop"
                    ),
                    "interactable": True,
                },
            ]
            if self.screen == "home":
                rows.append(
                    {
                        "instance_id": 3,
                        "path": "PlayScreen_Header/Missions/btn_mission",
                        "interactable": True,
                    }
                )
            else:
                rows.extend(
                    [
                        {
                            "instance_id": 4,
                            "path": (
                                "ShopScreenWithCardShop(Clone)/TopContainer/"
                                "TopCanvas/SafePanel/Header/offershop_menu_tabs/"
                                "img_mask/tabs_container/layout/"
                                "shop-tab-Credits/TooltipViewContainer"
                            ),
                            "interactable": True,
                        },
                        {
                            "instance_id": 5,
                            "path": (
                                "ShopScreenWithCardShop/OffersShopView/"
                                "shop_section_credits/contents/"
                                "shop_cell_credits/Contents/"
                                "BasicButton_Gold"
                            ),
                            "label": "FREE",
                            "interactable": True,
                        },
                        {
                            "instance_id": 6,
                            "path": (
                                "TopContainer/CurrencyHeaderView/"
                                "container_credits"
                            ),
                            "label": str(self.credits),
                            "interactable": True,
                        },
                    ]
                )
            return rows

        def click(self, instance_id):
            self.clicks.append(f"button:{instance_id}")

        def click_ui(self, fragment):
            if "Button_Shop" in fragment:
                self.screen = "shop"
            elif "Button_Play" in fragment:
                self.screen = "home"

        def click_control(self, instance_id):
            self.clicks.append(f"tap:{instance_id}")
            if instance_id == 5:
                self.credits += 25

    bridge = Bridge()
    collector = RewardCollector(
        bridge,
        RewardClaimOptions(shop=True),
        now=lambda: datetime(2026, 11, 23, 11, 10, tzinfo=SHANGHAI),
        sleep=lambda _seconds: None,
        timeout=0.01,
        click_control=bridge.click_control,
    )

    report = collector.collect()

    assert "button:5" in bridge.clicks
    assert "tap:5" in bridge.clicks
    assert bridge.credits == 350
    assert report.events[-1]["status"] == "claimed"


def test_token_collector_never_clicks_a_purchase_button() -> None:
    class Bridge:
        def __init__(self) -> None:
            self.screen = "home"
            self.claimed = False
            self.clicks: list[str] = []

        def inspect(self):
            return {"controller": False}

        def battle(self):
            raise BridgeError("no battle")

        def ui(self):
            rows = [
                {
                    "instance_id": 1,
                    "path": (
                        "Canvas-Navigator/Navigator/BottomHUD Container/"
                        "Button_Play"
                    ),
                    "interactable": True,
                },
                {
                    "instance_id": 2,
                    "path": (
                        "Canvas-Navigator/Navigator/BottomHUD Container/"
                        "Button_Shop"
                    ),
                    "interactable": True,
                },
            ]
            if self.screen == "home":
                rows.append(
                    {
                        "instance_id": 3,
                        "path": "PlayScreen_Header/Missions/btn_mission",
                        "interactable": True,
                    }
                )
            if self.screen != "home":
                rows.extend(
                    [
                        {
                            "instance_id": 4,
                            "path": (
                                "ShopScreenWithCardShop/TopContainer/"
                                "ShopSubSceneTabGroup/ViewPanel/OffersTab"
                            ),
                            "interactable": True,
                        },
                        {
                            "instance_id": 5,
                            "path": (
                                "ShopScreenWithCardShop/TopContainer/"
                                "ShopSubSceneTabGroup/ViewPanel/CardsTab"
                            ),
                            "interactable": True,
                        },
                        {
                            "instance_id": 6,
                            "path": (
                                "cardshop_menu_tabs/tabs_container/layout/"
                                "cards-shop-tab-TokenPackCardShopModule/"
                                "TooltipViewContainer"
                            ),
                            "interactable": True,
                        },
                    ]
                )
            if self.screen == "cards":
                rows.extend(
                    [
                        {
                            "instance_id": 7,
                            "path": (
                                "TokenPackShopModuleView/"
                                "TokenPackShopModuleItemView/Content/"
                                "BuyButtonContainer/CurrencyButtonContainer/"
                                "MainRoot/BasicButton"
                            ),
                            "label": "Claim!" if not self.claimed else "Buy",
                            "interactable": True,
                        },
                        {
                            "instance_id": 8,
                            "path": (
                                "TokenPackShopModuleView/"
                                "TokenPackShopModuleItemView/Content/"
                                "BuyButtonContainer/CurrencyButtonContainer/"
                                "MainRoot/BasicButton"
                            ),
                            "label": "Buy",
                            "interactable": True,
                        },
                    ]
                )
            return rows

        def click(self, instance_id):
            self.clicks.append(f"button:{instance_id}")
            if instance_id == 7:
                self.claimed = True

        def click_ui(self, fragment):
            self.clicks.append(f"ui:{fragment}")
            if "Button_Play" in fragment:
                self.screen = "home"
            elif "Button_Shop" in fragment:
                self.screen = "shop"
            elif "CardsTab" in fragment:
                self.screen = "cards"

        def mission_claims(self):
            return []

    bridge = Bridge()
    collector = RewardCollector(
        bridge,
        RewardClaimOptions(token=True),
        now=lambda: datetime(2026, 11, 23, 3, 10, tzinfo=SHANGHAI),
        sleep=lambda _seconds: None,
    )

    report = collector.collect()

    assert "button:7" in bridge.clicks
    assert "button:8" not in bridge.clicks
    assert report.events[-1]["kind"] == "token"
    assert report.events[-1]["status"] == "claimed"


def test_token_collector_retries_with_direct_button_click() -> None:
    class Bridge:
        def __init__(self) -> None:
            self.screen = "home"
            self.claimed = False
            self.pointer_clicks = 0
            self.direct_clicks = 0

        def inspect(self):
            return {"controller": False}

        def battle(self):
            raise BridgeError("no battle")

        def ui(self):
            rows = [
                {
                    "instance_id": 1,
                    "path": (
                        "Canvas-Navigator/Navigator/BottomHUD Container/"
                        "Button_Play"
                    ),
                    "label": "",
                    "interactable": True,
                },
                {
                    "instance_id": 2,
                    "path": (
                        "Canvas-Navigator/Navigator/BottomHUD Container/"
                        "Button_Shop"
                    ),
                    "label": "",
                    "interactable": True,
                },
            ]
            if self.screen == "home":
                rows.append(
                    {
                        "instance_id": 3,
                        "path": "PlayScreen_Header/Missions/btn_mission",
                        "label": "",
                        "interactable": True,
                    }
                )
            else:
                rows.extend(
                    [
                        {
                            "instance_id": 4,
                            "path": (
                                "ShopScreenWithCardShop/TopContainer/"
                                "ShopSubSceneTabGroup/ViewPanel/OffersTab"
                            ),
                            "label": "",
                            "interactable": True,
                        },
                        {
                            "instance_id": 5,
                            "path": (
                                "ShopScreenWithCardShop/TopContainer/"
                                "ShopSubSceneTabGroup/ViewPanel/CardsTab"
                            ),
                            "label": "",
                            "interactable": True,
                        },
                        {
                            "instance_id": 6,
                            "path": (
                                "cardshop_menu_tabs/tabs_container/layout/"
                                "cards-shop-tab-TokenPackCardShopModule"
                            ),
                            "label": "",
                            "interactable": True,
                        },
                    ]
                )
            if self.screen == "cards" and not self.claimed:
                rows.append(
                    {
                        "instance_id": 7,
                        "path": (
                            "TokenPackShopModuleView/"
                            "TokenPackShopModuleItemView/Content/"
                            "BuyButtonContainer/CurrencyButtonContainer/"
                            "MainRoot/BasicButton_Gold"
                        ),
                        "label": "Claim!",
                        "interactable": True,
                    }
                )
            return rows

        def click_pointer(self, instance_id):
            assert instance_id == 7
            self.pointer_clicks += 1
            return "OK raycast"

        def click(self, instance_id):
            if instance_id != 7:
                self.screen = "home" if instance_id == 1 else self.screen
                return "OK clicked"
            self.direct_clicks += 1
            self.claimed = True
            return "OK clicked"

        def click_ui(self, fragment):
            if "Button_Play" in fragment:
                self.screen = "home"
            elif "Button_Shop" in fragment:
                self.screen = "shop"
            elif "CardsTab" in fragment:
                self.screen = "cards"

        def dismiss_overlays(self):
            return False

    bridge = Bridge()
    collector = RewardCollector(
        bridge,
        RewardClaimOptions(token=True),
        now=lambda: datetime(2026, 11, 23, 3, 10, tzinfo=SHANGHAI),
        sleep=lambda _seconds: None,
        timeout=0.01,
    )

    report = collector.collect()

    assert bridge.pointer_clicks == 1
    assert bridge.direct_clicks == 1
    assert report.events[-1]["status"] == "claimed"


def test_gold_collector_claims_pass_and_delayed_reward_confirmation() -> None:
    class Bridge:
        def __init__(self) -> None:
            self.screen = "home"
            self.claimed = False
            self.confirmation_visible = False
            self.confirmation_pending = 0
            self.clicks: list[str] = []

        def inspect(self):
            return {"controller": False}

        def battle(self):
            raise BridgeError("no battle")

        def ui(self):
            rows = [
                {
                    "instance_id": 1,
                    "path": (
                        "Canvas-Navigator/Navigator/BottomHUD Container/"
                        "Button_Play"
                    ),
                    "interactable": True,
                },
                {
                    "instance_id": 2,
                    "path": (
                        "Canvas-Navigator/Navigator/BottomHUD Container/"
                        "Button_Shop"
                    ),
                    "interactable": True,
                },
            ]
            if self.screen == "home":
                rows.append(
                    {
                        "instance_id": 3,
                        "path": "PlayScreen_Header/Missions/btn_mission",
                        "interactable": True,
                    }
                )
            else:
                rows.append(
                    {
                        "instance_id": 4,
                        "path": (
                            "ShopScreenWithCardShop/TopContainer/"
                            "offershop_menu_tabs/tabs_container/layout/"
                            "shop-tab-Gold/TooltipViewContainer"
                        ),
                        "interactable": True,
                    }
                )
            if self.confirmation_pending > 0:
                self.confirmation_pending -= 1
                if self.confirmation_pending == 0:
                    self.confirmation_visible = True
            if self.screen == "gold":
                pass_path = (
                    "shop_section_gold(Clone)/GoldPassContainer/"
                    "shop_section_gold_pass/CellContainer/"
                    "shop_cell_gold_pass(Clone)/Contents/"
                )
                rows.extend(
                    [
                        {
                            "instance_id": 5,
                            "path": pass_path + "Purchased/btn_buy",
                            "label": "$4.99",
                            "interactable": True,
                        },
                    ]
                )
                rows.append(
                    {
                        "instance_id": 6,
                        "path": pass_path + "Purchased/btn_claim",
                        "label": "Claim!",
                        "interactable": not self.claimed,
                    }
                )
                if self.confirmation_visible:
                    rows.append(
                        {
                            "instance_id": 7,
                            "path": (
                                "Canvas-Rewards/RewardPanel/"
                                "WaitAndReceiveRewardView(Clone)/"
                                "RewardReceivedView/SafeAreaPanel/"
                                "ButtonCanvasGroup/btn_collect"
                            ),
                            "label": "Claim!",
                            "interactable": True,
                        }
                    )
            return rows

        def click(self, instance_id):
            self.clicks.append(f"button:{instance_id}")
            if instance_id == 6:
                self.claimed = True
                self.confirmation_pending = 3
            elif instance_id == 7:
                self.confirmation_visible = False

        def click_ui(self, fragment):
            self.clicks.append(f"ui:{fragment}")
            if "Button_Play" in fragment:
                self.screen = "home"
            elif "Button_Shop" in fragment:
                self.screen = "shop"
            elif "shop-tab-Gold" in fragment:
                self.screen = "gold"

    bridge = Bridge()
    collector = RewardCollector(
        bridge,
        RewardClaimOptions(gold=True),
        now=lambda: datetime(2026, 11, 23, 3, 10, tzinfo=SHANGHAI),
        sleep=lambda _seconds: None,
    )

    report = collector.collect()
    collector.collect()

    assert "ui:shop-tab-Gold" in bridge.clicks
    assert bridge.clicks.count("button:6") == 1
    assert bridge.clicks.count("button:7") == 1
    assert "button:5" not in bridge.clicks
    assert bridge.confirmation_visible is False
    assert report.events[-1]["kind"] == "gold"
    assert report.events[-1]["status"] == "claimed"

    bridge.confirmation_visible = True
    recovery = RewardCollector(
        bridge,
        RewardClaimOptions(gold=True),
        now=lambda: datetime(2026, 11, 23, 3, 10, tzinfo=SHANGHAI),
        sleep=lambda _seconds: None,
    ).collect()

    assert recovery.events[-1]["status"] == "claimed"
    assert recovery.events[-1]["detail"] == "free daily gold confirmation settled"
    assert bridge.clicks.count("button:7") == 2
    assert bridge.confirmation_visible is False


def test_battlepass_collector_claims_mastery_rewards_from_variant_cache() -> None:
    class Bridge:
        def __init__(self) -> None:
            self.screen = "home"
            self.popup: str | None = None
            self.animation_reads = 0
            self.caches = [{"button_id": 10}]
            self.clicks: list[int] = []

        def battle(self):
            raise BridgeError("no battle")

        def ui(self):
            rows = [
                {
                    "instance_id": 1,
                    "path": "PlayScreen_Header/Missions/btn_mission",
                    "interactable": True,
                },
                {
                    "instance_id": 2,
                    "path": (
                        "Canvas-Navigator/Navigator/BottomHUD Container/"
                        "Button_Play"
                    ),
                    "interactable": True,
                },
            ]
            if self.screen != "home":
                rows.extend(
                    [
                        {
                            "instance_id": 3,
                            "path": "SubSceneController/BattlePassScreen(Clone)",
                            "interactable": True,
                        },
                        {
                            "instance_id": 4,
                            "path": (
                                "BattlePassScreen(Clone)/TopCanvas/SafeArea/"
                                "FooterAnchor/Footer_BackButton/btn_hex_red"
                            ),
                            "interactable": True,
                        },
                    ]
                )
            if self.animation_reads > 0:
                self.animation_reads -= 1
                rows.append(
                    {
                        "instance_id": 19,
                        "path": "Canvas-Dialogs/BackgroundPanel",
                        "interactable": True,
                    }
                )
                if self.animation_reads == 0:
                    self.popup = "reward"
            if self.popup == "reward":
                rows.append(
                    {
                        "instance_id": 20,
                        "path": (
                            "Canvas-Rewards/RewardPanel/"
                            "RewardReceivedView(Clone)/SafeAreaPanel/"
                            "ButtonCanvasGroup/btn_collect"
                        ),
                        "label": "Claim!",
                        "interactable": True,
                    }
                )
            elif self.popup == "mastery":
                prefix = (
                    "Canvas-Rewards/RewardPanel/"
                    "RewardReceivedView_CharacterMasteryLevelUp(Clone)/"
                )
                rows.extend(
                    [
                        {
                            "instance_id": 21,
                            "path": (
                                prefix
                                + "SafeAreaPanel/ButtonCanvasGroup/"
                                "btn_hex_claimall"
                            ),
                            "label": "Nice!",
                            "interactable": True,
                        },
                        {
                            "instance_id": 30,
                            "path": (
                                prefix
                                + "SafeAreaPanel/DetailsBone/"
                                "MasteryRewardItemCell(Clone)/img_bg_panel"
                            ),
                            "label": "Cosmic",
                            "interactable": True,
                        },
                    ]
                )
            return rows

        def click(self, instance_id):
            self.clicks.append(instance_id)
            if instance_id == 10:
                self.animation_reads = 8
            elif instance_id == 20:
                self.popup = "mastery"
            elif instance_id == 21:
                self.popup = None
                self.caches = []

        def click_ui(self, fragment):
            if "btn_battlepass" in fragment:
                self.screen = "battlepass"
            elif "Button_Play" in fragment:
                self.screen = "home"

        def battlepass_caches(self):
            return list(self.caches)

    bridge = Bridge()
    report = RewardCollector(
        bridge,
        RewardClaimOptions(battlepass=True),
        sleep=lambda _seconds: None,
    ).collect()

    assert bridge.clicks == [10, 20, 21]
    assert bridge.popup is None
    assert bridge.screen == "home"
    assert report.events[-1]["kind"] == "battlepass"
    assert report.events[-1]["status"] == "claimed"
    assert report.events[-1]["count"] == 1


def test_collection_collector_claims_only_unlocked_and_closes_popup_x() -> None:
    class Bridge:
        def __init__(self) -> None:
            self.screen = "home"
            self.claimed: set[int] = set()
            self.clicks: list[int] = []

        def battle(self):
            raise BridgeError("no battle")

        def ui(self):
            home = [
                {
                    "instance_id": 1,
                    "path": (
                        "PlayScreen_Header/CollectionScoreTrophyRoad/"
                        "container_collectionscore"
                    ),
                    "label": "692",
                    "interactable": True,
                },
                {
                    "instance_id": 2,
                    "path": "PlayScreen_Header/Missions/btn_mission",
                    "label": "Missions",
                    "interactable": True,
                },
            ]
            if self.screen == "home":
                return home
            collection = [
                {
                    "instance_id": 20,
                    "path": (
                        "CSTR-Overlay/CollectionScoreOverlay/MainCanvas/"
                        "CSTR_Scroller/EnhancedScroller/Container/Cell 199770/"
                        "CollectionScoreRewardView/RewardContainer/"
                        "RewardsAnchor"
                    ),
                    "label": "Collector's Cache",
                    "interactable": True,
                },
                {
                    "instance_id": 21,
                    "path": (
                        "CSTR-Overlay/CollectionScoreOverlay/MainCanvas/"
                        "CSTR_Scroller/EnhancedScroller/Container/Cell 199772/"
                        "CollectionScoreRewardView/RewardContainer/"
                        "RewardsAnchor"
                    ),
                    "label": "Collector's Cache",
                    "interactable": True,
                },
                {
                    "instance_id": 22,
                    "path": (
                        "CSTR-Overlay/CollectionScoreOverlay/MainCanvas/"
                        "CSTR_Scroller/EnhancedScroller/Container/Cell 199771/"
                        "CollectionScoreRewardView/RewardContainer/"
                        "RewardsAnchor"
                    ),
                    "label": "50 Credits",
                    "interactable": True,
                },
                {
                    "instance_id": 3,
                    "path": (
                        "CSTR-Overlay/CollectionScoreOverlay/TopCanvas/"
                        "FooterAnchor/Footer_BackButton/btn_hex_red"
                    ),
                    "label": "",
                    "interactable": True,
                },
            ]
            if self.screen == "received":
                collection.append(
                    {
                        "instance_id": 30,
                        "path": (
                            "Canvas-Rewards/RewardPanel/"
                            "RewardReceivedView(Clone)/SafeAreaPanel/"
                            "ButtonCanvasGroup/btn_collect"
                        ),
                        "label": "Claim!",
                        "interactable": True,
                    }
                )
            if self.screen == "preview":
                collection.append(
                    {
                        "instance_id": 31,
                        "path": (
                            "Canvas-Rewards/RewardPanel/"
                            "CollectionScoreRewardPreviewView(Clone)/"
                            "SafeAreaPanel/DefaultContainer/BackButtonGroup/"
                            "Footer_BackButton/btn_hex_red"
                        ),
                        "label": "",
                        "interactable": True,
                    }
                )
            if self.screen == "overlay":
                collection.append(
                    {
                        "instance_id": 32,
                        "path": "CardUnlockOverlay/CloseButton",
                        "label": "",
                        "interactable": True,
                    }
                )
            return collection

        def click(self, instance_id):
            self.clicks.append(instance_id)
            if instance_id == 1:
                self.screen = "collection"
            elif instance_id == 20:
                self.screen = "received"
            elif instance_id == 30:
                self.claimed.add(20)
                self.screen = "overlay"
            elif instance_id == 32:
                self.screen = "collection"
            elif instance_id == 3:
                self.screen = "home"
            return "OK clicked"

        def click_ui(self, fragment):
            if "container_collectionscore" in fragment:
                self.screen = "collection"

        def dismiss_overlays(self):
            return False

        def collection_claims(self):
            return [
                {
                    "instance_id": 20,
                    "index": 1,
                    "claimed": 20 in self.claimed,
                    "claimable": True,
                    "path": "collection/reward/20",
                },
                {
                    "instance_id": 21,
                    "index": 2,
                    "claimed": False,
                    "claimable": False,
                    "path": "collection/reward/21",
                },
                {
                    "instance_id": 22,
                    "index": 3,
                    "claimed": False,
                    "claimable": False,
                    "path": "collection/reward/22",
                },
            ]

    bridge = Bridge()
    collector = RewardCollector(
        bridge,
        RewardClaimOptions(collection=True),
        sleep=lambda _seconds: None,
        timeout=0.01,
    )

    report = collector.collect()

    assert report.events[-1]["kind"] == "collection"
    assert report.events[-1]["status"] == "claimed"
    assert report.events[-1]["count"] == 1
    assert 21 not in bridge.clicks
    assert 22 not in bridge.clicks
    assert 32 in bridge.clicks
    assert bridge.screen == "home"


def test_collection_collector_refreshes_and_scrolls_until_all_claims_finish() -> None:
    class Bridge:
        def __init__(self) -> None:
            self.screen = "home"
            self.page = 0
            self.generation = 0
            self.claimed: set[int] = set()
            self.clicks: list[int] = []
            self.scroll_targets: list[int] = []
            self.scroll_to_calls: list[int] = []
            self.ui_calls = 0
            self.popup_visible = False
            self.popup_after = 0

        def battle(self):
            raise BridgeError("no battle")

        def instance_id(self, index: int) -> int:
            return self.generation * 100 + index

        def page_indices(self) -> range:
            start = self.page * 6
            return range(start, start + 6)

        def ui(self):
            self.ui_calls += 1
            if (
                self.popup_after
                and not self.popup_visible
                and self.ui_calls >= self.popup_after
            ):
                self.popup_visible = True
            rows = [
                {
                    "instance_id": 9999,
                    "path": (
                        "PlayScreen_Header/CollectionScoreTrophyRoad/"
                        "container_collectionscore"
                    ),
                    "label": "741",
                    "interactable": True,
                },
                {
                    "instance_id": 9998,
                    "path": "PlayScreen_Header/Missions/btn_mission",
                    "label": "Missions",
                    "interactable": True,
                },
            ]
            if self.screen != "collection":
                return rows
            rows.extend(
                {
                    "instance_id": self.instance_id(index),
                    "path": (
                        "CSTR-Overlay/CollectionScoreOverlay/MainCanvas/"
                        "CSTR_Scroller/EnhancedScroller/Container/"
                        f"Cell {index}/CollectionScoreRewardView/"
                        "RewardContainer/RewardsAnchor"
                    ),
                    "label": f"Reward {index}",
                    "interactable": True,
                }
                for index in self.page_indices()
            )
            rows.append(
                {
                    "instance_id": 9000,
                    "path": (
                        "CSTR-Overlay/CollectionScoreOverlay/TopCanvas/"
                        "FooterAnchor/Footer_BackButton/btn_hex_red"
                    ),
                    "label": "",
                    "interactable": True,
                }
            )
            if self.popup_visible:
                rows.append(
                    {
                        "instance_id": 8000,
                        "path": (
                            "Canvas-Rewards/RewardPanel/"
                            "RewardReceivedView(Clone)/SafeAreaPanel/"
                            "ButtonCanvasGroup/btn_collect"
                        ),
                        "label": "Claim!",
                        "interactable": True,
                    }
                )
            return rows

        def click(self, instance_id):
            self.clicks.append(instance_id)
            if instance_id == 9999:
                self.screen = "collection"
                return "OK clicked"
            if instance_id == 9000:
                self.screen = "home"
                return "OK clicked"
            if instance_id == 8000:
                self.popup_visible = False
                self.popup_after = 0
                return "OK clicked"
            for index in self.page_indices():
                if self.instance_id(index) == instance_id:
                    self.claimed.add(index)
                    self.generation += 1
                    if index == 9:
                        self.popup_after = self.ui_calls + 20
                    return "OK clicked"
            raise BridgeError(f"stale collection instance {instance_id}")

        def click_ui(self, fragment):
            if "container_collectionscore" in fragment:
                self.screen = "collection"
                return True
            return False

        def dismiss_overlays(self):
            return False

        def collection_claims(self):
            return [
                {
                    "instance_id": self.instance_id(index),
                    "index": index,
                    "claimed": index in self.claimed,
                    "claimable": (
                        index in {1, 3, 7, 9}
                        and index not in self.claimed
                    ),
                    "path": f"collection/reward/{index}",
                }
                for index in self.page_indices()
            ]

        def collection_targets(self):
            return [
                {
                    "data_index": 11 - index,
                    "index": index,
                    "claimed": index in self.claimed,
                    "claimable": (
                        index in {1, 3, 7, 9}
                        and index not in self.claimed
                    ),
                }
                for index in (1, 3, 7, 9)
            ]

        def collection_scroll(self, data_index):
            self.scroll_targets.append(data_index)
            self.page = 0 if data_index >= 6 else 1
            self.generation += 1
            return f"OK scrolled collection to {data_index}"

        def scroll_to(self, instance_id):
            self.scroll_to_calls.append(instance_id)
            self.generation += 1
            return f"OK scrolled {instance_id}"

    bridge = Bridge()
    collector = RewardCollector(
        bridge,
        RewardClaimOptions(collection=True),
        sleep=lambda _seconds: None,
        timeout=0.01,
    )

    report = collector.collect()

    assert report.events[-1]["kind"] == "collection"
    assert report.events[-1]["status"] == "claimed"
    assert report.events[-1]["count"] == 4
    assert bridge.claimed == {1, 3, 7, 9}
    assert bridge.scroll_targets == [10, 8, 4, 2]
    assert bridge.scroll_to_calls == []
    assert 8000 in bridge.clicks
    assert bridge.popup_visible is False
    assert bridge.screen == "home"


def test_daily_token_command_parser() -> None:
    args = build_parser().parse_args(
        [
            "daily-token",
            "--watch",
            "--start-snap",
            "--poll-seconds",
            "30",
        ]
    )

    assert args.command == "daily-token"
    assert args.watch is True
    assert args.start_snap is True
    assert args.poll_seconds == 30


def test_daily_gold_command_parser() -> None:
    args = build_parser().parse_args(
        [
            "daily-gold",
            "--watch",
            "--start-snap",
            "--poll-seconds",
            "30",
        ]
    )

    assert args.command == "daily-gold"
    assert args.watch is True
    assert args.start_snap is True
    assert args.poll_seconds == 30


def test_claim_collection_command_parser() -> None:
    args = build_parser().parse_args(
        [
            "claim-collection",
            "--bridge-timeout",
            "5",
        ]
    )

    assert args.command == "claim-collection"
    assert args.bridge_timeout == 5
