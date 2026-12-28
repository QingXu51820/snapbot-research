from __future__ import annotations

import json
from pathlib import Path

import pytest

import snapbot.cli as cli
from snapbot.cards import default_registry
from snapbot.cli import build_parser
from snapbot.live.clan_bounties import normalize_clan_bounty
from snapbot.live.clan_bounty_manager import (
    ClanBountyConfig,
    ClanBountyManager,
    ClanBountyState,
    TaskDeckBinding,
)
from snapbot.live.clan_bounty_policy import ClanBountyPolicy
from snapbot.types import Action, ActionType


class FakeTaskBridge:
    def __init__(self, offers):
        self.offers = [dict(item) for item in offers]
        self.active = []
        self.claims = []
        self.grabs = []
        self.selected_slots = []

    def clan_bounty_state(self):
        return {
            "offers": self.offers,
            "active": self.active,
            "can_accept": len(self.active) < 3,
        }

    def grab_clan_bounty(self, mission_id: str):
        self.grabs.append(mission_id)
        for index, offer in enumerate(self.offers):
            if offer["mission_id"] != mission_id:
                continue
            accepted = dict(offer)
            accepted.update(
                {
                    "current_progress": 0,
                    "claimed": False,
                    "can_claim": False,
                    "in_progress": True,
                }
            )
            self.active.append(accepted)
            self.offers.pop(index)
            return "grabbing"
        raise ValueError(f"unknown mission {mission_id}")

    def claim_clan_bounty(self, mission_id: str):
        self.claims.append(mission_id)
        self.active = [
            item
            for item in self.active
            if item["mission_id"] != mission_id
        ]
        return "claiming"

    def select_deck(self, slot: int):
        self.selected_slots.append(slot)
        return "selected"


def _offer(
    mission_id: str,
    def_id: str,
    points: int,
) -> dict:
    return {
        "mission_id": mission_id,
        "def_id": def_id,
        "required_progress": 1,
        "reward_points": points,
    }


def test_manager_fills_three_same_category_tasks() -> None:
    bridge = FakeTaskBridge(
        [
            _offer("m1", "BountyMoveCards", 10),
            _offer("m2", "BountyMoveFiveCards", 20),
            _offer("m3", "BountyMoveSevenCards", 30),
            _offer("g1", "BountySpendEnergy", 100),
        ]
    )
    manager = ClanBountyManager(
        bridge,
        config=ClanBountyConfig(enabled=True),
        sleep=lambda _seconds: None,
        poll_interval=0,
        operation_timeout=1,
    )

    state = manager.sync()

    assert bridge.grabs == ["m3", "m2", "m1"]
    assert sorted(item.def_id for item in state.active) == [
        "BountyMoveCards",
        "BountyMoveFiveCards",
        "BountyMoveSevenCards",
    ]


def test_manager_claims_one_and_refills_same_category() -> None:
    bridge = FakeTaskBridge(
        [
            _offer("d1", "BountyDestroyCards", 10),
            _offer("d2", "BountyDestroySixCards", 20),
            _offer("d3", "BountyDestroyEightCards", 30),
            _offer("d4", "BountyDestroyCards", 5),
        ]
    )
    manager = ClanBountyManager(
        bridge,
        config=ClanBountyConfig(enabled=True),
        sleep=lambda _seconds: None,
        poll_interval=0,
        operation_timeout=1,
    )
    manager.sync()
    bridge.active[0]["can_claim"] = True
    completed_id = bridge.active[0]["mission_id"]

    state = manager.sync()

    assert bridge.claims == [completed_id]
    assert len(state.active) == 3
    assert "d4" in {item.mission_id for item in state.active}


def test_manager_refills_empty_slot_with_another_allowed_single_category() -> None:
    bridge = FakeTaskBridge(
        [
            _offer("g1", "BountySpendEnergy", 100),
            _offer("f1", "BountyWinLocationWith4Cards", 80),
            _offer("m1", "BountyMoveCards", 70),
            _offer("x1", "BountyActivateCards", 200),
        ]
    )
    manager = ClanBountyManager(
        bridge,
        config=ClanBountyConfig(enabled=True),
        sleep=lambda _seconds: None,
        poll_interval=0,
        operation_timeout=1,
    )
    state = manager.sync()
    assert len(state.active) == 3
    assert "x1" not in {item.mission_id for item in state.active}

    bridge.active[0]["can_claim"] = True
    completed_id = bridge.active[0]["mission_id"]
    bridge.offers.append(_offer("d1", "BountyDestroySixCards", 60))

    state = manager.sync()

    assert completed_id in bridge.claims
    assert len(state.active) == 3
    assert "d1" in {item.mission_id for item in state.active}


def test_config_round_trips_full_strategy_binding(tmp_path: Path) -> None:
    path = tmp_path / "launcher-settings.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "task_mode_enabled": True,
                "task_bindings": {
                    "destroy": {
                        "strategy_id": "destroy",
                        "deck_path": "runs/destroy.deck.json",
                        "model_id": "destroy",
                        "checkpoint_path": "runs/best.pt",
                        "strategy_path": "runs/destroy.strategy.json",
                        "game_deck_slot": 4,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    config = ClanBountyConfig.load(path)

    assert config.enabled
    assert config.binding("destroy") == TaskDeckBinding(
        category="destroy",
        strategy_id="destroy",
        deck_path="runs/destroy.deck.json",
        model_id="destroy",
        checkpoint_path="runs/best.pt",
        strategy_path="runs/destroy.strategy.json",
        game_deck_slot=4,
    )


def test_state_applies_runtime_bounty_point_multiplier_to_offers() -> None:
    state = ClanBountyState.from_payload(
        {
            "active": [
                {
                    "mission_id": "a1",
                    "def_id": "BountyPlay6CostCards",
                    "reward_points": 375,
                    "base_reward_points": 75,
                }
            ],
            "offers": [
                {
                    "mission_id": "o1",
                    "def_id": "BountyPlay5CostCards",
                    "reward_points": 15,
                    "base_reward_points": 15,
                }
            ],
        }
    )

    assert state.reward_multiplier == 5.0
    assert state.offers[0].reward_points == 75


def test_task_policy_prefers_play_for_task_progress() -> None:
    class Base:
        def act(self, _observation, _legal):
            return Action.end_turn()

    policy = ClanBountyPolicy(
        Base(),
        registry=default_registry(),
    )
    policy.set_active(
        [
            normalize_clan_bounty(
                {
                    "mission_id": "g1",
                    "def_id": "BountyPlay3CostCards",
                    "reward_points": 20,
                }
            )
        ]
    )
    observation = {
        "hand": [{"hand_slot": 0, "cost": 3, "def_id": "Hulk"}],
        "board": [[[], [], []]],
    }
    play = Action.play(1, 0, "Hulk")

    selected = policy.act(
        observation,
        [play, Action.end_turn()],
    )

    assert selected == play


def test_task_policy_requests_snap_for_snap_bounty() -> None:
    class Base:
        def act(self, _observation, _legal):
            return Action.end_turn()

    policy = ClanBountyPolicy(
        Base(),
        registry=default_registry(),
    )
    policy.set_active(
        [
            normalize_clan_bounty(
                {
                    "mission_id": "s1",
                    "def_id": "BountyWinMatchesWithASnap",
                    "reward_points": 30,
                }
            )
        ]
    )

    assert policy.wants_snap
    assert (
        policy.act({}, [Action.snap(), Action.end_turn()]).type
        is ActionType.SNAP
    )
    assert not policy.wants_snap


def test_autoplay_cli_task_mode_options() -> None:
    args = build_parser().parse_args(
        [
            "autoplay",
            "--auto-clan-bounties",
            "--clan-bounty-config",
            "runs/task.json",
        ]
    )

    assert args.auto_clan_bounties
    assert args.clan_bounty_config == "runs/task.json"


def test_autoplay_allows_clan_bounties_in_proving_grounds(
    tmp_path: Path,
    monkeypatch,
) -> None:
    class GatePassed(RuntimeError):
        pass

    def load_config(_path):
        raise GatePassed

    monkeypatch.setattr(cli, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(
        "snapbot.live.clan_bounty_manager.load_clan_bounty_config",
        load_config,
    )
    args = build_parser().parse_args(
        [
            "autoplay",
            "--mode",
            "ai-test",
            "--auto-clan-bounties",
            "--clan-bounty-config",
            str(tmp_path / "task.json"),
        ]
    )

    with pytest.raises(GatePassed):
        cli.cmd_autoplay(args)
