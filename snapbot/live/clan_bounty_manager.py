"""Persistent clan-bounty batch orchestration for live autoplay."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
from pathlib import Path
from statistics import median
import time
from typing import Any, Callable, Mapping

from snapbot.live.clan_bounties import (
    ClanBounty,
    TASK_SELECTION_CATEGORIES,
    normalize_clan_bounty,
    select_initial_bounties,
    select_refill_bounty,
)


TASK_BINDING_CATEGORIES = (
    "destroy",
    "discard",
    "move",
    "fill",
    "any",
)


@dataclass(frozen=True)
class TaskDeckBinding:
    category: str
    strategy_id: str
    deck_path: str
    model_id: str
    checkpoint_path: str | None = None
    strategy_path: str | None = None
    game_deck_slot: int = 0

    def to_json(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "strategy_id": self.strategy_id,
            "deck_path": self.deck_path,
            "model_id": self.model_id,
            "checkpoint_path": self.checkpoint_path,
            "strategy_path": self.strategy_path,
            "game_deck_slot": self.game_deck_slot,
        }


@dataclass(frozen=True)
class ClanBountyConfig:
    enabled: bool = False
    bindings: Mapping[str, TaskDeckBinding] = field(default_factory=dict)
    allow_skill_tasks: bool = False
    allow_activate_tasks: bool = False
    version: int = 1

    @classmethod
    def load(cls, path: Path) -> "ClanBountyConfig":
        payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        raw_bindings = payload.get("task_bindings") or {}
        bindings: dict[str, TaskDeckBinding] = {}
        if isinstance(raw_bindings, Mapping):
            for category, raw in raw_bindings.items():
                if (
                    str(category) not in TASK_BINDING_CATEGORIES
                    or not isinstance(raw, Mapping)
                ):
                    continue
                bindings[str(category)] = TaskDeckBinding(
                    category=str(category),
                    strategy_id=str(raw.get("strategy_id") or ""),
                    deck_path=str(raw.get("deck_path") or ""),
                    model_id=str(raw.get("model_id") or ""),
                    checkpoint_path=(
                        str(raw["checkpoint_path"])
                        if raw.get("checkpoint_path")
                        else None
                    ),
                    strategy_path=(
                        str(raw["strategy_path"])
                        if raw.get("strategy_path")
                        else None
                    ),
                    game_deck_slot=int(raw.get("game_deck_slot") or 0),
                )
        return cls(
            enabled=bool(payload.get("task_mode_enabled")),
            bindings=bindings,
            allow_skill_tasks=bool(payload.get("allow_skill_tasks")),
            allow_activate_tasks=bool(
                payload.get("allow_activate_tasks")
            ),
            version=int(payload.get("version") or 1),
        )

    def binding(self, category: str) -> TaskDeckBinding | None:
        return self.bindings.get(category) or self.bindings.get("any")


@dataclass
class ClanBountyState:
    offers: list[ClanBounty] = field(default_factory=list)
    active: list[ClanBounty] = field(default_factory=list)
    can_accept: bool = False
    reward_multiplier: float = 1.0

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "ClanBountyState":
        def normalize_many(value: Any) -> list[ClanBounty]:
            if not isinstance(value, list):
                return []
            return [
                normalize_clan_bounty(item)
                for item in value
                if isinstance(item, Mapping)
            ]

        offers = normalize_many(payload.get("offers"))
        active = normalize_many(payload.get("active"))
        ratios = [
            task.reward_points / task.base_reward_points
            for task in active
            if task.base_reward_points > 0
            and task.reward_points > 0
        ]
        multiplier = (
            max(1.0, round(float(median(ratios)), 4))
            if ratios
            else 1.0
        )
        if multiplier != 1.0:
            offers = [
                replace(
                    task,
                    reward_points=max(
                        0,
                        round(
                            (
                                task.base_reward_points
                                or task.reward_points
                            )
                            * multiplier
                        ),
                    ),
                )
                for task in offers
            ]
        return cls(
            offers=offers,
            active=active,
            can_accept=bool(payload.get("can_accept")),
            reward_multiplier=multiplier,
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "offers": [item.to_json() for item in self.offers],
            "active": [item.to_json() for item in self.active],
            "can_accept": self.can_accept,
            "reward_multiplier": self.reward_multiplier,
        }


class ClanBountyManager:
    """Keep exactly one three-slot task batch when the bridge supports it."""

    def __init__(
        self,
        bridge,
        *,
        config: ClanBountyConfig,
        stop_file: Path | None = None,
        on_status: Callable[[str], None] | None = None,
        on_active_changed: Callable[[list[ClanBounty]], None] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        poll_interval: float = 0.5,
        operation_timeout: float = 30.0,
    ) -> None:
        self.bridge = bridge
        self.config = config
        self.stop_file = stop_file
        self.on_status = on_status or (lambda _message: None)
        self.on_active_changed = on_active_changed
        self.sleep = sleep
        self.poll_interval = max(0.05, float(poll_interval))
        self.operation_timeout = max(1.0, float(operation_timeout))
        self.state = ClanBountyState()
        self.events: list[dict[str, Any]] = []

    def _stopped(self) -> bool:
        return self.stop_file is not None and self.stop_file.exists()

    def _record(self, status: str, detail: str, **extra: Any) -> None:
        self.events.append(
            {
                "kind": "clan_bounties",
                "status": status,
                "detail": detail,
                **extra,
            }
        )
        self.on_status(f"clan bounties: {status} ({detail})")

    def refresh(self) -> ClanBountyState:
        payload = self.bridge.clan_bounty_state()
        self.state = ClanBountyState.from_payload(payload)
        self.state.active = [
            task for task in self.state.active if not task.claimed
        ]
        if self.on_active_changed is not None:
            self.on_active_changed(list(self.state.active))
        return self.state

    def _wait_for(
        self,
        predicate: Callable[[ClanBountyState], bool],
        *,
        timeout: float | None = None,
    ) -> ClanBountyState:
        deadline = time.monotonic() + (
            self.operation_timeout if timeout is None else timeout
        )
        last = self.state
        while time.monotonic() <= deadline:
            if self._stopped():
                raise InterruptedError("stop requested")
            last = self.refresh()
            if predicate(last):
                return last
            self.sleep(self.poll_interval)
        return last

    def sync(self, *, limit: int = 3) -> ClanBountyState:
        """Claim completed tasks, then replenish one slot at a time."""

        state = self.refresh()
        claimed_ids: set[str] = set()
        for active in list(state.active):
            if not active.can_claim or not active.mission_id:
                continue
            self.bridge.claim_clan_bounty(active.mission_id)
            self._record(
                "claiming",
                active.def_id,
                mission_id=active.mission_id,
            )
            self._wait_for(
                lambda current, mission_id=active.mission_id: (
                    mission_id not in {
                        item.mission_id
                        for item in current.active
                        if item.can_claim and not item.claimed
                    }
                )
            )
            claimed_ids.add(active.mission_id)
        if claimed_ids:
            self._record("claimed", f"{len(claimed_ids)} completed tasks")

        state = self.refresh()
        if not state.active:
            candidates = select_initial_bounties(
                state.offers,
                limit=limit,
                allow_skill_tasks=self.config.allow_skill_tasks,
                allow_activate_tasks=self.config.allow_activate_tasks,
            )
        else:
            candidate = select_refill_bounty(
                state.active,
                state.offers,
                limit=limit,
                allow_skill_tasks=self.config.allow_skill_tasks,
                allow_activate_tasks=self.config.allow_activate_tasks,
            )
            candidates = [candidate] if candidate is not None else []

        for candidate in candidates:
            if self._stopped():
                raise InterruptedError("stop requested")
            if len(state.active) >= limit:
                break
            before_ids = {
                item.mission_id for item in state.active if item.mission_id
            }
            before_count = len(state.active)
            self.bridge.grab_clan_bounty(candidate.mission_id)
            self._record(
                "grabbing",
                candidate.def_id,
                mission_id=candidate.mission_id,
                reward_points=candidate.reward_points,
            )
            state = self._wait_for(
                lambda current: (
                    len(current.active) > before_count
                    or any(
                        item.mission_id not in before_ids
                        for item in current.active
                        if item.mission_id
                    )
                )
            )
            if len(state.active) <= before_count:
                self._record(
                    "grab_unconfirmed",
                    candidate.def_id,
                    mission_id=candidate.mission_id,
                )
                break
            if len(state.active) >= limit:
                break
            candidate = select_refill_bounty(
                state.active,
                state.offers,
                limit=limit,
                allow_skill_tasks=self.config.allow_skill_tasks,
                allow_activate_tasks=self.config.allow_activate_tasks,
            )
            if candidate is None:
                break
        return state

    @staticmethod
    def _category_rank(
        tasks: list[ClanBounty],
        category: str,
    ) -> tuple[int, int, int]:
        matching = [
            task for task in tasks
            if task.selection_category == category
        ]
        return (
            -len(matching),
            -sum(task.reward_points for task in matching),
            TASK_SELECTION_CATEGORIES.index(category),
        )

    def preferred_binding(self) -> TaskDeckBinding | None:
        categories = [
            category
            for category in TASK_SELECTION_CATEGORIES
            if category in {"destroy", "discard", "move", "fill"}
            and any(
                task.selection_category == category
                and not task.claimed
                for task in self.state.active
            )
        ]
        if categories:
            category = min(
                categories,
                key=lambda value: self._category_rank(
                    self.state.active,
                    value,
                ),
            )
            binding = self.config.binding(category)
            if binding is not None:
                return binding
        return self.config.binding("any")

    def select_bound_deck(self) -> TaskDeckBinding | None:
        binding = self.preferred_binding()
        if binding is None:
            self._record("deck_missing", "no valid task deck binding")
            return None
        if binding.game_deck_slot <= 0:
            self._record(
                "deck_missing",
                f"{binding.category} has no game deck slot",
            )
            return None
        try:
            self.bridge.select_deck(binding.game_deck_slot)
        except Exception as exc:
            self._record(
                "deck_failed",
                f"{binding.category}: {type(exc).__name__}: {exc}",
                game_deck_slot=binding.game_deck_slot,
            )
            return None
        self._record(
            "deck_selected",
            f"{binding.strategy_id} at slot {binding.game_deck_slot}",
            category=binding.category,
            game_deck_slot=binding.game_deck_slot,
        )
        return binding


def load_clan_bounty_config(path: Path | None) -> ClanBountyConfig | None:
    if path is None or not Path(path).exists():
        return None
    return ClanBountyConfig.load(Path(path))
