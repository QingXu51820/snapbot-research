"""Ordered autoplay plans and safe-boundary refresh checks.

This module owns decisions about *what should run next*. It never clicks the
game. The runtime supplies one completed match and an authoritative snapshot of
the relevant game screens at a time.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, time, timedelta, timezone, tzinfo
import json
from pathlib import Path
from typing import Any, Callable, Mapping


CHECK_TIMES = (3, 11, 19)
GOAL_TYPES = frozenset(
    {"task", "consume_resource", "matches", "duration", "continuous"}
)
TASK_SCOPES = frozenset({"any", "all", "specific"})


class PlanError(ValueError):
    """The plan cannot be run as configured."""


@dataclass(frozen=True)
class Goal:
    kind: str
    scope: str = "any"
    task_ids: tuple[str, ...] = ()
    target_id: str = ""
    resource: str = "tickets"
    count: int = 1
    seconds: int = 0

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> "Goal":
        return cls(
            kind=str(value.get("kind") or ""),
            scope=str(value.get("scope") or "any"),
            task_ids=tuple(str(item) for item in value.get("task_ids", ())),
            target_id=str(value.get("target_id") or ""),
            resource=str(value.get("resource") or "tickets"),
            count=max(1, int(value.get("count", 1))),
            seconds=max(0, int(value.get("seconds", 0))),
        )


@dataclass(frozen=True)
class StrategySelection:
    kind: str = "model"
    model_id: str = ""
    deck_config: str = ""
    checkpoint: str = ""
    deck_strategy: str = ""
    device: str = "auto"
    auto_clan_bounties: bool = False

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> "StrategySelection":
        return cls(
            kind=str(value.get("kind") or "model"),
            model_id=str(value.get("model_id") or ""),
            deck_config=str(value.get("deck_config") or ""),
            checkpoint=str(value.get("checkpoint") or ""),
            deck_strategy=str(value.get("deck_strategy") or ""),
            device=str(value.get("device") or "auto"),
            auto_clan_bounties=bool(value.get("auto_clan_bounties")),
        )


@dataclass(frozen=True)
class DeckSelection:
    selection: str = "fixed"
    game_deck_slot: int = 0

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> "DeckSelection":
        return cls(
            selection=str(value.get("selection") or "fixed"),
            game_deck_slot=max(0, int(value.get("game_deck_slot", 0))),
        )


@dataclass(frozen=True)
class PlanStage:
    stage_id: str
    label: str
    mode: str
    goal: Goal
    strategy: StrategySelection
    deck: DeckSelection
    refresh_check: bool = False

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> "PlanStage":
        strategy = value.get("strategy")
        deck = value.get("deck")
        return cls(
            stage_id=str(value.get("id") or ""),
            label=str(value.get("label") or ""),
            mode=str(value.get("mode") or ""),
            goal=Goal.from_json(
                value.get("goal") if isinstance(value.get("goal"), Mapping) else {}
            ),
            strategy=StrategySelection.from_json(
                strategy if isinstance(strategy, Mapping) else {}
            ),
            deck=DeckSelection.from_json(
                deck if isinstance(deck, Mapping) else {}
            ),
            refresh_check=bool(value.get("refresh_check", False)),
        )


@dataclass(frozen=True)
class AutoplayPlan:
    name: str
    stages: tuple[PlanStage, ...]

    @classmethod
    def load(cls, path: Path) -> "AutoplayPlan":
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as exc:
            raise PlanError(f"无法读取计划：{exc}") from exc
        return cls.from_json(payload)

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> "AutoplayPlan":
        raw_stages = value.get("stages")
        if not isinstance(raw_stages, list):
            raise PlanError("计划必须包含阶段列表。")
        plan = cls(
            name=str(value.get("name") or "自动对战计划"),
            stages=tuple(
                PlanStage.from_json(item)
                for item in raw_stages
                if isinstance(item, Mapping)
            ),
        )
        validate_plan(plan)
        return plan

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "stages": [
                {
                    "id": stage.stage_id,
                    "label": stage.label,
                    "mode": stage.mode,
                    "goal": asdict(stage.goal),
                    "strategy": asdict(stage.strategy),
                    "deck": asdict(stage.deck),
                    "refresh_check": stage.refresh_check,
                }
                for stage in self.stages
            ],
        }


def _task_provider(stage: PlanStage) -> str | None:
    if stage.mode == "team-clash":
        return "team_clash"
    if stage.strategy.auto_clan_bounties and stage.strategy.kind == "task":
        return "clan_bounties"
    return None


def validate_plan(plan: AutoplayPlan) -> None:
    if not plan.stages:
        raise PlanError("计划至少需要一个阶段。")
    seen: set[str] = set()
    for index, stage in enumerate(plan.stages):
        where = f"第 {index + 1} 阶段"
        if not stage.stage_id or stage.stage_id in seen:
            raise PlanError(f"{where}缺少唯一标识。")
        seen.add(stage.stage_id)
        if not stage.label.strip():
            raise PlanError(f"{where}缺少名称。")
        if not stage.mode:
            raise PlanError(f"{where}没有选择模式。")
        if stage.goal.kind not in GOAL_TYPES:
            raise PlanError(f"{where}的目标类型无效。")
        if stage.goal.kind == "task":
            if stage.goal.scope not in TASK_SCOPES:
                raise PlanError(f"{where}的任务范围无效。")
            if _task_provider(stage) is None:
                raise PlanError(f"{where}的任务目标需要任务策略或团队对决。")
            if (
                stage.mode == "ai-test"
                and stage.strategy.kind == "task"
                and (
                    not stage.strategy.auto_clan_bounties
                    or stage.deck.selection != "auto"
                )
            ):
                raise PlanError("试炼之地的自动任务必须使用自动选卡。")
        if stage.goal.kind == "consume_resource":
            if stage.goal.resource != "tickets":
                raise PlanError(f"{where}的资源目标不受支持。")
            if stage.mode != "team-clash":
                raise PlanError("目前只有团队对决可以按票数判断完成。")
        if stage.goal.kind == "matches" and stage.goal.count < 1:
            raise PlanError(f"{where}的对局数必须大于 0。")
        if stage.goal.kind == "duration" and stage.goal.seconds < 1:
            raise PlanError(f"{where}的时长必须大于 0 秒。")
        if stage.goal.kind == "continuous" and index != len(plan.stages) - 1:
            raise PlanError("持续运行只能放在计划的最后。")
        if stage.refresh_check and stage.goal.kind not in {
            "task",
            "consume_resource",
        }:
            raise PlanError(f"{where}的定时检查只适用于任务或资源目标。")
        if stage.deck.selection not in {"fixed", "auto"}:
            raise PlanError(f"{where}的卡组选择方式无效。")
        if (
            stage.deck.selection == "fixed"
            and stage.strategy.kind != "task"
            and stage.deck.game_deck_slot <= 0
        ):
            raise PlanError(f"{where}没有选择游戏卡组。")
        if stage.strategy.kind not in {"model", "task"}:
            raise PlanError(f"{where}的策略类型无效。")
        if stage.strategy.kind == "model" and (
            not stage.strategy.model_id or not stage.strategy.deck_config
        ):
            raise PlanError(f"{where}的模型策略信息不完整。")
        if stage.strategy.kind == "task":
            if not stage.strategy.auto_clan_bounties:
                raise PlanError(f"{where}的自动任务策略没有启用联盟任务。")
            if not stage.strategy.model_id or not stage.strategy.deck_config:
                raise PlanError(f"{where}的自动任务策略缺少模型卡组。")


def latest_check_slot(
    now: datetime,
    *,
    hours: tuple[int, ...] = CHECK_TIMES,
) -> datetime:
    """Return the most recent configured local check at or before ``now``."""

    local = now.replace(tzinfo=now.tzinfo or timezone.utc)
    if local.tzinfo is None:
        local = local.replace(tzinfo=timezone.utc)
    local = local.astimezone(local.tzinfo)
    for hour in sorted(hours, reverse=True):
        candidate = datetime.combine(
            local.date(),
            time(hour),
            tzinfo=local.tzinfo,
        )
        if candidate <= local:
            return candidate
    last_hour = max(hours)
    return datetime.combine(
        local.date() - timedelta(days=1),
        time(last_hour),
        tzinfo=local.tzinfo,
    )


def next_check_slot(
    now: datetime,
    *,
    hours: tuple[int, ...] = CHECK_TIMES,
) -> datetime:
    """Return the next configured local check strictly after ``now``."""

    local = now.astimezone(now.tzinfo or timezone.utc)
    for hour in sorted(hours):
        candidate = datetime.combine(
            local.date(),
            time(hour),
            tzinfo=local.tzinfo,
        )
        if candidate > local:
            return candidate
    return datetime.combine(
        local.date() + timedelta(days=1),
        time(min(hours)),
        tzinfo=local.tzinfo,
    )


@dataclass(frozen=True)
class ObservedTask:
    task_id: str
    provider: str
    complete: bool = False


@dataclass(frozen=True)
class GameSnapshot:
    tasks: tuple[ObservedTask, ...] = ()
    resources: Mapping[str, int] = field(default_factory=dict)
    available_providers: frozenset[str] | None = None

    def active_tasks(self, provider: str) -> list[ObservedTask]:
        return [
            task
            for task in self.tasks
            if task.provider == provider and not task.complete
        ]


@dataclass(frozen=True)
class MatchOutcome:
    completed: bool
    elapsed_seconds: float = 0.0
    reason: str = ""
    message: str = ""
    counted: bool = True
    goal_completed: bool = False


@dataclass
class StageProgress:
    status: str = "pending"
    matches: int = 0
    elapsed_seconds: float = 0.0
    objective_ids: list[str] = field(default_factory=list)


@dataclass
class PlanDecision:
    action: str
    stage: PlanStage | None = None
    message: str = ""
    switched_from: str | None = None


class PlanScheduler:
    """Pure state machine around completed matches and fresh game snapshots."""

    def __init__(
        self,
        plan: AutoplayPlan,
        *,
        clock: Callable[[], datetime],
        observe: Callable[[], GameSnapshot],
        enabled_modes: set[str] | frozenset[str],
    ) -> None:
        validate_plan(plan)
        unsupported = [stage.mode for stage in plan.stages if stage.mode not in enabled_modes]
        if unsupported:
            raise PlanError(f"计划包含当前程序不支持的模式：{unsupported[0]}")
        self.plan = plan
        self.clock = clock
        self.observe = observe
        self.progress = {
            stage.stage_id: StageProgress() for stage in plan.stages
        }
        self.current_index: int | None = None
        self.last_check_slot: datetime | None = None
        self.events: list[dict[str, Any]] = []

    def _record(self, action: str, stage: PlanStage | None, message: str, **extra):
        event = {
            "time": self.clock().isoformat(),
            "action": action,
            "stage_id": stage.stage_id if stage is not None else None,
            "message": message,
            **extra,
        }
        self.events.append(event)
        return event

    def _stage(self) -> PlanStage | None:
        return (
            self.plan.stages[self.current_index]
            if self.current_index is not None
            else None
        )

    def _check_due(self, now: datetime) -> bool:
        if not any(stage.refresh_check for stage in self.plan.stages):
            return False
        slot = latest_check_slot(now)
        return self.last_check_slot is None or slot > self.last_check_slot

    def _task_ids(
        self,
        stage: PlanStage,
        snapshot: GameSnapshot,
    ) -> list[str]:
        provider = _task_provider(stage)
        assert provider is not None
        active = snapshot.active_tasks(provider)
        if stage.goal.scope == "specific":
            ids = [stage.goal.target_id] if stage.goal.target_id else list(
                stage.goal.task_ids
            )
            return [
                task.task_id
                for task in active
                if task.task_id in set(ids)
            ]
        # "Any" remembers every task present when the occurrence starts. The
        # clan policy may choose a different task from bridge order, and a
        # refill can replace the chosen task before the next observation.
        return [task.task_id for task in active]

    @staticmethod
    def _provider_readable(
        provider: str,
        snapshot: GameSnapshot,
    ) -> bool:
        return (
            snapshot.available_providers is None
            or provider in snapshot.available_providers
        )

    def _objective_done(
        self,
        stage: PlanStage,
        progress: StageProgress,
        snapshot: GameSnapshot,
    ) -> bool:
        if stage.goal.kind == "matches":
            return progress.matches >= stage.goal.count
        if stage.goal.kind == "duration":
            return progress.elapsed_seconds >= stage.goal.seconds
        if stage.goal.kind == "consume_resource":
            return snapshot.resources.get(stage.goal.resource, 0) <= 0
        if stage.goal.kind == "continuous":
            return False
        if stage.goal.kind == "task":
            provider = _task_provider(stage)
            assert provider is not None
            active_ids = {
                task.task_id for task in snapshot.active_tasks(provider)
            }
            if not progress.objective_ids:
                return False
            finished = [
                task_id
                for task_id in progress.objective_ids
                if task_id not in active_ids
            ]
            return (
                bool(finished)
                if stage.goal.scope == "any"
                else len(finished) == len(progress.objective_ids)
            )
        return False

    def _initialise_stage(
        self,
        stage: PlanStage,
        snapshot: GameSnapshot,
    ) -> PlanDecision | None:
        progress = self.progress[stage.stage_id]
        if stage.goal.kind == "consume_resource":
            if snapshot.resources.get(stage.goal.resource, 0) <= 0:
                progress.status = "done"
                return PlanDecision(
                    "stage_done",
                    stage,
                    "票已经用完，跳过该阶段。",
                )
        if stage.goal.kind == "task":
            ids = self._task_ids(stage, snapshot)
            if not ids:
                provider = _task_provider(stage)
                assert provider is not None
                readable = self._provider_readable(provider, snapshot)
                if not readable:
                    # An unavailable mode screen is not evidence that its
                    # missions were completed. Let the mode executor enter it.
                    return None
                if stage.goal.scope in {"any", "all"}:
                    progress.status = "done"
                    return PlanDecision(
                        "stage_done",
                        stage,
                        "当前没有需要完成的任务。",
                    )
                progress.status = "blocked"
                return PlanDecision(
                    "blocked",
                    stage,
                    "当前没有可执行的任务。",
                )
            progress.objective_ids = ids
        return None

    def _choose(self) -> int | None:
        return next(
            (
                index
                for index, stage in enumerate(self.plan.stages)
                if self.progress[stage.stage_id].status != "done"
            ),
            None,
        )

    def _inspect_refresh(
        self,
        now: datetime,
        snapshot: GameSnapshot,
    ) -> PlanDecision | None:
        slot = latest_check_slot(now)
        self.last_check_slot = slot
        reopened: list[PlanStage] = []
        for stage in self.plan.stages:
            if not stage.refresh_check:
                continue
            progress = self.progress[stage.stage_id]
            if progress.status != "done":
                continue
            if stage.goal.kind == "task":
                provider = _task_provider(stage)
                assert provider is not None
                # Entering a mode is the only way some game screens provide
                # mission state. An unread screen at a scheduled check is
                # therefore a reason to reopen and verify by executing that
                # mode, never evidence that nothing refreshed.
                if (
                    not self._provider_readable(provider, snapshot)
                    or self._task_ids(stage, snapshot)
                ):
                    progress.status = "pending"
                    progress.objective_ids.clear()
                    reopened.append(stage)
            elif stage.goal.kind == "consume_resource":
                if (
                    not self._provider_readable("team_clash", snapshot)
                    or snapshot.resources.get(stage.goal.resource, 0) > 0
                ):
                    progress.status = "pending"
                    reopened.append(stage)
        if not reopened:
            self._record(
                "refresh_checked",
                self._stage(),
                f"{slot:%H:%M} 检查：任务和票没有需要重新执行的变化。",
                slot=slot.isoformat(),
            )
            return None
        target_index = min(
            self.plan.stages.index(stage) for stage in reopened
        )
        for reopened_stage in reopened:
            if reopened_stage.goal.kind == "task":
                self.progress[reopened_stage.stage_id].objective_ids = (
                    self._task_ids(reopened_stage, snapshot)
                )
        previous = self._stage()
        self.current_index = target_index
        target = self.plan.stages[target_index]
        message = (
            f"{slot:%H:%M} 检查发现“{target.label}”需要重新执行"
            + (
                f"，结束后继续“{previous.label}”。"
                if previous is not None and previous.stage_id != target.stage_id
                else "。"
            )
        )
        self._record(
            "refresh_reopened",
            target,
            message,
            slot=slot.isoformat(),
            reopened=[stage.stage_id for stage in reopened],
            preempted=previous.stage_id if previous is not None else None,
        )
        return PlanDecision(
            "stage",
            target,
            message,
            previous.stage_id if previous is not None else None,
        )

    def next_action(self) -> PlanDecision:
        """Choose the stage for the next match, or report a terminal state."""

        now = self.clock()
        current = self._stage()
        if current is not None:
            progress = self.progress[current.stage_id]
            if current.goal.kind in {"matches", "duration"}:
                local_done = (
                    progress.matches >= current.goal.count
                    if current.goal.kind == "matches"
                    else progress.elapsed_seconds >= current.goal.seconds
                )
                if local_done:
                    progress.status = "done"
                    self._record(
                        "stage_done",
                        current,
                        f"“{current.label}”目标完成。",
                    )
                    self.current_index = self._choose()
        if self._check_due(now):
            try:
                snapshot = self.observe()
            except Exception as exc:
                stage = self._stage()
                return PlanDecision(
                    "blocked",
                    stage,
                    f"无法检查任务刷新：{type(exc).__name__}: {exc}",
                )
            refreshed = self._inspect_refresh(now, snapshot)
            if refreshed is not None:
                self.progress[refreshed.stage.stage_id].status = "pending"
                return refreshed
        else:
            snapshot = None

        if self.current_index is None:
            self.current_index = self._choose()
        if self.current_index is None:
            self._record("plan_done", None, "计划已完成。")
            return PlanDecision("complete", None, "计划已完成。")

        stage = self.plan.stages[self.current_index]
        progress = self.progress[stage.stage_id]
        if progress.status == "done":
            self.current_index = self._choose()
            return self.next_action()
        try:
            snapshot = snapshot or self.observe()
        except Exception as exc:
            progress.status = "blocked"
            message = f"无法确认目标状态：{type(exc).__name__}: {exc}"
            self._record("blocked", stage, message)
            return PlanDecision("blocked", stage, message)

        if self._objective_done(stage, progress, snapshot):
            progress.status = "done"
            self._record(
                "stage_done",
                stage,
                f"“{stage.label}”目标完成。",
            )
            self.current_index = self._choose()
            return self.next_action()

        if not progress.objective_ids:
            initial = self._initialise_stage(stage, snapshot)
            if initial is not None:
                if initial.action == "stage_done":
                    self._record(
                        "stage_done",
                        stage,
                        initial.message,
                    )
                    self.current_index = self._choose()
                    return self.next_action()
                self._record("blocked", stage, initial.message)
                return initial
        progress.status = "running"
        return PlanDecision("stage", stage)

    def record_match(
        self,
        stage_id: str,
        *,
        completed: bool,
        elapsed_seconds: float,
        counted: bool = True,
        goal_completed: bool = False,
    ) -> None:
        if self._stage() is None or self._stage().stage_id != stage_id:
            raise ValueError("match does not belong to the current stage")
        progress = self.progress[stage_id]
        if goal_completed:
            progress.status = "done"
        elif completed:
            if counted:
                progress.matches += 1
            progress.elapsed_seconds += max(0.0, float(elapsed_seconds))
            progress.status = "pending"
        else:
            progress.status = "blocked"

    def block(self, message: str) -> PlanDecision:
        stage = self._stage()
        if stage is not None:
            self.progress[stage.stage_id].status = "blocked"
        event = self._record("blocked", stage, message)
        return PlanDecision("blocked", stage, message)

    def status_json(self) -> dict[str, Any]:
        current = self._stage()
        now = self.clock()
        has_checks = any(stage.refresh_check for stage in self.plan.stages)
        scheduled_next = (
            next_check_slot(now).isoformat() if has_checks else None
        )
        current_progress = (
            self.progress[current.stage_id] if current is not None else None
        )
        remaining = ""
        if current is not None and current_progress is not None:
            if current.goal.kind == "matches":
                remaining = (
                    f"{max(0, current.goal.count - current_progress.matches)} 局"
                )
            elif current.goal.kind == "duration":
                remaining = (
                    f"{max(0.0, current.goal.seconds - current_progress.elapsed_seconds):.0f} 秒"
                )
            elif current.goal.kind == "task":
                remaining = "以游戏任务状态为准"
            elif current.goal.kind == "consume_resource":
                remaining = "剩余票数"
            else:
                remaining = "持续运行"
        return {
            "name": self.plan.name,
            "current_stage_id": current.stage_id if current else None,
            "current_stage": current.label if current else "",
            "remaining": remaining,
            "next_check": scheduled_next,
            "stages": [
                {
                    "id": stage.stage_id,
                    "label": stage.label,
                    **asdict(self.progress[stage.stage_id]),
                }
                for stage in self.plan.stages
            ],
            "last_check_slot": (
                self.last_check_slot.isoformat()
                if self.last_check_slot is not None
                else None
            ),
            "events": self.events,
        }
