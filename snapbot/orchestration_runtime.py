"""Connect the plan scheduler to one-match autoplay workers and the bridge."""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from snapbot.orchestration import (
    AutoplayPlan,
    GameSnapshot,
    MatchOutcome,
    ObservedTask,
    PlanScheduler,
    PlanStage,
)
from snapbot.paths import RUNS_DIR


def _atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


class BridgePlanObserver:
    """Read task and ticket state without opening menus or claiming rewards."""

    def __init__(
        self,
        bridge,
        *,
        open_team_clash: Any | None = None,
        stop_file: Path | None = None,
    ) -> None:
        self.bridge = bridge
        self._open_team_clash = open_team_clash or self._open_team_clash_screen
        self.stop_file = stop_file or (RUNS_DIR / "STOP")

    def _open_team_clash_screen(self) -> None:
        """Mount Team Clash without pressing Play or changing its missions."""

        from snapbot.live.control import LiveControlCenter

        center = LiveControlCenter(
            source=None,
            bridge=self.bridge,
            policy=None,
            stop_file=self.stop_file,
            pause_file=RUNS_DIR / "PAUSE",
            poll_interval=0.3,
            sleep=time.sleep,
        )
        center._wait_for_team_clash_start(self.bridge.ui())

    def observe(self) -> GameSnapshot:
        from snapbot.live.clan_bounty_manager import ClanBountyState
        from snapbot.live.team_clash import TeamClashState

        tasks: list[ObservedTask] = []
        resources: dict[str, int] = {}
        available: set[str] = set()
        try:
            team = TeamClashState.from_payload(
                self.bridge.team_clash_state()
            )
        except Exception:
            team = None
        if (
            (team is None or not team.available)
            and not self.stop_file.exists()
        ):
            try:
                self._open_team_clash()
                team = TeamClashState.from_payload(
                    self.bridge.team_clash_state()
                )
            except Exception:
                team = None
        if team is not None:
            if team.available:
                available.add("team_clash")
            if team.available:
                from snapbot.live.team_clash import TeamClashManager

                unclaimed = [
                    mission
                    for mission in team.missions
                    if mission.fulfilled and not mission.claimed
                ]
                if unclaimed:
                    deadline = time.monotonic() + 15.0
                    manager = TeamClashManager(
                        self.bridge,
                        sleep=time.sleep,
                    )
                    while (
                        unclaimed
                        and not any(item.can_claim for item in unclaimed)
                        and time.monotonic() < deadline
                    ):
                        time.sleep(0.5)
                        team = manager.refresh()
                        unclaimed = [
                            mission
                            for mission in team.missions
                            if mission.fulfilled and not mission.claimed
                        ]
                    if unclaimed:
                        try:
                            manager.claim_completed(team)
                        except Exception as exc:
                            raise RuntimeError(
                                "团队任务已完成，但奖励领取没有得到确认："
                                f"{type(exc).__name__}: {exc}"
                            ) from exc
                        team = manager.state
                        still_unclaimed = [
                            mission
                            for mission in team.missions
                            if mission.fulfilled and not mission.claimed
                        ]
                        if still_unclaimed:
                            raise RuntimeError(
                                "团队任务已完成，但奖励仍处于未领取状态"
                            )
            tasks.extend(
                ObservedTask(
                    mission.mission_id
                    or f"{mission.def_id}:{index}",
                    "team_clash",
                    complete=mission.claimed,
                )
                for index, mission in enumerate(team.missions)
                if not mission.claimed
                and (mission.is_unfinished or mission.fulfilled)
            )
            resources["tickets"] = team.tickets // team.ticket_cost
        try:
            clan = ClanBountyState.from_payload(
                self.bridge.clan_bounty_state()
            )
        except Exception:
            clan = None
        if clan is not None:
            available.add("clan_bounties")
            tasks.extend(
                ObservedTask(
                    task.mission_id or f"{task.def_id}:{index}",
                    "clan_bounties",
                    complete=task.claimed or task.can_claim,
                )
                for index, task in enumerate(clan.active)
                if task.mission_id and not task.claimed
            )
        return GameSnapshot(tuple(tasks), resources, frozenset(available))


class AutoplayMatchExecutor:
    """Give the existing supervisor exactly one match at a safe boundary."""

    def __init__(
        self,
        plan: AutoplayPlan,
        *,
        project_root: Path,
        output_root: Path,
        python: str | None = None,
        bridge=None,
        claim_mission_rewards: bool = False,
        claim_shop_rewards: bool = False,
        claim_token_rewards: bool = False,
        claim_gold_rewards: bool = False,
        claim_login_rewards: bool = False,
    ) -> None:
        self.plan = plan
        self.project_root = project_root
        self.output_root = output_root
        self.python = python or sys.executable
        self.bridge = bridge
        self.claim_mission_rewards = claim_mission_rewards
        self.claim_shop_rewards = claim_shop_rewards
        self.claim_token_rewards = claim_token_rewards
        self.claim_gold_rewards = claim_gold_rewards
        self.claim_login_rewards = claim_login_rewards
        self.run_number = 0

    def _arguments(self, stage: PlanStage, output_dir: Path) -> list[str]:
        strategy = stage.strategy
        arguments = [
            self.python,
            "-m",
            "snapbot.cli",
            "autoplay",
            "--mode",
            stage.mode,
            "--deck-config",
            strategy.deck_config,
            "--model-id",
            strategy.model_id,
            "--device",
            strategy.device,
            "--matches",
            "1",
            "--no-online-learning",
            "--out",
            str(output_dir),
        ]
        if strategy.checkpoint:
            arguments.extend(["--checkpoint", strategy.checkpoint])
        if strategy.deck_strategy:
            arguments.extend(["--deck-strategy", strategy.deck_strategy])
        if self.claim_mission_rewards:
            arguments.append("--claim-mission-rewards")
        if self.claim_shop_rewards:
            arguments.append("--claim-shop-rewards")
        if self.claim_token_rewards:
            arguments.append("--claim-token-rewards")
        if self.claim_gold_rewards:
            arguments.append("--claim-gold-rewards")
        if self.claim_login_rewards:
            arguments.append("--claim-login-rewards")
        if self.run_number > 1 and (
            self.claim_mission_rewards
            or self.claim_shop_rewards
            or self.claim_token_rewards
            or self.claim_gold_rewards
        ):
            arguments.append("--skip-startup-reward-check")
        if stage.strategy.kind == "task":
            arguments.extend(
                [
                    "--auto-clan-bounties",
                    "--clan-bounty-config",
                    str(
                        self.project_root
                        / "runs"
                        / "launcher-settings.json"
                    ),
                ]
            )
        return arguments

    def run(self, stage: PlanStage) -> MatchOutcome:
        from snapbot.paths import RUNS_DIR

        stop_file = RUNS_DIR / "STOP"
        pause_file = RUNS_DIR / "PAUSE"
        if stop_file.exists():
            return MatchOutcome(False, reason="stopped")
        if (
            self.bridge is not None
            and stage.deck.selection == "fixed"
            and stage.strategy.kind != "task"
            and stage.mode != "team-clash"
        ):
            try:
                self.bridge.select_deck(stage.deck.game_deck_slot)
            except Exception as exc:
                return MatchOutcome(
                    False,
                    reason="deck_unavailable",
                    message=f"无法选择卡组：{type(exc).__name__}: {exc}",
                )

        self.run_number += 1
        output_dir = self.output_root / (
            f"match-{self.run_number:05d}-{stage.stage_id}"
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        environment = os.environ.copy()
        environment["PYTHONUTF8"] = "1"
        started = time.monotonic()
        try:
            process = subprocess.Popen(
                self._arguments(stage, output_dir),
                cwd=self.project_root,
                env=environment,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            assert process.stdout is not None
            for line in process.stdout:
                text = line.rstrip()
                if text:
                    print(f"[{stage.label}] {text}", flush=True)
            return_code = process.wait()
        except OSError as exc:
            return MatchOutcome(
                False,
                reason="autoplay_unavailable",
                message=f"无法启动自动对战：{exc}",
            )
        elapsed = time.monotonic() - started
        if stop_file.exists():
            return MatchOutcome(False, reason="stopped")
        result_path = output_dir / "last-result.json"
        reason = ""
        try:
            payload = json.loads(result_path.read_text(encoding="utf-8"))
            reason = str(payload.get("stopped_reason") or "")
        except (OSError, json.JSONDecodeError):
            payload = {}
        if return_code == 0 and int(payload.get("matches", 0)) == 1:
            return MatchOutcome(True, elapsed, reason)
        boundary_completes = (
            reason == "team_clash_no_tickets"
            and stage.goal.kind == "consume_resource"
        ) or (
            reason == "team_clash_missions_complete"
            and stage.goal.kind == "task"
        )
        if boundary_completes:
            # No new match was started. This is still a safe boundary at which
            # the scheduler observes the authoritative state.
            return MatchOutcome(
                True,
                0.0,
                reason,
                counted=False,
            )
        if pause_file.exists() and reason == "stop_requested":
            return MatchOutcome(False, elapsed, reason)
        return MatchOutcome(
            False,
            elapsed,
            reason or f"exit_{return_code}",
            "自动对战没有完成这一局，已停在当前阶段。",
        )


def orchestrate(
    plan_path: Path,
    *,
    project_root: Path,
    output_root: Path,
    claim_mission_rewards: bool = False,
    claim_shop_rewards: bool = False,
    claim_token_rewards: bool = False,
    claim_gold_rewards: bool = False,
    claim_login_rewards: bool = False,
) -> int:
    from snapbot.live.bepinex_backend import BepInExBridgeClient
    from snapbot.live.control import LIVE_MODES
    from snapbot.live.host import (
        ensure_bridge_plugin,
        find_snap_executable,
        snap_running,
        start_snap,
    )
    from snapbot.paths import RUNS_DIR

    plan = AutoplayPlan.load(plan_path)
    if (RUNS_DIR / "STOP").exists():
        print("计划取消：检测到 STOP 文件。", flush=True)
        return 0
    bridge = BepInExBridgeClient()
    try:
        snap_exe = find_snap_executable(None)
        running = snap_running()
        changed = ensure_bridge_plugin(
            snap_exe,
            project_root,
            deploy=not running,
        )
        if changed and running:
            raise RuntimeError(
                "SnapDirectBridge 已更新，请先结束当前对局并重启 SNAP"
            )
        if not running:
            start_snap(snap_exe)
        deadline = time.monotonic() + 180.0
        while True:
            try:
                bridge.ping()
                break
            except Exception:
                if time.monotonic() >= deadline:
                    raise RuntimeError("SNAP BepInEx bridge did not start")
                time.sleep(0.5)
    except Exception as exc:
        print(
            f"无法准备 SNAP BepInEx 桥接：{type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return 2
    observer = BridgePlanObserver(bridge)
    status_root = output_root
    session_root = output_root
    if output_root.name.casefold() == "current":
        run_id = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-%f")
        session_root = output_root.parent / "runs" / run_id
    scheduler = PlanScheduler(
        plan,
        clock=lambda: datetime.now().astimezone(),
        observe=observer.observe,
        enabled_modes={mode.key for mode in LIVE_MODES},
    )
    executor = AutoplayMatchExecutor(
        plan,
        project_root=project_root,
        output_root=session_root,
        bridge=bridge,
        claim_mission_rewards=claim_mission_rewards,
        claim_shop_rewards=claim_shop_rewards,
        claim_token_rewards=claim_token_rewards,
        claim_gold_rewards=claim_gold_rewards,
        claim_login_rewards=claim_login_rewards,
    )
    status_path = status_root / "plan-status.json"
    result_path = status_root / "last-plan-result.json"

    def publish(last: dict[str, Any] | None = None) -> None:
        _atomic_json(
            status_path,
            {
                **scheduler.status_json(),
                "last_decision": last,
            },
        )

    terminal = ""
    message = ""
    try:
        while True:
            decision = scheduler.next_action()
            publish(
                {
                    "action": decision.action,
                    "stage_id": (
                        decision.stage.stage_id if decision.stage else None
                    ),
                    "message": decision.message,
                    "switched_from": decision.switched_from,
                }
            )
            if decision.message:
                print(decision.message, flush=True)
            if decision.action in {"complete", "blocked"}:
                terminal, message = decision.action, decision.message
                break
            if decision.action != "stage" or decision.stage is None:
                terminal = "blocked"
                message = "编排器返回了未知动作。"
                break
            stage = decision.stage
            position = plan.stages.index(stage) + 1
            state = scheduler.status_json()
            check_text = (
                f"；下次刷新检查 {datetime.fromisoformat(state['next_check']):%m-%d %H:%M}"
                if state.get("next_check")
                else "；未开启定时检查"
            )
            print(
                f"当前阶段 {position}/{len(plan.stages)}：{stage.label}"
                f"；剩余 {state['remaining']}{check_text}",
                flush=True,
            )
            outcome = executor.run(stage)
            scheduler.record_match(
                stage.stage_id,
                completed=outcome.completed,
                elapsed_seconds=outcome.elapsed_seconds,
                counted=outcome.counted,
                goal_completed=outcome.goal_completed,
            )
            if outcome.reason == "stopped" or (RUNS_DIR / "STOP").exists():
                terminal, message = "stopped", "计划已停止。"
                break
            if not outcome.completed:
                terminal = "blocked"
                message = (
                    outcome.message
                    or f"“{stage.label}”执行失败：{outcome.reason}"
                )
                scheduler.block(message)
                break
    except KeyboardInterrupt:
        terminal, message = "stopped", "计划被用户中断。"
    except Exception as exc:
        terminal = "blocked"
        message = f"编排器无法继续：{type(exc).__name__}: {exc}"
        scheduler.block(message)

    publish()
    _atomic_json(
        result_path,
        {
            "status": terminal,
            "message": message,
            **scheduler.status_json(),
        },
    )
    _atomic_json(
        session_root / "last-plan-result.json",
        {
            "status": terminal,
            "message": message,
            **scheduler.status_json(),
        },
    )
    print(f"计划{terminal}：{message}（{result_path}）", flush=True)
    return 0 if terminal in {"complete", "stopped"} else 2
