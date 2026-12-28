"""Standalone matchmaking and match lifecycle supervisor."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from snapbot.live.bepinex_backend import (
    BridgeError,
    advance_match_result,
)
from snapbot.live.control import (
    LiveControlCenter,
    LiveModePreset,
    LiveSourceUnavailable,
    MatchmakingUnavailable,
    StopRequested,
)
from snapbot.live.team_clash import TeamClashStop


@dataclass
class AutoplayResult:
    matches: int = 0
    restarts: int = 0
    stopped_reason: str = "max_matches"
    sessions: list[dict[str, Any]] = field(default_factory=list)
    online_updates: list[dict[str, Any]] = field(default_factory=list)
    reward_claims: list[dict[str, Any]] = field(default_factory=list)
    clan_bounty_events: list[dict[str, Any]] = field(default_factory=list)
    team_clash_events: list[dict[str, Any]] = field(default_factory=list)


class AutoplaySupervisor:
    def __init__(
        self,
        *,
        center: LiveControlCenter,
        mode: LiveModePreset,
        source,
        bridge,
        restart_game: Callable[[], None],
        output_dir: Path,
        start_game: Callable[[], None] | None = None,
        snap_running: Callable[[], bool] | None = None,
        max_decisions: int = 120,
        restart_limit: int = 3,
        allow_game_restart: bool = False,
        soft_recovery_limit: int = 10,
        recovery_cooldown: float = 15.0,
        stop_file: Path | None = None,
        pause_file: Path | None = None,
        on_status: Callable[[str], None] | None = None,
        on_match_start: Callable[[], None] | None = None,
        on_match_complete: (
            Callable[[dict[str, Any]], dict[str, Any] | None] | None
        ) = None,
        reward_collector=None,
        collect_rewards_at_start: bool = True,
        clan_bounty_manager=None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.center = center
        self.mode = mode
        self.source = source
        self.bridge = bridge
        self.restart_game = restart_game
        self.start_game = start_game
        self.snap_running = snap_running
        self.output_dir = Path(output_dir)
        self.max_decisions = int(max_decisions)
        self.restart_limit = int(restart_limit)
        self.allow_game_restart = bool(allow_game_restart)
        self.soft_recovery_limit = int(soft_recovery_limit)
        self.recovery_cooldown = float(recovery_cooldown)
        self.stop_file = stop_file
        self.pause_file = pause_file
        self.on_status = on_status or (lambda _message: None)
        self.on_match_start = on_match_start
        self.on_match_complete = on_match_complete
        self.reward_collector = reward_collector
        self.collect_rewards_at_start = bool(collect_rewards_at_start)
        self.clan_bounty_manager = clan_bounty_manager
        self.sleep = sleep
        self._conquest_run_locked = False

    def run(self, *, max_matches: int) -> AutoplayResult:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        result = AutoplayResult()
        if self.collect_rewards_at_start:
            result.reward_claims.extend(self._collect_rewards())
        restarts = 0
        consecutive_restarts = 0
        soft_recoveries = 0
        while max_matches <= 0 or result.matches < max_matches:
            if self.stop_file is not None and self.stop_file.exists():
                result.stopped_reason = "stop_requested"
                break
            if self.pause_file is not None and self.pause_file.exists():
                self.on_status("paused before next match")
                stopped_while_paused = False
                while self.pause_file.exists():
                    if (
                        self.stop_file is not None
                        and self.stop_file.exists()
                    ):
                        stopped_while_paused = True
                        break
                    self.sleep(1.0)
                if stopped_while_paused:
                    result.stopped_reason = "stop_requested"
                    break
                self.on_status("resumed")
            result.clan_bounty_events.extend(
                self._sync_clan_bounties(
                    select_deck=self._task_deck_switch_safe(),
                )
            )
            self.on_status(
                f"waiting for match {result.matches + 1}"
            )
            try:
                observation = self.center.start_mode(self.mode)
                soft_recoveries = 0
                self.on_status("match started")
                begin_match = getattr(self.center, "begin_match", None)
                if begin_match is not None:
                    begin_match()
                if self.on_match_start is not None:
                    try:
                        self.on_match_start()
                    except Exception as exc:
                        self.on_status(
                            f"online start failed: "
                            f"{type(exc).__name__}: {exc}"
                        )
                session = self.center.play_until_end(
                    observation,
                    max_decisions=self.max_decisions,
                )
                advisor = getattr(self.center, "decision_advisor", None)
                finish_match = getattr(advisor, "finish_match", None)
                if finish_match is not None:
                    finish_match(
                        winner=session.get("winner"),
                        cubes=session.get("cubes"),
                    )
            except StopRequested:
                result.stopped_reason = "stop_requested"
                break
            except TeamClashStop as exc:
                self._collect_team_clash_events(result)
                result.stopped_reason = exc.reason
                break
            except MatchmakingUnavailable:
                if soft_recoveries < self.soft_recovery_limit:
                    recovered = self.center.recover_mode_navigation()
                    soft_recoveries += 1
                    if recovered:
                        self.on_status(
                            "recovered game navigation "
                            f"({soft_recoveries}/{self.soft_recovery_limit})"
                        )
                    else:
                        self.on_status(
                            "navigation recovery failed "
                            f"({soft_recoveries}/{self.soft_recovery_limit})"
                        )
                    if soft_recoveries < self.soft_recovery_limit:
                        self.sleep(self.recovery_cooldown)
                        continue
                if not self.allow_game_restart:
                    if max_matches <= 0:
                        self.on_status(
                            "navigation recovery exhausted; waiting "
                            "without restarting SNAP"
                        )
                        soft_recoveries = 0
                        self.sleep(self.recovery_cooldown)
                        continue
                    result.stopped_reason = "game_restart_disabled"
                    break
                self.on_status("restarting SNAP after matchmaking failure")
                restarts += 1
                consecutive_restarts += 1
                if consecutive_restarts > self.restart_limit:
                    if max_matches <= 0:
                        self.on_status(
                            "restart limit reached; cooling down before "
                            "another recovery cycle"
                        )
                        consecutive_restarts = 0
                        soft_recoveries = 0
                        self.sleep(self.recovery_cooldown)
                        continue
                    result.stopped_reason = "matchmaking_unavailable"
                    break
                result.restarts = restarts
                self.restart_game()
                self._wait_for_bridge()
                soft_recoveries = 0
                continue
            except (BridgeError, LiveSourceUnavailable) as exc:
                if (
                    isinstance(exc, BridgeError)
                    and self.snap_running is not None
                    and self.start_game is not None
                    and not self.snap_running()
                ):
                    self.on_status(
                        "SNAP is not running; starting it without counting a restart"
                    )
                    self.start_game()
                    self._wait_for_bridge()
                    continue
                if (
                    isinstance(exc, LiveSourceUnavailable)
                    and soft_recoveries < self.soft_recovery_limit
                ):
                    recovered = self.center.recover_mode_navigation()
                    soft_recoveries += 1
                    if recovered:
                        self.on_status(
                            "recovered game navigation "
                            f"({soft_recoveries}/{self.soft_recovery_limit})"
                        )
                        continue
                    self.on_status(
                        "navigation recovery failed "
                        f"({soft_recoveries}/{self.soft_recovery_limit})"
                    )
                    if soft_recoveries < self.soft_recovery_limit:
                        self.sleep(self.recovery_cooldown)
                        continue
                if not self.allow_game_restart:
                    if max_matches <= 0:
                        self.on_status(
                            "SNAP bridge unavailable; waiting without "
                            "restarting SNAP"
                        )
                        self.sleep(self.recovery_cooldown)
                        continue
                    result.stopped_reason = "game_restart_disabled"
                    break
                restarts += 1
                consecutive_restarts += 1
                if consecutive_restarts > self.restart_limit:
                    if max_matches <= 0:
                        self.on_status(
                            "bridge restart limit reached; cooling down "
                            "before another recovery cycle"
                        )
                        consecutive_restarts = 0
                        self.sleep(self.recovery_cooldown)
                        continue
                    result.stopped_reason = "bridge_unavailable"
                    break
                result.restarts = restarts
                self.restart_game()
                self._wait_for_bridge()
                continue
            except TimeoutError:
                if soft_recoveries < self.soft_recovery_limit:
                    recovered = self.center.recover_mode_navigation()
                    soft_recoveries += 1
                    if recovered:
                        self.on_status(
                            "recovered game navigation "
                            f"({soft_recoveries}/{self.soft_recovery_limit})"
                        )
                        continue
                    self.on_status(
                        "navigation recovery failed "
                        f"({soft_recoveries}/{self.soft_recovery_limit})"
                    )
                    if soft_recoveries < self.soft_recovery_limit:
                        self.sleep(self.recovery_cooldown)
                        continue
                if not self.allow_game_restart:
                    if max_matches <= 0:
                        self.on_status(
                            "navigation timeout; waiting without "
                            "restarting SNAP"
                        )
                        soft_recoveries = 0
                        self.sleep(self.recovery_cooldown)
                        continue
                    result.stopped_reason = "game_restart_disabled"
                    break
                self.on_status("restarting SNAP after navigation timeout")
                restarts += 1
                consecutive_restarts += 1
                if consecutive_restarts > self.restart_limit:
                    if max_matches <= 0:
                        self.on_status(
                            "navigation restart limit reached; cooling down "
                            "before another recovery cycle"
                        )
                        consecutive_restarts = 0
                        soft_recoveries = 0
                        self.sleep(self.recovery_cooldown)
                        continue
                    result.stopped_reason = "match_start_timeout"
                    break
                result.restarts = restarts
                self.restart_game()
                self._wait_for_bridge()
                continue

            result.matches += 1
            self._collect_team_clash_events(result)
            consecutive_restarts = 0
            soft_recoveries = 0
            result.sessions.append(session)
            advisor = getattr(self.center, "decision_advisor", None)
            shadow_summary = getattr(advisor, "shadow_gate_summary", None)
            if shadow_summary is not None:
                session["shadow_gate"] = shadow_summary()
            rewards_ready = True
            rewards_unsettled = False
            if session.get("ok") and (
                self.reward_collector is not None
                or self.clan_bounty_manager is not None
            ):
                rewards_ready = self._rewards_ready_after_session()
            if (
                session.get("ok")
                and self.reward_collector is not None
                and rewards_ready
            ):
                if rewards_ready:
                    claims, rewards_settled = (
                        self._collect_rewards_before_next_match()
                    )
                    rewards_unsettled = not rewards_settled
                    session["reward_claims"] = claims
                    result.reward_claims.extend(claims)
            if session.get("ok") and self.clan_bounty_manager is not None:
                if getattr(self.mode, "navigation", None) == "conquest":
                    self._conquest_run_locked = not rewards_ready
                task_events = self._sync_clan_bounties(
                    select_deck=(
                        self._task_deck_switch_safe()
                        if rewards_ready
                        else False
                    ),
                )
                session["clan_bounty_events"] = task_events
                result.clan_bounty_events.extend(task_events)
            path = self._next_output_path()
            path.write_text(
                json.dumps(session, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            self.on_status(
                f"match {result.matches} ended after "
                f"{session.get('decisions', 0)} decisions"
            )
            if self.on_match_complete is not None:
                try:
                    update = self.on_match_complete(session)
                    if update is not None:
                        result.online_updates.append(update)
                        loss = update.get("policy_loss")
                        loss_text = (
                            f"{float(loss):.4f}"
                            if loss is not None
                            else "n/a"
                        )
                        self.on_status(
                            "online update: "
                            f"samples={update.get('samples', 0)} "
                            f"reward={float(update.get('reward', 0.0)):.1f} "
                            f"loss={loss_text}"
                        )
                except Exception as exc:
                    self.on_status(
                        f"online update failed: "
                        f"{type(exc).__name__}: {exc}"
                    )
            if not session["ok"]:
                result.stopped_reason = str(session["reason"])
                break
            if rewards_unsettled:
                self.on_status(
                    "mission rewards could not be confirmed; "
                    "not starting another match"
                )
                result.stopped_reason = "mission_rewards_unconfirmed"
                break
        advisor = getattr(self.center, "decision_advisor", None)
        shadow_summary = getattr(advisor, "shadow_gate_summary", None)
        if shadow_summary is not None:
            summary = shadow_summary()
            (self.output_dir / "shadow-gate.json").write_text(
                json.dumps(summary, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        return result

    def _collect_team_clash_events(
        self,
        result: AutoplayResult,
    ) -> None:
        manager = getattr(self.center, "team_clash_manager", None)
        events = getattr(manager, "events", None)
        if not isinstance(events, list):
            return
        if len(events) < len(result.team_clash_events):
            return
        result.team_clash_events[:] = list(events)

    def _sync_clan_bounties(
        self,
        *,
        select_deck: bool,
    ) -> list[dict[str, Any]]:
        manager = self.clan_bounty_manager
        if manager is None:
            return []
        before = len(manager.events)
        try:
            manager.sync()
            if select_deck:
                manager.select_bound_deck()
        except InterruptedError:
            raise StopRequested("stop requested")
        except Exception as exc:
            manager.events.append(
                {
                    "kind": "clan_bounties",
                    "status": "failed",
                    "detail": f"{type(exc).__name__}: {exc}",
                }
            )
            self.on_status(
                f"clan bounty sync failed: {type(exc).__name__}: {exc}"
            )
        return list(manager.events[before:])

    def _task_deck_switch_safe(self) -> bool:
        if self.clan_bounty_manager is None or self.bridge is None:
            return False
        if (
            getattr(self.mode, "navigation", None) == "conquest"
            and self._conquest_run_locked
        ):
            return False
        try:
            battle = self.bridge.battle()
        except BridgeError:
            return True
        return not (
            battle is not None
            and battle.turn > 0
            and not battle.finished
        )

    def _collect_rewards(self) -> list[dict[str, Any]]:
        if self.reward_collector is None:
            return []
        try:
            return list(self.reward_collector.collect().events)
        except Exception as exc:
            return [
                {
                    "kind": "rewards",
                    "status": "failed",
                    "detail": f"{type(exc).__name__}: {exc}",
                }
            ]

    @staticmethod
    def _mission_rewards_unsettled(
        events: list[dict[str, Any]],
    ) -> bool:
        return any(
            event.get("kind") == "missions"
            and event.get("status") in {"failed", "unconfirmed"}
            for event in events
        )

    def _collect_rewards_before_next_match(
        self,
    ) -> tuple[list[dict[str, Any]], bool]:
        events: list[dict[str, Any]] = []
        for attempt in range(3):
            current = self._collect_rewards()
            events.extend(current)
            if not self._mission_rewards_unsettled(current):
                return events, True
            if any(
                event.get("kind") == "missions"
                and event.get("status") == "stopped"
                for event in current
            ):
                return events, True
            if (
                self.stop_file is not None
                and self.stop_file.exists()
            ):
                return events, True
            if attempt < 2:
                self.on_status(
                    "mission rewards not confirmed; "
                    f"retrying before next match ({attempt + 1}/2)"
                )
                self.sleep(2.0)
        return events, False

    def _rewards_ready_after_session(self) -> bool:
        if getattr(self.mode, "navigation", None) != "conquest":
            return True
        if self.bridge is None:
            return False
        try:
            run_complete = advance_match_result(
                self.bridge,
                timeout=180.0,
                settle_grace=3.0,
                sleep=self.sleep,
            )
        except (BridgeError, TimeoutError):
            return False
        if run_complete:
            return True
        try:
            battle = self.bridge.battle()
        except BridgeError:
            return True
        return (
            battle is None
            or battle.finished
            or battle.turn <= 0
        )

    def _next_output_path(self) -> Path:
        indices: list[int] = []
        for path in self.output_dir.glob("match-*.json"):
            try:
                indices.append(int(path.stem.split("-", 1)[1]))
            except (IndexError, ValueError):
                continue
        return self.output_dir / f"match-{max(indices, default=0) + 1:04d}.json"

    def _wait_for_bridge(self, *, timeout: float = 180.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() <= deadline:
            try:
                if self.bridge.ping():
                    return
            except BridgeError:
                pass
            self.sleep(2.0)
        raise TimeoutError("SNAP bridge did not start")
