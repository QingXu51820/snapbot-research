from pathlib import Path
import json
from types import SimpleNamespace

from snapbot.cli import (
    _build_autoplay_policy,
    _default_deck_strategy_path,
    _load_live_catalog,
    _load_model_vocab,
    build_parser,
)
from snapbot.cards import default_registry
from snapbot.live.deck_strategy import DeckStrategy
from snapbot.live.autoplay import AutoplaySupervisor
from snapbot.live.bepinex_backend import BridgeError
from snapbot.live.control import (
    LiveSourceUnavailable,
    MatchmakingUnavailable,
    StopRequested,
)
from snapbot.live.host import (
    ensure_bridge_plugin,
    find_snap_executable,
    snap_running,
)
from snapbot.live.observation import GameObservation, LivePhase
from snapbot.live.rewards import RewardCollectionReport
from snapbot.ml.policy_agent import (
    AllocationGuardAgent,
    FinalTurnRetreatGuardAgent,
    GrowthAwareAgent,
    PolicyAgent,
    RetreatGuardAgent,
)


def test_live_catalog_falls_back_to_bundled_rules(tmp_path: Path) -> None:
    registry, snapshot = _load_live_catalog(tmp_path / "missing-catalog")

    assert snapshot is None
    assert registry.try_card("Hulk") is not None


def test_model_vocabulary_loads_frozen_indices(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "vocab.json").write_text(
        json.dumps(
            {
                "card_index": {"Hulk": 205},
                "location_index": {"Ruins": 773},
            }
        ),
        encoding="utf-8",
    )

    vocab = _load_model_vocab(model_dir, default_registry())

    assert vocab is not None
    assert vocab.get("Hulk") == 205
    assert vocab.get_location("Ruins") == 773


def test_autoplay_restarts_after_matchmaking_failure(tmp_path: Path) -> None:
    class Source:
        def observe(self):
            return GameObservation("ended", 2, LivePhase.MATCH_ENDED)

    class Bridge:
        def ping(self):
            return True

    class Center:
        def __init__(self):
            self.calls = 0
            self.returned = 0

        def start_mode(self, _mode):
            self.calls += 1
            if self.calls == 1:
                raise MatchmakingUnavailable("network")
            return GameObservation("match", 1, LivePhase.IN_MATCH)

        def play_until_end(self, _observation, max_decisions):
            return {"ok": True, "reason": "match ended", "decisions": 1}

        def recover_mode_navigation(self):
            return False


    center = Center()
    restarted = []
    statuses = []
    supervisor = AutoplaySupervisor(
        center=center,
        mode=object(),
        source=Source(),
        bridge=Bridge(),
        restart_game=lambda: restarted.append(True),
        output_dir=tmp_path,
        allow_game_restart=True,
        soft_recovery_limit=1,
        on_status=statuses.append,
        sleep=lambda _seconds: None,
    )

    result = supervisor.run(max_matches=1)

    assert result.matches == 1
    assert result.restarts == 1
    assert restarted == [True]
    assert (tmp_path / "match-0001.json").exists()


def test_autoplay_stops_without_recovery_when_start_is_cancelled(
    tmp_path: Path,
) -> None:
    class Center:
        def __init__(self) -> None:
            self.recoveries = 0

        def start_mode(self, _mode):
            raise StopRequested("stop")

        def recover_mode_navigation(self):
            self.recoveries += 1
            return True

    center = Center()
    supervisor = AutoplaySupervisor(
        center=center,
        mode=object(),
        source=object(),
        bridge=object(),
        restart_game=lambda: None,
        output_dir=tmp_path,
        sleep=lambda _seconds: None,
    )

    result = supervisor.run(max_matches=0)

    assert result.stopped_reason == "stop_requested"
    assert result.matches == 0
    assert center.recoveries == 0


def test_autoplay_does_not_overwrite_existing_match_files(tmp_path: Path) -> None:
    (tmp_path / "match-0007.json").write_text("{}", encoding="utf-8")

    supervisor = AutoplaySupervisor(
        center=object(),
        mode=object(),
        source=object(),
        bridge=object(),
        restart_game=lambda: None,
        output_dir=tmp_path,
    )

    assert supervisor._next_output_path() == tmp_path / "match-0008.json"


def test_autoplay_recovers_navigation_before_restarting_game(
    tmp_path: Path,
) -> None:
    class Source:
        def observe(self):
            return GameObservation("ended", 2, LivePhase.MATCH_ENDED)

    class Bridge:
        def ping(self):
            return True

    class Center:
        def __init__(self):
            self.calls = 0
            self.recoveries = 0

        def start_mode(self, _mode):
            self.calls += 1
            if self.calls == 1:
                raise MatchmakingUnavailable("error overlay")
            return GameObservation("match", 1, LivePhase.IN_MATCH)

        def recover_mode_navigation(self):
            self.recoveries += 1
            return True

        def play_until_end(self, _observation, max_decisions):
            return {"ok": True, "reason": "match ended", "decisions": 1}

    center = Center()
    restarted = []
    statuses = []
    supervisor = AutoplaySupervisor(
        center=center,
        mode=object(),
        source=Source(),
        bridge=Bridge(),
        restart_game=lambda: restarted.append(True),
        output_dir=tmp_path,
        allow_game_restart=True,
        on_status=statuses.append,
        sleep=lambda _seconds: None,
    )

    result = supervisor.run(max_matches=1)

    assert result.matches == 1
    assert center.recoveries == 1
    assert restarted == []
    assert "match started" in statuses
    assert any(
        message.startswith("recovered game navigation")
        for message in statuses
    )


def test_autoplay_spaces_successful_navigation_recoveries(
    tmp_path: Path,
) -> None:
    class Center:
        def __init__(self):
            self.calls = 0
            self.recoveries = 0

        def start_mode(self, _mode):
            self.calls += 1
            if self.calls <= 2:
                raise MatchmakingUnavailable("reconnect prompt")
            return GameObservation("match", 1, LivePhase.IN_MATCH)

        def recover_mode_navigation(self):
            self.recoveries += 1
            return True

        def play_until_end(self, _observation, max_decisions):
            return {"ok": True, "reason": "match ended", "decisions": 1}

    center = Center()
    sleeps = []
    supervisor = AutoplaySupervisor(
        center=center,
        mode=object(),
        source=object(),
        bridge=object(),
        restart_game=lambda: None,
        output_dir=tmp_path,
        soft_recovery_limit=5,
        recovery_cooldown=15.0,
        sleep=sleeps.append,
    )

    result = supervisor.run(max_matches=1)

    assert result.matches == 1
    assert center.recoveries == 2
    assert sleeps == [15.0, 15.0]


def test_autoplay_recovers_source_unavailable_before_restarting_game(
    tmp_path: Path,
) -> None:
    class Source:
        def observe(self):
            return GameObservation("ended", 2, LivePhase.MATCH_ENDED)

    class Bridge:
        def ping(self):
            return True

    class Center:
        def __init__(self):
            self.calls = 0
            self.recoveries = 0

        def start_mode(self, _mode):
            self.calls += 1
            if self.calls == 1:
                raise LiveSourceUnavailable("result screen")
            return GameObservation("match", 1, LivePhase.IN_MATCH)

        def recover_mode_navigation(self):
            self.recoveries += 1
            return True

        def play_until_end(self, _observation, max_decisions):
            return {"ok": True, "reason": "match ended", "decisions": 1}

    center = Center()
    restarted = []
    supervisor = AutoplaySupervisor(
        center=center,
        mode=object(),
        source=Source(),
        bridge=Bridge(),
        restart_game=lambda: restarted.append(True),
        output_dir=tmp_path,
        allow_game_restart=True,
        sleep=lambda _seconds: None,
    )

    result = supervisor.run(max_matches=1)

    assert result.matches == 1
    assert center.recoveries == 1
    assert restarted == []


def test_autoplay_exhausts_navigation_recovery_before_restarting(
    tmp_path: Path,
) -> None:
    class Source:
        def observe(self):
            return GameObservation("ended", 2, LivePhase.MATCH_ENDED)

    class Bridge:
        def ping(self):
            return True

    class Center:
        def __init__(self):
            self.calls = 0
            self.recoveries = 0

        def start_mode(self, _mode):
            self.calls += 1
            if self.calls <= 4:
                raise MatchmakingUnavailable("network")
            return GameObservation("match", 1, LivePhase.IN_MATCH)

        def recover_mode_navigation(self):
            self.recoveries += 1
            return True

        def play_until_end(self, _observation, max_decisions):
            return {"ok": True, "reason": "match ended", "decisions": 1}

    center = Center()
    restarted = []
    supervisor = AutoplaySupervisor(
        center=center,
        mode=object(),
        source=Source(),
        bridge=Bridge(),
        restart_game=lambda: restarted.append(True),
        output_dir=tmp_path,
        allow_game_restart=True,
        restart_limit=0,
        sleep=lambda _seconds: None,
    )

    result = supervisor.run(max_matches=1)

    assert result.matches == 1
    assert center.recoveries == 4
    assert restarted == []


def test_autoplay_does_not_restart_snap_by_default(tmp_path: Path) -> None:
    class Center:
        def start_mode(self, _mode):
            raise MatchmakingUnavailable("network")

        def recover_mode_navigation(self):
            return False

    restarted = []
    supervisor = AutoplaySupervisor(
        center=Center(),
        mode=object(),
        source=object(),
        bridge=object(),
        restart_game=lambda: restarted.append(True),
        output_dir=tmp_path,
        sleep=lambda _seconds: None,
    )

    result = supervisor.run(max_matches=1)

    assert result.stopped_reason == "game_restart_disabled"
    assert restarted == []


def test_autoplay_cli_disables_snap_restart_by_default() -> None:
    args = build_parser().parse_args(["autoplay"])

    assert args.allow_game_restart is False


def test_autoplay_cli_defaults_to_ten_soft_recoveries() -> None:
    args = build_parser().parse_args(["autoplay"])

    assert args.soft_recovery_limit == 10


def test_autoplay_cli_disables_online_learning_by_default() -> None:
    args = build_parser().parse_args(["autoplay"])

    assert args.online_learning is False


def test_autoplay_defaults_strategy_next_to_selected_deck() -> None:
    assert _default_deck_strategy_path(Path("runs/fixed-deck.json")) == Path(
        "runs/fixed-deck.strategy.json"
    )
    assert _default_deck_strategy_path(Path("runs/custom.deck.json")) == Path(
        "runs/custom.strategy.json"
    )


def test_autoplay_cli_exposes_shadow_and_teacher_sources() -> None:
    args = build_parser().parse_args(
        [
            "autoplay",
            "--shadow-checkpoint",
            "stage-a.pt",
            "--shadow-strategy",
            "allocation.strategy.json",
            "--teacher-strategy",
            "teacher.strategy.json",
        ]
    )

    assert args.shadow_checkpoint == "stage-a.pt"
    assert args.shadow_strategy == "allocation.strategy.json"
    assert args.teacher_strategy == "teacher.strategy.json"
    assert args.model_id is None
    assert args.event_log is False
    assert args.claim_mission_rewards is False
    assert args.claim_shop_rewards is False
    assert args.claim_token_rewards is False


def test_autoplay_manifest_builds_guarded_plays_only_package() -> None:
    class Model:
        def eval(self):
            return self

    root = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
    policy = _build_autoplay_policy(
        Model(),
        registry=default_registry(),
        strategy=DeckStrategy.load(root / "strong-guy.strategy.json"),
        device="cpu",
        policy_manifest={
            "class": "snapbot.ml.hybrid.ConfidenceHybridAgent",
            "model_override_margin": 0.2,
            "plays_only": True,
            "allocation_guard": {
                "overkill_threshold": 20,
            },
            "retreat_guard": True,
            "growth_aware": {
                "minimum_gain": 0.05,
            },
        },
        online_learning=False,
    )

    assert isinstance(policy, FinalTurnRetreatGuardAgent)
    assert isinstance(policy.base_agent, GrowthAwareAgent)
    assert isinstance(policy.base_agent.base_agent, RetreatGuardAgent)
    assert isinstance(
        policy.base_agent.base_agent.base_agent,
        AllocationGuardAgent,
    )
    assert (
        policy.base_agent.base_agent.base_agent.base_agent.plays_only
        is True
    )
    assert (
        policy.base_agent.base_agent.base_agent.base_agent.margin
        == 0.2
    )


def test_autoplay_plain_model_is_also_wrapped_by_final_turn_retreat() -> None:
    class Model:
        def eval(self):
            return self

    policy = _build_autoplay_policy(
        Model(),
        registry=default_registry(),
        strategy=None,
        device="cpu",
        policy_manifest={},
        online_learning=False,
    )

    assert isinstance(policy, FinalTurnRetreatGuardAgent)
    assert isinstance(policy.base_agent, PolicyAgent)


def test_autoplay_collects_rewards_after_final_match(
    tmp_path: Path,
) -> None:
    class Center:
        def start_mode(self, _mode):
            return GameObservation("match", 1, LivePhase.IN_MATCH)

        def play_until_end(self, _observation, max_decisions):
            return {"ok": True, "reason": "match ended", "decisions": 1}

    class Collector:
        def __init__(self):
            self.calls = 0

        def collect(self):
            self.calls += 1
            return RewardCollectionReport(
                events=[
                    {
                        "kind": "missions",
                        "status": "claimed",
                        "detail": "claimed 1 rewards",
                    }
                ]
            )

    collector = Collector()
    supervisor = AutoplaySupervisor(
        center=Center(),
        mode=object(),
        source=object(),
        bridge=object(),
        restart_game=lambda: None,
        output_dir=tmp_path,
        reward_collector=collector,
        sleep=lambda _seconds: None,
    )

    result = supervisor.run(max_matches=1)
    match = json.loads(
        (tmp_path / "match-0001.json").read_text(encoding="utf-8")
    )

    assert collector.calls == 2
    assert match["reward_claims"][0]["status"] == "claimed"
    assert result.reward_claims[-1] == match["reward_claims"][-1]


def test_conquest_rewards_wait_until_the_run_ends(
    tmp_path: Path,
    monkeypatch,
) -> None:
    class Bridge:
        def __init__(self, active: bool) -> None:
            self.active = active

        def inspect(self):
            return {"controller": self.active}

        def battle(self):
            from snapbot.live.bepinex_backend import BridgeBattleState

            return BridgeBattleState(
                turn=2 if self.active else 0,
                energy=0,
                finished=not self.active,
                local_player=1,
                league_def_id="ConquestGold",
                hand=[],
                locations=[],
            )

        def ui(self):
            return []

    class Center:
        def start_mode(self, _mode):
            return GameObservation("match", 1, LivePhase.IN_MATCH)

        def play_until_end(self, _observation, max_decisions):
            return {"ok": True, "reason": "match ended", "decisions": 1}

    class Collector:
        def __init__(self) -> None:
            self.calls = 0

        def collect(self):
            self.calls += 1
            return RewardCollectionReport(events=[])

    mode = SimpleNamespace(navigation="conquest")
    intermediate = Collector()
    intermediate_supervisor = AutoplaySupervisor(
        center=Center(),
        mode=mode,
        source=object(),
        bridge=Bridge(active=True),
        restart_game=lambda: None,
        output_dir=tmp_path / "intermediate",
        reward_collector=intermediate,
        sleep=lambda _seconds: None,
    )

    intermediate_supervisor.run(max_matches=1)

    monkeypatch.setattr(
        "snapbot.live.autoplay.advance_match_result",
        lambda *_args, **_kwargs: None,
    )
    completed = Collector()
    completed_supervisor = AutoplaySupervisor(
        center=Center(),
        mode=mode,
        source=object(),
        bridge=Bridge(active=False),
        restart_game=lambda: None,
        output_dir=tmp_path / "completed",
        reward_collector=completed,
        sleep=lambda _seconds: None,
    )

    completed_supervisor.run(max_matches=1)

    assert intermediate.calls == 1
    assert completed.calls == 2


def test_autoplay_continues_when_reward_collection_fails(
    tmp_path: Path,
) -> None:
    class Center:
        def __init__(self):
            self.matches = 0

        def start_mode(self, _mode):
            self.matches += 1
            return GameObservation("match", 1, LivePhase.IN_MATCH)

        def play_until_end(self, _observation, max_decisions):
            return {"ok": True, "reason": "match ended", "decisions": 1}

    class Collector:
        def collect(self):
            raise TimeoutError("reward page unavailable")

    center = Center()
    supervisor = AutoplaySupervisor(
        center=center,
        mode=object(),
        source=object(),
        bridge=object(),
        restart_game=lambda: None,
        output_dir=tmp_path,
        reward_collector=Collector(),
        sleep=lambda _seconds: None,
    )

    result = supervisor.run(max_matches=2)

    assert result.matches == 2
    assert center.matches == 2
    assert result.reward_claims[0]["status"] == "failed"


def test_autoplay_retries_unconfirmed_missions_before_next_match(
    tmp_path: Path,
) -> None:
    events: list[str] = []

    class Center:
        def start_mode(self, _mode):
            events.append("start_match")
            return GameObservation("match", 1, LivePhase.IN_MATCH)

        def play_until_end(self, _observation, max_decisions):
            return {"ok": True, "reason": "match ended", "decisions": 1}

    class Collector:
        def __init__(self) -> None:
            self.calls = 0

        def collect(self):
            self.calls += 1
            if self.calls == 1:
                events.append("missions_failed")
                event = {
                    "kind": "missions",
                    "status": "failed",
                    "detail": "mission button still loading",
                }
            else:
                events.append("missions_claimed")
                event = {
                    "kind": "missions",
                    "status": "claimed",
                    "detail": "claimed 1 rewards",
                }
            return RewardCollectionReport(events=[event])

    collector = Collector()
    supervisor = AutoplaySupervisor(
        center=Center(),
        mode=object(),
        source=object(),
        bridge=object(),
        restart_game=lambda: None,
        output_dir=tmp_path,
        reward_collector=collector,
        collect_rewards_at_start=False,
        sleep=lambda _seconds: None,
    )

    result = supervisor.run(max_matches=2)

    assert result.matches == 2
    assert collector.calls == 3
    assert events == [
        "start_match",
        "missions_failed",
        "missions_claimed",
        "start_match",
        "missions_claimed",
    ]


def test_autoplay_does_not_start_next_match_when_missions_stay_unconfirmed(
    tmp_path: Path,
) -> None:
    class Center:
        def __init__(self) -> None:
            self.starts = 0

        def start_mode(self, _mode):
            self.starts += 1
            return GameObservation("match", 1, LivePhase.IN_MATCH)

        def play_until_end(self, _observation, max_decisions):
            return {"ok": True, "reason": "match ended", "decisions": 1}

    class Collector:
        def __init__(self) -> None:
            self.calls = 0

        def collect(self):
            self.calls += 1
            return RewardCollectionReport(
                events=[
                    {
                        "kind": "missions",
                        "status": "failed",
                        "detail": "mission button not found",
                    }
                ]
            )

    center = Center()
    collector = Collector()
    supervisor = AutoplaySupervisor(
        center=center,
        mode=object(),
        source=object(),
        bridge=object(),
        restart_game=lambda: None,
        output_dir=tmp_path,
        reward_collector=collector,
        collect_rewards_at_start=False,
        sleep=lambda _seconds: None,
    )

    result = supervisor.run(max_matches=2)

    assert result.matches == 1
    assert center.starts == 1
    assert collector.calls == 3
    assert result.stopped_reason == "mission_rewards_unconfirmed"


def test_autoplay_waits_for_pause_file_before_next_match(
    tmp_path: Path,
) -> None:
    class Center:
        def __init__(self):
            self.starts = []

        def start_mode(self, mode):
            self.starts.append(mode)
            return GameObservation("match", 1, LivePhase.IN_MATCH)

        def play_until_end(self, _observation, max_decisions):
            return {"ok": True, "reason": "match ended", "decisions": 1}

    center = Center()
    pause_file = tmp_path / "PAUSE"
    pause_file.write_text("pause", encoding="utf-8")
    statuses = []
    sleeps = []

    def sleep(_seconds: float) -> None:
        sleeps.append(True)
        pause_file.unlink()

    supervisor = AutoplaySupervisor(
        center=center,
        mode=object(),
        source=object(),
        bridge=object(),
        restart_game=lambda: None,
        output_dir=tmp_path,
        pause_file=pause_file,
        on_status=statuses.append,
        sleep=sleep,
    )

    result = supervisor.run(max_matches=1)

    assert result.matches == 1
    assert len(center.starts) == 1
    assert sleeps == [True]
    assert statuses[:3] == [
        "paused before next match",
        "resumed",
        "waiting for match 1",
    ]


def test_autoplay_starts_missing_snap_without_counting_as_restart(
    tmp_path: Path,
) -> None:
    class Bridge:
        def ping(self):
            return True

    class Center:
        def __init__(self):
            self.calls = 0

        def start_mode(self, _mode):
            self.calls += 1
            if self.calls == 1:
                raise BridgeError("SNAP not running")
            return GameObservation("match", 2, LivePhase.IN_MATCH)

        def play_until_end(self, _observation, max_decisions):
            return {"ok": True, "reason": "match ended", "decisions": 1}

    started = []
    restarted = []
    supervisor = AutoplaySupervisor(
        center=Center(),
        mode=object(),
        source=object(),
        bridge=Bridge(),
        restart_game=lambda: restarted.append(True),
        start_game=lambda: started.append(True),
        snap_running=lambda: False,
        output_dir=tmp_path,
        sleep=lambda _seconds: None,
    )

    result = supervisor.run(max_matches=1)

    assert result.matches == 1
    assert result.restarts == 0
    assert started == [True]
    assert restarted == []


def test_autoplay_restarts_after_five_failed_recoveries(tmp_path: Path) -> None:
    class Bridge:
        def ping(self):
            return True

    class Center:
        def __init__(self):
            self.starts = 0
            self.recoveries = 0

        def start_mode(self, _mode):
            self.starts += 1
            if self.starts <= 5:
                raise MatchmakingUnavailable("network")
            return GameObservation("match", 1, LivePhase.IN_MATCH)

        def recover_mode_navigation(self):
            self.recoveries += 1
            return False

        def play_until_end(self, _observation, max_decisions):
            return {"ok": True, "reason": "match ended", "decisions": 1}

    center = Center()
    restarted = []
    supervisor = AutoplaySupervisor(
        center=center,
        mode=object(),
        source=object(),
        bridge=Bridge(),
        restart_game=lambda: restarted.append(True),
        output_dir=tmp_path,
        allow_game_restart=True,
        soft_recovery_limit=5,
        sleep=lambda _seconds: None,
    )

    result = supervisor.run(max_matches=1)

    assert result.matches == 1
    assert center.recoveries == 5
    assert restarted == [True]


def test_autoplay_resets_restart_limit_after_a_successful_match(
    tmp_path: Path,
) -> None:
    class Source:
        def observe(self):
            return GameObservation("ended", 2, LivePhase.MATCH_ENDED)

    class Bridge:
        def ping(self):
            return True

    class Center:
        def __init__(self):
            self.calls = 0

        def start_mode(self, _mode):
            self.calls += 1
            if self.calls % 2 == 0:
                raise BridgeError("SNAP exited")
            return GameObservation("match", 1, LivePhase.IN_MATCH)

        def play_until_end(self, _observation, max_decisions):
            return {"ok": True, "reason": "match ended", "decisions": 1}

    center = Center()
    restarted = []
    supervisor = AutoplaySupervisor(
        center=center,
        mode=object(),
        source=Source(),
        bridge=Bridge(),
        restart_game=lambda: restarted.append(True),
        output_dir=tmp_path,
        allow_game_restart=True,
        restart_limit=1,
        sleep=lambda _seconds: None,
    )

    result = supervisor.run(max_matches=3)

    assert result.matches == 3
    assert result.restarts == 2
    assert restarted == [True, True]


def test_autoplay_syncs_and_selects_deck_around_each_match(
    tmp_path: Path,
) -> None:
    class Center:
        def start_mode(self, _mode):
            return GameObservation("match", 1, LivePhase.IN_MATCH)

        def play_until_end(self, _observation, max_decisions):
            return {"ok": True, "reason": "match ended", "decisions": 1}

    class Bridge:
        def battle(self):
            raise BridgeError("no active battle")

    class TaskManager:
        def __init__(self) -> None:
            self.events = []
            self.syncs = 0
            self.deck_selections = 0

        def sync(self):
            self.syncs += 1
            self.events.append({"kind": "clan_bounties", "status": "synced"})

        def select_bound_deck(self):
            self.deck_selections += 1

    manager = TaskManager()
    supervisor = AutoplaySupervisor(
        center=Center(),
        mode=SimpleNamespace(navigation="ranked"),
        source=object(),
        bridge=Bridge(),
        restart_game=lambda: None,
        output_dir=tmp_path,
        clan_bounty_manager=manager,
        sleep=lambda _seconds: None,
    )

    result = supervisor.run(max_matches=1)

    assert manager.syncs == 2
    assert manager.deck_selections == 2
    assert result.clan_bounty_events


def test_find_snap_executable_accepts_installation_directory(tmp_path: Path) -> None:
    executable = tmp_path / "SNAP.exe"
    executable.write_bytes(b"")

    assert find_snap_executable(tmp_path) == executable


def test_snap_running_handles_missing_tasklist_output(monkeypatch) -> None:
    calls = []

    def fake_run(*args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(stdout=None)

    monkeypatch.setattr("snapbot.live.host.subprocess.run", fake_run)

    assert snap_running() is False
    assert calls[0][1]["encoding"] == "oem"
    assert calls[0][1]["errors"] == "replace"


def test_ensure_bridge_plugin_can_defer_copy_while_snap_is_running(
    tmp_path: Path,
) -> None:
    project = tmp_path / "project"
    snap_dir = tmp_path / "snap"
    source = (
        project
        / "tools"
        / "bepinex-plugin"
        / "SnapDirectBridge"
        / "bin"
        / "Release"
        / "net6.0"
        / "SnapDirectBridge.dll"
    )
    source.parent.mkdir(parents=True)
    source.write_bytes(b"new bridge")
    plugins = snap_dir / "BepInEx" / "plugins"
    plugins.mkdir(parents=True)
    target = plugins / "SnapDirectBridge.dll"
    target.write_bytes(b"running bridge")
    snap_exe = snap_dir / "SNAP.exe"
    snap_exe.write_bytes(b"")

    assert ensure_bridge_plugin(snap_exe, project, deploy=False)
    assert target.read_bytes() == b"running bridge"


def test_ensure_bridge_plugin_deploys_current_build(tmp_path: Path) -> None:
    project = tmp_path / "project"
    snap_dir = tmp_path / "snap"
    source = (
        project
        / "tools"
        / "bepinex-plugin"
        / "SnapDirectBridge"
        / "bin"
        / "Release"
        / "net6.0"
        / "SnapDirectBridge.dll"
    )
    source.parent.mkdir(parents=True)
    source.write_bytes(b"bridge")
    (snap_dir / "BepInEx" / "plugins").mkdir(parents=True)
    snap_exe = snap_dir / "SNAP.exe"
    snap_exe.write_bytes(b"")

    assert ensure_bridge_plugin(snap_exe, project)
    assert (
        snap_dir / "BepInEx" / "plugins" / "SnapDirectBridge.dll"
    ).read_bytes() == b"bridge"
    assert not ensure_bridge_plugin(snap_exe, project)


def test_ensure_bridge_plugin_honors_external_build_path(
    tmp_path: Path,
    monkeypatch,
) -> None:
    project = tmp_path / "project"
    snap_dir = tmp_path / "snap"
    source = tmp_path / "bridge" / "SnapDirectBridge.dll"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"external bridge")
    (snap_dir / "BepInEx" / "plugins").mkdir(parents=True)
    snap_exe = snap_dir / "SNAP.exe"
    snap_exe.write_bytes(b"")
    monkeypatch.setenv("SNAPBOT_BRIDGE_DLL", str(source))

    assert ensure_bridge_plugin(snap_exe, project)
    assert (
        snap_dir / "BepInEx" / "plugins" / "SnapDirectBridge.dll"
    ).read_bytes() == b"external bridge"
