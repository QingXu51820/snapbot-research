"""Command line entry points: ``snapbot <command>``."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from snapbot.agents import GreedyAgent, RandomAgent
from snapbot.cards import coverage_report, default_registry
from snapbot.collectors.calibration import calibrate
from snapbot.collectors.client_state import ClientStateReader
from snapbot.collectors.parser import parse_episode
from snapbot.collectors.recorder import Recorder, RecorderConfig, import_episode_file
from snapbot.collectors.synthetic import build_game_state, build_schema_state
from snapbot.collectors.viewer import render_episode
from snapbot.engine.env import MatchConfig, SnapEnv, default_deck
from snapbot.ml.dataset import SampleSet, expert_rollout_samples, recorded_samples, zip_samples
from snapbot.ml.evaluate import evaluate
from snapbot.ml.policy_agent import PolicyAgent
from snapbot.paths import DATA_DIR, DATASET_DIR, EPISODE_DIR, RUNS_DIR
from snapbot.types import Episode


def _configure_stdio() -> None:
    """Windows consoles default to GBK; force UTF-8 so reports never crash."""

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _load_episodes(path: Path) -> list[Episode]:
    episodes: list[Episode] = []
    if path.is_file():
        return [Episode.loads(path.read_text(encoding="utf-8"))]
    for candidate in sorted(path.rglob("*.json")):
        try:
            episodes.append(Episode.loads(candidate.read_text(encoding="utf-8")))
        except Exception:
            continue
    return episodes


def cmd_coverage(args: argparse.Namespace) -> int:
    if args.ranked_only:
        from snapbot.catalog import CatalogStore

        store = CatalogStore(Path(args.catalog_root))
        snapshot = store.load_current()
        if snapshot is None or snapshot.compiled_manifest is None:
            snapshot = store.load_candidate() or snapshot
        if snapshot is None or snapshot.compiled_manifest is None:
            print("no SnapComplete catalogue snapshot", file=sys.stderr)
            return 2
        manifest = snapshot.compiled_manifest or {}
        entities = manifest.get("entities") or []
        blockers = list(snapshot.training_blockers(now=time.time()))
        report = {
            "version": snapshot.version,
            "source": manifest.get("source"),
            "entities": len(entities),
            "by_kind": {
                kind: sum(1 for entity in entities if entity.get("kind") == kind)
                for kind in sorted({str(entity.get("kind")) for entity in entities})
            },
            "compiled": sum(1 for entity in entities if entity.get("effects")),
            "parsed": sum(1 for entity in entities if entity.get("parsed_effect")),
            "tested": sum(1 for entity in entities if entity.get("test_refs")),
            "unresolved": len(manifest.get("unresolved") or []),
            "training_blockers": len(blockers),
        }
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 1 if args.require_tested and blockers else 0
    report = coverage_report()
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def cmd_catalog_audit(args: argparse.Namespace) -> int:
    from snapbot.catalog import CatalogStore

    store = CatalogStore(Path(args.root))
    snapshot = store.load_current()
    if snapshot is None or snapshot.compiled_manifest is None:
        snapshot = store.load_candidate() or snapshot
    if snapshot is None:
        print("no activated catalogue snapshot", file=sys.stderr)
        return 2
    manifest = snapshot.compiled_manifest or {}
    entities = manifest.get("entities") or []
    unresolved = manifest.get("unresolved") or []
    blockers = list(snapshot.training_blockers(now=time.time()))
    report = {
        "version": snapshot.version,
        "source": manifest.get("source"),
        "entities": len(entities),
        "compiled": sum(1 for entity in entities if entity.get("effects")),
        "parsed": sum(1 for entity in entities if entity.get("parsed_effect")),
        "tested": sum(1 for entity in entities if entity.get("test_refs")),
        "unresolved_total": len(unresolved),
        "unresolved": unresolved[: args.unresolved_limit],
        "training_blocker_total": len(blockers),
        "training_blockers": blockers[: args.unresolved_limit],
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if not blockers else 1


def cmd_demo_data(args: argparse.Namespace) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    payload = build_game_state()
    (out / "GameState.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out / "SchemaState.json").write_text(json.dumps(build_schema_state(), indent=2), encoding="utf-8")
    episode = parse_episode(payload, local_account_id="local-account")
    (out / "episode.json").write_text(episode.dumps(), encoding="utf-8")
    print(render_episode(episode))
    print(f"\nwrote demo data to {out}")
    return 0


def cmd_record(args: argparse.Namespace) -> int:
    root = Path(args.root) if args.root else None
    config = RecorderConfig(client_root=root, interval=args.interval, local_account_id=args.account)
    reader = ClientStateReader(root)
    if not reader.available():
        print(f"client state directory not found: {reader.root}", file=sys.stderr)
        print("Install the PC client, then rerun (or pass --root).", file=sys.stderr)
        return 2
    recorder = Recorder(config)

    def on_event(_kind: str, result: dict) -> None:
        episode = result.get("episode")
        if episode:
            print(f"match archived: {episode}")

    stats = recorder.run(duration=args.duration, on_event=on_event)
    print(json.dumps(stats.__dict__, indent=2))
    return 0


def cmd_view(args: argparse.Namespace) -> int:
    episode = Episode.loads(Path(args.episode).read_text(encoding="utf-8"))
    print(render_episode(episode))
    return 0


def cmd_import(args: argparse.Namespace) -> int:
    episode = import_episode_file(Path(args.path), local_account_id=args.account)
    out = Path(args.out) if args.out else (EPISODE_DIR / f"{episode.match_id}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(episode.dumps(), encoding="utf-8")
    print(render_episode(episode))
    print(f"\nwrote {out}")
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    episodes = _load_episodes(Path(args.episodes))
    report = calibrate(episodes)
    print(json.dumps(report.to_json(), indent=2))
    return 0


def cmd_dataset(args: argparse.Namespace) -> int:
    registry = default_registry()
    samples: list[dict] = []
    if args.expert_episodes:
        samples.extend(
            expert_rollout_samples(
                GreedyAgent(),
                episodes=args.expert_episodes,
                seed=args.seed,
                registry=registry,
            )
        )
    recorded = 0
    if args.episodes:
        for episode in _load_episodes(Path(args.episodes)):
            converted = recorded_samples(episode, registry=registry)
            samples.extend(converted)
            recorded += len(converted)
    if not samples:
        print("no samples produced", file=sys.stderr)
        return 2
    dataset = zip_samples(samples)
    out = Path(args.out) if args.out else (DATASET_DIR / "il.npz")
    dataset.save(out)
    print(f"samples={len(dataset)} recorded={recorded} -> {out}")
    return 0


def cmd_train_il(args: argparse.Namespace) -> int:
    from snapbot.ml.il import ILConfig, train_il
    from snapbot.ml.tensorizer import CardVocab

    dataset = SampleSet.load(Path(args.dataset))
    vocab = CardVocab(default_registry())
    config = ILConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
    )
    result = train_il(
        dataset,
        vocab_size=len(vocab),
        config=config,
        output_dir=Path(args.out),
        resume=Path(args.resume) if args.resume else None,
    )
    print(json.dumps({k: v for k, v in result.items() if k != "history"}, indent=2))
    return 0


def cmd_train_ppo(args: argparse.Namespace) -> int:
    from snapbot.agent.config import DeckConfig
    from snapbot.catalog import CatalogStore
    from snapbot.meta.snapcomplete import SnapCompleteMetaClient, train_test_split
    from snapbot.ml.gate import training_blockers
    from snapbot.ml.ppo import PPOConfig, train_ppo

    registry = default_registry()
    fixed_deck = None
    if args.deck:
        deck_config = DeckConfig.load(Path(args.deck))
        fixed_deck = list(deck_config.card_def_ids)
        catalog_store = CatalogStore(Path(args.catalog_root))
        snapshot = catalog_store.load_current()
        if snapshot is None or snapshot.compiled_manifest is None:
            snapshot = catalog_store.load_candidate() or snapshot
        blockers = training_blockers(snapshot, deck=fixed_deck)
        if blockers:
            print(
                "training is blocked by the SnapComplete Rule gate:\n- "
                + "\n- ".join(blockers[:20]),
                file=sys.stderr,
            )
            return 2
        assert snapshot is not None
        registry = registry.from_snapshot(snapshot)
    opponent_decks = None
    if args.opponent_pool == "snapcomplete-meta":
        meta_decks = SnapCompleteMetaClient().fetch()
        train_decks, _heldout = train_test_split(meta_decks, seed=0)
        opponent_decks = [list(deck.def_ids) for deck in train_decks]

    requested_decks = [
        ("fixed deck", fixed_deck),
        *(
            [("opponent pool", opponent_deck) for opponent_deck in opponent_decks]
            if opponent_decks
            else []
        ),
    ]
    for label, cards in requested_decks:
        missing = [card for card in cards or () if registry.try_card(card) is None]
        if missing:
            print(
                f"{label} contains cards not executable by the current rules engine: "
                + ", ".join(missing),
                file=sys.stderr,
            )
            return 2
    config = PPOConfig(
        updates=args.updates,
        matches_per_update=args.matches,
        epochs=args.epochs,
        device=args.device,
        eval_every=args.eval_every,
        eval_matches=args.eval_matches,
    )
    result = train_ppo(
        config=config,
        output_dir=Path(args.out),
        resume=Path(args.resume) if args.resume else None,
        registry=registry,
        deck=fixed_deck,
        opponent_decks=opponent_decks,
    )
    print(json.dumps({k: v for k, v in result.items() if k != "history"}, indent=2))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    registry = default_registry()
    if args.checkpoint:
        from snapbot.ml.model import SnapPolicy

        model = SnapPolicy.load(Path(args.checkpoint))
        agent = PolicyAgent(model, registry=registry, device=args.device)
    else:
        agent = GreedyAgent()
    opponent = GreedyAgent() if args.opponent == "greedy" else RandomAgent(seed=1)
    result = evaluate(agent, opponent, matches=args.matches, seed=args.seed, registry=registry, verbose=True)
    print(json.dumps(result, indent=2))
    return 0


def cmd_deck_select(args: argparse.Namespace) -> int:
    from snapbot.agent.config import DeckConfig
    from snapbot.catalog.snapcomplete import SnapCompleteCatalogClient
    from snapbot.meta.snapcomplete import SnapCompleteMetaClient, select_fixed_deck

    catalog = SnapCompleteCatalogClient().fetch()
    decks = SnapCompleteMetaClient().fetch(
        mode=args.mode,
        period=args.period,
        min_games=args.min_games,
    )
    selected = select_fixed_deck(decks, min_games=args.min_games)
    missing = [
        def_id
        for def_id in selected.def_ids
        if catalog.by_id(def_id) is None
    ]
    if missing:
        print(
            "selected deck contains cards outside the released Ranked catalogue: "
            + ", ".join(missing),
            file=sys.stderr,
        )
        return 2
    config = DeckConfig(
        name=f"SnapComplete {args.mode} {args.period}",
        card_def_ids=selected.def_ids,
        source="snapcomplete",
        snapshot_version=catalog.version,
        mode=args.mode,
        period=args.period,
        min_games=args.min_games,
        matches=selected.matches,
        win_rate=selected.win_rate * 100,
        cube_rate=selected.cube_rate,
    )
    path = config.save(Path(args.out))
    print(json.dumps({**config.to_json(), "path": str(path)}, indent=2, ensure_ascii=False))
    return 0


def cmd_live_calibrate(args: argparse.Namespace) -> int:
    from snapbot.live.geometry import LiveLayout
    from snapbot.live.window import find_snap_window

    info = find_snap_window()
    if info is None:
        print("SNAP window not found; start the game first", file=sys.stderr)
        return 2
    print(f"window={info.rect} title={info.title!r} pid={info.pid}")
    layout = LiveLayout.load(Path(args.layout) if args.layout else None)
    print(json.dumps(layout.to_json(), indent=2))
    path = layout.save(Path(args.layout) if args.layout else None)
    print(f"saved layout to {path}")
    return 0


def cmd_live(args: argparse.Namespace) -> int:
    from snapbot.live.agent import LiveAgent, LiveConfig, LiveMode
    from snapbot.live.input import InputConfig, MouseController
    from snapbot.live.safety import SafetyConfig, SafetyEnvelope

    registry = default_registry()
    if args.checkpoint:
        from snapbot.ml.model import SnapPolicy

        agent = PolicyAgent(SnapPolicy.load(Path(args.checkpoint)), registry=registry, device="cpu")
    else:
        agent = GreedyAgent()
    config = LiveConfig(
        mode=LiveMode(args.mode),
        client_root=Path(args.root) if args.root else None,
        layout_path=Path(args.layout) if args.layout else None,
        dry_run=not args.live,
    )
    safety = SafetyEnvelope(SafetyConfig())
    mouse = MouseController(InputConfig(dry_run=not args.live))
    live = LiveAgent(agent, config=config, safety=safety, mouse=mouse)
    print(f"live mode={args.mode} dry_run={not args.live}")
    try:
        entries = live.run(duration=args.duration, max_steps=args.max_steps)
    except KeyboardInterrupt:
        entries = live.log
    print(json.dumps(entries[-10:], indent=2, ensure_ascii=False))
    return 0


def cmd_catalog_sync(args: argparse.Namespace) -> int:
    from snapbot.catalog import CatalogStore
    from snapbot.catalog.compiler import compile_catalog
    from snapbot.catalog.snapcomplete import SnapCompleteCatalogClient

    store = CatalogStore(Path(args.root))
    try:
        if args.source != "snapcomplete":
            from snapbot.catalog.sync import CatalogSyncer

            result = CatalogSyncer(store).sync()
            print(
                json.dumps(
                    {
                        "changed": result.changed,
                        "version": result.snapshot.version,
                        "cards": len(result.snapshot.cards("en")),
                        "locations": len(result.snapshot.locations("en")),
                        "message": result.message,
                    },
                    indent=2,
                )
            )
            return 0
        catalog = SnapCompleteCatalogClient().fetch()
        manifest = compile_catalog(catalog)
        snapshot = catalog.to_snapshot(manifest)
        store.save(snapshot, activate=not snapshot.candidate)
    except Exception as exc:
        print(f"catalogue sync failed: {exc}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "version": snapshot.version,
                "entities": len(snapshot.resources.get("ranked_entities", ())),
                "candidate": snapshot.candidate,
                "unresolved": len(manifest.get("unresolved") or []),
                "training_blockers": list(snapshot.training_blockers(now=time.time())),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if not snapshot.candidate else 1


def cmd_agent_run(args: argparse.Namespace) -> int:
    import asyncio
    import os
    import time

    from snapbot.agent.config import DeckConfig
    from snapbot.agent.ladder import LadderSupervisor
    from snapbot.agent.lock import InstanceLock, InstanceLockError
    from snapbot.agent.runner import AgentsMatchRuntime, MatchRunner
    from snapbot.catalog import CatalogStore
    from snapbot.catalog.sync import CatalogSyncer
    from snapbot.knowledge import AbilityIndex
    from snapbot.live.input import InputConfig, MouseController
    from snapbot.live.ladder import LiveLadderController
    from snapbot.live.observation import LiveObservationSource

    class DryRunRuntime:
        async def run_match(self, _observation, max_decisions=120):
            return f"dry_run: skipped model play ({max_decisions} decision budget)"

    catalog_store = CatalogStore(Path(args.catalog_root))
    try:
        sync_result = CatalogSyncer(catalog_store).sync()
        snapshot = sync_result.snapshot
        if not snapshot.is_fresh(time.time(), max_age=86400.0):
            print(
                "catalogue is older than 24 hours; refusing to start a new match",
                file=sys.stderr,
            )
            return 2

        deck = DeckConfig.load(Path(args.config))
        abilities = AbilityIndex.from_snapshot(snapshot)
        missing = [
            card for card in deck.card_def_ids if card not in abilities.records
        ]
        if missing:
            print(
                f"deck contains unknown cards: {', '.join(missing)}",
                file=sys.stderr,
            )
            return 2
    except Exception as exc:
        print(f"agent preparation failed: {exc}", file=sys.stderr)
        return 2

    if args.live and not os.environ.get("OPENAI_API_KEY"):
        print("OPENAI_API_KEY is required with --live", file=sys.stderr)
        return 2

    os.environ["SNAPBOT_CATALOG_DIR"] = str(Path(args.catalog_root))
    os.environ["SNAPBOT_LIVE_INPUT"] = "1" if args.live else "0"
    if args.root:
        os.environ["SNAPBOT_CLIENT_STATE_DIR"] = str(Path(args.root))

    source = LiveObservationSource(
        Path(args.root) if args.root else None,
        cost_lookup=lambda def_id: (
            abilities.records[def_id].cost if def_id in abilities.records else None
        ),
    )
    controller = LiveLadderController(
        source=source,
        mouse=MouseController(InputConfig(dry_run=not args.live)),
        dry_run=not args.live,
    )
    runtime = (
        AgentsMatchRuntime(model=args.model) if args.live else DryRunRuntime()
    )
    supervisor = LadderSupervisor(
        controller,
        MatchRunner(runtime),
        deck,
        stop_file=RUNS_DIR / "STOP",
        cooldown=args.cooldown,
    )
    try:
        with InstanceLock(RUNS_DIR / "AGENT_LOCK"):
            result = asyncio.run(supervisor.run(max_matches=args.max_matches))
    except InstanceLockError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(result.__dict__, ensure_ascii=False, indent=2))
    return 0 if result.stopped_reason in {"max_matches", "stop_requested"} else 2


def cmd_selfplay(args: argparse.Namespace) -> int:
    registry = default_registry()
    deck = default_deck(registry)
    agent0 = GreedyAgent() if args.agent0 == "greedy" else RandomAgent(seed=1)
    agent1 = GreedyAgent() if args.agent1 == "greedy" else RandomAgent(seed=2)
    result = evaluate(agent0, agent1, matches=args.matches, seed=args.seed, registry=registry, verbose=True)
    print(json.dumps(result, indent=2))
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    from snapbot.engine.parallel import parallel_selfplay

    result = parallel_selfplay(
        matches=args.matches,
        workers=args.workers,
        seed=args.seed,
        agent0=args.agent0,
        agent1=args.agent1,
    )
    print(json.dumps(result.to_json(), indent=2))
    return 0


def cmd_conformance(args: argparse.Namespace) -> int:
    from snapbot.engine.conformance import conformance_report

    episodes = _load_episodes(Path(args.episodes))
    if not episodes:
        print("no episodes found", file=sys.stderr)
        return 2
    report = conformance_report(episodes, seed=args.seed)
    if args.verbose:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        summary = {key: report[key] for key in ("matches", "passed", "failed", "pass_rate")}
        failures = [
            {"match_id": item["match_id"], "mismatches": item["mismatches"][:5]}
            for item in report["results"]
            if not item["ok"]
        ]
        print(json.dumps({"summary": summary, "failures": failures[:20]}, indent=2, ensure_ascii=False))
    return 0 if report["failed"] == 0 else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="snapbot", description="Marvel Snap research stack")
    sub = parser.add_subparsers(dest="command", required=True)

    coverage = sub.add_parser("coverage", help="card/location coverage report")
    coverage.add_argument("--ranked-only", action="store_true")
    coverage.add_argument("--require-released", action="store_true")
    coverage.add_argument("--require-tested", action="store_true")
    coverage.add_argument("--catalog-root", default=str(DATA_DIR / "catalog"))
    coverage.set_defaults(func=cmd_coverage)

    demo = sub.add_parser("demo-data", help="write a synthetic client state + episode")
    demo.add_argument("--out", default=str(RUNS_DIR / "demo"))
    demo.set_defaults(func=cmd_demo_data)

    record = sub.add_parser("record", help="poll the live client state directory")
    record.add_argument("--root", default=None)
    record.add_argument("--interval", type=float, default=0.5)
    record.add_argument("--duration", type=float, default=None)
    record.add_argument("--account", default=None)
    record.set_defaults(func=cmd_record)

    view = sub.add_parser("view", help="render an episode file")
    view.add_argument("episode")
    view.set_defaults(func=cmd_view)

    imp = sub.add_parser("import", help="parse an archived GameState.json into an episode")
    imp.add_argument("path")
    imp.add_argument("--out", default=None)
    imp.add_argument("--account", default=None)
    imp.set_defaults(func=cmd_import)

    cal = sub.add_parser("calibrate", help="check rule assumptions against recorded matches")
    cal.add_argument("episodes", nargs="?", default=str(EPISODE_DIR))
    cal.set_defaults(func=cmd_calibrate)

    ds = sub.add_parser("dataset", help="build an IL dataset")
    ds.add_argument("--out", default=None)
    ds.add_argument("--episodes", default=None)
    ds.add_argument("--expert-episodes", type=int, default=16)
    ds.add_argument("--seed", type=int, default=0)
    ds.set_defaults(func=cmd_dataset)

    il = sub.add_parser("train-il", help="behaviour cloning")
    il.add_argument("--dataset", required=True)
    il.add_argument("--out", required=True)
    il.add_argument("--resume", default=None)
    il.add_argument("--epochs", type=int, default=5)
    il.add_argument("--batch-size", type=int, default=128)
    il.add_argument("--lr", type=float, default=3e-4)
    il.add_argument("--device", default="cpu")
    il.set_defaults(func=cmd_train_il)

    ppo = sub.add_parser("train-ppo", help="self-play PPO")
    ppo.add_argument("--out", required=True)
    ppo.add_argument("--resume", default=None)
    ppo.add_argument("--updates", type=int, default=100)
    ppo.add_argument("--matches", type=int, default=32)
    ppo.add_argument("--epochs", type=int, default=4)
    ppo.add_argument("--device", default="auto")
    ppo.add_argument("--deck", default=None)
    ppo.add_argument("--opponent-pool", default="same-deck")
    ppo.add_argument("--catalog-root", default=str(DATA_DIR / "catalog"))
    ppo.add_argument("--eval-every", type=int, default=20)
    ppo.add_argument("--eval-matches", type=int, default=40)
    ppo.set_defaults(func=cmd_train_ppo)

    ev = sub.add_parser("eval", help="evaluate a checkpoint or the greedy baseline")
    ev.add_argument("--checkpoint", default=None)
    ev.add_argument("--opponent", choices=["greedy", "random"], default="greedy")
    ev.add_argument("--matches", type=int, default=100)
    ev.add_argument("--seed", type=int, default=0)
    ev.add_argument("--device", default="cpu")
    ev.set_defaults(func=cmd_eval)

    live = sub.add_parser("live", help="run the live client agent")
    live.add_argument("--mode", choices=["shadow", "assist", "semi", "auto"], default="shadow")
    live.add_argument("--checkpoint", default=None)
    live.add_argument("--root", default=None)
    live.add_argument("--layout", default=None)
    live.add_argument("--duration", type=float, default=None)
    live.add_argument("--max-steps", type=int, default=200)
    live.add_argument("--live", action="store_true", help="actually send mouse input")
    live.set_defaults(func=cmd_live)

    lc = sub.add_parser("live-calibrate", help="verify SNAP window + layout file")
    lc.add_argument("--layout", default=None)
    lc.set_defaults(func=cmd_live_calibrate)

    catalog_sync = sub.add_parser(
        "catalog-sync", help="sync the latest complete card catalogue"
    )
    catalog_sync.add_argument("--root", default=str(DATA_DIR / "catalog"))
    catalog_sync.add_argument(
        "--source", choices=["snapcomplete", "untapped"], default="snapcomplete"
    )
    catalog_sync.set_defaults(func=cmd_catalog_sync)

    catalog_audit = sub.add_parser(
        "catalog-audit", help="report compiled Ranked catalogue coverage"
    )
    catalog_audit.add_argument("--root", default=str(DATA_DIR / "catalog"))
    catalog_audit.add_argument("--unresolved-limit", type=int, default=20)
    catalog_audit.set_defaults(func=cmd_catalog_audit)

    deck_select = sub.add_parser(
        "deck-select", help="select the fixed SnapComplete Ranked deck"
    )
    deck_select.add_argument("--out", default=str(RUNS_DIR / "fixed-deck.json"))
    deck_select.add_argument("--mode", default="ranked-infinite")
    deck_select.add_argument("--period", default="week")
    deck_select.add_argument("--min-games", type=int, default=250)
    deck_select.set_defaults(func=cmd_deck_select)

    agent_run = sub.add_parser(
        "agent-run", help="run the continuous fixed-deck ladder agent"
    )
    agent_run.add_argument("--config", required=True)
    agent_run.add_argument("--root", default=None)
    agent_run.add_argument("--catalog-root", default=str(DATA_DIR / "catalog"))
    agent_run.add_argument("--model", default=None)
    agent_run.add_argument("--max-matches", type=int, default=1)
    agent_run.add_argument("--cooldown", type=float, default=20.0)
    agent_run.add_argument("--live", action="store_true")
    agent_run.set_defaults(func=cmd_agent_run)

    sp = sub.add_parser("selfplay", help="scripted baseline match-up")
    sp.add_argument("--matches", type=int, default=50)
    sp.add_argument("--agent0", choices=["greedy", "random"], default="greedy")
    sp.add_argument("--agent1", choices=["greedy", "random"], default="random")
    sp.add_argument("--seed", type=int, default=0)
    sp.set_defaults(func=cmd_selfplay)

    bench = sub.add_parser("benchmark", help="multiprocess self-play throughput")
    bench.add_argument("--matches", type=int, default=1000)
    bench.add_argument("--workers", type=int, default=8)
    bench.add_argument("--agent0", choices=["greedy", "random"], default="greedy")
    bench.add_argument("--agent1", choices=["greedy", "random"], default="random")
    bench.add_argument("--seed", type=int, default=0)
    bench.set_defaults(func=cmd_benchmark)

    conf = sub.add_parser("conformance", help="replay recorded matches through the engine")
    conf.add_argument("episodes", nargs="?", default=str(EPISODE_DIR))
    conf.add_argument("--seed", type=int, default=0)
    conf.add_argument("--verbose", action="store_true")
    conf.set_defaults(func=cmd_conformance)

    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
