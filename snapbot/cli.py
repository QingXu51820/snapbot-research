"""Command line entry points: ``snapbot <command>``."""

from __future__ import annotations

import argparse
import hashlib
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
        from snapbot.ml.gate import behavior_test_blockers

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
        blockers.extend(behavior_test_blockers(snapshot))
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
    from snapbot.cards import Registry
    from snapbot.ml.gate import behavior_test_blockers, runtime_execution_blockers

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
    registry = Registry.from_snapshot(snapshot)
    runtime_entities = len(registry.cards) + len(registry.locations)
    blockers.extend(runtime_execution_blockers(snapshot, registry=registry))
    blockers.extend(behavior_test_blockers(snapshot))
    report = {
        "version": snapshot.version,
        "source": manifest.get("source"),
        "entities": len(entities),
        "compiled": sum(1 for entity in entities if entity.get("effects")),
        "parsed": sum(1 for entity in entities if entity.get("parsed_effect")),
        "tested": sum(1 for entity in entities if entity.get("test_refs")),
        "runtime_entities": runtime_entities,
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
    from snapbot.agent.config import DeckConfig
    from snapbot.agents import ComboAgent, GreedyAgent
    from snapbot.catalog import CatalogStore
    from snapbot.live.deck_strategy import DeckStrategy
    from snapbot.meta.snapcomplete import SnapCompleteMetaClient
    from snapbot.ml.decks import (
        build_generalist_deck_pool,
        executable_cards,
    )
    from snapbot.ml.gate import training_blockers
    from snapbot.knowledge.active_locations import active_location_ids

    registry = default_registry()
    deck0 = None
    deck1 = None
    generalist_pool = None
    training_locations = None
    if args.generalist and (
        args.deck
        or args.opponent_deck
        or args.strategy
    ):
        print(
            "--generalist cannot be combined with fixed-deck arguments",
            file=sys.stderr,
        )
        return 2
    if args.generalist:
        snapshot = CatalogStore(Path(args.catalog_root)).load_current()
        if snapshot is None:
            print("no active SnapComplete catalogue snapshot", file=sys.stderr)
            return 2
        registry = registry.from_snapshot(snapshot)
        blockers = training_blockers(
            snapshot,
            deck=executable_cards(registry),
        )
        if blockers:
            print(
                "dataset generation is blocked by the SnapComplete Rule gate:\n- "
                + "\n- ".join(blockers[:20]),
                file=sys.stderr,
            )
            return 2
        generalist_pool = build_generalist_deck_pool(
            registry,
            SnapCompleteMetaClient().fetch(),
            seed=args.seed,
        )
        training_locations = active_location_ids(registry)
    if args.deck:
        deck0 = list(DeckConfig.load(Path(args.deck)).card_def_ids)
        snapshot = CatalogStore(Path(args.catalog_root)).load_current()
        blockers = training_blockers(snapshot, deck=deck0)
        if blockers:
            print(
                "dataset generation is blocked by the SnapComplete Rule gate:\n- "
                + "\n- ".join(blockers[:20]),
                file=sys.stderr,
            )
            return 2
        if snapshot is None:
            print("no active SnapComplete catalogue snapshot", file=sys.stderr)
            return 2
        registry = registry.from_snapshot(snapshot)
        training_locations = active_location_ids(registry)
    if args.opponent_deck:
        if deck0 is None:
            print("--opponent-deck requires --deck", file=sys.stderr)
            return 2
        deck1 = list(
            DeckConfig.load(Path(args.opponent_deck)).card_def_ids
        )
        missing = [card for card in deck1 if registry.try_card(card) is None]
        if missing:
            print(
                "opponent deck contains cards not executable by the current "
                "rules engine: "
                + ", ".join(missing),
                file=sys.stderr,
            )
            return 2
    expert_agent = GreedyAgent(
        registry=registry,
        allocation_weight=(
            1.0 if getattr(args, "allocation_teacher", False) else 0.0
        ),
    )
    if args.strategy:
        if deck0 is None:
            print("--strategy requires --deck", file=sys.stderr)
            return 2
        expert_agent = ComboAgent(
            DeckStrategy.load(Path(args.strategy)),
            registry=registry,
        )
    samples: list[dict] = []
    if args.generalist and args.expert_episodes:
        for index in range(args.expert_episodes):
            deck = list(
                generalist_pool.training_decks[
                    index % len(generalist_pool.training_decks)
                ]
            )
            opponent = list(
                generalist_pool.training_decks[
                    (index * 7 + 3)
                    % len(generalist_pool.training_decks)
                ]
            )
            samples.extend(
                expert_rollout_samples(
                    expert_agent,
                    episodes=1,
                    seed=args.seed + index * 100_000,
                    registry=registry,
                    deck0=deck,
                    deck1=opponent,
                    record_both_seats=args.record_both_seats,
                    location_pool=training_locations,
                )
            )
    elif args.expert_episodes:
        samples.extend(
            expert_rollout_samples(
                expert_agent,
                episodes=args.expert_episodes,
                seed=args.seed,
                registry=registry,
                deck0=deck0,
                deck1=deck1,
                record_both_seats=args.record_both_seats,
                location_pool=training_locations,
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
    if generalist_pool is not None:
        print(json.dumps(generalist_pool.manifest(), indent=2))
    return 0


def cmd_train_il(args: argparse.Namespace) -> int:
    from snapbot.agent.config import DeckConfig
    from snapbot.catalog import CatalogStore
    from snapbot.ml.il import ILConfig, train_il
    from snapbot.ml.gate import training_blockers
    from snapbot.ml.decks import executable_cards
    from snapbot.ml.model import resolve_device
    from snapbot.ml.run_layout import prepare_training_run_dir
    from snapbot.ml.tensorizer import CardVocab

    dataset = SampleSet.load(Path(args.dataset))
    registry = default_registry()
    if args.generalist and args.deck:
        print(
            "--generalist cannot be combined with --deck",
            file=sys.stderr,
        )
        return 2
    if args.generalist:
        snapshot = CatalogStore(Path(args.catalog_root)).load_current()
        if snapshot is None:
            print("no active SnapComplete catalogue snapshot", file=sys.stderr)
            return 2
        registry = registry.from_snapshot(snapshot)
        blockers = training_blockers(
            snapshot,
            deck=executable_cards(registry),
        )
        if blockers:
            print(
                "behaviour cloning is blocked by the SnapComplete Rule gate:\n- "
                + "\n- ".join(blockers[:20]),
                file=sys.stderr,
            )
            return 2
    if args.deck:
        deck = list(DeckConfig.load(Path(args.deck)).card_def_ids)
        snapshot = CatalogStore(Path(args.catalog_root)).load_current()
        blockers = training_blockers(snapshot, deck=deck)
        if blockers:
            print(
                "behaviour cloning is blocked by the SnapComplete Rule gate:\n- "
                + "\n- ".join(blockers[:20]),
                file=sys.stderr,
            )
            return 2
        if snapshot is None:
            print("no active SnapComplete catalogue snapshot", file=sys.stderr)
            return 2
        registry = registry.from_snapshot(snapshot)
    vocab = CardVocab(registry)
    config = ILConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=resolve_device(args.device),
        d_model=args.d_model,
        layers=args.layers,
        heads=args.heads,
        block_snap=args.block_snap,
    )
    resume = Path(args.resume) if args.resume else None
    try:
        output_dir = prepare_training_run_dir(
            Path(args.out),
            command="train-il",
            resume=resume,
        )
    except OSError as error:
        print(str(error), file=sys.stderr)
        return 2
    result = train_il(
        dataset,
        vocab_size=len(vocab),
        vocab=vocab,
        config=config,
        output_dir=output_dir,
        resume=resume,
    )
    print(json.dumps({k: v for k, v in result.items() if k != "history"}, indent=2))
    return 0


def cmd_train_ppo(args: argparse.Namespace) -> int:
    from snapbot.agent.config import DeckConfig
    from snapbot.agents import ComboAgent, GreedyAgent
    from snapbot.catalog import CatalogStore
    from snapbot.live.deck_strategy import DeckStrategy
    from snapbot.meta.snapcomplete import (
        SnapCompleteMetaClient,
        load_saved_opponent_decks,
        train_test_split,
    )
    from snapbot.ml.decks import (
        build_generalist_deck_pool,
        executable_cards,
    )
    from snapbot.ml.gate import training_blockers
    from snapbot.ml.league import LeagueConfig
    from snapbot.ml.ppo import (
        PPOConfig,
        evaluation_seed_blockers,
        train_ppo,
    )
    from snapbot.ml.run_layout import prepare_training_run_dir
    from snapbot.ml.evaluation_splits import resolve_exam_seeds
    from snapbot.ml.promotion import load_production_floor
    from snapbot.knowledge.active_locations import active_location_ids

    training_profile = None
    if args.training_profile:
        from snapbot.ml.training_profiles import (
            apply_training_profile,
            load_training_profile,
            profile_requirement_blockers,
        )

        training_profile = load_training_profile(args.training_profile)
        explicit_overrides = {
            token
            for token in sys.argv[1:]
            if token.startswith("--")
        }
        apply_training_profile(
            args,
            training_profile,
            explicit_overrides=explicit_overrides,
        )

    if args.fresh_init and args.resume:
        print(
            "--fresh-init cannot be combined with --resume",
            file=sys.stderr,
        )
        return 2
    if (
        args.snap_retreat_only
        and args.curriculum_stage != "cube"
    ):
        print(
            "Snap/retreat training requires --curriculum-stage cube",
            file=sys.stderr,
        )
        return 2
    if (
        args.curriculum_stage == "cube"
        and args.curriculum_cube_weight is not None
        and args.curriculum_cube_weight <= 0
    ):
        print(
            "cube training requires --curriculum-cube-weight > 0",
            file=sys.stderr,
        )
        return 2
    if (
        args.experiment_budget == "evidence"
        and args.min_training_samples <= 0
    ):
        print(
            "--min-training-samples must be positive for evidence runs",
            file=sys.stderr,
        )
        return 2
    if args.generalist and any(
        (
            args.deck,
            args.deck_strategy,
            args.opponent_strategy,
            args.opponent_deck,
        )
    ):
        print(
            "--generalist owns its deck pool and cannot be combined with "
            "fixed-deck or strategy arguments",
            file=sys.stderr,
        )
        return 2
    if args.generalist and args.training_opponent != "league":
        print(
            "--generalist requires league self-play opponents",
            file=sys.stderr,
        )
        return 2
    if args.resume:
        import torch

        payload = torch.load(
            Path(args.resume),
            map_location="cpu",
            weights_only=False,
        )
        prior_stage_value = (
            (payload.get("config") or {})
            .get("curriculum", {})
            .get("stage", "")
        )
        prior_stage = str(
            getattr(prior_stage_value, "value", prior_stage_value)
        )
        if prior_stage != args.curriculum_stage:
            expected = {
                "allocation": "power",
                "cube": "allocation",
            }.get(args.curriculum_stage)
            gate = payload.get("last_stage_gate") or {}
            if (
                expected is None
                or gate.get("stage") != expected
                or gate.get("advance") is not True
            ):
                print(
                    f"cannot enter {args.curriculum_stage}: the resumed "
                    f"checkpoint has not passed the {expected or 'previous'} "
                    "stage gate",
                    file=sys.stderr,
                )
                return 2
    registry = default_registry()
    if not 0.0 <= args.exploration <= 1.0:
        print("--exploration must be between 0 and 1", file=sys.stderr)
        return 2
    if args.lr <= 0 or args.min_lr <= 0 or args.min_lr > args.lr:
        print(
            "--lr and --min-lr must be positive and min-lr <= lr",
            file=sys.stderr,
        )
        return 2
    if not 0.0 < args.lr_decay <= 1.0:
        print("--lr-decay must be in (0, 1]", file=sys.stderr)
        return 2
    if args.experiment_budget == "evidence":
        if args.opponent_deck:
            print(
                "evidence runs require league opponents; "
                "--opponent-deck forces latest-only self-play",
                file=sys.stderr,
            )
            return 2
        if args.training_opponent != "league":
            print(
                "evidence runs require league opponents",
                file=sys.stderr,
            )
            return 2
        if not args.opponent_library:
            print(
                "evidence runs require --opponent-library",
                file=sys.stderr,
            )
            return 2
    fixed_deck = None
    training_decks = None
    training_deck_weights = None
    evaluation_decks = None
    deck_pool_manifest = None
    strategy = None
    opponent_strategy = None
    catalog_version = None
    training_locations = None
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
        catalog_version = getattr(snapshot, "version", None)
        registry = registry.from_snapshot(snapshot)
        training_locations = active_location_ids(registry)
        if args.deck_strategy:
            strategy = DeckStrategy.load(Path(args.deck_strategy))
            if (
                strategy.deck_id is not None
                and strategy.deck_id != (
                    deck_config.model_id or Path(args.deck).stem
                )
            ):
                print(
                    "training strategy does not match the deck model",
                    file=sys.stderr,
                )
                return 2
    elif args.generalist:
        catalog_store = CatalogStore(Path(args.catalog_root))
        snapshot = catalog_store.load_current()
        if snapshot is None or snapshot.compiled_manifest is None:
            snapshot = catalog_store.load_candidate() or snapshot
        if snapshot is None:
            print(
                "generalist training requires an active catalogue snapshot",
                file=sys.stderr,
            )
            return 2
        registry = registry.from_snapshot(snapshot)
        training_locations = active_location_ids(registry)
        deckable_cards = executable_cards(registry)
        blockers = training_blockers(
            snapshot,
            deck=deckable_cards,
        )
        if blockers:
            print(
                "training is blocked by the SnapComplete Rule gate:\n- "
                + "\n- ".join(blockers[:20]),
                file=sys.stderr,
            )
            return 2
        catalog_version = getattr(snapshot, "version", None)
        meta_decks = SnapCompleteMetaClient().fetch()
        deck_pool = build_generalist_deck_pool(
            registry,
            meta_decks,
            seed=0,
        )
        deck_pool_manifest = deck_pool.manifest()
        if (
            deck_pool_manifest["training_card_coverage"]
            != deck_pool_manifest["deckable_cards"]
        ):
            print(
                "generalist deck pool does not cover every executable card",
                file=sys.stderr,
            )
            return 2
        fixed_deck = list(deck_pool.training_decks[0])
        training_decks = [
            list(candidate) for candidate in deck_pool.training_decks
        ]
        training_deck_weights = list(deck_pool.training_weights)
        opponent_decks = [
            list(candidate) for candidate in deck_pool.training_decks
        ]
        evaluation_decks = [
            list(candidate) for candidate in deck_pool.evaluation_decks
        ]
    if args.training_locations:
        requested_locations = tuple(
            value.strip()
            for value in args.training_locations.split(",")
            if value.strip()
        )
        active_locations = active_location_ids(registry)
        invalid_locations = sorted(
            set(requested_locations) - set(active_locations)
        )
        if not requested_locations or invalid_locations:
            print(
                "training locations must be a non-empty subset of the "
                "active location pool"
                + (
                    ": " + ", ".join(invalid_locations)
                    if invalid_locations
                    else ""
                ),
                file=sys.stderr,
            )
            return 2
        training_locations = tuple(sorted(set(requested_locations)))
    if args.opponent_strategy:
        opponent_strategy = DeckStrategy.load(Path(args.opponent_strategy))
    opponent_decks = None
    opponent_agents = None
    if args.opponent_limit < 0:
        print("--opponent-limit must be zero or positive", file=sys.stderr)
        return 2
    if args.generalist:
        pass
    elif args.opponent_deck:
        opponent_config = DeckConfig.load(Path(args.opponent_deck))
        opponent_decks = [list(opponent_config.card_def_ids)]
    elif args.opponent_decks_json:
        cached_decks = [
            deck
            for deck in load_saved_opponent_decks(
                Path(args.opponent_decks_json)
            )
            if all(registry.try_card(card) is not None for card in deck)
        ]
        if args.opponent_limit:
            cached_decks = cached_decks[: args.opponent_limit]
        if not cached_decks:
            print(
                "no executable cached opponent deck is available",
                file=sys.stderr,
            )
            return 2
        opponent_decks = [list(deck) for deck in cached_decks]
    elif args.opponent_pool == "snapcomplete-meta":
        meta_decks = SnapCompleteMetaClient().fetch(
            period=args.meta_period,
            min_games=args.meta_min_games,
        )
        train_decks, _heldout = train_test_split(meta_decks, seed=0)
        train_decks = sorted(
            train_decks,
            key=lambda deck: (
                deck.matches,
                deck.players,
                deck.win_rate,
                deck.cube_rate,
                deck.key,
            ),
            reverse=True,
        )
        train_decks = [
            deck
            for deck in train_decks
            if len(deck.def_ids) == 12
            and len(set(deck.def_ids)) == 12
            and all(registry.try_card(card) is not None for card in deck.def_ids)
        ]
        if args.opponent_limit:
            train_decks = train_decks[: args.opponent_limit]
        if not train_decks:
            print(
                "no executable SnapComplete meta deck is available for "
                "the active catalogue",
                file=sys.stderr,
            )
            return 2
        opponent_decks = [list(deck.def_ids) for deck in train_decks]

    requested_decks = [
        ("fixed deck", fixed_deck),
        *(
            [("training pool", cards) for cards in training_decks]
            if training_decks
            else []
        ),
        *(
            [("evaluation pool", cards) for cards in evaluation_decks]
            if evaluation_decks
            else []
        ),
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
    try:
        league = (
            LeagueConfig(
                latest_weight=1.0,
                history_weight=0.0,
                calibrated_weight=0.0,
                history_size=0,
            )
            if args.opponent_deck
            else LeagueConfig(
                latest_weight=args.opponent_self_weight,
                history_weight=args.opponent_history_weight,
                calibrated_weight=args.opponent_calibrated_weight,
                history_size=args.opponent_history_size,
            )
        )
    except ValueError as error:
        print(str(error), file=sys.stderr)
        return 2
    if (
        args.experiment_budget == "evidence"
        and (league.history_weight <= 0 or league.history_size < 1)
    ):
        print(
            "evidence runs require --opponent-history-weight > 0 "
            "and history capacity",
            file=sys.stderr,
        )
        return 2
    if args.training_opponent != "league":
        expert_strategy = opponent_strategy or strategy
        if expert_strategy is None:
            print(
                "--training-opponent requires --opponent-strategy or --deck-strategy",
                file=sys.stderr,
            )
            return 2
        combo = ComboAgent(expert_strategy, registry=registry)
        opponent_agents = {
            "greedy": [GreedyAgent(registry=registry)],
            "combo": [combo],
            "greedy-combo": [GreedyAgent(registry=registry), combo],
        }[args.training_opponent]
    baseline = {}
    if args.curriculum_baseline:
        baseline = json.loads(
            Path(args.curriculum_baseline).read_text(encoding="utf-8")
        )
    baseline_source = dict(baseline.get("strategy_metrics") or {})
    baseline_source.update(baseline)
    baseline_metrics = {
        str(key): float(value)
        for key, value in baseline_source.items()
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
    }
    production_floor = (
        load_production_floor(Path(args.production_floor))
        if args.production_floor
        else None
    )
    if training_profile is not None:
        profile_blockers = profile_requirement_blockers(
            training_profile,
            production_floor_provided=production_floor is not None,
        )
        if profile_blockers:
            print("; ".join(profile_blockers), file=sys.stderr)
            return 2
    from snapbot.ml.curriculum import (
        CurriculumConfig,
        CurriculumStage,
    )
    from dataclasses import replace as dataclass_replace

    curriculum = CurriculumConfig.for_stage(
        CurriculumStage(args.curriculum_stage)
    )
    default_power_floor = (
        baseline_metrics.get("own_total_power")
        if args.curriculum_stage == "allocation"
        else None
    )
    power_floor = (
        args.curriculum_power_floor
        if args.curriculum_power_floor is not None
        else default_power_floor
    )
    power_floor_weight = (
        args.curriculum_power_floor_weight
        if args.curriculum_power_floor_weight is not None
        else 0.5 if power_floor is not None else 0.0
    )
    weight_overrides = {
        key: value
        for key, value in (
            ("power_weight", args.curriculum_power_weight),
            ("allocation_weight", args.curriculum_allocation_weight),
            ("cube_weight", args.curriculum_cube_weight),
            ("power_floor", power_floor),
            ("power_floor_weight", power_floor_weight),
            ("auxiliary_coef", args.auxiliary_coef),
        )
        if value is not None
    }
    if weight_overrides:
        curriculum = dataclass_replace(
            curriculum,
            **weight_overrides,
        )
    validation_seed = (
        args.seed + 1
        if args.validation_seed is None
        else args.validation_seed
    )
    if args.gate_seeds is None:
        promotion_seeds = tuple(
            validation_seed + offset
            for offset in (1, 2, 3, 4)
        )
    else:
        try:
            promotion_seeds = tuple(
                int(value.strip())
                for value in args.gate_seeds.split(",")
                if value.strip()
            )
        except ValueError:
            print("--gate-seeds must be comma-separated integers", file=sys.stderr)
            return 2
        if not promotion_seeds:
            print("--gate-seeds cannot be empty", file=sys.stderr)
            return 2
    if args.exam_seeds is None:
        exam_seeds = resolve_exam_seeds(
            validation_seed=validation_seed,
            promotion_seeds=promotion_seeds,
        )
    else:
        try:
            exam_seeds = tuple(
                int(value.strip())
                for value in args.exam_seeds.split(",")
                if value.strip()
            )
        except ValueError:
            print("--exam-seeds must be comma-separated integers", file=sys.stderr)
            return 2
        if not exam_seeds:
            print("--exam-seeds cannot be empty", file=sys.stderr)
            return 2
    gate_matches = 0 if args.experiment_budget == "smoke" else args.gate_matches
    if gate_matches >= 2:
        seed_blockers = evaluation_seed_blockers(
            validation_seed=validation_seed,
            promotion_seeds=promotion_seeds,
            exam_seeds=exam_seeds,
        )
        if seed_blockers:
            print("; ".join(seed_blockers), file=sys.stderr)
            return 2
    minimum_training_samples = (
        0
        if args.experiment_budget == "smoke"
        else args.min_training_samples
    )

    config = PPOConfig(
        seed=args.seed,
        validation_seed=validation_seed,
        promotion_seeds=promotion_seeds,
        exam_seeds=exam_seeds,
        minimum_training_samples=minimum_training_samples,
        updates=args.updates,
        matches_per_update=args.matches,
        parallel_envs=args.parallel_envs,
        parallel_rollout_workers=args.parallel_rollout_workers,
        epochs=args.epochs,
        minibatch=args.minibatch,
        gamma=args.gamma,
        clip=args.clip,
        max_grad_norm=args.max_grad_norm,
        lam=args.lam,
        entropy_coef=args.entropy_coef,
        target_kl=args.target_kl,
        lr=args.lr,
        min_lr=args.min_lr,
        lr_decay=args.lr_decay,
        reset_learning_rate=args.reset_learning_rate,
        device=args.device,
        opponent_device=args.opponent_device,
        d_model=args.d_model,
        layers=args.layers,
        heads=args.heads,
        eval_every=args.eval_every,
        eval_matches=args.eval_matches,
        snapshot_every=args.snapshot_every,
        screening_every=args.screening_every,
        screening_matches=args.screening_matches,
        screening_top_k=args.screening_top_k,
        screening_final_matches=args.screening_final_matches,
        league=league,
        alternate_decks=bool(args.opponent_deck),
        trace_matches=args.trace_matches,
        min_retreat_turn=args.min_retreat_turn,
        min_snap_turn=args.min_snap_turn,
        allow_end_turn_with_play=args.allow_end_turn_with_play,
        snap_retreat_only=args.snap_retreat_only,
        block_snap=args.block_snap,
        exploration=args.exploration,
        learner_temperature=args.learner_temperature,
        learner_mix=args.learner_mix,
        bc_coef=args.bc_coef,
        bc_batch=args.bc_batch,
        bc_steps_per_update=args.bc_steps_per_update,
        bc_snap_negative_multiplier=(
            args.bc_snap_negative_multiplier
        ),
        bc_retreat_negative_multiplier=(
            args.bc_retreat_negative_multiplier
        ),
        separate_critic=args.separate_critic,
        critic_warmup=args.critic_warmup,
        critic_epochs=args.critic_epochs,
        critic_lr=args.critic_lr,
        critic_device=args.critic_device,
        pfsp_floor=args.pfsp_floor,
        hard_deck_threshold=args.hard_deck_threshold,
        gate_matches=gate_matches,
        gate_min_gain=args.gate_min_gain,
        gate_min_champion_rate=args.gate_min_champion_rate,
        gate_objective=args.gate_objective,
        evaluation_patience=args.evaluation_patience,
        evaluation_patience_start_update=(
            args.evaluation_patience_start_update
        ),
        production_floor=production_floor,
        reset_history=args.reset_history,
        reset_best_score=args.reset_best_score,
        phase_log=args.phase_log,
        profile_evidence_eligible=(
            training_profile.evidence_eligible
            if training_profile is not None
            else None
        ),
        actual_quota_required=(
            training_profile.actual_quota_required
            if training_profile is not None
            else None
        ),
        preview_mode=args.preview_mode,
        simulation_scenarios=max(1, int(args.simulation_scenarios)),
        simulation_seed=int(args.simulation_seed),
        hybrid_margin=args.hybrid_margin,
        long_horizon_coef=args.long_horizon_coef,
        curriculum=curriculum,
        curriculum_baseline=baseline_metrics,
        generalist_base_model=bool(args.generalist),
        training_locations=training_locations,
    )
    bc_dataset = (
        SampleSet.load(Path(args.bc_dataset))
        if args.bc_dataset
        else None
    )
    opponent_library = None
    if args.opponent_library:
        from snapbot.ml.opponent_library import (
            OpponentLibrary,
            opponent_library_evidence_blockers,
        )

        opponent_library = OpponentLibrary.load(
            Path(args.opponent_library)
        )
        if args.experiment_budget == "evidence":
            library_blockers = opponent_library_evidence_blockers(
                opponent_library
            )
            if library_blockers:
                print("; ".join(library_blockers), file=sys.stderr)
                return 2
    metadata = {
        "catalogue_version": catalog_version,
        "deck_path": str(Path(args.deck).resolve()) if args.deck else None,
        "strategy_path": (
            str(Path(args.deck_strategy).resolve())
            if args.deck_strategy
            else None
        ),
        "strategy_sha256": (
            hashlib.sha256(
                Path(args.deck_strategy).read_bytes()
            ).hexdigest()
            if args.deck_strategy and Path(args.deck_strategy).exists()
            else None
        ),
        "bc_dataset": (
            str(Path(args.bc_dataset).resolve())
            if args.bc_dataset
            else None
        ),
        "fresh_init": bool(args.fresh_init),
        "curriculum_stage": args.curriculum_stage,
        "curriculum_weights": {
            "power": curriculum.power_weight,
            "allocation": curriculum.allocation_weight,
            "cube": curriculum.cube_weight,
            "power_floor": curriculum.power_floor,
            "power_floor_weight": curriculum.power_floor_weight,
            "auxiliary_coef": curriculum.auxiliary_coef,
        },
        "curriculum_baseline": baseline_metrics,
        "opponent_deck_count": (
            len(opponent_decks)
            if opponent_decks is not None
            else 1
        ),
        "opponent_weights": {
            "self": league.latest_weight,
            "history": league.history_weight,
            "calibrated": league.calibrated_weight,
        },
        "experiment_budget": args.experiment_budget,
        "minimum_training_samples": minimum_training_samples,
        "training_profile": (
            training_profile.name if training_profile is not None else None
        ),
        "training_profile_evidence_eligible": (
            training_profile.evidence_eligible
            if training_profile is not None
            else None
        ),
        "training_profile_actual_quota_required": (
            training_profile.actual_quota_required
            if training_profile is not None
            else None
        ),
        "validation_seed": validation_seed,
        "promotion_seeds": list(promotion_seeds),
        "exam_seeds": list(exam_seeds),
        "deck_pool": deck_pool_manifest,
        "training_location_pool": (
            list(training_locations) if training_locations else None
        ),
    }
    resume = Path(args.resume) if args.resume else None
    try:
        output_dir = prepare_training_run_dir(
            Path(args.out),
            command="train-ppo",
            resume=resume,
        )
    except OSError as error:
        print(str(error), file=sys.stderr)
        return 2
    try:
        result = train_ppo(
            config=config,
            output_dir=output_dir,
            resume=resume,
            warm_start=(
                Path(args.warm_start) if args.warm_start else None
            ),
            registry=registry,
            deck=fixed_deck,
            training_decks=training_decks,
            training_deck_weights=training_deck_weights,
            opponent_decks=opponent_decks,
            evaluation_decks=evaluation_decks,
            strategy=strategy,
            opponent_agents=opponent_agents,
            bc_dataset=bc_dataset,
            metadata=metadata,
            opponent_library=opponent_library,
        )
    except ValueError as error:
        print(str(error), file=sys.stderr)
        return 2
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
    from snapbot.meta.snapcomplete import SnapCompleteMetaClient, select_ranked_deck

    catalog = SnapCompleteCatalogClient().fetch()
    decks = SnapCompleteMetaClient().fetch(
        mode=args.mode,
        period=args.period,
        min_games=args.min_games,
    )
    selected = select_ranked_deck(
        decks,
        min_games=args.min_games,
        rank=args.rank,
    )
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
        name=(
            f"SnapComplete {args.mode} {args.period}"
            + (f" rank {args.rank}" if args.rank != 1 else "")
        ),
        card_def_ids=selected.def_ids,
        source="snapcomplete",
        snapshot_version=catalog.version,
        mode=args.mode,
        period=args.period,
        min_games=args.min_games,
        matches=selected.matches,
        win_rate=selected.win_rate * 100,
        cube_rate=selected.cube_rate,
        selection_rank=args.rank,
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
    from snapbot.ml.policy_agent import FinalTurnRetreatGuardAgent

    registry = default_registry()
    if args.checkpoint:
        from snapbot.ml.model import SnapPolicy

        agent = PolicyAgent(SnapPolicy.load(Path(args.checkpoint)), registry=registry, device="cpu")
        agent = FinalTurnRetreatGuardAgent(
            agent,
            registry=registry,
            require_visible_retreat_button=False,
        )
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


def cmd_live_control(args: argparse.Namespace) -> int:
    import ctypes

    from snapbot.live.bepinex_backend import (
        BepInExBridgeClient,
        BepInExObservationSource,
    )
    from snapbot.live.control import LIVE_MODES, LiveControlCenter
    from snapbot.live.deck_strategy import DeckStrategy
    from snapbot.live.direct_input import (
        TouchPointerController,
        WindowPointerController,
    )
    from snapbot.live.input import InputConfig
    from snapbot.live.observation import LiveObservationSource, LivePhase
    from snapbot.live.window import find_snap_window, window_rect_or_default
    from snapbot.ml.model import SnapPolicy, resolve_device

    by_key = {mode.key: mode for mode in LIVE_MODES}
    mode_key = args.mode or "ai-test"
    mode = by_key.get(mode_key)
    if mode is None:
        print(f"unknown game mode: {mode_key}", file=sys.stderr)
        return 2

    registry, snapshot = _load_live_catalog(Path(args.catalog_root))
    if snapshot is None:
        print(
            "未找到完整卡牌目录，使用仓库内置规则继续启动；"
            "部分新卡牌或特殊地点可能无法被完整识别。",
            file=sys.stderr,
            flush=True,
        )

    device = resolve_device(args.device)
    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        print(f"checkpoint not found: {checkpoint}", file=sys.stderr)
        return 2
    model = SnapPolicy.load(checkpoint).to(device)
    vocab = _load_model_vocab(checkpoint.parent, registry)
    strategy_path = (
        Path(args.deck_strategy)
        if args.deck_strategy
        else _default_deck_strategy_path(deck_path)
    )
    strategy = (
        DeckStrategy.load(strategy_path)
        if strategy_path.exists()
        else None
    )
    policy = PolicyAgent(
        model,
        registry=registry,
        vocab=vocab,
        device=device,
        deterministic=True,
        name="live-model",
        strategy=strategy,
    )
    policy = _with_final_turn_retreat(
        policy,
        registry=registry,
        strategy=strategy,
        require_visible_retreat_button=args.input == "bepinex",
    )

    pointer = None
    bridge = None
    if args.input == "bepinex":
        bridge = BepInExBridgeClient()
        if not bridge.ping():
            print("SNAP BepInEx bridge is not responding", file=sys.stderr)
            return 2
        source = BepInExObservationSource(bridge, registry=registry)
        window = None
    else:
        info = find_snap_window()
        if info is None:
            print("SNAP window not found; start the game first", file=sys.stderr)
            return 2
        ctypes.windll.user32.ShowWindow(info.hwnd, 9)
        ctypes.windll.user32.SetForegroundWindow(info.hwnd)
        input_config = InputConfig(dry_run=args.dry_run)
        if args.input == "window-messages":
            pointer = WindowPointerController(
                info.hwnd,
                config=input_config,
            )
        else:
            pointer = TouchPointerController(config=input_config)
        source = LiveObservationSource(
            Path(args.root) if args.root else None
        )
        window = window_rect_or_default
    center = LiveControlCenter(
        source=source,
        pointer=pointer,
        bridge=bridge,
        policy=policy,
        registry=registry,
        window=window,
        on_event=lambda event: print(
            json.dumps(event, ensure_ascii=False),
            flush=True,
        ),
    )
    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    sessions: list[dict] = []
    try:
        for match_index in range(args.matches):
            observation = center.start_mode(mode)
            current = source.observe()
            if current is not None and current.phase == LivePhase.MATCH_ENDED:
                break
            result = center.play_until_end(
                observation,
                max_decisions=args.max_decisions,
            )
            sessions.append(result)
            (output_dir / f"match-{match_index + 1:04d}.json").write_text(
                json.dumps(result, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            if not result["ok"]:
                break
    finally:
        close = getattr(pointer, "close", None)
        if close is not None:
            close()
    print(json.dumps(sessions, indent=2, ensure_ascii=False))
    return 0 if sessions and all(item["ok"] for item in sessions) else 2


def _load_live_catalog(catalog_root: Path):
    """Load a full catalogue when present, otherwise use bundled rules."""

    from snapbot.catalog import CatalogStore

    snapshot = CatalogStore(Path(catalog_root)).load_current()
    if snapshot is None:
        return default_registry(), None
    return default_registry().from_snapshot(snapshot), snapshot


def _load_model_vocab(model_dir: Path, registry):
    """Load a checkpoint's frozen vocabulary when the package provides one."""

    from snapbot.ml.tensorizer import CardVocab

    path = Path(model_dir) / "vocab.json"
    if not path.is_file():
        return None
    return CardVocab.from_file(path, registry=registry)


def _build_autoplay_policy(
    model,
    *,
    registry,
    vocab=None,
    strategy,
    device: str,
    policy_manifest: dict,
    online_learning: bool,
):
    if policy_manifest.get("class") == (
        "snapbot.ml.policy_agent.SnapRetreatAgent"
    ):
        from snapbot.ml.policy_agent import SnapRetreatAgent

        return SnapRetreatAgent(
            model,
            registry=registry,
            device=device,
            deterministic=not online_learning,
            block_snap=bool(policy_manifest.get("block_snap", False)),
            min_retreat_turn=int(
                policy_manifest.get("min_retreat_turn", 0)
            ),
            allow_end_turn_with_play=bool(
                policy_manifest.get(
                    "allow_end_turn_with_play",
                    False,
                )
            ),
        )
    if policy_manifest.get("class") == (
        "snapbot.ml.hybrid.ConfidenceHybridAgent"
    ):
        from snapbot.ml.hybrid import ConfidenceHybridAgent

        policy = ConfidenceHybridAgent(
            model,
            registry=registry,
            vocab=vocab,
            strategy=strategy,
            device=device,
            margin=float(policy_manifest.get("model_override_margin", 0.5)),
            plays_only=bool(policy_manifest.get("plays_only", False)),
            card_only=bool(policy_manifest.get("card_only", False)),
            adjust_model_action=bool(
                policy_manifest.get("adjust_model_action", True)
            ),
            block_snap=bool(policy_manifest.get("block_snap", False)),
        )
        allocation_guard = policy_manifest.get("allocation_guard")
        if allocation_guard:
            from snapbot.ml.policy_agent import AllocationGuardAgent

            guard_config = (
                allocation_guard
                if isinstance(allocation_guard, dict)
                else {}
            )
            policy = AllocationGuardAgent(
                policy,
                registry=registry,
                min_turn=int(guard_config.get("min_turn", 0)),
                overkill_threshold=float(
                    guard_config.get("overkill_threshold", 28.0)
                ),
                max_second_lane_loss=float(
                    guard_config.get("max_second_lane_loss", 1.0)
                ),
                overkill_penalty=float(
                    guard_config.get("overkill_penalty", 0.8)
                ),
                power_bonus=float(guard_config.get("power_bonus", 0.1)),
            )
        retreat_guard = policy_manifest.get("retreat_guard")
        if retreat_guard:
            from snapbot.ml.policy_agent import RetreatGuardAgent

            guard_config = (
                retreat_guard if isinstance(retreat_guard, dict) else {}
            )
            policy = RetreatGuardAgent(policy, **guard_config)
        growth_aware = policy_manifest.get("growth_aware")
        if growth_aware and strategy is not None:
            from snapbot.ml.policy_agent import GrowthAwareAgent

            growth_config = (
                growth_aware if isinstance(growth_aware, dict) else {}
            )
            policy = GrowthAwareAgent(
                policy,
                model,
                registry=registry,
                vocab=vocab,
                strategy=strategy,
                device=device,
                **growth_config,
            )
        return _with_final_turn_retreat(
            policy,
            registry=registry,
            strategy=strategy,
        )
    return _with_final_turn_retreat(
        PolicyAgent(
            model,
            registry=registry,
            vocab=vocab,
            device=device,
            deterministic=not online_learning,
            name="autoplay-model",
            strategy=strategy,
        ),
        registry=registry,
        strategy=strategy,
    )


def _with_final_turn_retreat(
    policy,
    *,
    registry,
    strategy,
    require_visible_retreat_button: bool = True,
):
    from snapbot.ml.policy_agent import FinalTurnRetreatGuardAgent

    return FinalTurnRetreatGuardAgent(
        policy,
        registry=registry,
        strategy=strategy,
        require_visible_retreat_button=require_visible_retreat_button,
    )


def _load_task_binding_policy(
    binding,
    *,
    registry,
    device: str,
):
    from snapbot.agent.config import DeckConfig
    from snapbot.live.deck_strategy import DeckStrategy
    from snapbot.ml.gate import model_usability_blockers
    from snapbot.ml.model import SnapPolicy

    deck_path = Path(binding.deck_path)
    model_dir = RUNS_DIR / "models" / binding.model_id
    checkpoint = (
        Path(binding.checkpoint_path)
        if binding.checkpoint_path
        else model_dir / "latest.pt"
    )
    if not deck_path.exists():
        raise FileNotFoundError(f"task deck not found: {deck_path}")
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"task checkpoint not found: {checkpoint}"
        )
    deck = DeckConfig.load(deck_path)
    if (
        len(deck.card_def_ids) != 12
        or len(set(deck.card_def_ids)) != 12
        or any(
            registry.try_card(card) is None
            for card in deck.card_def_ids
        )
    ):
        raise ValueError(
            f"task deck is not a valid executable 12-card deck: {deck_path}"
        )
    manifest_path = model_dir / "model.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {}
    )
    blockers = model_usability_blockers(manifest)
    if blockers:
        raise ValueError(
            f"task model {binding.model_id!r} is not usable: "
            + "; ".join(blockers)
        )
    strategy_path = (
        Path(binding.strategy_path)
        if binding.strategy_path
        else _default_deck_strategy_path(deck_path)
    )
    strategy = (
        DeckStrategy.load(strategy_path)
        if strategy_path is not None and strategy_path.exists()
        else None
    )
    strategy_model_id = (
        manifest.get("strategy_id")
        if isinstance(manifest, dict)
        else None
    ) or binding.model_id
    is_generalist = bool(
        isinstance(manifest, dict)
        and (
            (manifest.get("policy") or {}).get("generalist")
            or manifest.get("generalist")
        )
    )
    if (
        strategy is not None
        and not is_generalist
        and strategy.deck_id not in {
            None,
            binding.model_id,
            strategy_model_id,
        }
    ):
        raise ValueError(
            f"task strategy {binding.strategy_id!r} does not match "
            f"model {binding.model_id!r}"
        )
    model = SnapPolicy.load(checkpoint).to(device)
    vocab = _load_model_vocab(model_dir, registry)
    return _build_autoplay_policy(
        model,
        registry=registry,
        vocab=vocab,
        strategy=strategy,
        device=device,
        policy_manifest=(
            manifest.get("policy", {})
            if isinstance(manifest, dict)
            else {}
        ),
        online_learning=False,
    )


def cmd_shadow_promote(args: argparse.Namespace) -> int:
    from snapbot.live.shadow_gate import (
        _signed_cubes,
        build_promotion_manifest,
    )

    def load_json(path: Path) -> dict:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"{path} must contain a JSON object")
        return payload

    shadow = load_json(Path(args.shadow_gate))
    production = load_json(Path(args.production_floor))
    exam = load_json(Path(args.exam_result))
    shadow_passed = bool(shadow.get("passed", False))
    shadow_blockers = tuple(str(item) for item in shadow.get("blockers", ()))
    if not shadow_passed and shadow_blockers == (
        "paired deterministic exam outcomes are missing",
    ):
        live_outcomes = shadow.get("outcomes") or ()
        paired = exam.get("paired_outcomes") or {}
        consistent = bool(live_outcomes) and all(
            str(row.get("match_index")) in paired
            and _signed_cubes(row.get("winner"), row.get("cubes"))
            == _signed_cubes(
                paired[str(row.get("match_index"))].get("winner"),
                paired[str(row.get("match_index"))].get("cubes"),
            )
            for row in live_outcomes
        )
        shadow_passed = consistent
    production_passed = bool(
        production.get(
            "production_floor_passed",
            production.get("accepted", False),
        )
    )
    exam_passed = bool(
        exam.get(
            "exam_split_passed",
            exam.get("passed", exam.get("accepted", False)),
        )
    )
    previous_champion = Path(args.previous_champion)
    if not previous_champion.is_file():
        raise ValueError(
            f"previous champion archive not found: {previous_champion}"
        )
    previous_hash = hashlib.sha256(
        previous_champion.read_bytes()
    ).hexdigest()
    if args.previous_champion_sha256 != previous_hash:
        raise ValueError(
            "previous champion hash does not match archive checkpoint"
        )
    manifest = build_promotion_manifest(
        policy_class=args.policy_class,
        strategy=None,
        block_snap=bool(args.block_snap),
        production_floor_passed=production_passed,
        exam_split_passed=exam_passed,
        shadow_gate_passed=shadow_passed,
        checkpoint_sha256=args.checkpoint_sha256,
        previous_champion_path=str(previous_champion.resolve()),
        previous_champion_sha256=previous_hash,
    )
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0 if manifest["live_use_allowed"] else 1


def _default_deck_strategy_path(deck_path: Path) -> Path:
    path = Path(deck_path)
    if path.name.lower().endswith(".deck.json"):
        return path.with_name(path.name[: -len(".deck.json")] + ".strategy.json")
    return path.with_suffix("").with_suffix(".strategy.json")


def cmd_autoplay(args: argparse.Namespace) -> int:
    import time

    from snapbot.agent.config import DeckConfig
    from snapbot.live.autoplay import AutoplaySupervisor
    from snapbot.live.bepinex_backend import (
        BepInExBridgeClient,
        BepInExObservationSource,
        BridgeError,
    )
    from snapbot.live.control import LIVE_MODES, LiveControlCenter
    from snapbot.live.clan_bounty_manager import (
        ClanBountyManager,
        load_clan_bounty_config,
    )
    from snapbot.live.clan_bounty_policy import ClanBountyPolicy
    from snapbot.live.deck_strategy import DeckStrategy
    from snapbot.live.rewards import RewardClaimOptions, RewardCollector
    from snapbot.live.host import (
        ensure_bridge_plugin,
        find_snap_executable,
        restart_snap,
        snap_running,
        start_snap,
        stop_snap,
    )
    from snapbot.paths import PROJECT_ROOT
    from snapbot.ml.online import OnlinePPOLearner
    from snapbot.ml.model import SnapPolicy, resolve_device
    from snapbot.ml.gate import model_usability_blockers

    stop_path = RUNS_DIR / "STOP"
    if stop_path.exists():
        print("autoplay cancelled by stop request", flush=True)
        return 0

    mode = next((item for item in LIVE_MODES if item.key == args.mode), None)
    if mode is None:
        print(f"unknown game mode: {args.mode}", file=sys.stderr)
        return 2
    task_config = None
    if args.auto_clan_bounties:
        if (
            mode.key not in {"ranked", "ai-test"}
            and mode.navigation != "conquest"
        ):
            print(
                "automatic clan bounties are supported only in ranked, "
                "trial grounds, and conquest modes",
                file=sys.stderr,
            )
            return 2
        task_config = load_clan_bounty_config(
            Path(args.clan_bounty_config)
        )
        if task_config is None or not task_config.enabled:
            print(
                "clan bounty mode requires an enabled launcher settings file",
                file=sys.stderr,
            )
            return 2

    registry, snapshot = _load_live_catalog(Path(args.catalog_root))
    if snapshot is None:
        print(
            "未找到完整卡牌目录，使用仓库内置规则继续启动；"
            "部分新卡牌或特殊地点可能无法被完整识别。",
            file=sys.stderr,
            flush=True,
        )
    deck_path = Path(args.deck_config)
    deck_config = DeckConfig.load(deck_path)
    model_id = args.model_id or deck_config.model_id or deck_path.stem
    model_dir = RUNS_DIR / "models" / model_id
    manifest_path = model_dir / "model.json"
    manifest = None
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        usability_blockers = model_usability_blockers(manifest)
        if usability_blockers and not args.allow_unvalidated_model:
            print(
                f"model {model_id!r} is not technically usable: "
                f"{'; '.join(usability_blockers)}",
                file=sys.stderr,
            )
            return 2
    online_checkpoint = (
        Path(args.online_checkpoint)
        if args.online_checkpoint
        else model_dir / "online-policy.pt"
    )
    checkpoint = (
        online_checkpoint
        if args.online_learning and online_checkpoint.exists()
        else (
            Path(args.checkpoint)
            if args.checkpoint
            else model_dir / "latest.pt"
        )
    )
    if not checkpoint.exists():
        print(f"checkpoint not found: {checkpoint}", file=sys.stderr)
        return 2

    device = resolve_device(args.device)
    model = SnapPolicy.load(checkpoint).to(device)
    vocab = _load_model_vocab(model_dir, registry)
    policy_manifest = (
        manifest.get("policy", {})
        if isinstance(manifest, dict)
        else {}
    )
    strategy_path = (
        Path(args.deck_strategy)
        if args.deck_strategy
        else RUNS_DIR / "current-deck.strategy.json"
    )
    strategy = (
        DeckStrategy.load(strategy_path)
        if strategy_path.exists()
        else None
    )
    if not bool(policy_manifest.get("use_deck_strategy", True)):
        strategy = None
        strategy_path = None
    strategy_model_id = (
        manifest.get("strategy_id")
        if isinstance(manifest, dict)
        else None
    ) or model_id
    is_generalist = bool(
        isinstance(manifest, dict)
        and (
            (manifest.get("policy") or {}).get("generalist")
            or manifest.get("generalist")
        )
    )
    if (
        strategy is not None
        and not is_generalist
        and strategy.deck_id not in {None, model_id, strategy_model_id}
    ):
        print(
            "deck strategy does not match the configured model: "
            f"{strategy.deck_id!r} != {strategy_model_id!r}",
            file=sys.stderr,
        )
        return 2
    learner = (
        OnlinePPOLearner(
            model,
            registry=registry,
            checkpoint=online_checkpoint,
            device=device,
            learning_rate=args.online_lr,
            minibatch=args.online_minibatch,
            epochs=args.online_epochs,
            metadata={
                "strategy": str(strategy_path),
                "strategy_sha256": (
                    hashlib.sha256(strategy_path.read_bytes()).hexdigest()
                    if strategy_path.exists()
                    else None
                ),
                "catalog_snapshot": str(
                    getattr(snapshot, "version", "")
                ),
                "deck": str(deck_path),
                "deck_sha256": hashlib.sha256(
                    deck_path.read_bytes()
                ).hexdigest(),
                "model_id": model_id,
            },
        )
        if args.online_learning
        else None
    )
    if policy_manifest.get("class") == (
        "snapbot.ml.hybrid.ConfidenceHybridAgent"
    ):
        if strategy is None:
            print(
                "hybrid autoplay requires --deck-strategy",
                file=sys.stderr,
            )
            return 2
        if args.online_learning:
            print(
                "online learning is not supported with hybrid autoplay",
                file=sys.stderr,
            )
            return 2
    policy = _build_autoplay_policy(
        model,
        registry=registry,
        vocab=vocab,
        strategy=strategy,
        device=device,
        policy_manifest=policy_manifest,
        online_learning=args.online_learning,
    )
    task_policy = None
    task_binding_policies = {}
    if task_config is not None:
        task_binding_policies = {"any": policy}
        for category, binding in task_config.bindings.items():
            if (
                binding.model_id == model_id
                and Path(binding.deck_path).resolve()
                == deck_path.resolve()
                and (
                    not binding.checkpoint_path
                    or Path(binding.checkpoint_path).resolve()
                    == checkpoint.resolve()
                )
            ):
                task_binding_policies[category] = policy
                continue
            try:
                task_binding_policies[category] = (
                    _load_task_binding_policy(
                        binding,
                        registry=registry,
                        device=device,
                    )
                )
            except Exception as exc:
                print(
                    f"task deck {category} is unavailable: "
                    f"{type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                return 2
        task_policy = ClanBountyPolicy(
            policy,
            registry=registry,
        )

    from snapbot.agents import ComboAgent
    from snapbot.live.decision_advisor import LiveDecisionAdvisor

    def file_sha256(path: Path | None) -> str | None:
        return (
            hashlib.sha256(path.read_bytes()).hexdigest()
            if path is not None and path.exists()
            else None
        )

    shadow_checkpoint = (
        Path(args.shadow_checkpoint)
        if args.shadow_checkpoint
        else None
    )
    if shadow_checkpoint is not None and not shadow_checkpoint.exists():
        print(
            f"shadow checkpoint not found: {shadow_checkpoint}",
            file=sys.stderr,
        )
        return 2
    shadow_strategy_none = bool(
        getattr(args, "shadow_strategy_none", False)
    )
    if shadow_strategy_none:
        shadow_strategy_path = None
        shadow_strategy = None
    else:
        shadow_strategy_path = (
            Path(args.shadow_strategy)
            if args.shadow_strategy
            else strategy_path
        )
        shadow_strategy = strategy
        if (
            shadow_strategy_path is not None
            and shadow_strategy_path != strategy_path
        ):
            shadow_strategy = (
                DeckStrategy.load(shadow_strategy_path)
                if shadow_strategy_path.exists()
                else None
            )
    shadow_policy = None
    if shadow_checkpoint is not None:
        shadow_model = SnapPolicy.load(shadow_checkpoint).to(device)
        shadow_manifest_path = shadow_checkpoint.with_name("model.json")
        shadow_policy_manifest = (
            json.loads(
                shadow_manifest_path.read_text(encoding="utf-8")
            ).get("policy", {})
            if shadow_manifest_path.is_file()
            else {}
        )
        if shadow_strategy_none and (
            shadow_policy_manifest.get("class")
            != "snapbot.ml.policy_agent.SnapRetreatAgent"
            or not bool(shadow_policy_manifest.get("block_snap", False))
        ):
            print(
                "--shadow-strategy-none requires a SnapRetreatAgent "
                "checkpoint with block_snap=true",
                file=sys.stderr,
            )
            return 2
        shadow_policy = _build_autoplay_policy(
            shadow_model,
            registry=registry,
            vocab=_load_model_vocab(
                shadow_checkpoint.parent,
                registry,
            ),
            strategy=shadow_strategy,
            device=device,
            policy_manifest=shadow_policy_manifest,
            online_learning=False,
        )
    teacher_strategy_path = (
        Path(args.teacher_strategy)
        if args.teacher_strategy
        else strategy_path
    )
    teacher_strategy = strategy
    if (
        teacher_strategy_path is not None
        and teacher_strategy_path != strategy_path
    ):
        teacher_strategy = (
            DeckStrategy.load(teacher_strategy_path)
            if teacher_strategy_path.exists()
            else None
        )
    teacher_policy = (
        ComboAgent(
            teacher_strategy,
            registry=registry,
        )
        if teacher_strategy is not None
        else None
    )
    live_metadata = {
        "model_id": model_id,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_sha256(checkpoint),
        "catalog_snapshot": str(getattr(snapshot, "version", "") or ""),
        "catalog_sha256": getattr(snapshot, "source_hash", None),
        "deck": str(deck_path),
        "deck_sha256": file_sha256(deck_path),
        "strategy": (
            str(strategy_path)
            if strategy_path is not None and strategy_path.exists()
            else None
        ),
        "strategy_sha256": file_sha256(strategy_path),
        "shadow_checkpoint": (
            str(shadow_checkpoint)
            if shadow_checkpoint is not None
            else None
        ),
        "shadow_checkpoint_sha256": file_sha256(shadow_checkpoint),
        "shadow_strategy": (
            str(shadow_strategy_path)
            if shadow_strategy_path is not None
            and shadow_strategy_path.exists()
            else None
        ),
        "shadow_strategy_sha256": file_sha256(shadow_strategy_path),
        "teacher_strategy": (
            str(teacher_strategy_path)
            if teacher_strategy_path is not None
            and teacher_strategy_path.exists()
            else None
        ),
        "teacher_strategy_sha256": file_sha256(teacher_strategy_path),
    }
    decision_advisor = (
        LiveDecisionAdvisor(
            candidate_policy=shadow_policy,
            teacher_policy=teacher_policy,
            executed_name=model_id,
            candidate_name=(
                shadow_checkpoint.stem
                if shadow_checkpoint is not None
                else "shadow-candidate"
            ),
            teacher_name=(
                teacher_strategy_path.stem
                if teacher_strategy_path is not None
                else "allocation-teacher"
            ),
            metadata=live_metadata,
            expected_cards=tuple(deck_config.card_def_ids),
        )
        if shadow_policy is not None or teacher_policy is not None
        else None
    )

    if stop_path.exists():
        print("autoplay cancelled by stop request", flush=True)
        return 0

    snap_exe = find_snap_executable(args.snap_exe)
    game_running = snap_running()
    plugin_changed = ensure_bridge_plugin(
        snap_exe,
        PROJECT_ROOT,
        deploy=not game_running,
    )
    if plugin_changed and game_running:
        probe = BepInExBridgeClient()
        try:
            match_active = bool(probe.inspect().get("controller"))
        except BridgeError:
            match_active = False
        if match_active:
            print(
                "SnapDirectBridge.dll was updated, but SNAP is in an "
                "active match; finish the match and run autoplay again",
                file=sys.stderr,
            )
            return 2
        print(
            "SnapDirectBridge.dll was updated; restarting SNAP "
            "to load the new bridge",
            flush=True,
        )
        stop_snap()
        game_running = False
        ensure_bridge_plugin(snap_exe, PROJECT_ROOT, deploy=True)
    if not game_running and not stop_path.exists():
        start_snap(snap_exe)

    bridge = BepInExBridgeClient()
    if not _wait_for_bridge(bridge, args.bridge_timeout):
        print("SNAP BepInEx bridge did not start", file=sys.stderr)
        return 2

    source = BepInExObservationSource(
        bridge,
        registry=registry,
        deck_def_ids=list(deck_config.card_def_ids),
    )
    reward_options = RewardClaimOptions(
        missions=args.claim_mission_rewards,
        shop=args.claim_shop_rewards,
        token=args.claim_token_rewards,
        gold=args.claim_gold_rewards,
        login_bonus=args.claim_login_rewards,
        card_wishlist=True,
    )
    reward_collector = (
        RewardCollector(
            bridge,
            reward_options,
            stop_file=RUNS_DIR / "STOP",
            pause_file=RUNS_DIR / "PAUSE",
            state_file=RUNS_DIR / "reward-collection-state.json",
            wishlist_file=RUNS_DIR / "launcher-settings.json",
            on_status=lambda message: print(message, flush=True),
        )
        if reward_options.any
        else None
    )
    clan_bounty_manager = None
    if task_config is not None and task_policy is not None:
        category_order = {
            "destroy": 0,
            "discard": 1,
            "move": 2,
            "fill": 3,
        }

        def activate_task_policy(active) -> None:
            task_policy.set_active(active)
            groups: dict[str, list] = {}
            for task in active:
                if task.selection_category in category_order:
                    groups.setdefault(
                        task.selection_category,
                        [],
                    ).append(task)
            category = None
            if groups:
                category = min(
                    groups,
                    key=lambda value: (
                        -len(groups[value]),
                        -sum(
                            task.reward_points
                            for task in groups[value]
                        ),
                        category_order[value],
                    ),
                )
            binding = task_config.binding(category or "any")
            policy_key = binding.category if binding is not None else "any"
            task_policy.set_base_policy(
                task_binding_policies.get(policy_key, policy)
            )

        clan_bounty_manager = ClanBountyManager(
            bridge,
            config=task_config,
            stop_file=RUNS_DIR / "STOP",
            on_status=lambda message: print(message, flush=True),
            on_active_changed=activate_task_policy,
        )
    team_clash_manager = None
    if getattr(mode, "navigation", None) == "team-clash":
        from snapbot.live.team_clash import TeamClashManager

        team_clash_manager = TeamClashManager(
            bridge,
            on_status=lambda message: print(message, flush=True),
        )
    center = LiveControlCenter(
        source=source,
        bridge=bridge,
        policy=task_policy or policy,
        registry=registry,
        decision_advisor=decision_advisor,
        metadata=live_metadata,
        on_decision=learner.record if learner is not None else None,
        on_event=(
            lambda event: print(
                json.dumps(event, ensure_ascii=False),
                flush=True,
            )
            if args.event_log
            else None
        ),
        stop_file=RUNS_DIR / "STOP",
        pause_file=RUNS_DIR / "PAUSE",
        team_clash_manager=team_clash_manager,
    )

    def restart() -> None:
        restart_snap(snap_exe)

    supervisor = AutoplaySupervisor(
        center=center,
        mode=mode,
        source=source,
        bridge=bridge,
        restart_game=restart,
        start_game=lambda: start_snap(snap_exe),
        snap_running=snap_running,
        output_dir=Path(args.out),
        max_decisions=args.max_decisions,
        restart_limit=args.restart_limit,
        allow_game_restart=args.allow_game_restart,
        soft_recovery_limit=args.soft_recovery_limit,
        recovery_cooldown=args.recovery_cooldown,
        stop_file=RUNS_DIR / "STOP",
        pause_file=RUNS_DIR / "PAUSE",
        on_status=lambda message: print(message, flush=True),
        on_match_start=learner.begin_match if learner is not None else None,
        on_match_complete=(
            learner.complete_match if learner is not None else None
        ),
        reward_collector=reward_collector,
        collect_rewards_at_start=not args.skip_startup_reward_check,
        clan_bounty_manager=clan_bounty_manager,
    )
    try:
        result = supervisor.run(max_matches=args.matches)
    except KeyboardInterrupt:
        print("autoplay stopped by user", file=sys.stderr)
        return 130
    result_path = Path(args.out) / "last-result.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(
        json.dumps(result.__dict__, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"autoplay finished: matches={result.matches} "
        f"stopped={result.stopped_reason} summary={result_path}",
        flush=True,
    )
    return 0 if result.stopped_reason in {
        "max_matches",
        "stop_requested",
        "team_clash_missions_complete",
        "team_clash_no_tickets",
    } else 2


def cmd_orchestrate(args: argparse.Namespace) -> int:
    from snapbot.orchestration import PlanError
    from snapbot.orchestration_runtime import orchestrate
    from snapbot.paths import PROJECT_ROOT

    try:
        return orchestrate(
            Path(args.plan),
            project_root=PROJECT_ROOT,
            output_root=Path(args.out),
            claim_mission_rewards=args.claim_mission_rewards,
            claim_shop_rewards=args.claim_shop_rewards,
            claim_token_rewards=args.claim_token_rewards,
            claim_gold_rewards=args.claim_gold_rewards,
            claim_login_rewards=args.claim_login_rewards,
        )
    except PlanError as exc:
        print(f"计划无法运行：{exc}", file=sys.stderr)
        return 2


def cmd_card_lock(args: argparse.Namespace) -> int:
    from snapbot.live.card_shop import (
        CardNameDictionary,
        pin_requested_cards,
    )
    from snapbot.live.bepinex_backend import BepInExBridgeClient

    dictionary = CardNameDictionary.load(Path(args.glossary))
    result = pin_requested_cards(
        BepInExBridgeClient(),
        dictionary,
        args.names,
    )
    print(
        json.dumps(
            {
                "locked": result.locked,
                "already_pinned": result.already_pinned,
                "problems": result.problems,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if result.locked or (
        result.already_pinned and not result.problems
    ) else 2


def cmd_card_search(args: argparse.Namespace) -> int:
    from snapbot.live.bepinex_backend import BepInExBridgeClient
    from snapbot.live.card_shop import CardNameDictionary, catalog_offers

    dictionary = CardNameDictionary.load(Path(args.glossary))
    offers = dictionary.suggestions(catalog_offers(), args.query)
    current_ids = set()
    try:
        current_ids = {
            str(offer.get("card_def_id"))
            for offer in BepInExBridgeClient().card_shop_offers()
            if offer.get("card_def_id")
            and offer.get("art_variant_id") in {"", "None", None}
        }
    except Exception:
        pass
    for offer in offers:
        offer["in_current_shop"] = offer["card_def_id"] in current_ids
    print(
        json.dumps(
            offers,
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def cmd_claim_battlepass(args: argparse.Namespace) -> int:
    from snapbot.live.bepinex_backend import BepInExBridgeClient
    from snapbot.live.rewards import RewardClaimOptions, RewardCollector

    report = RewardCollector(
        BepInExBridgeClient(),
        RewardClaimOptions(battlepass=True),
        stop_file=RUNS_DIR / "STOP",
        pause_file=RUNS_DIR / "PAUSE",
        on_status=lambda message: print(message, flush=True),
    ).collect()
    print("; ".join(event["detail"] for event in report.events))
    return 0 if any(
        event["kind"] == "battlepass"
        and event["status"] in {"claimed", "unavailable"}
        for event in report.events
    ) else 2


def _cmd_daily_reward(args: argparse.Namespace, *, kind: str) -> int:
    import time
    from datetime import datetime

    from snapbot.live.bepinex_backend import BepInExBridgeClient, BridgeError
    from snapbot.live.host import (
        find_snap_executable,
        snap_running,
        start_snap,
    )
    from snapbot.live.rewards import (
        RewardClaimOptions,
        RewardCollector,
        reward_schedule,
    )

    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / "last-result.json"
    stop_file = (
        Path(args.stop_file)
        if args.stop_file
        else output_dir / "STOP"
    )
    bridge = BepInExBridgeClient()
    collector = RewardCollector(
        bridge,
        RewardClaimOptions(**{kind: True}),
        stop_file=stop_file,
        now=lambda: datetime.now().astimezone(),
        on_status=lambda message: print(message, flush=True),
    )
    events: list[dict] = []
    handled_slot: str | None = None
    last_state: tuple[str, str] | None = None

    def record(
        status: str,
        detail: str,
        **extra,
    ) -> None:
        nonlocal last_state
        state = (status, detail)
        if state == last_state:
            return
        last_state = state
        events.append(
            {
                "kind": f"daily_{kind}",
                "status": status,
                "detail": detail,
                "time": datetime.now().astimezone().isoformat(),
                **extra,
            }
        )
        result_path.write_text(
            json.dumps({"events": events}, indent=2, ensure_ascii=False)
            + "\n",
            encoding="utf-8",
        )
        print(f"daily {kind}: {status} ({detail})", flush=True)

    try:
        while True:
            now = datetime.now().astimezone()
            window = reward_schedule(now)
            slot = getattr(window, f"{kind}_slot")
            if slot is None:
                if not args.watch:
                    record(
                        "not_due",
                        "daily refresh has not cleared its five-minute grace",
                    )
                    return 0
                time.sleep(max(1.0, args.poll_seconds))
                continue

            slot_id = slot.isoformat()
            if slot_id == handled_slot:
                if not args.watch:
                    record("already_handled", slot_id, slot=slot_id)
                    return 0
                time.sleep(max(1.0, args.poll_seconds))
                continue

            try:
                bridge.ping()
            except BridgeError:
                if args.start_snap and not snap_running():
                    try:
                        start_snap(find_snap_executable(args.snap_exe))
                        if _wait_for_bridge(bridge, args.bridge_timeout):
                            continue
                    except (OSError, TimeoutError) as exc:
                        record("failed", f"{type(exc).__name__}: {exc}")
                else:
                    record("failed", "SNAP BepInEx bridge unavailable")
                if not args.watch:
                    return 2
                time.sleep(max(1.0, args.poll_seconds))
                continue

            report = collector.collect()
            if report.events:
                events.extend(report.events)
                result_path.write_text(
                    json.dumps(
                        {"events": events},
                        indent=2,
                        ensure_ascii=False,
                    )
                    + "\n",
                    encoding="utf-8",
                )
            terminal = [
                event
                for event in report.events
                if event.get("status") in {"claimed", "unavailable"}
            ]
            stopped = any(
                event.get("status") == "stopped"
                for event in report.events
            )
            if terminal:
                handled_slot = slot_id
            if not args.watch:
                return 0 if terminal else 2
            if stopped:
                return 130
            time.sleep(max(1.0, args.poll_seconds))
    except KeyboardInterrupt:
        record("stopped", "interrupted by user")
        return 130


def cmd_daily_token(args: argparse.Namespace) -> int:
    return _cmd_daily_reward(args, kind="token")


def cmd_daily_gold(args: argparse.Namespace) -> int:
    return _cmd_daily_reward(args, kind="gold")


def cmd_claim_collection(args: argparse.Namespace) -> int:
    from datetime import datetime

    from snapbot.live.bepinex_backend import BepInExBridgeClient
    from snapbot.live.rewards import RewardClaimOptions, RewardCollector

    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / "last-result.json"
    stop_file = (
        Path(args.stop_file)
        if args.stop_file
        else RUNS_DIR / "STOP"
    )
    if stop_file.exists():
        print("collection reward claim cancelled by stop request", flush=True)
        return 130

    bridge = BepInExBridgeClient()
    if not _wait_for_bridge(bridge, args.bridge_timeout):
        print("SNAP BepInEx bridge is unavailable", file=sys.stderr)
        return 2
    collector = RewardCollector(
        bridge,
        RewardClaimOptions(collection=True),
        stop_file=stop_file,
        on_status=lambda message: print(message, flush=True),
    )
    report = collector.collect()
    result = {
        "finished_at": datetime.now().astimezone().isoformat(),
        "events": report.events,
    }
    result_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    if any(event.get("status") == "stopped" for event in report.events):
        return 130
    statuses = {str(event.get("status")) for event in report.events}
    if "failed" in statuses:
        return 2
    print(
        f"collection rewards finished: summary={result_path}",
        flush=True,
    )
    return 0


def cmd_clan_bounties(args: argparse.Namespace) -> int:
    from snapbot.live.clan_bounties import (
        clan_bounty_catalog,
        load_current_clan_bounties,
    )

    try:
        if args.live:
            from snapbot.live.bepinex_backend import (
                BepInExBridgeClient,
                BridgeError,
            )

            try:
                live = BepInExBridgeClient().clan_bounty_state()
                from snapbot.live.clan_bounty_manager import (
                    ClanBountyState,
                )

                live_state = ClanBountyState.from_payload(live)
            except BridgeError as exc:
                print(
                    f"unable to read live clan bounties: {exc}",
                    file=sys.stderr,
                )
                return 2
            records = live_state.to_json()
        elif args.catalog:
            records = [
                item.to_json()
                for item in clan_bounty_catalog()
            ]
        else:
            state_root = (
                Path(args.state_root)
                if args.state_root
                else None
            )
            records = load_current_clan_bounties(state_root)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"unable to read clan bounties: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(records, indent=2, ensure_ascii=False))
        return 0
    if args.live:
        for section in ("offers", "active"):
            for record in records.get(section, []):
                classification = record["classification"]
                print(
                    f"{section} {record['mission_id']} "
                    f"{record['def_id']} "
                    f"[{classification['selection_category']}] "
                    f"points={record['reward_points']} "
                    f"progress={record['current_progress']}/"
                    f"{record['required_progress']} "
                    f"claim={record['can_claim']}"
                )
        return 0

    for record in records:
        if "classification" in record:
            classification = record["classification"]
            def_id = record["def_id"]
        else:
            classification = record
            def_id = record["def_id"]
        print(
            f"{def_id} [{classification['family']}] "
            f"metric={classification['metric']} "
            f"per_match={classification['per_match']} "
            f"requires_win={classification['requires_win']}"
        )
    return 0


def _wait_for_bridge(bridge, timeout: float) -> bool:
    import time

    from snapbot.live.bepinex_backend import BridgeError

    deadline = time.monotonic() + timeout
    while time.monotonic() <= deadline:
        try:
            if bridge.ping():
                return True
        except BridgeError:
            pass
        time.sleep(2.0)
    return False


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
        store.update_compiled_manifest(
            snapshot,
            activate=not snapshot.candidate,
        )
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
    ds.add_argument("--deck", default=None)
    ds.add_argument(
        "--generalist",
        action="store_true",
        help="generate samples across the all-card training deck pool",
    )
    ds.add_argument("--opponent-deck", default=None)
    ds.add_argument("--strategy", default=None)
    ds.add_argument("--record-both-seats", action="store_true")
    ds.add_argument(
        "--allocation-teacher",
        action="store_true",
        help=(
            "prefer less overkill among already-winning lanes "
            "in teacher labels"
        ),
    )
    ds.add_argument("--catalog-root", default=str(DATA_DIR / "catalog"))
    ds.set_defaults(func=cmd_dataset)

    il = sub.add_parser("train-il", help="behaviour cloning")
    il.add_argument("--dataset", required=True)
    il.add_argument("--out", required=True)
    il.add_argument("--resume", default=None)
    il.add_argument("--epochs", type=int, default=5)
    il.add_argument("--batch-size", type=int, default=128)
    il.add_argument("--lr", type=float, default=3e-4)
    il.add_argument("--d-model", type=int, default=128)
    il.add_argument("--layers", type=int, default=4)
    il.add_argument("--heads", type=int, default=4)
    il.add_argument("--device", default="cpu")
    il.add_argument(
        "--block-snap",
        action="store_true",
        help="remove Snap from IL targets and legal masks",
    )
    il.add_argument("--deck", default=None)
    il.add_argument(
        "--generalist",
        action="store_true",
        help="validate the full catalogue and use its complete card vocabulary",
    )
    il.add_argument("--catalog-root", default=str(DATA_DIR / "catalog"))
    il.set_defaults(func=cmd_train_il)

    ppo = sub.add_parser("train-ppo", help="self-play PPO")
    ppo.add_argument("--out", required=True)
    ppo.add_argument("--resume", default=None)
    ppo.add_argument(
        "--warm-start",
        default=None,
        help="load model weights without restoring training state",
    )
    ppo.add_argument(
        "--fresh-init",
        action="store_true",
        help="require a new randomly initialized model with no resumed weights",
    )
    ppo.add_argument(
        "--training-profile",
        choices=["smoke", "pilot", "evidence", "production"],
        default=None,
        help="apply a predefined evidence-scale training budget",
    )
    ppo.add_argument("--updates", type=int, default=100)
    ppo.add_argument("--matches", type=int, default=512)
    ppo.add_argument("--seed", type=int, default=0)
    ppo.add_argument(
        "--validation-seed",
        type=int,
        default=None,
        help="fixed seed used for comparable in-training evaluation",
    )
    ppo.add_argument(
        "--gate-seeds",
        default=None,
        help=(
            "comma-separated unseen seeds for the final promotion panel; "
            "defaults to validation seed + 1,+2,+3"
        ),
    )
    ppo.add_argument(
        "--exam-seeds",
        default=None,
        help=(
            "comma-separated final exam seeds; must differ from validation "
            "and promotion seeds, defaults to the next four free seeds"
        ),
    )
    ppo.add_argument(
        "--experiment-budget",
        choices=["smoke", "evidence"],
        default="evidence",
        help=(
            "evidence runs enforce a minimum learner-decision budget; "
            "smoke disables that check for wiring and failure tests"
        ),
    )
    ppo.add_argument(
        "--min-training-samples",
        type=int,
        default=100_000,
        help="minimum planned learner decisions for an evidence run",
    )
    ppo.add_argument("--parallel-envs", type=int, default=16)
    ppo.add_argument(
        "--parallel-rollout-workers",
        type=int,
        default=4,
        help=(
            "process workers for quota-required rollouts; zero keeps "
            "parallel environments in the training process"
        ),
    )
    ppo.add_argument("--epochs", type=int, default=4)
    ppo.add_argument("--minibatch", type=int, default=128)
    ppo.add_argument("--gamma", type=float, default=1.0)
    ppo.add_argument("--clip", type=float, default=0.2)
    ppo.add_argument("--max-grad-norm", type=float, default=1.0)
    ppo.add_argument("--lam", type=float, default=0.95)
    ppo.add_argument("--entropy-coef", type=float, default=0.01)
    ppo.add_argument("--target-kl", type=float, default=0.03)
    ppo.add_argument("--lr", type=float, default=1e-4)
    ppo.add_argument(
        "--min-lr",
        type=float,
        default=1e-6,
        help="floor for automatic KL-triggered actor learning-rate decay",
    )
    ppo.add_argument(
        "--lr-decay",
        type=float,
        default=0.7,
        help="automatic actor learning-rate multiplier on high KL/clip",
    )
    ppo.add_argument(
        "--reset-learning-rate",
        action="store_true",
        help=(
            "on resume, replace the checkpoint optimizer LR with --lr "
            "instead of preserving the adapted LR"
        ),
    )
    ppo.add_argument("--device", default="auto")
    ppo.add_argument(
        "--opponent-device",
        default=None,
        help="device for frozen/scripted opponent agents; defaults to --device",
    )
    ppo.add_argument("--d-model", type=int, default=128)
    ppo.add_argument("--layers", type=int, default=4)
    ppo.add_argument("--heads", type=int, default=4)
    ppo.add_argument(
        "--preview-mode",
        choices=["legacy", "full_simulation"],
        default="full_simulation",
    )
    ppo.add_argument("--simulation-scenarios", type=int, default=1)
    ppo.add_argument("--simulation-seed", type=int, default=0)
    ppo.add_argument(
        "--generalist",
        action="store_true",
        help=(
            "train across SnapComplete meta decks plus all-card coverage "
            "decks instead of one fixed deck"
        ),
    )
    ppo.add_argument("--deck", default=None)
    ppo.add_argument(
        "--deck-strategy",
        default=None,
        help=(
            "legacy runtime expert override; omit it for pure-model training"
        ),
    )
    ppo.add_argument("--opponent-strategy", default=None)
    opponent = ppo.add_mutually_exclusive_group()
    opponent.add_argument("--opponent-pool", default="same-deck")
    opponent.add_argument("--opponent-deck", default=None)
    opponent.add_argument(
        "--opponent-decks-json",
        default=None,
        help=(
            "load opponent decks from a deck_stats.json report instead of "
            "refreshing the live SnapComplete meta"
        ),
    )
    ppo.add_argument(
        "--opponent-limit",
        type=int,
        default=0,
        help="limit the Ranked meta pool; zero uses the complete executable pool",
    )
    ppo.add_argument(
        "--meta-period",
        default="week",
        help="SnapComplete period for the Ranked meta opponent pool",
    )
    ppo.add_argument(
        "--meta-min-games",
        type=int,
        default=250,
        help="minimum matches for each SnapComplete meta opponent deck",
    )
    ppo.add_argument(
        "--training-opponent",
        choices=["league", "greedy", "combo", "greedy-combo"],
        default="league",
        help="replace league sampling with a fixed simulator opponent pool",
    )
    ppo.add_argument("--opponent-self-weight", type=float, default=0.3)
    ppo.add_argument("--opponent-history-weight", type=float, default=0.3)
    ppo.add_argument("--opponent-history-size", type=int, default=8)
    ppo.add_argument(
        "--opponent-calibrated-weight",
        type=float,
        default=0.4,
    )
    ppo.add_argument(
        "--opponent-library",
        default=None,
        help=(
            "JSON opponent library whose train split defines calibrated "
            "league entries"
        ),
    )
    ppo.add_argument("--catalog-root", default=str(DATA_DIR / "catalog"))
    ppo.add_argument(
        "--training-locations",
        default=None,
        help="comma-separated active location subset for targeted training",
    )
    ppo.add_argument("--eval-every", type=int, default=20)
    ppo.add_argument("--eval-matches", type=int, default=800)
    ppo.add_argument(
        "--snapshot-every",
        type=int,
        default=0,
        help=(
            "optionally save periodic checkpoints every N updates; "
            "zero keeps only best.pt and latest.pt"
        ),
    )
    ppo.add_argument(
        "--screening-every",
        type=int,
        default=20,
        help=(
            "intermediate layered-evaluation cadence; zero disables cheap "
            "screening and candidate retention"
        ),
    )
    ppo.add_argument(
        "--screening-matches",
        type=int,
        default=200,
        help="paired matches per intermediate screening panel",
    )
    ppo.add_argument(
        "--screening-top-k",
        type=int,
        default=4,
        help="number of best intermediate candidates retained",
    )
    ppo.add_argument(
        "--screening-final-matches",
        type=int,
        default=400,
        help="common-panel matches per retained candidate at final audit",
    )
    ppo.add_argument("--trace-matches", action="store_true")
    ppo.add_argument("--min-retreat-turn", type=int, default=0)
    ppo.add_argument("--min-snap-turn", type=int, default=0)
    ppo.add_argument(
        "--allow-end-turn-with-play",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "let the learner deliberately pass even when an affordable legal "
            "play exists"
        ),
    )
    ppo.add_argument(
        "--snap-retreat-only",
        action="store_true",
        help=(
            "train only between the expert continuation action and legal "
            "Snap/retreat choices"
        ),
    )
    ppo.add_argument(
        "--block-snap",
        action="store_true",
        help="temporarily remove Snap from learner and pure-policy choices",
    )
    ppo.add_argument("--exploration", type=float, default=0.0)
    ppo.add_argument("--learner-temperature", type=float, default=1.0)
    ppo.add_argument("--learner-mix", type=float, default=0.0)
    ppo.add_argument("--bc-dataset", default=None)
    ppo.add_argument(
        "--bc-coef",
        type=float,
        default=0.0,
        help=(
            "optional BC auxiliary weight; disabled by default after "
            "the bootstrap phase"
        ),
    )
    ppo.add_argument("--bc-batch", type=int, default=128)
    ppo.add_argument(
        "--bc-steps-per-update",
        type=int,
        default=1,
        help="number of behaviour-cloning batches per PPO update",
    )
    ppo.add_argument(
        "--bc-snap-negative-multiplier",
        type=float,
        default=1.0,
        help=(
            "relative BC weight for expert examples that did not Snap "
            "while Snap was legal"
        ),
    )
    ppo.add_argument(
        "--bc-retreat-negative-multiplier",
        type=float,
        default=1.0,
        help=(
            "relative BC weight for expert examples that did not retreat "
            "while retreat was legal"
        ),
    )
    ppo.add_argument(
        "--separate-critic",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    ppo.add_argument("--critic-warmup", type=int, default=5000)
    ppo.add_argument("--critic-epochs", type=int, default=2)
    ppo.add_argument("--critic-lr", type=float, default=1e-4)
    ppo.add_argument("--critic-device", default="auto")
    ppo.add_argument("--pfsp-floor", type=float, default=0.05)
    ppo.add_argument("--hard-deck-threshold", type=float, default=0.55)
    ppo.add_argument("--gate-matches", type=int, default=1000)
    ppo.add_argument("--gate-min-gain", type=float, default=0.03)
    ppo.add_argument("--gate-min-champion-rate", type=float, default=0.55)
    ppo.add_argument(
        "--gate-objective",
        choices=["cube_ev", "win_rate"],
        default="cube_ev",
        help="primary paired metric used for promotion",
    )
    ppo.add_argument(
        "--evaluation-patience",
        type=int,
        default=5,
        help=(
            "stop after this many consecutive formal gates without a "
            "promotion; zero disables patience early stopping"
        ),
    )
    ppo.add_argument(
        "--evaluation-patience-start-update",
        type=int,
        default=0,
        help=(
            "do not count non-promotions or trigger patience before this "
            "durable update; zero activates patience from the first gate"
        ),
    )
    ppo.add_argument(
        "--production-floor",
        default=None,
        help=(
            "JSON file with absolute candidate_win_rate and "
            "candidate_mean_cubes promotion floors"
        ),
    )
    ppo.add_argument("--hybrid-margin", type=float, default=0.5)
    ppo.add_argument(
        "--curriculum-stage",
        choices=["power", "allocation", "cube"],
        default="cube",
    )
    ppo.add_argument("--curriculum-power-weight", type=float, default=None)
    ppo.add_argument(
        "--curriculum-allocation-weight",
        type=float,
        default=None,
    )
    ppo.add_argument("--curriculum-cube-weight", type=float, default=None)
    ppo.add_argument("--curriculum-power-floor", type=float, default=None)
    ppo.add_argument(
        "--curriculum-power-floor-weight",
        type=float,
        default=None,
    )
    ppo.add_argument("--auxiliary-coef", type=float, default=None)
    ppo.add_argument(
        "--long-horizon-coef",
        type=float,
        default=0.2,
    )
    ppo.add_argument("--curriculum-baseline", default=None)
    ppo.add_argument(
        "--reset-history",
        action="store_true",
        help=(
            "start a new experiment from resumed weights without "
            "inheriting prior episode/history evidence"
        ),
    )
    ppo.add_argument(
        "--reset-best-score",
        action="store_true",
        help=(
            "one-shot on resume: reset the best-evaluation threshold and "
            "score-history floor without resetting model, optimizer or "
            "training history"
        ),
    )
    ppo.add_argument(
        "--phase-log",
        action="store_true",
        help="print rollout and PPO update phase timing to the run log",
    )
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

    lc = sub.add_parser(
        "live-control",
        help="select an AI mode and let the model control SNAP directly",
    )
    lc.add_argument(
        "--mode",
        default="ai-test",
        help="configured game mode key",
    )
    lc.add_argument(
        "--checkpoint",
        default=str(RUNS_DIR / "ppo-fixed-ab-from-il" / "best.pt"),
    )
    lc.add_argument("--device", default="auto")
    lc.add_argument("--deck-strategy", default=None)
    lc.add_argument("--root", default=None)
    lc.add_argument("--catalog-root", default=str(DATA_DIR / "catalog"))
    lc.add_argument(
        "--input",
        choices=["bepinex", "synthetic-touch", "window-messages"],
        default="bepinex",
    )
    lc.add_argument("--matches", type=int, default=1)
    lc.add_argument("--max-decisions", type=int, default=120)
    lc.add_argument("--out", default=str(RUNS_DIR / "live-control"))
    lc.add_argument("--dry-run", action="store_true")
    lc.set_defaults(func=cmd_live_control)

    lc = sub.add_parser("live-calibrate", help="verify SNAP window + layout file")
    lc.add_argument("--layout", default=None)
    lc.set_defaults(func=cmd_live_calibrate)

    autoplay = sub.add_parser(
        "autoplay",
        help="start SNAP and run the direct in-process autoplay loop",
    )
    autoplay.add_argument("--mode", default="ai-test")
    autoplay.add_argument(
        "--deck-config",
        default=str(RUNS_DIR / "current-deck.json"),
    )
    autoplay.add_argument(
        "--model-id",
        default=None,
        help="override the model directory selected by the deck metadata",
    )
    autoplay.add_argument(
        "--checkpoint",
        default=None,
    )
    autoplay.add_argument(
        "--allow-unvalidated-model",
        action="store_true",
        help="allow live play despite failing model usability checks",
    )
    autoplay.add_argument("--device", default="auto")
    autoplay.add_argument("--deck-strategy", default=None)
    autoplay.add_argument(
        "--shadow-checkpoint",
        default=None,
        help="trial candidate evaluated in shadow mode; never controls input",
    )
    shadow_strategy_group = autoplay.add_mutually_exclusive_group()
    shadow_strategy_group.add_argument(
        "--shadow-strategy",
        default=None,
        help="strategy used only by the shadow candidate",
    )
    shadow_strategy_group.add_argument(
        "--shadow-strategy-none",
        action="store_true",
        help="explicit pure shadow candidate with no deck strategy",
    )
    autoplay.add_argument(
        "--teacher-strategy",
        default=None,
        help="strategy expert used to relabel accepted live states",
    )
    autoplay.add_argument("--catalog-root", default=str(DATA_DIR / "catalog"))
    autoplay.add_argument("--snap-exe", default=None)
    autoplay.add_argument("--matches", type=int, default=0)
    autoplay.add_argument(
        "--event-log",
        action="store_true",
        help="print every decision event as JSON",
    )
    autoplay.add_argument("--max-decisions", type=int, default=120)
    autoplay.add_argument("--restart-limit", type=int, default=3)
    autoplay.add_argument(
        "--allow-game-restart",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="allow SNAP restart only after configured soft-recovery attempts fail",
    )
    autoplay.add_argument("--soft-recovery-limit", type=int, default=10)
    autoplay.add_argument("--recovery-cooldown", type=float, default=15.0)
    autoplay.add_argument("--bridge-timeout", type=float, default=180.0)
    autoplay.add_argument("--out", default=str(RUNS_DIR / "autoplay"))
    autoplay.add_argument(
        "--claim-mission-rewards",
        action="store_true",
        help="claim completed mission and weekly milestone rewards after each match",
    )
    autoplay.add_argument(
        "--claim-shop-rewards",
        action="store_true",
        help=(
            "claim free daily Credits after the 3:00, 11:00 or 19:00 "
            "shop refresh"
        ),
    )
    autoplay.add_argument(
        "--claim-token-rewards",
        action="store_true",
        help="claim the free daily token pack after the 3:00 refresh",
    )
    autoplay.add_argument(
        "--claim-gold-rewards",
        action="store_true",
        help="claim free daily gold from the Gold Pass at the 3:00 refresh",
    )
    autoplay.add_argument(
        "--claim-login-rewards",
        action="store_true",
        help="claim an event login reward and close only that event prompt",
    )
    autoplay.add_argument(
        "--skip-startup-reward-check",
        action="store_true",
        help=(
            "do not repeat reward checks before the first match; rewards "
            "are still collected after a completed match"
        ),
    )
    autoplay.add_argument(
        "--auto-clan-bounties",
        action="store_true",
        help=(
            "keep three clan bounty tasks active and prefer task progress "
            "during ranked, trial grounds, or conquest matches"
        ),
    )
    autoplay.add_argument(
        "--clan-bounty-config",
        default=str(RUNS_DIR / "launcher-settings.json"),
        help="launcher-generated clan task and deck binding settings",
    )
    autoplay.add_argument(
        "--online-learning",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    autoplay.add_argument(
        "--online-checkpoint",
        default=None,
    )
    autoplay.add_argument("--online-lr", type=float, default=1e-5)
    autoplay.add_argument("--online-minibatch", type=int, default=128)
    autoplay.add_argument("--online-epochs", type=int, default=1)
    autoplay.set_defaults(func=cmd_autoplay)

    orchestrate = sub.add_parser(
        "orchestrate",
        help="run an ordered autoplay plan one safe match at a time",
    )
    orchestrate.add_argument("--plan", required=True)
    orchestrate.add_argument(
        "--out",
        default=str(RUNS_DIR / "autoplay" / "plans" / "current"),
    )
    orchestrate.add_argument("--claim-mission-rewards", action="store_true")
    orchestrate.add_argument("--claim-shop-rewards", action="store_true")
    orchestrate.add_argument("--claim-token-rewards", action="store_true")
    orchestrate.add_argument("--claim-gold-rewards", action="store_true")
    orchestrate.add_argument("--claim-login-rewards", action="store_true")
    orchestrate.set_defaults(func=cmd_orchestrate)

    card_lock = sub.add_parser(
        "card-lock",
        help="pin Card shop offers matched by English or Chinese card name",
    )
    card_lock.add_argument("--glossary", required=True)
    card_lock.add_argument("--names", nargs="+", required=True)
    card_lock.set_defaults(func=cmd_card_lock)
    card_search = sub.add_parser(
        "card-search",
        help="fuzzy-search currently available base cards by name",
    )
    card_search.add_argument("--glossary", required=True)
    card_search.add_argument("--query", required=True)
    card_search.set_defaults(func=cmd_card_search)
    claim_bp = sub.add_parser(
        "claim-battlepass",
        help="claim all currently available Season Pass caches",
    )
    claim_bp.set_defaults(func=cmd_claim_battlepass)

    shadow_promote = sub.add_parser(
        "shadow-promote",
        help="write a fail-closed promotion manifest from shadow evidence",
    )
    shadow_promote.add_argument("--shadow-gate", required=True)
    shadow_promote.add_argument("--production-floor", required=True)
    shadow_promote.add_argument("--exam-result", required=True)
    shadow_promote.add_argument("--previous-champion", required=True)
    shadow_promote.add_argument(
        "--previous-champion-sha256",
        required=True,
    )
    shadow_promote.add_argument("--checkpoint-sha256", required=True)
    shadow_promote.add_argument(
        "--policy-class",
        default="model_only_no_snap",
    )
    shadow_promote.add_argument(
        "--no-block-snap",
        dest="block_snap",
        action="store_false",
    )
    shadow_promote.set_defaults(block_snap=True)
    shadow_promote.add_argument("--out", required=True)
    shadow_promote.set_defaults(func=cmd_shadow_promote)

    daily_token = sub.add_parser(
        "daily-token",
        help="claim the free daily token pack without starting a match",
    )
    daily_token.add_argument(
        "--watch",
        action="store_true",
        help="keep running and claim once for each daily refresh",
    )
    daily_token.add_argument(
        "--start-snap",
        action="store_true",
        help="start SNAP when the daily claim is due and SNAP is closed",
    )
    daily_token.add_argument("--snap-exe", default=None)
    daily_token.add_argument("--poll-seconds", type=float, default=60.0)
    daily_token.add_argument("--bridge-timeout", type=float, default=180.0)
    daily_token.add_argument("--stop-file", default=None)
    daily_token.add_argument(
        "--out",
        default=str(RUNS_DIR / "daily-token"),
    )
    daily_token.set_defaults(func=cmd_daily_token)

    daily_gold = sub.add_parser(
        "daily-gold",
        help="claim the free daily gold reward without starting a match",
    )
    daily_gold.add_argument(
        "--watch",
        action="store_true",
        help="keep running and claim once for each daily refresh",
    )
    daily_gold.add_argument(
        "--start-snap",
        action="store_true",
        help="start SNAP when the daily claim is due and SNAP is closed",
    )
    daily_gold.add_argument("--snap-exe", default=None)
    daily_gold.add_argument("--poll-seconds", type=float, default=60.0)
    daily_gold.add_argument("--bridge-timeout", type=float, default=180.0)
    daily_gold.add_argument("--stop-file", default=None)
    daily_gold.add_argument(
        "--out",
        default=str(RUNS_DIR / "daily-gold"),
    )
    daily_gold.set_defaults(func=cmd_daily_gold)

    claim_collection = sub.add_parser(
        "claim-collection",
        help="claim all currently available collection-track rewards",
    )
    claim_collection.add_argument(
        "--bridge-timeout",
        type=float,
        default=10.0,
    )
    claim_collection.add_argument("--stop-file", default=None)
    claim_collection.add_argument(
        "--out",
        default=str(RUNS_DIR / "collection-rewards"),
    )
    claim_collection.set_defaults(func=cmd_claim_collection)

    clan_bounties = sub.add_parser(
        "clan-bounties",
        help="list and classify current clan bounty missions",
    )
    clan_bounties.add_argument(
        "--catalog",
        action="store_true",
        help="list every known mission definition instead of current offers",
    )
    clan_bounties.add_argument(
        "--state-root",
        default=None,
        help="override the SNAP nvprod client-state directory",
    )
    clan_bounties.add_argument(
        "--json",
        action="store_true",
        help="write structured JSON",
    )
    clan_bounties.add_argument(
        "--live",
        action="store_true",
        help="read offers and active progress from the running SNAP bridge",
    )
    clan_bounties.set_defaults(func=cmd_clan_bounties)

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
    deck_select.add_argument("--rank", type=int, default=1)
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
