"""Run the paired pure/package champion gate for one saved checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from snapbot.agent.config import DeckConfig
from snapbot.agents import ComboAgent, GreedyAgent
from snapbot.catalog import CatalogStore
from snapbot.live.deck_strategy import DeckStrategy
from snapbot.meta.snapcomplete import (
    SnapCompleteMetaClient,
    load_saved_opponent_decks,
    train_test_split,
)
from snapbot.ml.gate import training_blockers
from snapbot.ml.evaluation_splits import (
    BenchmarkSplit,
    benchmark_split_blockers,
    write_split_manifests,
)
from snapbot.ml.opponent_library import OpponentLibrary
from snapbot.ml.hybrid import ConfidenceHybridAgent
from snapbot.ml.league import League
from snapbot.ml.model import SnapPolicy, resolve_device
from snapbot.ml.policy_agent import (
    AllocationGuardAgent,
    FinalTurnRetreatGuardAgent,
    GrowthAwareAgent,
    PolicyAgent,
    ProjectedAllocationAgent,
    ProjectedPowerAgent,
    RetreatGuardAgent,
)
from snapbot.ml.promotion import (
    load_production_floor,
    paired_benchmark_panel,
    promotion_decision,
)
from snapbot.ml.ppo import evaluation_seed_blockers
from snapbot.knowledge.active_locations import active_location_ids


class _WeightedLogitEnsemble:
    def __init__(self, models, weights):
        if len(models) != len(weights):
            raise ValueError("ensemble models and weights must align")
        if not models or any(weight <= 0 for weight in weights):
            raise ValueError("ensemble requires positive weighted models")
        total = sum(weights)
        self.models = [model.eval() for model in models]
        self.weights = [weight / total for weight in weights]

    def eval(self):
        for model in self.models:
            model.eval()
        return self

    def __call__(self, batch):
        logits = None
        value = None
        for model, weight in zip(self.models, self.weights):
            current_logits, current_value = model(batch)
            scaled_logits = current_logits * weight
            scaled_value = current_value * weight
            logits = scaled_logits if logits is None else logits + scaled_logits
            value = scaled_value if value is None else value + scaled_value
        return logits, value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--champion", type=Path, required=True)
    parser.add_argument("--deck", type=Path, required=True)
    parser.add_argument("--strategy", type=Path, required=True)
    parser.add_argument("--catalog-root", type=Path, required=True)
    parser.add_argument("--matches", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--margin", type=float, default=0.5)
    parser.add_argument(
        "--candidate-block-snap",
        action="store_true",
        help="temporarily remove Snap from the candidate model policy",
    )
    parser.add_argument(
        "--candidate-model-only",
        action="store_true",
        help=(
            "use the candidate model for every non-Snap action, with no "
            "expert fallback or strategy adjustment"
        ),
    )
    parser.add_argument("--opponent-limit", type=int, default=20)
    parser.add_argument("--meta-period", default="week")
    parser.add_argument("--meta-min-games", type=int, default=250)
    parser.add_argument(
        "--opponent-decks-json",
        type=Path,
        help=(
            "Load a reproducible opponent pool from a deck_stats.json "
            "or JSON object whose keys are pipe-delimited 12-card decks."
        ),
    )
    parser.add_argument(
        "--opponent-library",
        type=Path,
        help=(
            "JSON opponent library whose train/validation/exam splits are "
            "used to validate and record split isolation"
        ),
    )
    parser.add_argument(
        "--training-seed",
        type=int,
        help=(
            "training seed used by the evaluated run; required when split "
            "isolation claims are made"
        ),
    )
    parser.add_argument("--minimum-gain", type=float, default=0.03)
    parser.add_argument("--minimum-rate", type=float, default=0.5)
    parser.add_argument(
        "--production-floor",
        type=Path,
        help=(
            "JSON file with absolute candidate_win_rate and "
            "candidate_mean_cubes promotion floors"
        ),
    )
    parser.add_argument(
        "--promotion-seeds",
        default=None,
        help="comma-separated unseen promotion seeds",
    )
    parser.add_argument(
        "--exam-seeds",
        default=None,
        help="comma-separated final exam seeds, distinct from promotion",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--package-allocation-guard",
        action="store_true",
    )
    parser.add_argument(
        "--allocation-guard-threshold",
        type=float,
        default=28.0,
    )
    parser.add_argument(
        "--allocation-guard-min-turn",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--allocation-guard-max-second-loss",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--allocation-guard-overkill-penalty",
        type=float,
        default=0.8,
    )
    parser.add_argument(
        "--allocation-guard-power-bonus",
        type=float,
        default=0.1,
    )
    parser.add_argument(
        "--package-retreat-guard",
        action="store_true",
    )
    parser.add_argument(
        "--final-turn-retreat",
        action="store_true",
    )
    parser.add_argument(
        "--package-plays-only",
        action="store_true",
        help="Use the model for play-like actions and the expert for snap/retreat.",
    )
    parser.add_argument(
        "--package-card-only",
        action="store_true",
        help="Use model card choices at the expert's chosen location.",
    )
    parser.add_argument(
        "--package-raw-model-plays",
        action="store_true",
        help="Do not apply deck-specific strategy edits to model play actions.",
    )
    parser.add_argument(
        "--package-projected-allocation",
        action="store_true",
    )
    parser.add_argument(
        "--package-projected-power",
        action="store_true",
    )
    parser.add_argument("--package-ensemble-checkpoint", type=Path)
    parser.add_argument("--package-ensemble-weight", type=float, default=0.5)
    parser.add_argument("--package-growth-aware", action="store_true")
    parser.add_argument("--growth-cube-weight", type=float, default=1.0)
    parser.add_argument("--growth-power-weight", type=float, default=0.2)
    parser.add_argument(
        "--growth-allocation-weight",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--growth-minimum-gain",
        type=float,
        default=0.05,
    )
    parser.add_argument(
        "--champion-standard-package",
        action="store_true",
        help="Keep the champion on standard ConfidenceHybrid behavior.",
    )
    args = parser.parse_args()
    args.device = resolve_device(args.device)
    production_floor = (
        load_production_floor(args.production_floor)
        if args.production_floor is not None
        else None
    )

    def parse_seeds(value: str | None) -> tuple[int, ...]:
        if not value:
            return ()
        try:
            return tuple(int(item.strip()) for item in value.split(",") if item.strip())
        except ValueError as error:
            raise ValueError(f"seed lists must be comma-separated integers: {value}") from error

    promotion_seeds = parse_seeds(args.promotion_seeds)
    exam_seeds = parse_seeds(args.exam_seeds)
    if promotion_seeds or exam_seeds:
        seed_blockers = evaluation_seed_blockers(
            validation_seed=args.seed,
            promotion_seeds=promotion_seeds,
            exam_seeds=exam_seeds,
        )
        if seed_blockers:
            raise RuntimeError("; ".join(seed_blockers))
    split_library = (
        OpponentLibrary.load(args.opponent_library)
        if args.opponent_library is not None
        else None
    )
    if promotion_seeds or exam_seeds:
        if split_library is None:
            raise RuntimeError(
                "--opponent-library is required when promotion or exam seeds "
                "are supplied"
            )
        if args.training_seed is None:
            raise RuntimeError(
                "--training-seed is required when promotion or exam seeds "
                "are supplied"
            )
        training = BenchmarkSplit(
            name="training",
            seeds=(args.training_seed,),
            opponent_keys=tuple(
                entry.key for entry in split_library.by_split("train")
            ),
            decks=tuple(
                entry.deck for entry in split_library.by_split("train")
            ),
        )
        validation = BenchmarkSplit(
            name="validation",
            seeds=(args.seed,),
            opponent_keys=tuple(
                entry.key for entry in split_library.by_split("validation")
            ),
            decks=tuple(
                entry.deck for entry in split_library.by_split("validation")
            ),
        )
        promotion = BenchmarkSplit(
            name="promotion",
            seeds=promotion_seeds,
            opponent_keys=validation.opponent_keys,
            decks=validation.decks,
        )
        exam = BenchmarkSplit(
            name="exam",
            seeds=exam_seeds,
            opponent_keys=tuple(
                entry.key for entry in split_library.by_split("exam")
            ),
            decks=tuple(
                entry.deck for entry in split_library.by_split("exam")
            ),
            location_holdout_claimed=False,
        )
        split_blockers = benchmark_split_blockers(
            training_keys=training.opponent_keys,
            validation_keys=validation.opponent_keys,
            promotion_keys=promotion.opponent_keys,
            exam_keys=exam.opponent_keys,
            training_decks=training.decks,
            validation_decks=validation.decks,
            promotion_decks=promotion.decks,
            exam_decks=exam.decks,
            validation_seeds=validation.seeds,
            promotion_seeds=promotion.seeds,
            exam_seeds=exam.seeds,
            training_seeds=(
                (args.training_seed,)
                if args.training_seed is not None
                else ()
            ),
        )
        if split_blockers:
            raise RuntimeError("; ".join(split_blockers))

    deck = DeckConfig.load(args.deck)
    strategy = DeckStrategy.load(args.strategy)
    snapshot = CatalogStore(args.catalog_root).load_current()
    blockers = training_blockers(snapshot, deck=deck.card_def_ids)
    if blockers:
        raise RuntimeError("\n".join(blockers))
    assert snapshot is not None
    from snapbot.cards import Registry

    registry = Registry.from_snapshot(snapshot)
    location_pool = active_location_ids(registry)
    if args.opponent_decks_json is not None:
        opponent_decks = [
            list(deck)
            for deck in load_saved_opponent_decks(
                args.opponent_decks_json
            )
            if all(registry.try_card(card) is not None for card in deck)
        ]
        if args.opponent_limit:
            opponent_decks = opponent_decks[: args.opponent_limit]
    else:
        meta = SnapCompleteMetaClient().fetch(
            period=args.meta_period,
            min_games=args.meta_min_games,
        )
        train_decks, _ = train_test_split(meta, seed=0)
        train_decks = sorted(
            train_decks,
            key=lambda item: (
                item.matches,
                item.players,
                item.win_rate,
                item.cube_rate,
                item.key,
            ),
            reverse=True,
        )
        opponent_decks = [
            list(item.def_ids)
            for item in train_decks
            if len(item.def_ids) == 12
            and len(set(item.def_ids)) == 12
            and all(
                registry.try_card(card) is not None
                for card in item.def_ids
            )
        ][: args.opponent_limit]
    if not opponent_decks:
        raise RuntimeError("no executable meta opponent deck is available")

    candidate = SnapPolicy.load(args.candidate).to(args.device)
    champion = SnapPolicy.load(args.champion).to(args.device)
    package_candidate_model = candidate
    if args.package_ensemble_checkpoint is not None:
        package_candidate_model = _WeightedLogitEnsemble(
            [
                candidate,
                SnapPolicy.load(args.package_ensemble_checkpoint).to(
                    args.device
                ),
            ],
            [1.0 - args.package_ensemble_weight, args.package_ensemble_weight],
        )
    if split_library is not None:
        materialized = League(
            model=object(),
            registry=registry,
            device=args.device,
        ).materialize_library_split(
            split_library,
            "validation",
            registry=registry,
            device=args.device,
        )
        benchmarks = [
            (entry.key, lambda agent=agent: agent)
            for entry, agent in materialized
        ]
        opponent_decks = [entry.deck for entry, _agent in materialized]
    else:
        benchmarks = [
            ("greedy", GreedyAgent),
            ("combo", lambda: ComboAgent(strategy, registry=registry)),
        ]

    def pure_factory(model, name, *, block_snap: bool = False):
        def factory():
            agent = PolicyAgent(
                model,
                registry=registry,
                device=args.device,
                deterministic=True,
                name=name,
                block_snap=block_snap,
            )
            if args.final_turn_retreat:
                agent = FinalTurnRetreatGuardAgent(
                    agent,
                    registry=registry,
                    strategy=strategy,
                    require_visible_retreat_button=False,
                )
            return agent

        return factory

    def package_factory(
        model,
        *,
        standard: bool = False,
        block_snap: bool = False,
    ):
        def factory():
            agent = ConfidenceHybridAgent(
                model,
                registry=registry,
                strategy=strategy,
                device=args.device,
                margin=args.margin,
                block_snap=block_snap,
                plays_only=(
                    args.package_plays_only and not standard
                ),
                card_only=args.package_card_only and not standard,
                adjust_model_action=(
                    not args.package_raw_model_plays or standard
                ),
            )
            if args.package_projected_allocation and not standard:
                agent = ProjectedAllocationAgent(
                    agent,
                    model,
                    registry=registry,
                    device=args.device,
                )
            if args.package_allocation_guard and not standard:
                agent = AllocationGuardAgent(
                    agent,
                    registry=registry,
                    overkill_threshold=args.allocation_guard_threshold,
                    min_turn=args.allocation_guard_min_turn,
                    max_second_lane_loss=(
                        args.allocation_guard_max_second_loss
                    ),
                    overkill_penalty=(
                        args.allocation_guard_overkill_penalty
                    ),
                    power_bonus=args.allocation_guard_power_bonus,
                )
            if args.package_projected_power and not standard:
                agent = ProjectedPowerAgent(
                    agent,
                    model,
                    registry=registry,
                    device=args.device,
                )
            if args.package_retreat_guard and not standard:
                agent = RetreatGuardAgent(agent)
            if args.final_turn_retreat:
                agent = FinalTurnRetreatGuardAgent(
                    agent,
                    registry=registry,
                    strategy=strategy,
                    require_visible_retreat_button=False,
                )
            if args.package_growth_aware and not standard:
                agent = GrowthAwareAgent(
                    agent,
                    model,
                    registry=registry,
                    strategy=strategy,
                    device=args.device,
                    cube_weight=args.growth_cube_weight,
                    power_weight=args.growth_power_weight,
                    allocation_weight=args.growth_allocation_weight,
                    minimum_gain=args.growth_minimum_gain,
                )
            return agent

        return factory

    reports = {}
    decisions = {}
    exam_candidate_factory = None
    exam_champion_factory = None
    for kind, candidate_factory, champion_factory in (
        (
            "pure",
            pure_factory(
                candidate,
                "candidate",
                block_snap=(
                    args.candidate_block_snap
                    or args.candidate_model_only
                ),
            ),
            pure_factory(champion, "champion"),
        ),
        (
            "package",
            (
                pure_factory(
                    package_candidate_model,
                    "candidate-model-only",
                    block_snap=True,
                )
                if args.candidate_model_only
                else package_factory(
                    package_candidate_model,
                    block_snap=args.candidate_block_snap,
                )
            ),
            package_factory(
                champion,
                standard=args.champion_standard_package,
            ),
        ),
    ):
        report = paired_benchmark_panel(
            candidate_factory=candidate_factory,
            champion_factory=champion_factory,
            benchmarks=benchmarks,
            matches=args.matches,
            seed=args.seed,
            additional_seeds=promotion_seeds,
            deck=deck.card_def_ids,
            opponent_decks=opponent_decks,
            registry=registry,
            location_pool=location_pool,
        )
        reports[kind] = report
        decisions[kind] = promotion_decision(
            report,
            min_gain=args.minimum_gain,
            min_champion_rate=args.minimum_rate,
            production_floor=production_floor,
        )
        if kind == "pure":
            exam_candidate_factory = candidate_factory
            exam_champion_factory = champion_factory

    exam_report = None
    if exam_seeds:
        if split_library is None:
            raise RuntimeError("exam seeds require --opponent-library")
        exam_materialized = League(
            model=object(),
            registry=registry,
            device=args.device,
        ).materialize_library_split(
            split_library,
            "exam",
            registry=registry,
            device=args.device,
        )
        if not exam_materialized:
            raise RuntimeError("exam split has no materialized opponents")
        exam_benchmarks = [
            (entry.key, lambda agent=agent: agent)
            for entry, agent in exam_materialized
        ]
        exam_opponent_decks = [
            entry.deck for entry, _agent in exam_materialized
        ]
        exam_report = paired_benchmark_panel(
            candidate_factory=exam_candidate_factory,
            champion_factory=exam_champion_factory,
            benchmarks=exam_benchmarks,
            matches=args.matches,
            seed=exam_seeds[0],
            additional_seeds=exam_seeds[1:],
            deck=deck.card_def_ids,
            opponent_decks=exam_opponent_decks,
            registry=registry,
            location_pool=location_pool,
        )

    payload = {
        "candidate": str(args.candidate.resolve()),
        "champion": str(args.champion.resolve()),
        "matches": args.matches,
        "seed": args.seed,
        "training_seed": args.training_seed,
        "opponent_decks_json": (
            str(args.opponent_decks_json.resolve())
            if args.opponent_decks_json is not None
            else None
        ),
        "opponent_library": (
            str(args.opponent_library.resolve())
            if args.opponent_library is not None
            else None
        ),
        "hybrid_margin": args.margin,
        "candidate_block_snap": bool(args.candidate_block_snap),
        "candidate_model_only": bool(args.candidate_model_only),
        "package_allocation_guard": bool(
            args.package_allocation_guard
        ),
        "allocation_guard_max_second_loss": (
            args.allocation_guard_max_second_loss
        ),
        "allocation_guard_overkill_penalty": (
            args.allocation_guard_overkill_penalty
        ),
        "allocation_guard_power_bonus": (
            args.allocation_guard_power_bonus
        ),
        "package_retreat_guard": bool(args.package_retreat_guard),
        "package_plays_only": bool(args.package_plays_only),
        "package_card_only": bool(args.package_card_only),
        "package_raw_model_plays": bool(args.package_raw_model_plays),
        "package_projected_allocation": bool(
            args.package_projected_allocation
        ),
        "package_projected_power": bool(args.package_projected_power),
        "package_ensemble_checkpoint": (
            str(args.package_ensemble_checkpoint.resolve())
            if args.package_ensemble_checkpoint is not None
            else None
        ),
        "package_ensemble_weight": args.package_ensemble_weight,
        "package_growth_aware": bool(args.package_growth_aware),
        "champion_standard_package": bool(
            args.champion_standard_package
        ),
        "pure": {
            "report": {key: value for key, value in reports["pure"].items() if key != "rows"},
            "decision": decisions["pure"],
        },
        "package": {
            "report": {key: value for key, value in reports["package"].items() if key != "rows"},
            "decision": decisions["package"],
        },
        "exam": (
            {
                "report": {
                    key: value
                    for key, value in exam_report.items()
                    if key != "rows"
                },
                "selectable": False,
            }
            if exam_report is not None
            else None
        ),
        "promoted": bool(
            decisions["pure"]["accepted"]
            and decisions["package"]["accepted"]
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    split_dir = args.out.parent / "split-manifests"
    gate_splits = {
        "training": training,
        "validation": validation,
        "promotion": promotion,
        "exam": exam,
    } if promotion_seeds or exam_seeds else {
        "validation": BenchmarkSplit(
            name="validation",
            seeds=(args.seed,),
        ),
        "promotion": BenchmarkSplit(
            name="promotion",
            seeds=promotion_seeds,
        ),
        "exam": BenchmarkSplit(name="exam", seeds=exam_seeds),
    }
    write_split_manifests(
        split_dir,
        gate_splits,
    )
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
