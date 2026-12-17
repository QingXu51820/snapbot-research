"""Compare Snap/retreat telemetry for a pure policy and the champion package."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from snapbot.agent.config import DeckConfig
from snapbot.agents import ComboAgent, GreedyAgent
from snapbot.catalog import CatalogStore
from snapbot.knowledge.active_locations import active_location_ids
from snapbot.live.deck_strategy import DeckStrategy
from snapbot.meta.snapcomplete import load_saved_opponent_decks
from snapbot.ml.evaluate import play_match
from snapbot.ml.hybrid import ConfidenceHybridAgent
from snapbot.ml.model import SnapPolicy, resolve_device
from snapbot.ml.policy_agent import PolicyAgent
from snapbot.ml.snap_gate import SnapDecisionHead


def summarize(rows: list[dict]) -> dict:
    wins = sum(row["outcome"] > 0.5 for row in rows)
    losses = sum(row["outcome"] < 0.5 for row in rows)
    cubes = sum(row["cubes"] for row in rows)
    snaps = sum(
        step["type"] == "snap"
        for row in rows
        for step in row["actions"]
    )
    retreats = [
        step
        for row in rows
        for step in row["actions"]
        if step["type"] == "retreat"
    ]
    snap_games = sum(
        any(step["type"] == "snap" for step in row["actions"])
        for row in rows
    )
    snap_probabilities = [
        float(step["snap_probability"])
        for row in rows
        for step in row["actions"]
        if step.get("snap_probability") is not None
    ]
    gate_probabilities = [
        float(step["snap_gate_probability"])
        for row in rows
        for step in row["actions"]
        if step.get("snap_gate_probability") is not None
    ]
    sorted_probabilities = sorted(snap_probabilities)
    sorted_gate_probabilities = sorted(gate_probabilities)

    def disagreement_kind(step: dict) -> str:
        raw = step.get("raw_model_action")
        expert = step.get("expert_action")
        if not isinstance(raw, dict) or not isinstance(expert, dict):
            return "unavailable"
        if raw == expert:
            return "agreement"
        if raw.get("type") != expert.get("type"):
            return "type_change"
        if raw.get("type") == "play":
            same_card = (
                raw.get("card_def_id") == expert.get("card_def_id")
                and raw.get("card_eid") == expert.get("card_eid")
            )
            if same_card and raw.get("location") != expert.get("location"):
                return "same_card_different_lane"
            if not same_card:
                return "different_card"
        return "other"

    def quantile(value: float):
        if not sorted_probabilities:
            return None
        index = round(value * (len(sorted_probabilities) - 1))
        return sorted_probabilities[index]

    return {
        "matches": len(rows),
        "wins": wins,
        "losses": losses,
        "draws": len(rows) - wins - losses,
        "win_rate": wins / max(1, wins + losses),
        "mean_cubes": cubes / max(1, len(rows)),
        "snaps": snaps,
        "snap_games": snap_games,
        "mean_snap_probability": (
            sum(snap_probabilities) / len(snap_probabilities)
            if snap_probabilities
            else None
        ),
        "snap_probability_samples": len(snap_probabilities),
        "snap_probability_quantiles": {
            str(percent): quantile(percent / 100)
            for percent in (10, 25, 50, 75, 90)
        },
        "mean_snap_gate_probability": (
            sum(gate_probabilities) / len(gate_probabilities)
            if gate_probabilities
            else None
        ),
        "snap_gate_probability_quantiles": {
            str(percent): (
                sorted_gate_probabilities[
                    round(
                        percent
                        / 100
                        * (len(sorted_gate_probabilities) - 1)
                    )
                ]
                if sorted_gate_probabilities
                else None
            )
            for percent in (10, 25, 50, 75, 90, 95, 99)
        },
        "retreats": len(retreats),
        "retreat_turns": dict(
            sorted(Counter(int(step["turn"] or 0) for step in retreats).items())
        ),
        "decision_sources": dict(
            sorted(
                Counter(
                    str(step["decision_source"])
                    for row in rows
                    for step in row["actions"]
                ).items()
            )
        ),
        "model_expert_disagreements": dict(
            sorted(
                Counter(
                    disagreement_kind(step)
                    for row in rows
                    for step in row["actions"]
                ).items()
            )
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--champion", type=Path, required=True)
    parser.add_argument("--deck", type=Path, required=True)
    parser.add_argument("--strategy", type=Path, required=True)
    parser.add_argument("--catalog-root", type=Path, required=True)
    parser.add_argument("--opponent-decks-json", type=Path, required=True)
    parser.add_argument("--matches", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--snap-min-probability", type=float, default=0.0)
    parser.add_argument("--snap-compare-best-continue", action="store_true")
    parser.add_argument("--snap-gate", type=Path)
    parser.add_argument("--snap-gate-threshold", type=float)
    parser.add_argument("--snap-gate-is-value", action="store_true")
    parser.add_argument(
        "--candidate-block-snap",
        action="store_true",
        help="remove Snap from candidate model choices",
    )
    parser.add_argument(
        "--candidate-package",
        action="store_true",
        help="evaluate the candidate through the standard confidence hybrid",
    )
    parser.add_argument(
        "--candidate-margin",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--candidate-plays-only",
        action="store_true",
    )
    parser.add_argument(
        "--candidate-raw-model-plays",
        action="store_true",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    snapshot = CatalogStore(args.catalog_root).load_current()
    if snapshot is None:
        raise RuntimeError("no active catalogue snapshot")
    from snapbot.cards import Registry

    registry = Registry.from_snapshot(snapshot)
    deck = list(DeckConfig.load(args.deck).card_def_ids)
    strategy = DeckStrategy.load(args.strategy)
    location_pool = active_location_ids(registry)
    opponent_decks = [
        list(deck)
        for deck in load_saved_opponent_decks(
            args.opponent_decks_json
        )
        if all(registry.try_card(card) is not None for card in deck)
    ]
    device = resolve_device(args.device)
    candidate_model = SnapPolicy.load(args.candidate).to(device)
    champion_model = SnapPolicy.load(args.champion).to(device)
    snap_gate = None
    snap_gate_threshold = 0.5
    snap_gate_is_value = bool(args.snap_gate_is_value)
    if args.snap_gate is not None:
        snap_gate, gate_payload = SnapDecisionHead.load(
            args.snap_gate,
            device=device,
        )
        snap_gate_threshold = float(
            gate_payload.get("threshold", 0.5)
        )
        if args.snap_gate_threshold is not None:
            snap_gate_threshold = args.snap_gate_threshold
        snap_gate_is_value = (
            snap_gate_is_value
            or gate_payload.get("output_type") == "value"
        )

    rows: dict[str, list[dict]] = {"candidate": [], "champion": []}
    for index in range(args.matches):
        benchmark_name = "greedy" if index % 2 == 0 else "combo"
        benchmark = (
            GreedyAgent(registry=registry)
            if benchmark_name == "greedy"
            else ComboAgent(strategy, registry=registry)
        )
        opponent_deck = opponent_decks[index % len(opponent_decks)]
        seat = index % 2
        match_seed = args.seed * 1_000_003 + index
        for name, model, package in (
            (
                "candidate",
                candidate_model,
                args.candidate_package,
            ),
            ("champion", champion_model, True),
        ):
            if package:
                agent = ConfidenceHybridAgent(
                    model,
                    registry=registry,
                    strategy=strategy,
                    device=device,
                    margin=(
                        args.candidate_margin
                        if name == "candidate"
                        else 0.5
                    ),
                    plays_only=(
                        args.candidate_plays_only
                        if name == "candidate"
                        else True
                    ),
                    adjust_model_action=(
                        not args.candidate_raw_model_plays
                        if name == "candidate"
                        else True
                    ),
                    block_snap=(
                        args.candidate_block_snap
                        if name == "candidate"
                        else False
                    ),
                )
            else:
                agent = PolicyAgent(
                    model,
                    registry=registry,
                    device=device,
                    deterministic=True,
                    name=name,
                    block_snap=(
                        args.candidate_block_snap
                        if name == "candidate"
                        else False
                    ),
                    snap_min_probability=(
                        args.snap_min_probability
                        if name == "candidate"
                        else 0.0
                    ),
                    snap_compare_best_continue=(
                        args.snap_compare_best_continue
                        if name == "candidate"
                        else False
                    ),
                    snap_gate=(
                        snap_gate if name == "candidate" else None
                    ),
                    snap_gate_threshold=snap_gate_threshold,
                    snap_gate_is_value=snap_gate_is_value,
                )
            if seat == 0:
                result = play_match(
                    agent,
                    benchmark,
                    deck0=deck,
                    deck1=opponent_deck,
                    seed=match_seed,
                    registry=registry,
                    location_pool=location_pool,
                    trace_actions=True,
                )
                winner = result["winner"]
            else:
                result = play_match(
                    benchmark,
                    agent,
                    deck0=opponent_deck,
                    deck1=deck,
                    seed=match_seed,
                    registry=registry,
                    location_pool=location_pool,
                    trace_actions=True,
                )
                winner = (
                    None
                    if result["winner"] is None
                    else 1 - result["winner"]
                )
            outcome = (
                0.5
                if winner is None
                else 1.0
                if winner == 0
                else 0.0
            )
            cubes = (
                0.0
                if winner is None
                else float(result["cubes"] if winner == 0 else -result["cubes"])
            )
            rows[name].append(
                {
                    "outcome": outcome,
                    "cubes": cubes,
                    "actions": [
                        step
                        for step in result["action_trace"]
                        if step["player"] == seat
                    ],
                }
            )
        if (index + 1) % 50 == 0:
            print(f"analyzed {index + 1}/{args.matches}", flush=True)

    payload = {
        "candidate_checkpoint": str(args.candidate.resolve()),
        "champion_checkpoint": str(args.champion.resolve()),
        "matches": args.matches,
        "seed": args.seed,
        "snap_min_probability": args.snap_min_probability,
        "snap_compare_best_continue": args.snap_compare_best_continue,
        "snap_gate": (
            str(args.snap_gate.resolve())
            if args.snap_gate is not None
            else None
        ),
        "snap_gate_threshold": (
            snap_gate_threshold if snap_gate is not None else None
        ),
        "snap_gate_is_value": snap_gate_is_value,
        "candidate_block_snap": bool(args.candidate_block_snap),
        "candidate_package": bool(args.candidate_package),
        "candidate_margin": args.candidate_margin,
        "candidate_plays_only": bool(args.candidate_plays_only),
        "candidate_raw_model_plays": bool(
            args.candidate_raw_model_plays
        ),
        **{name: summarize(group) for name, group in rows.items()},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
