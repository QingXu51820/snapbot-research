"""Evaluate a learned policy and champion on location-stratified triplets."""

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
from snapbot.knowledge.active_locations import active_location_ids
from snapbot.knowledge.strategy_profiles import StrategyProfiles
from snapbot.live.deck_strategy import DeckStrategy
from snapbot.meta.snapcomplete import load_saved_opponent_decks
from snapbot.ml.evaluate import play_match
from snapbot.ml.model import SnapPolicy, resolve_device
from snapbot.ml.policy_agent import PolicyAgent


def _outcome(result: dict, seat: int) -> float:
    winner = result["winner"]
    if winner is None:
        return 0.5
    return 1.0 if winner == seat else 0.0


def _cubes(result: dict, seat: int) -> float:
    winner = result["winner"]
    if winner is None:
        return 0.0
    return float(result["cubes"] if winner == seat else -result["cubes"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--champion", type=Path, required=True)
    parser.add_argument("--deck", type=Path, required=True)
    parser.add_argument("--strategy", type=Path, required=True)
    parser.add_argument("--catalog-root", type=Path, required=True)
    parser.add_argument("--opponent-decks-json", type=Path, required=True)
    parser.add_argument("--matches-per-location", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--locations",
        default=None,
        help="comma-separated subset of active location ids",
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
    profiles = StrategyProfiles.build(registry)
    locations = active_location_ids(registry)
    if args.locations:
        requested = tuple(
            value.strip()
            for value in args.locations.split(",")
            if value.strip()
        )
        missing = sorted(set(requested) - set(locations))
        if missing:
            raise ValueError(
                "unknown active locations: " + ", ".join(missing)
            )
        locations = requested
    opponent_decks = [
        list(candidate)
        for candidate in load_saved_opponent_decks(
            args.opponent_decks_json
        )
        if all(registry.try_card(card) is not None for card in candidate)
    ]
    device = resolve_device(args.device)
    candidate_model = SnapPolicy.load(args.candidate).to(device)
    champion_model = SnapPolicy.load(args.champion).to(device)

    rows = []
    for location_index, location_id in enumerate(locations):
        for match_index in range(args.matches_per_location):
            seat = match_index % 2
            benchmark_name = (
                "greedy" if match_index % 2 == 0 else "combo"
            )
            position = match_index % 3
            triplet = ["Ruins", "Ruins", "Ruins"]
            triplet[position] = location_id
            opponent_deck = opponent_decks[
                (location_index * args.matches_per_location + match_index)
                % len(opponent_decks)
            ]
            seed = (
                args.seed * 10_000_019
                + location_index * 101
                + match_index
            )

            def benchmark_factory():
                return (
                    GreedyAgent(registry=registry, profiles=profiles)
                    if benchmark_name == "greedy"
                    else ComboAgent(
                        strategy,
                        registry=registry,
                        profiles=profiles,
                    )
                )

            def run(model):
                agent = PolicyAgent(
                    model,
                    registry=registry,
                    device=device,
                    deterministic=True,
                    profiles=profiles,
                )
                if seat == 0:
                    return play_match(
                        agent,
                        benchmark_factory(),
                        deck0=deck,
                        deck1=opponent_deck,
                        seed=seed,
                        registry=registry,
                        location_def_ids=triplet,
                    )
                return play_match(
                    benchmark_factory(),
                    agent,
                    deck0=opponent_deck,
                    deck1=deck,
                    seed=seed,
                    registry=registry,
                    location_def_ids=triplet,
                )

            candidate = run(candidate_model)
            champion = run(champion_model)
            rows.append(
                {
                    "location": location_id,
                    "match": match_index,
                    "benchmark": benchmark_name,
                    "seat": seat,
                    "triplet": triplet,
                    "candidate": _outcome(candidate, seat),
                    "champion": _outcome(champion, seat),
                    "candidate_cubes": _cubes(candidate, seat),
                    "champion_cubes": _cubes(champion, seat),
                }
            )
        if (location_index + 1) % 20 == 0:
            print(
                f"evaluated {location_index + 1}/{len(locations)} locations",
                flush=True,
            )

    strata = []
    for location_id in locations:
        selected = [
            row for row in rows if row["location"] == location_id
        ]
        candidate_rate = sum(
            row["candidate"] for row in selected
        ) / len(selected)
        champion_rate = sum(
            row["champion"] for row in selected
        ) / len(selected)
        strata.append(
            {
                "location": location_id,
                "matches": len(selected),
                "candidate_win_rate": candidate_rate,
                "champion_win_rate": champion_rate,
                "gain": candidate_rate - champion_rate,
                "candidate_mean_cubes": (
                    sum(row["candidate_cubes"] for row in selected)
                    / len(selected)
                ),
                "champion_mean_cubes": (
                    sum(row["champion_cubes"] for row in selected)
                    / len(selected)
                ),
            }
        )
    payload = {
        "candidate": str(args.candidate.resolve()),
        "champion": str(args.champion.resolve()),
        "locations": len(locations),
        "matches_per_location": args.matches_per_location,
        "candidate_win_rate": sum(
            row["candidate"] for row in rows
        )
        / len(rows),
        "champion_win_rate": sum(
            row["champion"] for row in rows
        )
        / len(rows),
        "candidate_mean_cubes": sum(
            row["candidate_cubes"] for row in rows
        )
        / len(rows),
        "champion_mean_cubes": sum(
            row["champion_cubes"] for row in rows
        )
        / len(rows),
        "worst_gain": sorted(
            strata,
            key=lambda row: row["gain"],
        )[:20],
        "best_gain": sorted(
            strata,
            key=lambda row: row["gain"],
            reverse=True,
        )[:10],
        "strata": strata,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "locations": payload["locations"],
                "candidate_win_rate": payload["candidate_win_rate"],
                "champion_win_rate": payload["champion_win_rate"],
                "candidate_mean_cubes": payload["candidate_mean_cubes"],
                "champion_mean_cubes": payload["champion_mean_cubes"],
                "worst_gain": [
                    {
                        "location": row["location"],
                        "gain": row["gain"],
                    }
                    for row in payload["worst_gain"][:10]
                ],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
