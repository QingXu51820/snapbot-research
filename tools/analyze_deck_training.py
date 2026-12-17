"""Summarize card usage and combo contexts from PPO match traces."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def _cards_in_lane(state: dict[str, Any], owner: int, lane: int) -> list[str]:
    lanes = state.get("lanes", [])
    if owner >= len(lanes) or lane >= len(lanes[owner]):
        return []
    return [
        str(card.get("def_id"))
        for card in lanes[owner][lane]
        if card.get("def_id")
    ]


def _lane_power(state: dict[str, Any], owner: int, lane: int) -> int:
    lanes = state.get("lanes", [])
    if owner >= len(lanes) or lane >= len(lanes[owner]):
        return 0
    return sum(int(card.get("power") or 0) for card in lanes[owner][lane])


def analyze(decks: list[str], trace_path: Path) -> dict[str, Any]:
    cards = {
        card: {
            "plays": 0,
            "turns": Counter(),
            "lanes": Counter(),
            "ally_contexts": Counter(),
            "saw_venus": 0,
            "elsa_fill": 0,
            "winning_lane": 0,
            "hostile_lane": 0,
        }
        for card in decks
    }
    matches = 0
    steps = 0
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        trace = json.loads(line)
        matches += 1
        for step in trace.get("steps", ()):
            if int(step.get("player", -1)) != 0:
                continue
            action = step.get("action", {})
            if action.get("type") != "play":
                continue
            card = str(action.get("card_def_id") or "")
            if card not in cards:
                continue
            steps += 1
            lane = int(action.get("location") or 0)
            before = step.get("state_before", {})
            own = _cards_in_lane(before, 0, lane)
            enemy = _cards_in_lane(before, 1, lane)
            own_power = _lane_power(before, 0, lane)
            enemy_power = _lane_power(before, 1, lane)
            row = cards[card]
            row["plays"] += 1
            row["turns"][int(step.get("turn") or 0)] += 1
            row["lanes"][lane] += 1
            row["ally_contexts"].update(own)
            if "Venus" in _cards_in_lane(before, 0, lane) or any(
                "Venus" in _cards_in_lane(before, 0, index)
                for index in range(3)
            ):
                row["saw_venus"] += 1
            if any(
                "ElsaBloodstone" in _cards_in_lane(before, 0, index)
                for index in range(3)
            ) and len(own) == 3:
                row["elsa_fill"] += 1
            if own_power > enemy_power:
                row["winning_lane"] += 1
            if own_power < 0 or own_power < enemy_power:
                row["hostile_lane"] += 1

    blockers: list[str] = []
    output: dict[str, Any] = {}
    for card, row in cards.items():
        plays = row["plays"]
        turn_count = len(row["turns"])
        lane_count = len(row["lanes"])
        if plays < 100:
            blockers.append(f"{card}: plays {plays} < 100")
        if turn_count < 2:
            blockers.append(f"{card}: turns {turn_count} < 2")
        if lane_count < 2:
            blockers.append(f"{card}: lanes {lane_count} < 2")
        output[card] = {
            "plays": plays,
            "turn_counts": dict(sorted(row["turns"].items())),
            "lane_counts": dict(sorted(row["lanes"].items())),
            "distinct_ally_contexts": len(row["ally_contexts"]),
            "saw_venus": row["saw_venus"],
            "elsa_fill": row["elsa_fill"],
            "winning_lane": row["winning_lane"],
            "hostile_lane": row["hostile_lane"],
        }

    for card in (
        "AmericaChavez",
        "JaneFosterFracturedFrontier",
        "KittyPryde",
        "MarvelBoy",
        "NicoMinoru",
    ):
        if card in output and output[card]["saw_venus"] < 20:
            blockers.append(
                f"{card}: Venus combo contexts "
                f"{output[card]['saw_venus']} < 20"
            )
    for card in ("KittyPryde", "Nightcrawler"):
        if card in output and output[card]["elsa_fill"] < 20:
            blockers.append(
                f"{card}: Elsa fill contexts {output[card]['elsa_fill']} < 20"
            )
    if "Nebula" in output and output["Nebula"]["hostile_lane"] < 20:
        blockers.append(
            f"Nebula: hostile-lane contexts "
            f"{output['Nebula']['hostile_lane']} < 20"
        )
    if "AdamWarlock" in output and output["AdamWarlock"]["winning_lane"] < 20:
        blockers.append(
            f"AdamWarlock: winning-lane contexts "
            f"{output['AdamWarlock']['winning_lane']} < 20"
        )
    return {
        "matches": matches,
        "own_plays": steps,
        "cards": output,
        "passed": not blockers,
        "blockers": blockers,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--deck",
        default="runs/current-deck.json",
    )
    parser.add_argument(
        "--traces",
        default=(
            "runs/models/venus-kitty-quickdraw/"
            "candidate-strategy/matches.jsonl"
        ),
    )
    parser.add_argument(
        "--out",
        default=None,
    )
    parser.add_argument("--require-pass", action="store_true")
    args = parser.parse_args()
    deck = json.loads(Path(args.deck).read_text(encoding="utf-8"))
    result = analyze(list(deck["card_def_ids"]), Path(args.traces))
    text = json.dumps(result, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0 if result["passed"] or not args.require_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
