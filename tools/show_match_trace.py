"""Render one match from a PPO matches.jsonl trace.

Usage:
    python tools/show_match_trace.py runs/<run>/matches.jsonl --index 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _lane_summary(state: dict, owner: int) -> str:
    lanes = state.get("lanes", [[], []])[owner]
    rendered = []
    for lane in lanes:
        cards = ", ".join(
            f"{card['def_id']}[{card['power']}]"
            for card in lane
        )
        rendered.append(cards or "-")
    return " | ".join(rendered)


def _location_summary(state: dict) -> str:
    return " | ".join(
        f"L{index + 1} {location.get('def_id', '?')}"
        for index, location in enumerate(state.get("locations", ()))
    )


def render_match(match: dict) -> str:
    result = match["result"]
    lines = [
        f"Seed: {match['seed']}",
        f"Deck 1: {', '.join(match['deck0'])}",
        f"Deck 2: {', '.join(match['deck1'])}",
        f"Locations: {_location_summary(match['steps'][0]['state_before']) if match['steps'] else '-'}",
        "",
    ]
    previous_locations = None
    for step in match["steps"]:
        action = step["action"]
        card = action.get("card_def_id") or ""
        location = action.get("location")
        target = f" -> L{int(location) + 1}" if location is not None else ""
        before = step["state_before"]
        after = step["state_after"]
        current_locations = _location_summary(before)
        if current_locations != previous_locations:
            lines.append(f"  locations: {current_locations}")
            previous_locations = current_locations
        lines.append(
            f"T{step['turn']} P{step['player'] + 1} "
            f"{action['type'].upper()} {card}{target}"
        )
        lines.append(
            "  P1 lanes: "
            + _lane_summary(after, 0)
            + " | energy "
            + str(after.get("energy", [0, 0])[0])
        )
        lines.append(
            "  P2 lanes: "
            + _lane_summary(after, 1)
            + " | energy "
            + str(after.get("energy", [0, 0])[1])
        )
        if before.get("stake") != after.get("stake"):
            lines.append(
                f"  stake changed: {before.get('stake')} -> "
                f"{after.get('stake')}"
            )
        lines.append("")
    lines.append(
        "Result: winner={winner}, cubes={cubes}, "
        "retreat_player={retreat_player}, finished={finished}".format(
            **result
        )
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    matches = [
        json.loads(line)
        for line in args.path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not matches:
        raise SystemExit("trace contains no matches")
    if not 0 <= args.index < len(matches):
        raise SystemExit(
            f"match index must be between 0 and {len(matches) - 1}"
        )
    print(render_match(matches[args.index]))


if __name__ == "__main__":
    main()
