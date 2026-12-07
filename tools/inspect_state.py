"""Structural summary of a GameState.json (live or archived) without guessing.

    python tools/inspect_state.py                       # newest raw snapshot
    python tools/inspect_state.py path/to/GameState.json
    python tools/inspect_state.py --parse               # also run the episode parser
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from snapbot.collectors.client_state import deref, json_path  # noqa: E402
from snapbot.collectors.parser import find_result_message, parse_episode  # noqa: E402
from snapbot.collectors.viewer import render_episode  # noqa: E402
from snapbot.paths import RAW_SNAPSHOT_DIR, default_client_state_dir  # noqa: E402


def newest_snapshot() -> Path | None:
    files = sorted(RAW_SNAPSHOT_DIR.rglob("GameState.json.*.json.gz"), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def load_payload(path: Path) -> dict:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            data = json.load(handle)
        return data.get("payload", data)
    return json.loads(path.read_text(encoding="utf-8"))


def summarise(payload: dict) -> dict:
    payload = deref(payload)
    game_state = json_path(payload, "RemoteGame", "GameState", default={}) or {}
    players = game_state.get("_players") or []
    result = find_result_message(payload)
    lanes = game_state.get("_to") or []
    lane_summary = []
    for location, lane in enumerate(lanes):
        if not isinstance(lane, dict):
            continue
        lane_summary.append(
            {
                "location": location,
                "player1": len(lane.get("_player1Cards") or []),
                "player2": len(lane.get("_player2Cards") or []),
                "card_fields": sorted(
                    {
                        key
                        for key in (lane.get("_player1Cards") or [{}])[0].keys()
                        if not key.startswith("$")
                    }
                )
                if lane.get("_player1Cards")
                else [],
            }
        )
    return {
        "top_level": sorted(key for key in payload.keys() if not key.startswith("$")),
        "local_player_entity": json_path(payload, "RemoteGame", "ClientGameInfo", "LocalPlayerEntityId", default=None),
        "enemy_player_entity": json_path(payload, "RemoteGame", "ClientGameInfo", "EnemyPlayerEntityId", default=None),
        "players": [
            {
                "account": json_path(player, "PlayerInfo", "AccountId", default=None),
                "name": json_path(player, "PlayerInfo", "Name", default=None),
                "snap_turns": player.get("_turnsOnStakesRaiseRequested"),
                "keys": sorted(k for k in player.keys() if not k.startswith("$")),
            }
            for player in players
        ],
        "cards_played": len(json_path(payload, "RemoteGame", "ClientPlayerInfo", "CardsPlayed", default=[]) or []),
        "cards_drawn": len(json_path(payload, "RemoteGame", "ClientPlayerInfo", "CardsDrawn", default=[]) or []),
        "lanes": lane_summary,
        "has_result": bool(result),
        "result": {
            key: result.get(key)
            for key in (
                "GameId",
                "TurnsTaken",
                "TotalTurns",
                "FinalCubeValue",
                "LocationDefIdsAtEndOfGame",
                "IsBattleMode",
                "IsBattleFriendMode",
                "LeagueDefId",
            )
        }
        if result
        else None,
        "game_state_keys": sorted(k for k in game_state.keys() if not k.startswith("$")),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", nargs="?", default=None)
    parser.add_argument("--parse", action="store_true")
    args = parser.parse_args(argv)
    if args.path:
        path = Path(args.path)
    else:
        path = newest_snapshot() or (default_client_state_dir() / "GameState.json")
    if not path.exists():
        print(f"no state file at {path}", file=sys.stderr)
        return 1
    print(f"# {path}")
    payload = load_payload(path)
    print(json.dumps(summarise(payload), indent=2, ensure_ascii=False))
    if args.parse:
        episode = parse_episode(payload)
        print()
        print(render_episode(episode))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
