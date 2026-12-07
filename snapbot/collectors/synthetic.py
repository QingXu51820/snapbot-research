"""Build a realistic ``GameState.json`` fixture.

Used by tests and by ``tools/make_demo_data.py`` so the whole pipeline can run
without a live client. The shape mirrors the field paths published by the
community tracker's parsing metadata.
"""

from __future__ import annotations

from typing import Any


def build_game_state(
    *,
    game_id: str = "demo-game-1",
    local_account: str = "local-account",
    opponent_account: str = "opponent-account",
    turns_taken: int = 6,
    final_cube_value: int = 2,
    local_wins: bool = True,
    local_snaps: list[int] | None = None,
    opponent_snaps: list[int] | None = None,
    locations: list[str] | None = None,
    local_deck: list[str] | None = None,
    plays: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    local_snaps = local_snaps or []
    opponent_snaps = opponent_snaps or []
    locations = locations or ["Xandar", "Ruins", "Nidavellir"]
    local_deck = local_deck or [
        "MistyKnight",
        "Hawkeye",
        "SquirrelGirl",
        "AntMan",
        "Angela",
        "Armor",
        "Bishop",
        "CaptainAmerica",
        "Punisher",
        "Gamora",
        "IronMan",
        "Hulk",
    ]
    if plays is None:
        plays = [
            {"player": 1, "card": "MistyKnight", "location": 0, "turn": 1, "cost": 1, "power": 2},
            {"player": 2, "card": "Hawkeye", "location": 1, "turn": 1, "cost": 1, "power": 1},
            {"player": 1, "card": "Angela", "location": 1, "turn": 2, "cost": 2, "power": 3},
            {"player": 2, "card": "AntMan", "location": 1, "turn": 2, "cost": 1, "power": 1},
            {"player": 1, "card": "Armor", "location": 2, "turn": 3, "cost": 2, "power": 3},
            {"player": 2, "card": "Bishop", "location": 0, "turn": 3, "cost": 3, "power": 2},
            {"player": 1, "card": "CaptainAmerica", "location": 0, "turn": 4, "cost": 3, "power": 3},
            {"player": 2, "card": "Punisher", "location": 2, "turn": 4, "cost": 3, "power": 3},
            {"player": 1, "card": "Gamora", "location": 2, "turn": 5, "cost": 5, "power": 12},
            {"player": 2, "card": "IronMan", "location": 1, "turn": 5, "cost": 5, "power": 0},
            {"player": 1, "card": "Hulk", "location": 0, "turn": 6, "cost": 6, "power": 12},
            {"player": 2, "card": "SquirrelGirl", "location": 0, "turn": 6, "cost": 1, "power": 2},
        ]
    lanes: list[dict[str, list[dict[str, Any]]]] = [
        {"_player1Cards": [], "_player2Cards": []} for _ in range(3)
    ]
    for play in plays:
        lane = lanes[int(play["location"])]
        key = "_player1Cards" if int(play["player"]) == 1 else "_player2Cards"
        lane[key].append(
            {
                "CardDefId": play["card"],
                "TurnResolved": int(play["turn"]),
                "DefCost": int(play.get("cost", 0)),
                "DefPower": int(play.get("power", 0)),
                "Cost": int(play.get("cost", 0)),
                "Power": int(play.get("power", 0)),
            }
        )
    cumulative_power = []
    for loc in range(3):
        cumulative_power.append(
            {
                "StatUpdates": [
                    {
                        "Stat": "Power",
                        "Player1Total": sum(c["Power"] for c in lanes[loc]["_player1Cards"]),
                        "Player2Total": sum(c["Power"] for c in lanes[loc]["_player2Cards"]),
                    }
                ]
            }
        )
    local_is_player1 = True
    return {
        "RemoteGame": {
            "ClientGameInfo": {"LocalPlayerEntityId": 1001, "EnemyPlayerEntityId": 2001},
            "ClientPlayerInfo": {
                "CardsPlayed": [p for p in plays if int(p["player"]) == 1],
                "CardsDrawn": [{"CardDefId": card, "TurnDrawn": i + 1} for i, card in enumerate(local_deck[:9])],
            },
            "GameState": {
                "_players": [
                    {
                        "PlayerInfo": {"AccountId": local_account, "Name": "Local Player"},
                        "_turnsOnStakesRaiseRequested": list(local_snaps),
                    },
                    {
                        "PlayerInfo": {"AccountId": opponent_account, "Name": "Opponent"},
                        "_turnsOnStakesRaiseRequested": list(opponent_snaps),
                    },
                ],
                "_to": lanes,
                "Locations": cumulative_power,
                "ClientResultMessage": {
                    "GameId": game_id,
                    "TurnsTaken": turns_taken,
                    "TotalTurns": 6,
                    "LeagueDefId": "Ladder",
                    "IsBattleMode": False,
                    "IsBattleFriendMode": False,
                    "FinalCubeValue": int(final_cube_value),
                    "LocationDefIdsAtEndOfGame": list(locations),
                    "GameResultAccountItems": [
                        {
                            "AccountId": local_account,
                            "IsWinner": bool(local_wins),
                            "IsLoser": not bool(local_wins),
                            "Conceded": False,
                            "Deck": {
                                "Id": "deck-local",
                                "Name": "Demo Deck",
                                "Cards": [{"CardDefId": card} for card in local_deck],
                            },
                            "LocationResults": [
                                {"IsWinner": bool(local_wins), "CardsPlayed": 4, "PowerPlayed": 30},
                                {"IsWinner": bool(local_wins), "CardsPlayed": 2, "PowerPlayed": 12},
                                {"IsWinner": not bool(local_wins), "CardsPlayed": 1, "PowerPlayed": 3},
                            ],
                        },
                        {
                            "AccountId": opponent_account,
                            "IsWinner": not bool(local_wins),
                            "IsLoser": bool(local_wins),
                            "Conceded": False,
                            "Deck": {"Id": "deck-opponent", "Name": "Opponent Deck", "Cards": []},
                            "LocationResults": [],
                        },
                    ],
                },
                "_localIsPlayer1": local_is_player1,
            },
        }
    }


def build_schema_state(major: str = "0", minor: str = "", data_version: str = "demo") -> dict[str, Any]:
    return {"SchemaRecord": {"ApplicationVersion": {"Major": major, "Minor": minor}, "DefDataVersion": data_version}}
