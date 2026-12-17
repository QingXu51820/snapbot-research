"""SnapComplete Ranked deck statistics without cross-site merging."""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence


PUBLIC_KEY = "sb_publishable_VlU5KB6tysM0IlsvxsskUg_Bo9Jz6BO"
RPC_ROOT = "https://ytdzngkbndthkutccrkn.supabase.co/rest/v1/rpc/"


@dataclass(frozen=True)
class MetaDeck:
    def_ids: tuple[str, ...]
    players: int
    matches: int
    wins: int
    cubes_won: int
    cubes_lost: int
    deck_id: int | None = None
    source: str = "snapcomplete"

    def __post_init__(self) -> None:
        if len(self.def_ids) != 12 or len(set(self.def_ids)) != 12:
            raise ValueError("meta deck must contain 12 unique card def ids")
        if self.matches < 0 or self.wins < 0:
            raise ValueError("match and win counts must be non-negative")

    @property
    def key(self) -> str:
        return hashlib.sha256("|".join(sorted(self.def_ids)).encode()).hexdigest()[:16]

    @property
    def win_rate(self) -> float:
        return self.wins / self.matches if self.matches else 0.0

    @property
    def cube_rate(self) -> float:
        return (self.cubes_won - self.cubes_lost) / self.matches if self.matches else 0.0


def dedupe_decks(decks: Iterable[MetaDeck]) -> list[MetaDeck]:
    best: dict[str, MetaDeck] = {}
    for deck in decks:
        current = best.get(deck.key)
        ranking = (deck.matches, deck.players, deck.win_rate, deck.cube_rate)
        if current is None:
            best[deck.key] = deck
            continue
        current_ranking = (current.matches, current.players, current.win_rate, current.cube_rate)
        if ranking > current_ranking:
            best[deck.key] = deck
    return sorted(best.values(), key=lambda deck: deck.key)


def select_ranked_deck(
    decks: Iterable[MetaDeck],
    *,
    min_games: int = 250,
    rank: int = 1,
) -> MetaDeck:
    if rank < 1:
        raise ValueError("deck rank must be at least 1")
    eligible = [deck for deck in dedupe_decks(decks) if deck.matches >= min_games]
    if not eligible:
        raise ValueError(f"no SnapComplete deck has at least {min_games} matches")
    ranked = sorted(
        eligible,
        key=lambda deck: (deck.win_rate, deck.matches, deck.cube_rate, deck.players, deck.key),
        reverse=True,
    )
    if rank > len(ranked):
        raise ValueError(
            f"SnapComplete has only {len(ranked)} eligible decks; rank {rank} is unavailable"
        )
    return ranked[rank - 1]


def select_fixed_deck(decks: Iterable[MetaDeck], *, min_games: int = 250) -> MetaDeck:
    return select_ranked_deck(decks, min_games=min_games, rank=1)


def train_test_split(
    decks: Sequence[MetaDeck],
    *,
    seed: int = 0,
    test_fraction: float = 0.2,
) -> tuple[list[MetaDeck], list[MetaDeck]]:
    unique = dedupe_decks(decks)
    if len(unique) < 2:
        raise ValueError("at least two unique meta decks are required")
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be between zero and one")
    ranked = sorted(
        unique,
        key=lambda deck: hashlib.sha256(f"{seed}:{deck.key}".encode()).hexdigest(),
    )
    test_count = max(1, min(len(ranked) - 1, round(len(ranked) * test_fraction)))
    test_keys = {deck.key for deck in ranked[:test_count]}
    train = [deck for deck in unique if deck.key not in test_keys]
    test = [deck for deck in unique if deck.key in test_keys]
    return train, test


def _urllib_post(method: str, payload: dict[str, Any]) -> Any:
    request = urllib.request.Request(
        RPC_ROOT + method,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "Accept": "application/json",
            "Content-Type": "application/json",
            "apikey": PUBLIC_KEY,
            "Authorization": f"Bearer {PUBLIC_KEY}",
            "User-Agent": "SNAP-Data-Hub/0.1 personal-validation",
        },
    )
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=40) as response:  # noqa: S310
                return json.loads(response.read())
        except (
            TimeoutError,
            urllib.error.URLError,
        ) as exc:
            last_error = exc
            if attempt == 2:
                break
            time.sleep(1.0 + attempt)
    assert last_error is not None
    raise last_error


class SnapCompleteMetaClient:
    def __init__(
        self,
        post: Callable[[str, dict[str, Any]], Any] | None = None,
    ):
        self.post = post or _urllib_post

    def fetch(
        self,
        *,
        mode: str = "ranked-infinite",
        period: str = "week",
        min_games: int = 250,
    ) -> list[MetaDeck]:
        dictionary = self.post("get_card_dictionary", {})
        names = {int(card_id): str(name) for card_id, name in dictionary}
        snapshot = self.post(
            "get_deck_snapshot_v4",
            {
                "p_period": period,
                "p_mode_filter": mode,
                "p_min_games": min_games,
                "p_sort": "m",
                "p_sort_dir": "desc",
                "p_limit": 5000,
            },
        )
        decks: list[MetaDeck] = []
        for row in snapshot.get("decks") or []:
            if not isinstance(row, list) or len(row) < 7:
                continue
            card_ids = [int(card_id) for card_id in row[0]]
            if len(card_ids) != 12 or any(card_id not in names for card_id in card_ids):
                continue
            decks.append(
                MetaDeck(
                    def_ids=tuple(names[card_id] for card_id in card_ids),
                    players=int(row[1]),
                    matches=int(row[2]),
                    wins=int(row[3]),
                    cubes_won=int(row[5]),
                    cubes_lost=int(row[6]),
                    deck_id=int(row[12]) if len(row) > 12 and row[12] is not None else None,
                )
            )
        return dedupe_decks(decks)


def load_saved_opponent_decks(path: Path) -> list[tuple[str, ...]]:
    """Load canonical opponent decks from a training deck-stats report."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("deck stats payload must be an object")
    decks: set[tuple[str, ...]] = set()
    for key in payload:
        parts = tuple(
            part for part in str(key).split("|") if part
        )
        if len(parts) == 12 and len(set(parts)) == 12:
            decks.add(tuple(sorted(parts)))
    if not decks:
        raise ValueError("deck stats contain no valid 12-card opponent decks")
    return sorted(decks)
