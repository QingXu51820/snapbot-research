"""Command-line encoder for compact MARVEL SNAP deck-sharing codes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from snapbot.cards import default_registry
from snapbot.catalog import CatalogStore
from snapbot.deck_code import encode_deck_code
from snapbot.paths import DATA_DIR


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Encode 12 card definition IDs or display names as the compact "
            "deck code used by the installed SNAP client."
        ),
    )
    parser.add_argument(
        "cards",
        nargs="*",
        help="card definition IDs or English display names, in deck order",
    )
    parser.add_argument(
        "--deck-json",
        type=Path,
        help="read card_def_ids from an existing deck JSON file",
    )
    parser.add_argument(
        "--catalog-root",
        type=Path,
        default=DATA_DIR / "catalog",
        help="catalogue used to canonicalize and validate the cards",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.deck_json is not None and args.cards:
        raise SystemExit("use either --deck-json or explicit cards, not both")

    if args.deck_json is not None:
        payload = json.loads(args.deck_json.read_text(encoding="utf-8"))
        raw_cards = payload.get("card_def_ids")
        if not isinstance(raw_cards, list):
            raise SystemExit("deck JSON has no card_def_ids list")
    else:
        raw_cards = args.cards

    snapshot = CatalogStore(args.catalog_root).load_current()
    if snapshot is None:
        raise SystemExit(
            f"no active card catalogue at {args.catalog_root}; run catalog-sync"
        )
    registry = default_registry().from_snapshot(snapshot)

    canonical: list[str] = []
    for value in raw_cards:
        card = registry.try_card(str(value))
        if card is None:
            raise SystemExit(f"unknown card definition or name: {value}")
        if card.token:
            raise SystemExit(f"token card cannot occupy a deck: {value}")
        canonical.append(card.card_def_id)

    try:
        code = encode_deck_code(canonical)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    print(code)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
