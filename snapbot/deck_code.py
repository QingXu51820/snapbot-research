"""Encode the compact deck-sharing codes used by the SNAP client."""

from __future__ import annotations

import base64
from collections.abc import Iterable


_REMOVED_VOWELS = frozenset("aeiouy")
_DECK_SIZE = 12


def compact_card_code(card_def_id: str) -> str:
    """Return the client's short code for one canonical ``CardDefId``.

    The client removes lowercase vowels, then appends the original ID length
    as uppercase hexadecimal. Uppercase vowels are retained.
    """

    if not isinstance(card_def_id, str) or not card_def_id:
        raise ValueError("card definition ID must be a non-empty string")
    if not card_def_id.isascii():
        raise ValueError(f"card definition ID must be ASCII: {card_def_id!r}")
    consonants = "".join(
        character
        for character in card_def_id
        if character not in _REMOVED_VOWELS
    )
    return f"{consonants}{len(card_def_id):X}"


def encode_deck_code(card_def_ids: Iterable[str]) -> str:
    """Encode twelve ordered card definition IDs as a client deck code."""

    cards = tuple(card_def_ids)
    if len(cards) != _DECK_SIZE:
        raise ValueError(f"a deck code requires exactly {_DECK_SIZE} cards")
    if len(set(cards)) != len(cards):
        raise ValueError("a deck code cannot contain duplicate cards")

    payload = ",".join(compact_card_code(card) for card in cards)
    encoded = base64.b64encode(payload.encode("ascii"))
    return encoded.decode("ascii")
