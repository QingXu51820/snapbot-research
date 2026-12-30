from __future__ import annotations

import json
from pathlib import Path

import pytest

from snapbot.deck_code import compact_card_code, encode_deck_code


ROOT = Path(__file__).resolve().parent.parent


STRONG_GUY_ORDER = (
    "StrongGuy",
    "SwordMaster",
    "KaZar",
    "BlueMarvel",
    "AntMan",
    "AmericaChavez",
    "SquirrelGirl",
    "Blade",
    "Angela",
    "Bishop",
    "Sunspot",
    "Iceman",
)


def test_compact_card_code_removes_only_lowercase_vowels() -> None:
    assert compact_card_code("StrongGuy") == "StrngG9"
    assert compact_card_code("BlueMarvel") == "BlMrvlA"
    assert compact_card_code("AmericaChavez") == "AmrcChvzD"
    assert compact_card_code("AntiPolarMagneto") == "AntPlrMgnt10"


def test_encode_matches_official_strong_guy_deck_code() -> None:
    assert encode_deck_code(STRONG_GUY_ORDER) == (
        "U3RybmdHOSxTd3JkTXN0ckIsS1pyNSxCbE1ydmxBLEFudE1uNixBbXJj"
        "Q2h2ekQsU3FycmxHcmxDLEJsZDUsQW5nbDYsQnNocDYsU25zcHQ3LEljbW42"
    )


def test_encode_new_sabah_dump_deck_code() -> None:
    cards = (
        "CaptainBritain",
        "CalibanHorseman",
        "Jubilee",
        "ArthurPendragon",
        "EnSabahNur",
        "CaptainMarvel",
        "IronLad",
        "DragonLord",
        "Gorr",
        "AntiPolarMagneto",
        "DrDoomDoomsday",
        "SirPercyBlackKnight",
    )
    assert encode_deck_code(cards) == (
        "Q3B0bkJydG5FLENsYm5IcnNtbkYsSmJsNyxBcnRoclBuZHJnbkYsRW5TYmhO"
        "ckEsQ3B0bk1ydmxELElybkxkNyxEcmduTHJkQSxHcnI0LEFudFBsck1nbnQx"
        "MCxEckRtRG1zZEUsU3JQcmNCbGNrS25naHQxMw=="
    )


def test_stored_new_sabah_dump_code_matches_encoder() -> None:
    payload = json.loads(
        (ROOT / "runs" / "new-sabah-dump.deck.json").read_text(
            encoding="utf-8"
        )
    )
    assert payload["deck_code"] == encode_deck_code(payload["card_def_ids"])


def test_encode_preserves_card_order() -> None:
    forward = encode_deck_code(STRONG_GUY_ORDER)
    reverse = encode_deck_code(reversed(STRONG_GUY_ORDER))
    assert reverse != forward


@pytest.mark.parametrize(
    ("cards", "message"),
    [
        (("AntMan",), "exactly 12"),
        (("AntMan", "AntMan") + STRONG_GUY_ORDER[:10], "duplicate"),
        (("AntMan",) + STRONG_GUY_ORDER[1:], "duplicate"),
        (("AntMän",) + STRONG_GUY_ORDER[1:], "ASCII"),
        (("",) + STRONG_GUY_ORDER[1:], "non-empty"),
    ],
)
def test_encode_rejects_invalid_card_lists(
    cards: tuple[str, ...],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        encode_deck_code(cards)
