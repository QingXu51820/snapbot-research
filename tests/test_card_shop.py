from pathlib import Path

from snapbot.live.card_shop import CardNameDictionary, pin_requested_cards


GLOSSARY = Path(__file__).resolve().parents[1] / "configs" / "snap-glossary.json"


def test_glossary_maps_card_ids_english_and_chinese() -> None:
    dictionary = CardNameDictionary.load(GLOSSARY)
    offers = [
        {"card_def_id": "LadyDeathstrike", "art_variant_id": "LadyDeathstrike_08"},
        {"card_def_id": "JaneFoster", "art_variant_id": "None"},
        {"card_def_id": "BlackSwan", "art_variant_id": "None"},
    ]

    matched, problems = dictionary.match(
        offers,
        [
            "LadyDeathstrike",
            "夺命女郎",
            "JaneFoster",
            "简·福斯特",
            "黑天鹅",
        ],
    )

    assert not problems
    assert [item["card_def_id"] for item in matched] == [
        "LadyDeathstrike",
        "JaneFoster",
        "BlackSwan",
    ]


def test_fuzzy_search_finds_chinese_english_and_partial_names() -> None:
    dictionary = CardNameDictionary.load(GLOSSARY)
    offers = [
        {"card_def_id": "Supergiant", "art_variant_id": "None"},
        {"card_def_id": "BlackSwan", "art_variant_id": "None"},
        {"card_def_id": "JaneFoster", "art_variant_id": "None"},
    ]

    assert dictionary.suggestions(offers, "超巨")[0]["card_def_id"] == "Supergiant"
    assert dictionary.suggestions(offers, "blak swan")[0]["card_def_id"] == "BlackSwan"
    assert dictionary.suggestions(offers, "简福")[0]["card_def_id"] == "JaneFoster"


def test_pin_verifies_state_and_does_not_unpin_or_guess() -> None:
    class Bridge:
        def __init__(self):
            self.pinned = False
            self.clicks = []

        def card_shop_offers(self):
            return [
                {
                    "item_state_guid": "state",
                    "card_def_id": "BlackSwan",
                    "art_variant_id": "None",
                    "is_pinned": self.pinned,
                    "frozen": self.pinned,
                    "is_pinnable": True,
                    "pin_button_id": 42,
                },
                {
                    "item_state_guid": "other",
                    "card_def_id": "WhiteQueen",
                    "art_variant_id": "WhiteQueen_04",
                    "is_pinned": False,
                    "is_pinnable": True,
                    "pin_button_id": 43,
                },
            ]

        def click(self, button_id):
            self.clicks.append(button_id)
            if button_id == 42:
                self.pinned = True

    bridge = Bridge()
    dictionary = CardNameDictionary.load(GLOSSARY)
    result = pin_requested_cards(
        bridge,
        dictionary,
        ["黑天鹅", "白皇后", "不存在的卡"],
        sleep=lambda _seconds: None,
    )

    assert bridge.clicks == [42]
    assert result.locked == ("BlackSwan",)
    assert result.problems == (
        "未在当前 Card 商店找到：白皇后",
        "未在当前 Card 商店找到：不存在的卡",
    )
