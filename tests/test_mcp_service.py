from snapbot.knowledge.abilities import AbilityIndex
from snapbot.mcp.service import SnapToolService


class Source:
    def __init__(self, value):
        self.value = value

    def observe(self):
        return self.value


def test_get_card_returns_visible_catalogue_record():
    abilities = AbilityIndex.from_records(
        [
            {
                "defId": "Hulk",
                "name": "Hulk",
                "description": "Big.",
                "cost": 6,
                "power": 12,
                "series": 1,
            }
        ]
    )
    service = SnapToolService(Source(None), None, abilities, None, None, "v1")
    card = service.get_card("Hulk")
    assert card["name"] == "Hulk"
    assert card["cost"] == 6
    assert card["catalog_version"] == "v1"
