from snapbot.knowledge.abilities import extract_ability


def test_extracts_destroy_trigger_and_effect():
    record = extract_ability(
        {
            "defId": "Carnage",
            "name": "Carnage",
            "description": "<b>On Reveal:</b> Destroy your other cards here. +2 Power for each destroyed.",
            "cost": 2,
            "power": 2,
            "series": 3,
        }
    )
    assert "on_reveal" in record.events
    assert "destroy" in record.effects
    assert "power" in record.effects
    assert "here" in record.targets
