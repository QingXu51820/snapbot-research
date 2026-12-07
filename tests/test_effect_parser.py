from snapbot.catalog.compiler import parse_effect_text


def test_effect_parser_extracts_event_clauses_and_values():
    parsed = parse_effect_text(
        "On Reveal: Destroy one of your other cards here. Draw a card."
    )

    assert parsed.event == "on_reveal"
    assert [clause.verb for clause in parsed.clauses] == ["destroy", "draw"]
    assert parsed.clauses[0].counts == {"cards": 1}
    assert parsed.clauses[1].counts == {"cards": 1}
    assert "your other cards here" in parsed.clauses[0].targets


def test_effect_parser_handles_ongoing_condition_and_empty_text():
    parsed = parse_effect_text(
        "Ongoing: +2 Power for each card in your opponent's hand."
    )
    empty = parse_effect_text("")

    assert parsed.event == "ongoing"
    assert parsed.clauses[0].verb == "modify_power"
    assert parsed.clauses[0].amounts == {"power": 2}
    assert parsed.clauses[0].conditions == ("for each card in your opponent's hand",)
    assert empty.event == "passive"
    assert empty.clauses[0].kind == "passive"


def test_effect_parser_keeps_quoted_flavor_as_one_passive_clause():
    parsed = parse_effect_text('"Foolish rabble! You are beneath me!"')

    assert parsed.event == "passive"
    assert len(parsed.clauses) == 1
    assert parsed.clauses[0].kind == "passive"


def test_effect_parser_preserves_trigger_phrase_and_maps_cost_changes():
    parsed = parse_effect_text(
        "After you play a card here, give it +2 Power. On turn 3, reduce its Cost by 1."
    )

    assert parsed.event == "triggered"
    assert "after you play a card here" in parsed.trigger.casefold()
    assert parsed.clauses[0].verb == "modify_power"
    assert parsed.clauses[1].verb == "modify_cost"
