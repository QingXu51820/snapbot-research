from snapbot.cards import Registry
from snapbot.engine.effects import triggered_sources
from snapbot.engine.state import LocationInPlay, MatchState


def _registry() -> Registry:
    return Registry.from_json(
        [
            {
                "card_def_id": "Hulk",
                "name": "Hulk",
                "cost": 6,
                "power": 12,
                "series": "test",
                "triggers": [
                    {
                        "event": "on_reveal",
                        "effects": [{"op": "draw", "count": 1}],
                    }
                ],
            }
        ],
        [
            {
                "def_id": "Restricted",
                "name": "Restricted",
                "effects": [
                    {"op": "location_block_cost_le", "amount": 3},
                    {"op": "location_capacity", "amount": 1},
                ],
            },
            {
                "def_id": "NoReveal",
                "name": "No Reveal",
                "effects": [{"op": "location_block_on_reveal"}],
            },
        ],
    )


def test_location_restrictions_apply_to_play_and_capacity():
    registry = _registry()
    state = MatchState(registry=registry)
    state.locations = [
        LocationInPlay("Restricted", revealed=True),
        LocationInPlay("Restricted", revealed=True),
        LocationInPlay("Restricted", revealed=True),
    ]
    state.turn = 3
    state.players[0].energy = 6
    hulk = state.new_card("Hulk", 0, "hand")
    state.players[0].hand.append(hulk)
    small = state.new_card("Hulk", 0, "hand")
    state.cards[small].cost_delta = -3
    state.players[0].hand.append(small)

    assert not state.can_play(0, small, 0)
    assert state.can_play(0, hulk, 0)
    first = state.new_card("Hulk", 0, "board", location=0)
    state.players[0].lanes[0].append(first)
    assert state.lane_capacity_reached(0, 0)


def test_location_can_block_on_reveal():
    state = MatchState(registry=_registry())
    state.locations = [
        LocationInPlay("NoReveal", revealed=True),
        LocationInPlay("Restricted", revealed=True),
        LocationInPlay("Restricted", revealed=True),
    ]
    hulk = state.new_card("Hulk", 0, "board", location=0)
    state.cards[hulk].revealed = True
    state.players[0].lanes[0].append(hulk)

    assert triggered_sources(state, "on_reveal", card=hulk) == []


def test_scheduled_location_effect_sets_power_at_configured_turn():
    registry = Registry.from_json(
        [{"card_def_id": "Hulk", "name": "Hulk", "cost": 6, "power": 12, "series": "test"}],
        [
            {
                "def_id": "Camelot",
                "name": "Camelot",
                "effects": [
                    {
                        "op": "location_scheduled_effect",
                        "turn": 3,
                        "effects": [{"op": "set_power_here", "amount": 5}],
                    }
                ],
            }
        ],
    )
    state = MatchState(registry=registry)
    state.locations = [LocationInPlay("Camelot", revealed=True) for _ in range(3)]
    hulk = state.new_card("Hulk", 0, "board", location=0)
    state.cards[hulk].revealed = True
    state.players[0].lanes[0].append(hulk)
    state.turn = 3

    from snapbot.engine.rules import resolve_turn

    resolve_turn(state)

    assert state.card_power(hulk) >= 5
