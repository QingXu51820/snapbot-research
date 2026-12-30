import random

import pytest

from snapbot.cards import default_registry
from snapbot.cards.registry import Registry
from snapbot.engine.env import MatchConfig, SnapEnv, default_deck
from snapbot.engine.effects import run_effects
from snapbot.engine.rules import (
    RuleSpec,
    _assign_next_priority,
    new_match,
)
from snapbot.engine.state import LocationInPlay, MatchState
from snapbot.types import Action, ActionType

REGISTRY = default_registry()
DECK = default_deck(REGISTRY)


def make_env(seed: int = 1) -> SnapEnv:
    env = SnapEnv(
        MatchConfig(
            deck0=tuple(DECK),
            deck1=tuple(DECK),
            seed=seed,
            registry=REGISTRY,
            location_def_ids=("Ruins",),
        )
    )
    env.reset()
    return env


def test_turn_one_draws_and_energy():
    env = make_env()
    obs = env.observation()
    assert obs["turn"] == 1
    assert obs["energy"] == 1
    assert len(obs["hand"]) == 4
    assert sum(1 for loc in obs["locations"] if loc["revealed"]) == 1


def test_legal_actions_respect_energy_and_capacity():
    env = make_env(seed=5)
    legal = env.legal_actions()
    plays = [a for a in legal if a.type is ActionType.PLAY]
    assert plays
    for action in plays:
        card = next(c for c in env.observation()["hand"] if c["eid"] == action.card_eid)
        assert card["cost"] <= env.observation()["energy"]
    assert any(a.type is ActionType.END_TURN for a in legal)
    assert any(a.type is ActionType.SNAP for a in legal)


def test_lane_capacity_is_enforced():
    state = MatchState(seed=1)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    state.turn = 3
    state.players[0].energy = 10
    for _ in range(4):
        eid = state.new_card("MistyKnight", 0, "hand")
        state.players[0].hand.append(eid)
        assert state.play_card(0, eid, 0)
    extra = state.new_card("MistyKnight", 0, "hand")
    state.players[0].hand.append(extra)
    assert not state.can_play(0, extra, 0)
    assert state.can_play(0, extra, 1)


def test_cyclops_doomsday_energy_gate_and_optic_blast_affliction() -> None:
    registry = Registry.from_json(
        [
            {
                "card_def_id": "CyclopsDoomsday",
                "name": "Cyclops Doomsday",
                "cost": 3,
                "power": 5,
                "triggers": [
                    {
                        "event": "start_of_turn",
                        "condition": {"op": "energy_at_least", "n": 6},
                        "effects": [
                            {
                                "op": "add_to_hand",
                                "source": "card_def",
                                "card_def_id": "OpticBlast",
                                "count": 1,
                            }
                        ],
                    }
                ],
            },
            {
                "card_def_id": "OpticBlast",
                "name": "Optic Blast",
                "cost": 2,
                "power": 0,
                "triggers": [
                    {
                        "event": "on_reveal",
                        "effects": [
                            {
                                "op": "afflict_random_enemy_here",
                                "amount": -7,
                            }
                        ],
                    }
                ],
            },
            {
                "card_def_id": "Hulk",
                "name": "Hulk",
                "cost": 6,
                "power": 12,
            },
        ],
        [{"def_id": "Ruins", "name": "Ruins"}],
    )
    state = MatchState(seed=1, registry=registry)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    state.turn = 1
    player = state.players[0]
    cyclops = state.new_card("CyclopsDoomsday", 0, "board", location=0)
    state.cards[cyclops].revealed = True
    player.lanes[0].append(cyclops)

    player.energy = 5
    run_effects(state, cyclops, "start_of_turn", location=0, player=0)
    assert not any(
        state.cards[eid].def_id == "OpticBlast" for eid in player.hand
    )

    player.energy = 6
    run_effects(state, cyclops, "start_of_turn", location=0, player=0)
    assert any(
        state.cards[eid].def_id == "OpticBlast" for eid in player.hand
    )

    enemy = state.new_card("Hulk", 1, "board", location=0)
    state.cards[enemy].revealed = True
    state.players[1].lanes[0].append(enemy)
    blast = next(
        eid for eid in player.hand if state.cards[eid].def_id == "OpticBlast"
    )
    player.hand.remove(blast)
    state.cards[blast].zone = "board"
    state.cards[blast].location = 0
    state.cards[blast].revealed = True
    player.lanes[0].append(blast)
    run_effects(state, blast, "on_reveal", location=0, player=0)

    assert state.card_power(enemy) == 5


def test_retreat_cube_math():
    state = MatchState(seed=1)
    state.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    state.retreat_player = 1
    state.stake_snaps = 1  # stake = 2
    state.finish()
    assert state.winner == 0
    assert state.cubes == 1
    state2 = MatchState(seed=1)
    state2.locations = [LocationInPlay("Ruins", revealed=True) for _ in range(3)]
    state2.retreat_player = 0
    state2.stake_snaps = 2  # stake = 4
    state2.finish()
    assert state2.winner == 1
    assert state2.cubes == 2


def _state_with_lane_powers(
    powers: tuple[tuple[int, int, int], tuple[int, int, int]],
) -> MatchState:
    state = MatchState(seed=7)
    state.locations = [
        LocationInPlay("Ruins", revealed=True) for _ in range(3)
    ]
    state.turn = 2
    for owner in range(2):
        for lane in range(3):
            eid = state.new_card("Hulk", owner, "board", location=lane)
            state.cards[eid].revealed = True
            state.cards[eid].flags["base_power_override"] = powers[owner][lane]
            state.players[owner].lanes[lane].append(eid)
    return state


def test_priority_uses_lane_wins_before_total_power():
    state = _state_with_lane_powers(((5, 5, 0), (1, 1, 100)))

    _assign_next_priority(state)

    assert state.players[0].priority is True
    assert state.players[1].priority is False


def test_priority_uses_total_power_when_lane_wins_tie():
    state = _state_with_lane_powers(((5, 1, 0), (1, 5, 100)))

    _assign_next_priority(state)

    assert state.players[0].priority is False
    assert state.players[1].priority is True


def test_priority_is_random_only_when_lane_wins_and_total_power_tie():
    state = _state_with_lane_powers(((5, 1, 2), (1, 5, 2)))

    class FixedRandom:
        @staticmethod
        def randrange(stop):
            assert stop == 2
            return 1

    state.rng = FixedRandom()
    _assign_next_priority(state)

    assert state.players[0].priority is False
    assert state.players[1].priority is True


def test_stake_cap():
    state = MatchState(seed=1)
    state.stake_snaps = 5
    assert state.current_stake() == 8


def test_match_ends_by_turn_limit():
    env = make_env(seed=3)
    state = env.state
    assert state is not None
    rng = random.Random(0)
    for _ in range(400):
        legal = env.legal_actions()
        if not legal:
            break
        if env.step(rng.choice(legal)).done:
            break
    assert state.finished
    assert state.turn <= state.total_turns
    assert state.winner in (0, 1, None)


def test_determinism_same_seed_same_log():
    logs = []
    for _ in range(2):
        env = make_env(seed=11)
        rng = random.Random(4)
        for _ in range(200):
            legal = env.legal_actions()
            if not legal:
                break
            result = env.step(rng.choice(legal))
            if result.done:
                break
        assert env.state is not None
        logs.append((env.state.winner, env.state.cubes, len(env.state.log)))
    assert logs[0] == logs[1]


def test_illegal_action_raises():
    env = make_env(seed=2)
    hand = env.observation()["hand"]
    expensive = next((card for card in hand if card["cost"] > env.observation()["energy"]), None)
    if expensive is None:
        pytest.skip("no expensive card in opening hand")
    with pytest.raises(ValueError):
        env.step(Action.play(expensive["eid"], 0, expensive["def_id"]))
