from types import SimpleNamespace

from snapbot.cards import default_registry
from snapbot.ml.policy_agent import FinalTurnRetreatGuardAgent
from snapbot.types import Action, ActionType


class _EndTurnAgent:
    def act(self, _observation, _legal_actions):
        return Action.end_turn()


def _observation(
    *,
    own: list[int],
    enemy: list[int],
    turn: int = 6,
    hand: list[dict] | None = None,
    retreat_available: bool = True,
    location: str = "Ruins",
) -> dict:
    return {
        "turn": turn,
        "total_turns": 6,
        "energy": 6,
        "hand": hand or [],
        "board": [[[], [], []], [[], [], []]],
        "lane_power": [own, enemy],
        "locations": [
            {
                "def_id": location,
                "player1_power": own[index],
                "player2_power": enemy[index],
            }
            for index in range(3)
        ],
        "retreat_available": retreat_available,
    }


def test_final_turn_forces_retreat_only_after_losing_power_envelope():
    guard = FinalTurnRetreatGuardAgent(
        _EndTurnAgent(),
        registry=default_registry(),
    )
    observation = _observation(
        own=[0, 0, 0],
        enemy=[10, 10, 10],
    )

    action = guard.act(observation, [Action.end_turn()])

    assert action.type is ActionType.RETREAT
    assessment = guard.last_decision_trace["final_turn_power"]
    assert assessment["should_retreat"] is True
    assert assessment["maximum_extra_power"] == 0


def test_final_turn_does_not_retreat_when_a_play_can_still_win():
    guard = FinalTurnRetreatGuardAgent(
        _EndTurnAgent(),
        registry=default_registry(),
    )
    hand = [{"eid": 1, "def_id": "Hulk", "cost": 6, "power": 12}]
    observation = _observation(
        own=[0, 0, 0],
        enemy=[1, 1, 100],
        hand=hand,
    )

    action = guard.act(
        observation,
        [
            Action.play(1, 0, "Hulk"),
            Action.play(1, 1, "Hulk"),
            Action.end_turn(),
        ],
    )

    assert action.type is ActionType.END_TURN
    assessment = guard.last_decision_trace["final_turn_power"]
    assert assessment["can_win"] is True


def test_final_turn_retreats_when_no_play_can_bridge_the_power_gap() -> None:
    guard = FinalTurnRetreatGuardAgent(
        _EndTurnAgent(),
        registry=default_registry(),
    )
    observation = _observation(
        own=[12, 7, 0],
        enemy=[10, 20, 0],
    )

    action = guard.act(
        observation,
        [Action.end_turn(), Action.retreat()],
    )

    assessment = guard.last_decision_trace["final_turn_power"]
    assert assessment["maximum_extra_power"] == 0
    assert assessment["can_win"] is False
    assert action.type is ActionType.RETREAT


def test_final_turn_counts_energy_saved_by_a_sunspot_played_this_turn():
    guard = FinalTurnRetreatGuardAgent(
        _EndTurnAgent(),
        registry=default_registry(),
    )
    hand = [{"eid": 1, "def_id": "Sunspot", "cost": 1, "power": 0}]
    observation = _observation(
        own=[4, 5, 0],
        enemy=[8, 1, 0],
        hand=hand,
    )

    action = guard.act(
        observation,
        [
            Action.play(1, 0, "Sunspot"),
            Action.end_turn(),
        ],
    )

    assert action.type is ActionType.END_TURN
    assessment = guard.last_decision_trace["final_turn_power"]
    assert assessment["maximum_extra_power"] == 5
    assert assessment["can_win"] is True


def test_final_turn_uses_conservative_margin_for_unmodeled_effects():
    guard = FinalTurnRetreatGuardAgent(
        _EndTurnAgent(),
        registry=default_registry(),
        power_estimate_margin=6,
    )
    hand = [{"eid": 1, "def_id": "Hulk", "cost": 6, "power": 12}]
    observation = _observation(
        own=[0, 5, 0],
        enemy=[17, 4, 50],
        hand=hand,
    )

    action = guard.act(
        observation,
        [Action.play(1, 0, "Hulk"), Action.end_turn()],
    )

    assessment = guard.last_decision_trace["final_turn_power"]
    assert assessment["maximum_extra_power"] == 12
    assert assessment["power_estimate_margin"] == 6
    assert assessment["can_win"] is True
    assert action.type is ActionType.END_TURN


def test_final_turn_does_not_retreat_before_the_final_turn():
    guard = FinalTurnRetreatGuardAgent(
        _EndTurnAgent(),
        registry=default_registry(),
    )
    observation = _observation(
        own=[0, 0, 0],
        enemy=[10, 10, 10],
        turn=5,
    )

    action = guard.act(observation, [Action.end_turn()])

    assert action.type is ActionType.END_TURN


def test_model_retreat_is_blocked_before_the_final_turn():
    class _RetreatAgent:
        def act(self, _observation, _legal_actions):
            return Action.retreat()

    guard = FinalTurnRetreatGuardAgent(
        _RetreatAgent(),
        registry=default_registry(),
    )
    observation = _observation(
        own=[0, 0, 0],
        enemy=[10, 10, 10],
        turn=5,
    )

    action = guard.act(
        observation,
        [Action.end_turn(), Action.retreat()],
    )

    assert action.type is ActionType.END_TURN
    assert (
        guard.last_decision_trace["guard_layers"][-1]["reason"]
        == "retreat_blocked_before_final_turn"
    )


def test_final_turn_skips_retreat_when_power_outcome_is_uncertain():
    guard = FinalTurnRetreatGuardAgent(
        _EndTurnAgent(),
        registry=default_registry(),
    )
    observation = _observation(
        own=[0, 0, 0],
        enemy=[10, 10, 10],
        location="BarWithNoName",
    )

    action = guard.act(observation, [Action.end_turn()])

    assert action.type is ActionType.END_TURN
    assessment = guard.last_decision_trace["final_turn_power"]
    assert assessment["uncertain_reason"]


def test_claimed_first_fill_location_does_not_block_final_turn_retreat() -> None:
    guard = FinalTurnRetreatGuardAgent(
        _EndTurnAgent(),
        registry=default_registry(),
    )
    observation = _observation(
        own=[12, 7, 0],
        enemy=[10, 20, 0],
        location="Raft",
    )
    observation["locations"][1]["def_id"] = "Ruins"
    observation["locations"][2]["def_id"] = "Ruins"
    observation["locations"][0]["first_fill_available"] = False

    action = guard.act(
        observation,
        [Action.end_turn(), Action.retreat()],
    )

    assessment = guard.last_decision_trace["final_turn_power"]
    assert assessment["uncertain_reason"] is None
    assert action.type is ActionType.RETREAT


def test_final_turn_skips_retreat_when_the_button_is_unavailable():
    guard = FinalTurnRetreatGuardAgent(
        _EndTurnAgent(),
        registry=default_registry(),
    )
    observation = _observation(
        own=[0, 0, 0],
        enemy=[10, 10, 10],
        retreat_available=False,
    )

    action = guard.act(observation, [Action.end_turn()])

    assert action.type is ActionType.END_TURN


def test_final_turn_skips_retreat_when_engine_disallows_it():
    guard = FinalTurnRetreatGuardAgent(
        _EndTurnAgent(),
        registry=default_registry(),
        require_visible_retreat_button=False,
    )
    observation = _observation(
        own=[0, 0, 0],
        enemy=[10, 10, 10],
    )

    action = guard.act(observation, [Action.end_turn()])

    assert action.type is ActionType.END_TURN


def test_final_turn_does_not_retreat_from_a_tied_match():
    guard = FinalTurnRetreatGuardAgent(
        _EndTurnAgent(),
        registry=default_registry(),
    )
    observation = _observation(own=[5, 5, 5], enemy=[5, 5, 5])

    action = guard.act(observation, [Action.end_turn()])

    assert action.type is ActionType.END_TURN


def test_non_strong_guy_model_also_retreats_after_power_envelope_loss():
    guard = FinalTurnRetreatGuardAgent(
        _EndTurnAgent(),
        registry=default_registry(),
        strategy=SimpleNamespace(deck_id="anti-polar-magneto"),
    )
    observation = _observation(
        own=[0, 0, 0],
        enemy=[10, 10, 10],
        hand=[{"eid": 1, "def_id": "Hulk", "cost": 6, "power": 12}],
    )

    action = guard.act(
        observation,
        [Action.play(1, 0, "Hulk"), Action.end_turn()],
    )

    assert action.type is ActionType.RETREAT
    assert (
        guard.last_decision_trace["guard_layers"][-1]["reason"]
        == "final_turn_power_envelope_cannot_win"
    )
