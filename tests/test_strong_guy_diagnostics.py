from __future__ import annotations

from types import SimpleNamespace

from snapbot.ml.strong_guy_diagnostics import (
    aggregate_strong_guy_diagnostics,
    analyze_strong_guy_events,
    analyze_strong_guy_state,
    behavior_regression_blockers,
    location_hazard_kinds,
    strong_guy_diagnostics_for_match,
)
from snapbot.ml.promotion import promotion_decision


def test_blade_discard_before_strong_guy_is_reported() -> None:
    record = analyze_strong_guy_events(
        [
            {"event": "play", "player": 0, "def_id": "Blade", "turn": 1},
            {"event": "play", "player": 0, "def_id": "StrongGuy", "turn": 4},
        ]
    )

    assert record["blade_early_plays"] == 1
    assert record["strong_guy_online_after_blade"] == 1


def _state(
    *,
    hand_count: int,
    strong_guy: bool,
    ant_man_full: bool,
    locations: list[str],
    cards: list[tuple[int, str, int]],
) -> SimpleNamespace:
    class Card:
        def __init__(self, owner, def_id, location):
            self.owner = owner
            self.def_id = def_id
            self.location = location

    board = []
    if strong_guy:
        board.append(["StrongGuy"])
    if ant_man_full:
        board.append(["AntMan", "B", "C", "D"])
    state = SimpleNamespace(
        players=[
            SimpleNamespace(
                lanes=board,
                hand=[str(index) for index in range(hand_count)],
            ),
            SimpleNamespace(lanes=[], hand=[]),
        ],
        cards={
            100 + index: Card(card[0], card[1], card[2])
            for index, card in enumerate(cards)
        },
        locations=[
            SimpleNamespace(def_id=location) for location in locations
        ],
    )
    return state


def test_strong_guy_state_reports_payoff_and_ant_man_fill() -> None:
    state = _state(
        hand_count=1,
        strong_guy=True,
        ant_man_full=True,
        locations=[],
        cards=[],
    )

    record = analyze_strong_guy_state(state)

    assert record["strong_guy_payoff"] == 1
    assert record["ant_man_filled"] == 1


def test_strong_guy_state_reports_hostile_location_misplays() -> None:
    state = _state(
        hand_count=2,
        strong_guy=False,
        ant_man_full=False,
        locations=["Knowhere", "IsleOfSilence"],
        cards=[
            (0, "AmericaChavez", 0),
            (0, "KaZar", 1),
        ],
    )

    record = analyze_strong_guy_state(state)

    assert record["reveal_misplays"] == 1
    assert record["ongoing_misplays"] == 1


def test_diagnostics_for_match_merges_event_and_state_metrics() -> None:
    state = _state(
        hand_count=1,
        strong_guy=True,
        ant_man_full=False,
        locations=[],
        cards=[],
    )
    record = strong_guy_diagnostics_for_match(
        state,
        events=[
            {"event": "play", "player": 0, "def_id": "Blade", "turn": 6},
        ],
        action_metrics={"end_turn_with_play": 1},
    )

    assert record["blade_plays"] == 1
    assert record["strong_guy_payoff"] == 1
    assert record["end_turn_with_play"] == 1


def test_aggregate_diagnostics_by_opponent_and_location() -> None:
    report = aggregate_strong_guy_diagnostics(
        [
            {
                "opponent_class": "calibrated",
                "location_triplet": ["Knowhere"],
                "strong_guy_diagnostics": {
                    "strong_guy_payoff": 1,
                    "blade_early_plays": 0,
                    "ant_man_filled": 1,
                    "end_turn_with_play": 0,
                    "reveal_misplays": 0,
                    "ongoing_misplays": 0,
                },
            }
        ]
    )

    assert report["by_opponent_category"]["calibrated"]["matches"] == 1
    assert report["by_location"]["Knowhere"]["strong_guy_buff_rate"] == 1.0


def test_behavior_regression_blockers_reject_regressions() -> None:
    blockers = behavior_regression_blockers(
        {
            "early_blade_rate": 0.10,
            "strong_guy_buff_rate": 0.70,
            "end_turn_with_play_rate": 0.05,
            "hostile_location_violation_rate": 0.01,
        },
        {
            "early_blade_rate": 0.13,
            "strong_guy_buff_rate": 0.66,
            "end_turn_with_play_rate": 0.07,
            "hostile_location_violation_rate": 0.05,
        },
    )

    assert len(blockers) == 4


def test_location_hazard_kinds_are_effect_driven() -> None:
    from snapbot.cards import default_registry

    assert "destroy_on_play" in location_hazard_kinds(
        "DeathsDomain",
        default_registry(),
    )
    assert "ongoing_disabled" in location_hazard_kinds(
        "DeepSpace",
        default_registry(),
    )
    assert "placement_limit" in location_hazard_kinds(
        "Flooded",
        default_registry(),
    )


def test_swordmaster_discard_of_setup_card_is_measured() -> None:
    class Card:
        def __init__(self, def_id: str) -> None:
            self.def_id = def_id

    record = analyze_strong_guy_events(
        [
            {"event": "play", "player": 0, "def_id": "SwordMaster", "turn": 6},
            {"event": "discard", "owner": 0, "eid": 9, "cause": "discard", "turn": 6},
        ],
        cards={9: Card("Sunspot")},
    )

    assert record["swordmaster_discard_setup"] == 1


def test_promotion_rejects_behavior_regression() -> None:
    report = {
        "candidate_win_rate": 0.80,
        "champion_win_rate": 0.30,
        "candidate_mean_cubes": 0.5,
        "champion_mean_cubes": -0.5,
        "gain": 0.5,
        "gain_ci95": [0.4, 0.6],
        "groups": {"greedy": {"gain": 0.5}},
        "candidate_strong_guy_diagnostics": {
            "overall": {
                "early_blade_rate": 0.13,
                "strong_guy_buff_rate": 0.70,
                "end_turn_with_play_rate": 0.02,
                "hostile_location_violation_rate": 0.01,
            }
        },
        "champion_strong_guy_diagnostics": {
            "overall": {
                "early_blade_rate": 0.10,
                "strong_guy_buff_rate": 0.70,
                "end_turn_with_play_rate": 0.02,
                "hostile_location_violation_rate": 0.01,
            }
        },
    }

    decision = promotion_decision(report, pure_no_snap=True)

    assert decision["accepted"] is False
    assert decision["reason"] == "behavior_regression"
    assert decision["behavior_blockers"]


def test_behavior_gate_blocks_hostile_location_cohort_regression() -> None:
    blockers = behavior_regression_blockers(
        {
            "early_blade_rate": 0.10,
            "strong_guy_buff_rate": 0.70,
            "end_turn_with_play_rate": 0.05,
            "hostile_location_violation_rate": 0.10,
        },
        {
            "early_blade_rate": 0.10,
            "strong_guy_buff_rate": 0.70,
            "end_turn_with_play_rate": 0.05,
            "hostile_location_violation_rate": 0.10,
        },
        baseline_by_location={
            "Death's Domain": {
                "hostile_location_violation_rate": 0.10,
            }
        },
        candidate_by_location={
            "Death's Domain": {
                "hostile_location_violation_rate": 0.14,
            }
        },
    )

    assert any("Death's Domain" in blocker for blocker in blockers)
