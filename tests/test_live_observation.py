import json

from snapbot.collectors.synthetic import build_game_state
from snapbot.live.observation import LivePhase, LiveObservationSource


def test_completed_fixture_is_reported_finished(tmp_path):
    state = build_game_state()
    (tmp_path / "GameState.json").write_text(json.dumps(state), encoding="utf-8")
    source = LiveObservationSource(tmp_path)
    observation = source.observe()
    assert observation is not None
    assert observation.phase == LivePhase.MATCH_ENDED


def test_missing_state_returns_none(tmp_path):
    assert LiveObservationSource(tmp_path).observe() is None


def test_in_match_fixture_hides_opponent_and_builds_actions(tmp_path):
    state = build_game_state()
    game = state["RemoteGame"]["GameState"]
    game.pop("ClientResultMessage", None)
    game["_turn"] = 2
    state["RemoteGame"]["ClientPlayerInfo"]["CardsDrawn"].append(
        {"CardDefId": "Hulk", "TurnDrawn": 2}
    )
    (tmp_path / "GameState.json").write_text(json.dumps(state), encoding="utf-8")

    observation = LiveObservationSource(tmp_path, cost_lookup=lambda _: 0).observe()

    assert observation is not None
    assert observation.phase == LivePhase.IN_MATCH
    assert observation.turn == 2
    assert any(action.kind == "play" for action in observation.legal_actions)
    assert all(
        card["hidden"] and not card["def_id"] for card in observation.board[1][0]
    )


def test_unknown_cost_does_not_create_play_action(tmp_path):
    state = build_game_state()
    game = state["RemoteGame"]["GameState"]
    game.pop("ClientResultMessage", None)
    game["_turn"] = 2
    (tmp_path / "GameState.json").write_text(json.dumps(state), encoding="utf-8")

    observation = LiveObservationSource(tmp_path).observe()

    assert observation is not None
    assert not any(action.kind == "play" for action in observation.legal_actions)
    assert any(warning == "card costs unavailable" for warning in observation.visible_warnings)


def test_live_hand_exposes_current_and_initial_cost(tmp_path):
    state = build_game_state()
    game = state["RemoteGame"]["GameState"]
    game.pop("ClientResultMessage", None)
    game["_turn"] = 2
    state["RemoteGame"]["ClientPlayerInfo"]["CardsDrawn"].append(
        {
            "CardDefId": "Hulk",
            "TurnDrawn": 2,
            "Cost": 2,
            "DefCost": 6,
        }
    )
    (tmp_path / "GameState.json").write_text(
        json.dumps(state),
        encoding="utf-8",
    )

    observation = LiveObservationSource(tmp_path).observe()

    assert observation is not None
    hulk = next(
        card for card in observation.hand if card["def_id"] == "Hulk"
    )
    assert hulk["cost"] == 2
    assert hulk["initial_cost"] == 6
