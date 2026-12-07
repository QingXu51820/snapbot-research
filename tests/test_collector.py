import json
from pathlib import Path

from snapbot.collectors.calibration import calibrate
from snapbot.collectors.client_state import ClientStateReader, deref
from snapbot.collectors.parser import parse_episode, parse_match_state
from snapbot.collectors.recorder import Recorder, RecorderConfig, import_episode_file
from snapbot.collectors.synthetic import build_game_state, build_schema_state
from snapbot.collectors.viewer import render_episode


def test_parse_synthetic_episode():
    payload = build_game_state(local_snaps=[3], opponent_snaps=[5], final_cube_value=4)
    episode = parse_episode(payload, local_account_id="local-account")
    assert episode.match_id == "demo-game-1"
    assert episode.winner == 0
    assert episode.cubes == 4
    assert episode.reconstruction["local_cards_played"] == 6
    assert episode.reconstruction["opponent_cards_played"] == 6
    assert episode.reconstruction["local_snap_turns"] == [3]
    assert episode.reconstruction["opponent_snap_turns"] == [5]
    assert len(episode.states) == 6
    final = episode.states[-1]
    assert len(final.board[0][0]) == 3
    assert final.stake == 4


def test_parse_without_account_id_uses_default():
    payload = build_game_state()
    episode = parse_episode(payload)
    assert episode.states
    assert episode.winner == 0


def test_viewer_renders_turns():
    episode = parse_episode(build_game_state(), local_account_id="local-account")
    text = render_episode(episode)
    assert "turn 1" in text
    assert "play Hulk" in text
    assert "locations: Xandar, Ruins, Nidavellir" in text


def test_calibration_report():
    episode = parse_episode(build_game_state(), local_account_id="local-account")
    report = calibrate([episode])
    assert report.matches == 1
    assert report.turns_taken == {6: 1}
    assert 1 in report.stake_values


def test_reader_and_recorder(tmp_path: Path):
    client = tmp_path / "client"
    client.mkdir()
    (client / "GameState.json").write_text(json.dumps(build_game_state()), encoding="utf-8")
    (client / "SchemaState.json").write_text(json.dumps(build_schema_state()), encoding="utf-8")
    (client / "AccountState.json").write_text(
        json.dumps({"ServerState": {"Account": {"Id": "local-account"}}}), encoding="utf-8"
    )
    reader = ClientStateReader(client)
    assert reader.available()
    states = reader.read_all()
    assert "GameState.json" in states
    version = reader.schema_version(states)
    assert version["data_version"] == "demo"

    recorder = Recorder(
        RecorderConfig(
            client_root=client,
            raw_dir=tmp_path / "raw",
            episode_dir=tmp_path / "episodes",
        )
    )
    result = recorder.record_once()
    assert result["ok"] is True
    assert result["episode"] == "demo-game-1"
    assert result["account"] == "local-account"
    assert (tmp_path / "episodes" / "demo-game-1.json").exists()
    # Second poll with the same content must not duplicate the episode.
    assert recorder.record_once()["episode"] is None


def test_import_archived_file(tmp_path: Path):
    path = tmp_path / "GameState.json"
    path.write_text(json.dumps(build_game_state()), encoding="utf-8")
    episode = import_episode_file(path, local_account_id="local-account")
    assert episode.match_id == "demo-game-1"


def test_deref_resolves_refs():
    payload = {"a": {"$id": "1", "value": 5}, "b": {"$ref": "1"}}
    resolved = deref(payload)
    assert resolved["b"]["value"] == 5


def test_deref_resolves_shared_targets_once_and_breaks_cycles():
    payload = {
        "a": {
            "$id": "1",
            "child": {
                "$id": "2",
                "parent": {"$ref": "1"},
                "value": 7,
            },
        },
        "b": {"$ref": "2"},
    }

    resolved = deref(payload)

    assert resolved["b"]["value"] == 7
    assert resolved["a"]["child"] is resolved["b"]
