from __future__ import annotations

from snapbot.agent.config import DeckConfig
from snapbot.cli import build_parser


def test_deck_config_round_trip_preserves_selection_metadata(tmp_path):
    deck = DeckConfig(
        name="SnapComplete Ranked Infinite",
        card_def_ids=tuple(f"Card{i}" for i in range(12)),
        source="snapcomplete",
        snapshot_version="abc123",
        mode="ranked-infinite",
        period="week",
        min_games=250,
        matches=408,
        win_rate=60.54,
        cube_rate=0.59,
    )
    path = tmp_path / "fixed-deck.json"

    deck.save(path)
    loaded = DeckConfig.load(path)

    assert loaded == deck


def test_cli_exposes_full_pool_training_commands():
    parser = build_parser()

    il = parser.parse_args(
        [
            "train-il",
            "--dataset",
            "dataset.npz",
            "--out",
            "runs/il",
            "--block-snap",
        ]
    )
    assert il.block_snap is True

    args = parser.parse_args(["deck-select", "--out", "deck.json"])
    assert args.command == "deck-select"
    assert args.min_games == 250
    assert args.rank == 1

    train = parser.parse_args(
        [
            "train-ppo",
            "--out",
            "runs/ppo",
            "--deck",
            "deck.json",
            "--opponent-pool",
            "snapcomplete-meta",
            "--device",
            "auto",
        ]
    )
    assert train.opponent_pool == "snapcomplete-meta"
    assert train.opponent_limit == 0
    assert train.device == "auto"

    cached_pool = parser.parse_args(
        [
            "train-ppo",
            "--out",
            "runs/ppo",
            "--deck",
            "deck.json",
            "--opponent-decks-json",
            "runs/training/deck_stats.json",
            "--bc-steps-per-update",
            "4",
            "--snap-retreat-only",
            "--block-snap",
            "--training-locations",
            "Worldship,Panoptichron",
            "--device",
            "auto",
        ]
    )
    assert (
        cached_pool.opponent_decks_json
        == "runs/training/deck_stats.json"
    )
    assert cached_pool.bc_steps_per_update == 4
    assert cached_pool.snap_retreat_only is True
    assert cached_pool.block_snap is True
    assert (
        cached_pool.training_locations
        == "Worldship,Panoptichron"
    )
    assert cached_pool.snapshot_every == 0

    periodic_checkpoints = parser.parse_args(
        [
            "train-ppo",
            "--out",
            "runs/ppo",
            "--deck",
            "deck.json",
            "--snapshot-every",
            "5",
        ]
    )
    assert periodic_checkpoints.snapshot_every == 5

    fixed_self_play = parser.parse_args(
        [
            "train-ppo",
            "--out",
            "runs/ppo",
            "--deck",
            "deck.json",
            "--opponent-deck",
            "opponent.json",
        ]
    )
    assert fixed_self_play.opponent_deck == "opponent.json"
