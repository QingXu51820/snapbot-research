"""Filesystem locations used across the project."""

from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(
    os.environ.get(
        "SNAPBOT_PROJECT_ROOT",
        Path(__file__).resolve().parent.parent,
    )
).resolve()

DATA_DIR = PROJECT_ROOT / "data"
RUNS_DIR = PROJECT_ROOT / "runs"
RAW_SNAPSHOT_DIR = DATA_DIR / "raw"
EPISODE_DIR = DATA_DIR / "episodes"
DATASET_DIR = DATA_DIR / "datasets"
CHECKPOINT_DIR = DATA_DIR / "checkpoints"
CARD_DATA_DIR = DATA_DIR / "cards"


def default_client_state_dir() -> Path:
    """Where the Marvel Snap PC client writes its state files."""

    override = os.environ.get("SNAPBOT_CLIENT_STATE_DIR")
    if override:
        return Path(override)
    local_low = Path(os.environ.get("USERPROFILE", str(Path.home()))) / "AppData" / "LocalLow"
    return local_low / "Second Dinner" / "SNAP" / "Standalone" / "States" / "nvprod"


CLIENT_STATE_FILES = (
    "GameState.json",
    "AccountState.json",
    "CollectionState.json",
    "SchemaState.json",
    "PlayState.json",
)
