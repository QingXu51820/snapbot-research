"""Passive data collection from the live Marvel Snap client.

The client writes JSON state files into
``%USERPROFILE%/AppData/LocalLow/Second Dinner/SNAP/Standalone/States/nvprod``.
We never modify the client: we read those files, keep raw snapshots, and
reconstruct per-turn episodes for imitation learning and rule calibration.
"""

from snapbot.collectors.client_state import ClientStateReader, read_state_dir
from snapbot.collectors.parser import parse_episode, parse_match_state
from snapbot.collectors.recorder import Recorder, RecorderConfig

__all__ = [
    "ClientStateReader",
    "Recorder",
    "RecorderConfig",
    "parse_episode",
    "parse_match_state",
    "read_state_dir",
]
