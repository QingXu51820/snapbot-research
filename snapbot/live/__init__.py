"""UI-level execution layer for the real Marvel Snap client.

The client is never modified: we locate the window, translate model decisions
into human-like mouse input, and verify each action by re-reading the client
state files.
"""

from snapbot.live.agent import LiveAgent, LiveConfig, LiveMode
from snapbot.live.geometry import LiveLayout, Rect
from snapbot.live.safety import SafetyConfig, SafetyEnvelope, SafetyStop

__all__ = [
    "LiveAgent",
    "LiveConfig",
    "LiveLayout",
    "LiveMode",
    "Rect",
    "SafetyConfig",
    "SafetyEnvelope",
    "SafetyStop",
]
