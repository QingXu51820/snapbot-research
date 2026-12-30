"""Card and location definitions.

``implemented.json`` holds the specs the engine can actually execute.
``locations.json`` does the same for locations. Everything else that exists in
the game is reported as *unimplemented* by :func:`coverage_report`, and the
training/live stack refuses to use unimplemented definitions.
"""

from snapbot.cards.registry import (
    CardSpec,
    LocationSpec,
    Registry,
    coverage_report,
    default_registry,
    location_lane_capacity,
)

__all__ = [
    "CardSpec",
    "LocationSpec",
    "Registry",
    "coverage_report",
    "default_registry",
    "location_lane_capacity",
]
