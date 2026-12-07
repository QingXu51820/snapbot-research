"""Marvel Snap research stack.

Layers:

* ``snapbot.collectors`` - passive recorder for the live client's local state files.
* ``snapbot.engine``     - self-contained rules engine used for self-play RL.
* ``snapbot.cards``      - card/location DSL and coverage registry.
* ``snapbot.ml``         - tensorizer, policy/value model, imitation learning, PPO.
* ``snapbot.live``       - UI-level execution layer for the real client.
"""

__version__ = "0.1.0"
