"""Pytest plugin that records runtime effect-handler coverage.

Run with:
    $env:PYTHONPATH = "tools"
    $env:PYTEST_PLUGINS = "effect_coverage_plugin"
    $env:EFFECT_COVERAGE_OUT = "runs/effect-coverage.json"
    python -m pytest -q
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable

from snapbot.engine import effects as effect_module
from snapbot.engine.state import MatchState


_EFFECTS: set[str] = set()
_CONDITIONS: set[str] = set()
_LOCATION_EFFECTS: set[str] = set()
_STATIC_CONDITIONS: set[str] = set()


def _record_effect(name: str, handler: Callable[..., Any]) -> Callable[..., Any]:
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        _EFFECTS.add(name)
        return handler(*args, **kwargs)

    return wrapped


if not getattr(effect_module, "_behavior_coverage_installed", False):
    effect_module.EFFECTS.update(
        {
            name: _record_effect(name, handler)
            for name, handler in list(effect_module.EFFECTS.items())
        }
    )
    _original_condition = effect_module._check_condition

    def _check_condition(*args: Any, **kwargs: Any) -> bool:
        condition = args[2] if len(args) > 2 else None
        if condition and condition.get("op"):
            _CONDITIONS.add(str(condition["op"]))
        return _original_condition(*args, **kwargs)

    effect_module._check_condition = _check_condition
    effect_module._behavior_coverage_installed = True

    _original_location_effect = MatchState.location_effect

    def _location_effect(
        self: MatchState, location: int | None, op: str
    ) -> Any:
        effect = _original_location_effect(self, location, op)
        if effect is not None:
            _LOCATION_EFFECTS.add(op)
        return effect

    MatchState.location_effect = _location_effect

    _original_state_condition = MatchState._condition

    def _state_condition(
        self: MatchState, condition: dict[str, Any] | None, eid: int
    ) -> bool:
        if condition and condition.get("op"):
            _STATIC_CONDITIONS.add(str(condition["op"]))
        return _original_state_condition(self, condition, eid)

    MatchState._condition = _state_condition
    effect_module._state_behavior_coverage_installed = True


def pytest_sessionfinish(session: Any, exitstatus: int) -> None:
    output = os.environ.get("EFFECT_COVERAGE_OUT")
    if not output:
        return
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "effects": sorted(_EFFECTS),
                "conditions": sorted(_CONDITIONS),
                "location_effects": sorted(_LOCATION_EFFECTS),
                "static_conditions": sorted(_STATIC_CONDITIONS),
                "exitstatus": exitstatus,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
