"""Card ability and combo knowledge.

Exports are resolved lazily so lightweight consumers such as the tensorizer do
not pull live observations back into the module graph during package import.
"""

from importlib import import_module
from typing import Any

_EXPORTS = {
    "AbilityIndex": "snapbot.knowledge.abilities",
    "AbilityRecord": "snapbot.knowledge.abilities",
    "ComboAttributor": "snapbot.knowledge.attribution",
    "ComboMemory": "snapbot.knowledge.memory",
    "ComboObservation": "snapbot.knowledge.memory",
    "ComboSummary": "snapbot.knowledge.memory",
    "MatchTraceEntry": "snapbot.knowledge.attribution",
    "SynergyEdge": "snapbot.knowledge.synergies",
    "SynergyIndex": "snapbot.knowledge.synergies",
    "extract_ability": "snapbot.knowledge.abilities",
}

__all__ = [
    "AbilityIndex",
    "AbilityRecord",
    "ComboAttributor",
    "ComboMemory",
    "ComboObservation",
    "ComboSummary",
    "MatchTraceEntry",
    "SynergyEdge",
    "SynergyIndex",
    "extract_ability",
]


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value
