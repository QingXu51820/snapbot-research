"""Typed rules intermediate representation.

The JSON card files remain the source format for the existing implemented
subset. New compiled cards use these dataclasses at the loader boundary.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Selector:
    zone: str = "board"
    owner: str = "self"
    location: str | None = None
    order: str | None = None
    filters: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Condition:
    op: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EffectSpec:
    op: str
    selector: Selector = field(default_factory=Selector)
    condition: Condition | None = None
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TriggerSpec:
    event: str
    effects: tuple[EffectSpec, ...] = ()
    condition: Condition | None = None
    once_per: str | None = None


@dataclass(frozen=True)
class CompiledAbility:
    def_id: str
    triggers: tuple[TriggerSpec, ...] = ()
    statics: tuple[EffectSpec, ...] = ()
    source_hash: str = ""
    test_refs: tuple[str, ...] = ()
    unresolved: tuple[str, ...] = ()
