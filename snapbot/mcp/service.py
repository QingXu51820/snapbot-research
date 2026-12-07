"""Transport-independent MCP tool implementations."""

from __future__ import annotations

from dataclasses import asdict
import time

from snapbot.knowledge.abilities import AbilityIndex
from snapbot.knowledge.attribution import ComboAttributor, MatchTraceEntry
from snapbot.knowledge.memory import ComboMemory
from snapbot.knowledge.synergies import SynergyIndex
from snapbot.live.execution import ActionExecutor
from snapbot.live.observation import LiveObservationSource


class SnapToolService:
    def __init__(
        self,
        source: LiveObservationSource,
        executor: ActionExecutor | None,
        abilities: AbilityIndex,
        synergies: SynergyIndex | None,
        combo: ComboMemory | None,
        catalog_version: str,
    ):
        self.source = source
        self.executor = executor
        self.abilities = abilities
        self.synergies = synergies
        self.combo = combo
        self.catalog_version = catalog_version
        self._trace: list[MatchTraceEntry] = []
        self._finalized_match: str | None = None

    def observe_game(self) -> dict | None:
        observation = self.source.observe()
        if observation is None:
            return None
        if (
            observation.phase.value == "match_ended"
            and self.combo is not None
            and self.synergies is not None
            and self._finalized_match != observation.match_id
        ):
            for evidence in ComboAttributor().attribute(
                self._trace,
                self.synergies,
                self.catalog_version,
                time.time(),
            ):
                self.combo.record(evidence)
            self._finalized_match = observation.match_id
            self._trace.clear()
        return asdict(observation) if observation is not None else None

    def get_session_status(self) -> dict:
        observation = self.source.observe()
        return {
            "phase": observation.phase.value if observation is not None else "no_client",
            "snapshot_id": observation.snapshot_id if observation is not None else None,
            "client_revision": observation.client_revision if observation is not None else 0,
            "catalog_version": self.catalog_version,
        }

    def get_card(self, def_id: str) -> dict:
        record = self.abilities.get(def_id)
        if record is None:
            return {"error": "unknown card", "def_id": def_id}
        return {**asdict(record), "catalog_version": self.catalog_version}

    def get_synergies(self, def_ids: list[str], limit: int = 30) -> list[dict]:
        if self.synergies is None:
            return []
        bounded = min(max(int(limit), 1), 100)
        return [
            asdict(edge)
            for edge in self.synergies.edges_for(def_ids, limit=bounded)
        ]

    def get_combo_memory(self, def_ids: list[str]) -> list[dict]:
        if self.combo is None:
            return []
        return [asdict(item) for item in self.combo.summarize(def_ids)]

    def execute_action(self, snapshot_id: str, action_id: str) -> dict:
        if self.executor is None:
            return {"accepted": False, "reason": "executor unavailable"}
        before = self.source.observe()
        action = None
        if before is not None and before.snapshot_id == snapshot_id:
            action = next(
                (
                    candidate
                    for candidate in before.legal_actions
                    if candidate.action_id == action_id
                ),
                None,
            )
        result = asdict(self.executor.execute(snapshot_id, action_id))
        after = self.source.observe()
        if result["accepted"] and action is not None and after is not None:
            self._trace.append(MatchTraceEntry(before, action, after))
        return result
