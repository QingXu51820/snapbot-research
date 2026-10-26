"""Attribute visible effects to card combinations after they occur."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from snapbot.knowledge.memory import ComboObservation
from snapbot.knowledge.synergies import SynergyIndex
from snapbot.live.observation import ActionRef, GameObservation


@dataclass(frozen=True)
class MatchTraceEntry:
    before: GameObservation
    action: ActionRef
    after: GameObservation


def _powers(observation: GameObservation) -> dict[str, list[float]]:
    result: dict[str, list[float]] = defaultdict(list)
    for lanes in observation.board:
        for lane in lanes:
            for card in lane:
                if (
                    not card.get("hidden")
                    and card.get("def_id")
                    and card.get("power") is not None
                ):
                    result[str(card["def_id"])].append(float(card["power"]))
    return result


class ComboAttributor:
    def attribute(
        self,
        entries: list[MatchTraceEntry],
        synergies: SynergyIndex,
        catalog_version: str,
        observed_at: float,
    ) -> list[ComboObservation]:
        result: list[ComboObservation] = []
        for entry in entries:
            if entry.action.kind != "play" or not entry.action.card_def_id:
                continue
            edges = [
                edge
                for edge in synergies.edges
                if edge.source_def_id == entry.action.card_def_id
            ]
            before_power = _powers(entry.before)
            after_power = _powers(entry.after)
            for edge in edges:
                before = before_power.get(edge.target_def_id, [])
                after = after_power.get(edge.target_def_id, [])
                if not (before or after):
                    continue
                changed = before != after
                result.append(
                    ComboObservation(
                        match_id=entry.before.match_id,
                        turn=entry.before.turn,
                        source_def_id=edge.source_def_id,
                        target_def_id=edge.target_def_id,
                        mechanism=edge.mechanism,
                        status="confirmed" if changed else "unconfirmed",
                        context={
                            "lane": entry.action.lane,
                            "before_power": before,
                            "after_power": after,
                        },
                        catalog_version=catalog_version,
                        observed_at=observed_at,
                    )
                )
        return result
