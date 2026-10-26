"""Evidence-bearing directed relationships between cards."""

from __future__ import annotations

from dataclasses import dataclass

from snapbot.knowledge.abilities import AbilityIndex


@dataclass(frozen=True)
class SynergyEdge:
    source_def_id: str
    target_def_id: str
    mechanism: str
    rationale: str
    evidence: str


_PAYOFFS = {
    "destroy": ("destroyed", "destroy"),
    "discard": ("discarded", "discard"),
    "move": ("moved", "move"),
    "draw": ("draw",),
    "add": ("cards in your hand", "cards in hand", "hand"),
}


class SynergyIndex:
    def __init__(self, edges: list[SynergyEdge]):
        self.edges = edges

    @staticmethod
    def from_abilities(abilities: AbilityIndex) -> "SynergyIndex":
        records = list(abilities.records.values())
        edges: list[SynergyEdge] = []
        for source in records:
            for mechanism, payoff_words in _PAYOFFS.items():
                if mechanism not in source.effects:
                    continue
                for target in records:
                    if target.def_id == source.def_id:
                        continue
                    if any(word in target.text.lower() for word in payoff_words):
                        edges.append(
                            SynergyEdge(
                                source.def_id,
                                target.def_id,
                                mechanism,
                                f"{source.name} provides {mechanism}; {target.name} benefits from it.",
                                f"{source.text} || {target.text}",
                            )
                        )
        return SynergyIndex(edges)

    def edges_for(self, def_ids: list[str], limit: int = 30) -> list[SynergyEdge]:
        wanted = set(def_ids)
        return [
            edge
            for edge in self.edges
            if edge.source_def_id in wanted or edge.target_def_id in wanted
        ][:limit]
