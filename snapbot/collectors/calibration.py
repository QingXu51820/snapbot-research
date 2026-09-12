"""Compare recorded real matches against the engine's rule assumptions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from snapbot.types import Episode


@dataclass
class CalibrationReport:
    matches: int = 0
    turns_taken: dict[int, int] = field(default_factory=dict)
    stake_values: dict[int, int] = field(default_factory=dict)
    snap_combinations: dict[str, int] = field(default_factory=dict)
    local_first_turn_cards: dict[int, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_json(self) -> dict:
        return {
            "matches": self.matches,
            "turns_taken": self.turns_taken,
            "stake_values": self.stake_values,
            "snap_combinations": self.snap_combinations,
            "local_first_turn_cards": self.local_first_turn_cards,
            "warnings": self.warnings,
        }


def calibrate(episodes: Iterable[Episode]) -> CalibrationReport:
    report = CalibrationReport()
    for episode in episodes:
        report.matches += 1
        turns = int(episode.reconstruction.get("turns_taken", 0) or 0)
        report.turns_taken[turns] = report.turns_taken.get(turns, 0) + 1
        final = episode.states[-1] if episode.states else None
        stake = final.stake if final else 1
        report.stake_values[stake] = report.stake_values.get(stake, 0) + 1
        local_snaps = len(episode.reconstruction.get("local_snap_turns", []) or [])
        opponent_snaps = len(episode.reconstruction.get("opponent_snap_turns", []) or [])
        key = f"{local_snaps}+{opponent_snaps}"
        report.snap_combinations[key] = report.snap_combinations.get(key, 0) + 1
        if turns > 7:
            report.warnings.append(f"{episode.match_id}: turns_taken={turns} exceeds engine max")
        if stake not in (1, 2, 4, 8):
            report.warnings.append(f"{episode.match_id}: unexpected stake {stake}")
        if final is not None:
            for lane in final.board.get(0, []):
                for card in lane:
                    if card.turn_resolved is not None and card.turn_resolved > turns:
                        report.warnings.append(
                            f"{episode.match_id}: card {card.card_def_id} resolved on turn {card.turn_resolved} > {turns}"
                        )
    return report
