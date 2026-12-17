"""Deterministic shadow-run gate for pure no-Snap live candidates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence


MIN_ACCEPTED_DECISIONS = 1_000
MIN_MATCHES = 50
MIN_LOCATIONS = 20


@dataclass(frozen=True)
class ShadowDecisionRecord:
    match_index: int
    snapshot_id: str
    candidate_action: Mapping[str, Any]
    champion_action: Mapping[str, Any]
    legal_indices: tuple[int, ...]
    legal_actions: tuple[Mapping[str, Any], ...]
    candidate_legal: bool
    champion_legal: bool
    candidate_end_turn_with_play: bool
    champion_end_turn_with_play: bool
    accepted: bool | None = None
    checkpoint_sha256: str | None = None
    strategy_sha256: str | None = None
    champion_checkpoint_sha256: str | None = None
    champion_strategy_sha256: str | None = None
    hand_card_def_ids: tuple[str, ...] = ()
    card_def_ids: tuple[str, ...] = ()
    location_def_ids: tuple[str, ...] = ()
    winner: int | None = None
    cubes: int | None = None


@dataclass(frozen=True)
class ShadowGateSummary:
    accepted_decisions: int
    matches: int
    observed_cards: tuple[str, ...]
    observed_locations: tuple[str, ...]
    outcomes: tuple[Mapping[str, Any], ...]
    inconsistent_exam_outcomes: int
    candidate_illegal_actions: int
    candidate_end_turn_with_play: int
    champion_end_turn_with_play: int
    candidate_end_turn_rate: float
    champion_end_turn_rate: float
    passed: bool
    blockers: tuple[str, ...] = ()


def _rate(count: int, decisions: int) -> float:
    return float(count) / max(1, decisions)


def evaluate_shadow_gate(
    records: Iterable[ShadowDecisionRecord],
    *,
    expected_cards: Sequence[str],
    exam_consistency: bool | None = None,
    exam_paired_outcomes: Mapping[int, Mapping[str, Any]] | None = None,
    hostile_location_blockers: Sequence[str] = (),
) -> ShadowGateSummary:
    rows = list(records)
    accepted = [record for record in rows if record.accepted is True]
    accepted_decisions = len(accepted)

    observed_cards: set[str] = set()
    observed_locations: set[str] = set()
    outcomes: dict[int, Mapping[str, Any]] = {}
    candidate_illegal = 0
    candidate_end_turn_with_play = 0
    champion_end_turn_with_play = 0
    matches: set[int] = set()
    inconsistent_exam_outcomes = 0
    for record in rows:
        matches.add(record.match_index)
        observed_cards.update(record.hand_card_def_ids)
        observed_cards.update(record.card_def_ids)
        observed_locations.update(record.location_def_ids)
    for record in accepted:
        if record.winner is not None or record.cubes is not None:
            outcomes[record.match_index] = {
                "match_index": record.match_index,
                "winner": record.winner,
                "cubes": record.cubes,
            }
        if record.candidate_end_turn_with_play:
            candidate_end_turn_with_play += 1
        if record.champion_end_turn_with_play:
            champion_end_turn_with_play += 1
    for record in rows:
        if record.candidate_legal is False:
            candidate_illegal += 1

    if exam_paired_outcomes is not None:
        for match_index, live_outcome in outcomes.items():
            expected = exam_paired_outcomes.get(match_index)
            if expected is None:
                inconsistent_exam_outcomes += 1
                continue
            if _signed_cubes(
                live_outcome.get("winner"),
                live_outcome.get("cubes"),
            ) != _signed_cubes(
                expected.get("winner"),
                expected.get("cubes"),
            ):
                inconsistent_exam_outcomes += 1

    blockers: list[str] = []
    if accepted_decisions < MIN_ACCEPTED_DECISIONS:
        blockers.append(
            f"accepted live decisions below {MIN_ACCEPTED_DECISIONS}"
        )
    missing_cards = sorted(set(expected_cards) - observed_cards)
    if missing_cards:
        blockers.append(f"deck cards not observed live: {missing_cards}")
    if len(matches) < MIN_MATCHES:
        blockers.append(f"live matches below {MIN_MATCHES}")
    if len(observed_locations) < MIN_LOCATIONS:
        blockers.append(f"live locations below {MIN_LOCATIONS}")
    if candidate_illegal:
        blockers.append("candidate returned an illegal live action")
    missing_outcomes = sorted(set(matches) - set(outcomes))
    if missing_outcomes:
        blockers.append(f"live matches missing outcome evidence: {missing_outcomes[:20]}")
    if inconsistent_exam_outcomes:
        blockers.append(
            "live outcome evidence is inconsistent with deterministic exam"
        )
    if exam_paired_outcomes is None:
        blockers.append("paired deterministic exam outcomes are missing")

    candidate_rate = _rate(candidate_end_turn_with_play, accepted_decisions)
    champion_rate = _rate(champion_end_turn_with_play, accepted_decisions)
    if candidate_rate > champion_rate:
        blockers.append(
            "candidate ends turn with a legal play more often than champion"
        )
    if hostile_location_blockers:
        blockers.append(
            "hostile-location behavior regression: "
            + "; ".join(hostile_location_blockers)
        )
    if exam_consistency is False:
        blockers.append("live outcome evidence is inconsistent with exam")

    return ShadowGateSummary(
        accepted_decisions=accepted_decisions,
        matches=len(matches),
        observed_cards=tuple(sorted(observed_cards)),
        observed_locations=tuple(sorted(observed_locations)),
        outcomes=tuple(outcomes[match] for match in sorted(outcomes)),
        inconsistent_exam_outcomes=inconsistent_exam_outcomes,
        candidate_illegal_actions=candidate_illegal,
        candidate_end_turn_with_play=candidate_end_turn_with_play,
        champion_end_turn_with_play=champion_end_turn_with_play,
        candidate_end_turn_rate=candidate_rate,
        champion_end_turn_rate=champion_rate,
        passed=not blockers,
        blockers=tuple(blockers),
    )


def _signed_cubes(winner: Any, cubes: Any) -> int:
    if winner is None or cubes is None:
        return 0
    value = int(cubes)
    return value if int(winner) == 0 else -value


def build_promotion_manifest(
    *,
    policy_class: str,
    strategy: Any,
    block_snap: bool,
    production_floor_passed: bool,
    exam_split_passed: bool,
    shadow_gate_passed: bool,
    checkpoint_sha256: str | None = None,
    previous_champion_path: str | None = None,
    previous_champion_sha256: str | None = None,
) -> dict[str, Any]:
    pure = (
        policy_class == "model_only_no_snap"
        and strategy is None
        and block_snap is True
    )
    blockers: list[str] = []
    if not pure:
        blockers.append("pure no-Snap promotion requires null strategy")
    if not production_floor_passed:
        blockers.append("production floor has not passed")
    if not exam_split_passed:
        blockers.append("final exam split has not passed")
    if not shadow_gate_passed:
        blockers.append("live shadow gate has not passed")
    if previous_champion_path is None or previous_champion_sha256 is None:
        blockers.append("previous champion rollback reference is missing")
    if checkpoint_sha256 is None:
        blockers.append("candidate checkpoint hash is missing")
    rollback_available = bool(
        previous_champion_path and previous_champion_sha256
    )

    return {
        "policy_class": policy_class,
        "strategy": None if strategy is None else str(strategy),
        "block_snap": bool(block_snap),
        "checkpoint_sha256": checkpoint_sha256,
        "production_floor_passed": bool(production_floor_passed),
        "exam_split_passed": bool(exam_split_passed),
        "shadow_gate_passed": bool(shadow_gate_passed),
        "previous_champion_path": previous_champion_path,
        "previous_champion_sha256": previous_champion_sha256,
        "rollback_available": rollback_available,
        "live_use_allowed": not blockers,
        "blocking_reason": "; ".join(blockers),
    }
