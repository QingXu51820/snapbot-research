"""Shadow policy and teacher records for live allocation DAgger data."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from snapbot.ml.actions import action_index
from snapbot.live.shadow_gate import (
    ShadowDecisionRecord,
    build_promotion_manifest,
    evaluate_shadow_gate,
)
from snapbot.types import Action


class LiveDecisionAdvisor:
    """Record alternate decisions without changing the executed action."""

    def __init__(
        self,
        *,
        candidate_policy=None,
        teacher_policy=None,
        executed_name: str = "live-champion",
        candidate_name: str = "shadow-candidate",
        teacher_name: str = "allocation-teacher",
        metadata: Mapping[str, Any] | None = None,
        expected_cards: Sequence[str] = (),
    ) -> None:
        self.candidate_policy = candidate_policy
        self.teacher_policy = teacher_policy
        self.executed_name = executed_name
        self.candidate_name = candidate_name
        self.teacher_name = teacher_name
        self.metadata = dict(metadata or {})
        self.expected_cards = tuple(expected_cards)
        self.match_index = 0
        self._records: list[ShadowDecisionRecord] = []
        self._pending: dict[str, ShadowDecisionRecord] = {}

    def reset(self) -> None:
        for policy in (self.candidate_policy, self.teacher_policy):
            reset = getattr(policy, "reset", None)
            if reset is not None:
                reset()

    def advise(
        self,
        observation: Mapping[str, Any],
        legal_actions: Sequence[Action],
        executed_action: Action,
        *,
        snapshot_id: str | None = None,
    ) -> dict[str, Any]:
        legal = list(legal_actions)
        executed = self._record(
            self.executed_name,
            executed_action,
            observation,
            legal,
        )
        candidate = self._policy_record(
            self.candidate_name,
            self.candidate_policy,
            observation,
            legal,
        )
        teacher = self._policy_record(
            self.teacher_name,
            self.teacher_policy,
            observation,
            legal,
        )
        candidate_action = candidate.get("action")
        teacher_action = teacher.get("action")
        snapshot_id = snapshot_id or str(getattr(observation, "snapshot_id", ""))
        record = self._build_record(
            observation,
            legal,
            executed_action,
            candidate_action,
            snapshot_id,
        )
        if snapshot_id:
            self._pending[snapshot_id] = record
        return {
            "executed": executed,
            "candidate": candidate,
            "teacher": teacher,
            "agreement": {
                "candidate_vs_teacher": (
                    candidate_action is not None
                    and candidate_action == teacher_action
                ),
                "executed_vs_candidate": (
                    candidate_action is not None
                    and executed["action"] == candidate_action
                ),
                "executed_vs_teacher": (
                    teacher_action is not None
                    and executed["action"] == teacher_action
                ),
            },
            "legal_candidates": [
                {
                    "index": action_index(observation, action),
                    "action": action.to_json(),
                }
                for action in legal
            ],
            "metadata": dict(self.metadata),
            "shadow_record": _record_to_dict(record),
        }

    def _policy_record(
        self,
        name: str,
        policy,
        observation: Mapping[str, Any],
        legal: list[Action],
    ) -> dict[str, Any]:
        if policy is None:
            return {
                "name": name,
                "action": None,
                "index": None,
                "legal": None,
            }
        try:
            action = policy.act(observation, legal)
        except Exception as exc:
            return {
                "name": name,
                "action": None,
                "index": None,
                "legal": None,
                "error": f"{type(exc).__name__}: {exc}",
            }
        return self._record(name, action, observation, legal)

    @staticmethod
    def _record(
        name: str,
        action: Action,
        observation: Mapping[str, Any],
        legal: list[Action],
    ) -> dict[str, Any]:
        index = action_index(observation, action)
        return {
            "name": name,
            "action": action.to_json(),
            "index": index,
            "legal": action in set(legal),
        }

    def _build_record(
        self,
        observation: Mapping[str, Any],
        legal: list[Action],
        executed_action: Action,
        candidate_action: dict[str, Any] | None,
        snapshot_id: str,
    ) -> ShadowDecisionRecord:
        legal_indices = tuple(
            index
            for action in legal
            if (index := action_index(observation, action)) is not None
        )
        legal_actions = tuple(action.to_json() for action in legal)
        candidate_card = _card_id(candidate_action)
        executed_card = _card_id(executed_action.to_json())
        hand_cards = tuple(
            str(
                card.get("card_def_id")
                or card.get("def_id")
                or ""
            )
            for card in observation.get("hand", ())
            if card.get("card_def_id") or card.get("def_id")
        )
        raw_locations = (
            observation.get("location_def_ids", ())
            or observation.get("locations", ())
        )
        location_ids = tuple(
            str(
                value.get("def_id")
                or value.get("location_def_id")
                or value.get("id")
                or value
            )
            if isinstance(value, Mapping)
            else str(value)
            for value in raw_locations
        )
        has_play = any(
            action.to_json().get("type") == "play"
            for action in legal
        )
        return ShadowDecisionRecord(
            match_index=self.match_index,
            snapshot_id=snapshot_id,
            candidate_action=candidate_action or {},
            champion_action=executed_action.to_json(),
            legal_indices=legal_indices,
            legal_actions=legal_actions,
            candidate_legal=bool(candidate_action is not None)
            and candidate_action in [action.to_json() for action in legal],
            champion_legal=executed_action in set(legal),
            candidate_end_turn_with_play=bool(
                candidate_action
                and candidate_action.get("type") == "end_turn"
                and has_play
            ),
            champion_end_turn_with_play=bool(
                executed_action.to_json().get("type") == "end_turn"
                and has_play
            ),
            accepted=None,
            checkpoint_sha256=(
                str(self.metadata["shadow_checkpoint_sha256"])
                if self.metadata.get("shadow_checkpoint_sha256")
                else None
            ),
            strategy_sha256=(
                str(self.metadata["shadow_strategy_sha256"])
                if self.metadata.get("shadow_strategy_sha256")
                else None
            ),
            champion_checkpoint_sha256=(
                str(self.metadata["checkpoint_sha256"])
                if self.metadata.get("checkpoint_sha256")
                else None
            ),
            champion_strategy_sha256=(
                str(self.metadata["strategy_sha256"])
                if self.metadata.get("strategy_sha256")
                else None
            ),
            hand_card_def_ids=hand_cards,
            card_def_ids=tuple(
                value
                for value in (candidate_card, executed_card)
                if value
            ),
            location_def_ids=location_ids,
        )

    def record_execution(
        self,
        snapshot_id: str,
        *,
        accepted: bool,
    ) -> None:
        record = self._pending.pop(snapshot_id, None)
        if record is None:
            return
        record = ShadowDecisionRecord(
            **{
                **record.__dict__,
                "accepted": bool(accepted),
            }
        )
        self._records.append(record)

    def finish_match(
        self,
        *,
        winner: int | None = None,
        cubes: int | None = None,
    ) -> None:
        index = self.match_index
        for position, record in enumerate(self._records):
            if record.match_index != index:
                continue
            self._records[position] = ShadowDecisionRecord(
                **{
                    **record.__dict__,
                    "winner": winner,
                    "cubes": cubes,
                }
            )
        self._pending.clear()
        self.match_index += 1

    def records(self) -> tuple[ShadowDecisionRecord, ...]:
        return tuple(self._records)

    def shadow_gate_summary(
        self,
        *,
        exam_consistency: bool | None = None,
        exam_paired_outcomes: Mapping[int, Mapping[str, Any]] | None = None,
        hostile_location_blockers: Sequence[str] = (),
    ) -> dict[str, Any]:
        summary = evaluate_shadow_gate(
            self.records(),
            expected_cards=self.expected_cards,
            exam_consistency=exam_consistency,
            exam_paired_outcomes=exam_paired_outcomes,
            hostile_location_blockers=hostile_location_blockers,
        )
        return {
            "accepted_decisions": summary.accepted_decisions,
            "matches": summary.matches,
            "observed_cards": list(summary.observed_cards),
            "observed_locations": list(summary.observed_locations),
            "outcomes": list(summary.outcomes),
            "inconsistent_exam_outcomes": summary.inconsistent_exam_outcomes,
            "candidate_illegal_actions": summary.candidate_illegal_actions,
            "candidate_end_turn_with_play": summary.candidate_end_turn_with_play,
            "champion_end_turn_with_play": summary.champion_end_turn_with_play,
            "candidate_end_turn_rate": summary.candidate_end_turn_rate,
            "champion_end_turn_rate": summary.champion_end_turn_rate,
            "passed": summary.passed,
            "blockers": list(summary.blockers),
        }

    def promotion_manifest(
        self,
        *,
        policy_class: str,
        strategy,
        block_snap: bool,
        production_floor_passed: bool,
        exam_split_passed: bool,
        shadow_gate_passed: bool,
        previous_champion_path: str | None = None,
        previous_champion_sha256: str | None = None,
    ) -> dict[str, Any]:
        return build_promotion_manifest(
            policy_class=policy_class,
            strategy=strategy,
            block_snap=block_snap,
            production_floor_passed=production_floor_passed,
            exam_split_passed=exam_split_passed,
            shadow_gate_passed=shadow_gate_passed,
            checkpoint_sha256=(
                str(self.metadata["shadow_checkpoint_sha256"])
                if self.metadata.get("shadow_checkpoint_sha256")
                else None
            ),
            previous_champion_path=previous_champion_path,
            previous_champion_sha256=previous_champion_sha256,
        )


def _card_id(action: Mapping[str, Any] | None) -> str | None:
    if not action:
        return None
    value = action.get("card_def_id")
    return str(value) if value else None


def _record_to_dict(record: ShadowDecisionRecord) -> dict[str, Any]:
    return {
        "match_index": record.match_index,
        "snapshot_id": record.snapshot_id,
        "candidate_action": dict(record.candidate_action),
        "champion_action": dict(record.champion_action),
        "legal_indices": list(record.legal_indices),
        "legal_actions": list(record.legal_actions),
        "candidate_legal": record.candidate_legal,
        "champion_legal": record.champion_legal,
        "candidate_end_turn_with_play": record.candidate_end_turn_with_play,
        "champion_end_turn_with_play": record.champion_end_turn_with_play,
        "accepted": record.accepted,
        "checkpoint_sha256": record.checkpoint_sha256,
        "strategy_sha256": record.strategy_sha256,
        "champion_checkpoint_sha256": record.champion_checkpoint_sha256,
        "champion_strategy_sha256": record.champion_strategy_sha256,
        "hand_card_def_ids": list(record.hand_card_def_ids),
        "card_def_ids": list(record.card_def_ids),
        "location_def_ids": list(record.location_def_ids),
        "winner": record.winner,
        "cubes": record.cubes,
    }
