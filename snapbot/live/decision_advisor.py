"""Shadow policy and teacher records for live allocation DAgger data."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from snapbot.ml.actions import action_index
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
    ) -> None:
        self.candidate_policy = candidate_policy
        self.teacher_policy = teacher_policy
        self.executed_name = executed_name
        self.candidate_name = candidate_name
        self.teacher_name = teacher_name
        self.metadata = dict(metadata or {})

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
