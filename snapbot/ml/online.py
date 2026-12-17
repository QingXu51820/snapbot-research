"""Online PPO updates from live SNAP matches."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from snapbot.cards import Registry, default_registry
from snapbot.ml.actions import action_index
from snapbot.ml.dataset import stack_sample_arrays
from snapbot.ml.model import TORCH_AVAILABLE, batch_from_samples, resolve_device
from snapbot.ml.ppo import PPOConfig, ppo_update
from snapbot.ml.tensorizer import CardVocab, encode_observation
from snapbot.types import Action

if TORCH_AVAILABLE:  # pragma: no branch
    import torch


class OnlinePPOLearner:
    """Collect one live match and apply a conservative terminal-return update."""

    def __init__(
        self,
        model,
        *,
        registry: Registry | None = None,
        checkpoint: Path,
        device: str = "auto",
        learning_rate: float = 1e-5,
        minibatch: int = 128,
        epochs: int = 1,
        clip: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 1.0,
        metadata: Mapping[str, Any] | None = None,
    ):
        if not TORCH_AVAILABLE:  # pragma: no cover
            raise RuntimeError("torch is not installed")
        self.model = model
        self.registry = registry or default_registry()
        self.vocab = CardVocab.for_model(model, self.registry)
        if getattr(self.model, "vocabulary", None) is None:
            self.model.bind_vocabulary(self.vocab)
        self.device = resolve_device(device)
        self.model.to(self.device)
        self.checkpoint = Path(checkpoint)
        self.metrics_path = self.checkpoint.with_name("online-metrics.json")
        self.learning_rate = float(learning_rate)
        self.minibatch = int(minibatch)
        self.epochs = int(epochs)
        self.clip = float(clip)
        self.value_coef = float(value_coef)
        self.entropy_coef = float(entropy_coef)
        self.max_grad_norm = float(max_grad_norm)
        self.metadata = dict(metadata or {})
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=1e-4,
        )
        self.pending: list[dict[str, Any]] = []
        self.total_samples = 0
        self.completed_matches = 0
        self.skipped_decisions = 0
        self.history: list[dict[str, Any]] = []
        self.last_error: str | None = None
        self.match_active = False
        self._load_checkpoint()

    @property
    def pending_samples(self) -> int:
        return len(self.pending)

    def begin_match(self) -> None:
        self.pending.clear()
        self.last_error = None
        self.match_active = True

    def record(
        self,
        observation: Mapping[str, Any],
        legal_actions: Sequence[Action],
        action: Action,
    ) -> bool:
        """Record a decision only after the live executor accepted it."""

        if not self.match_active:
            self.begin_match()
        legal = list(legal_actions)
        if action not in set(legal):
            return False
        index = action_index(observation, action)
        if index is None:
            return False
        try:
            encoded = encode_observation(
                observation,
                vocab=self.vocab,
                registry=self.registry,
            )
            if not 0 <= index < len(encoded["legal_mask"]):
                return False
            legal_mask = np.zeros_like(encoded["legal_mask"])
            for candidate in legal:
                candidate_index = action_index(observation, candidate)
                if (
                    candidate_index is not None
                    and 0 <= candidate_index < len(legal_mask)
                ):
                    legal_mask[candidate_index] = True
            if not legal_mask[index]:
                return False
            encoded["legal_mask"] = legal_mask
            batch = batch_from_samples([encoded], device=self.device)
            action_tensor = torch.as_tensor(
                [index],
                dtype=torch.long,
                device=self.device,
            )
            self.model.eval()
            with torch.no_grad():
                log_prob, _entropy, value = self.model.evaluate_actions(
                    batch,
                    action_tensor,
                )
            self.pending.append(
                {
                    "encoded": encoded,
                    "action": index,
                    "log_prob": float(log_prob.item()),
                    "value": float(value.item()),
                }
            )
            return True
        except Exception as exc:
            self.skipped_decisions += 1
            self.last_error = f"{type(exc).__name__}: {exc}"
            return False

    def complete_match(self, session: Mapping[str, Any]) -> dict[str, Any]:
        winner = session.get("winner")
        cubes = session.get("cubes")
        return self.finish_match(
            winner=int(winner) if winner in (0, 1) else None,
            cubes=int(cubes) if cubes is not None else None,
        )

    def finish_match(
        self,
        *,
        winner: int | None,
        cubes: int | None,
    ) -> dict[str, Any]:
        sample_count = len(self.pending)
        self.match_active = False
        if not self.pending:
            return self._result(
                samples=0,
                reward=0.0,
                policy_loss=None,
                value_loss=None,
                entropy=None,
                updated=False,
            )
        if winner not in (0, 1) or cubes is None or cubes <= 0:
            self.pending.clear()
            return self._result(
                samples=sample_count,
                reward=0.0,
                policy_loss=None,
                value_loss=None,
                entropy=None,
                updated=False,
            )

        reward = float(cubes if winner == 0 else -cubes)
        samples = [item["encoded"] for item in self.pending]
        arrays = stack_sample_arrays(samples)
        arrays["actions"] = np.asarray(
            [item["action"] for item in self.pending],
            dtype=np.int64,
        )
        arrays["log_probs"] = np.asarray(
            [item["log_prob"] for item in self.pending],
            dtype=np.float32,
        )
        arrays["values"] = np.asarray(
            [item["value"] for item in self.pending],
            dtype=np.float32,
        )
        arrays["returns"] = np.full(
            sample_count,
            reward,
            dtype=np.float32,
        )
        arrays["advantages"] = arrays["returns"] - arrays["values"]
        config = PPOConfig(
            epochs=self.epochs,
            minibatch=self.minibatch,
            lr=self.learning_rate,
            clip=self.clip,
            entropy_coef=self.entropy_coef,
            value_coef=self.value_coef,
            max_grad_norm=self.max_grad_norm,
            device=self.device,
        )
        metrics = ppo_update(
            self.model,
            arrays,
            self.optimizer,
            config,
        )
        self.model.eval()
        self.pending.clear()
        self.total_samples += sample_count
        self.completed_matches += 1
        result = self._result(
            samples=sample_count,
            reward=reward,
            policy_loss=metrics["policy_loss"],
            value_loss=metrics["value_loss"],
            entropy=metrics["entropy"],
            updated=True,
        )
        self.history.append(result)
        self._save_checkpoint()
        return result

    def _result(
        self,
        *,
        samples: int,
        reward: float,
        policy_loss: float | None,
        value_loss: float | None,
        entropy: float | None,
        updated: bool,
    ) -> dict[str, Any]:
        return {
            "samples": int(samples),
            "reward": float(reward),
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "entropy": entropy,
            "updated": updated,
            "total_samples": self.total_samples,
            "completed_matches": self.completed_matches,
            "skipped_decisions": self.skipped_decisions,
            "error": self.last_error,
            "checkpoint": (
                str(self.checkpoint)
                if updated or self.checkpoint.exists()
                else None
            ),
        }

    def _load_checkpoint(self) -> None:
        if not self.checkpoint.exists():
            return
        payload = torch.load(
            self.checkpoint,
            map_location=self.device,
            weights_only=False,
        )
        vocabulary = payload.get("vocabulary")
        if isinstance(vocabulary, dict):
            self.vocab = CardVocab.from_metadata(vocabulary)
            self.model.bind_vocabulary(self.vocab)
        if "state_dict" in payload:
            self.model.load_state_dict(payload["state_dict"])
        if "optimizer" in payload:
            self.optimizer.load_state_dict(payload["optimizer"])
        self.total_samples = int(payload.get("total_samples", 0))
        self.completed_matches = int(payload.get("completed_matches", 0))
        self.skipped_decisions = int(payload.get("skipped_decisions", 0))
        self.history = list(payload.get("history", ()))
        self.metadata.update(dict(payload.get("metadata", {})))
        self.model.eval()

    def _save_checkpoint(self) -> None:
        self.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": self.model.config.__dict__,
            "state_dict": self.model.state_dict(),
            "vocabulary": self.model.vocabulary_metadata(),
            "optimizer": self.optimizer.state_dict(),
            "total_samples": self.total_samples,
            "completed_matches": self.completed_matches,
            "skipped_decisions": self.skipped_decisions,
            "history": self.history,
            "metadata": self.metadata,
        }
        temporary = self.checkpoint.with_suffix(
            self.checkpoint.suffix + ".tmp"
        )
        torch.save(payload, temporary)
        temporary.replace(self.checkpoint)
        metrics_temporary = self.metrics_path.with_suffix(
            self.metrics_path.suffix + ".tmp"
        )
        metrics_temporary.write_text(
            json.dumps(
                {
                    "total_samples": self.total_samples,
                    "completed_matches": self.completed_matches,
                    "skipped_decisions": self.skipped_decisions,
                    "metadata": self.metadata,
                    "history": self.history,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        metrics_temporary.replace(self.metrics_path)
