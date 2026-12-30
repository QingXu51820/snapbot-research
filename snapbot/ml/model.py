"""Entity-transformer policy/value network.

Small by design so it trains on a single 8 GB laptop GPU: ~1-2M parameters at
the default width. Card ids are embedded; unseen cards fall back to the padding
embedding and rely on the numeric/text-free features.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

try:  # pragma: no cover - exercised when torch is installed
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

from snapbot.ml.actions import CANDIDATE_COUNT
from snapbot.ml.action_preview import ACTION_PREVIEW_FEATURES
from snapbot.ml.full_simulation_preview import (
    FULL_SIMULATION_PREVIEW_FEATURES,
)
from snapbot.ml.tensorizer import (
    CANDIDATE_FEATURES,
    CardVocab,
    GLOBAL_FEATURES,
    MAX_TOKENS,
    TOKEN_FEATURES,
)


def resolve_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    return "cuda" if TORCH_AVAILABLE and torch.cuda.is_available() else "cpu"


@dataclass
class ModelConfig:
    vocab_size: int
    d_model: int = 128
    layers: int = 4
    heads: int = 4
    dropout: float = 0.0
    preview_mode: str = "legacy"
    simulation_scenarios: int = 1
    simulation_seed: int = 0
    feature_mode: str = "auto"

    def preview_feature_count(self) -> int:
        if self.preview_mode == "full_simulation":
            return FULL_SIMULATION_PREVIEW_FEATURES
        if self.preview_mode == "legacy":
            return ACTION_PREVIEW_FEATURES
        raise ValueError(f"unknown preview mode: {self.preview_mode!r}")

    def resolved_feature_mode(self) -> str:
        if self.feature_mode != "auto":
            return self.feature_mode
        return "pure" if self.preview_mode == "full_simulation" else "legacy"


def masked_log_softmax(logits, legal_mask):
    """Masked log-softmax that tolerates all-false masks."""

    if torch is None:  # pragma: no cover
        raise RuntimeError("torch is not installed")
    mask = legal_mask.bool()
    any_legal = mask.any(dim=-1, keepdim=True)
    safe_mask = mask | (~any_legal)
    neg_inf = torch.finfo(logits.dtype).min
    masked = torch.where(safe_mask, logits, torch.full_like(logits, neg_inf))
    return F.log_softmax(masked, dim=-1)


def temperature_mix_log_softmax(
    logits,
    legal_mask,
    *,
    temperature: float = 1.0,
    mix: float = 0.0,
):
    """Deployment temperature with an optional untempered exploration share."""

    if not 0.0 <= mix <= 1.0:
        raise ValueError("mix must be between 0 and 1")
    if temperature <= 0:
        base = masked_log_softmax(logits, legal_mask)
        best = base.argmax(dim=-1, keepdim=True)
        return torch.full_like(base, float("-inf")).scatter(-1, best, 0.0)
    base = masked_log_softmax(logits, legal_mask)
    if temperature == 1.0 and mix == 0.0:
        return base
    sharp = masked_log_softmax(logits / temperature, legal_mask)
    if mix == 0.0:
        return sharp
    legal = legal_mask.bool()
    sharp_term = torch.where(
        legal,
        sharp + torch.log1p(torch.tensor(-mix, device=sharp.device)),
        torch.full_like(sharp, float("-inf")),
    )
    base_term = torch.where(
        legal,
        base + torch.log(torch.tensor(mix, device=sharp.device)),
        torch.full_like(base, float("-inf")),
    )
    return torch.logaddexp(sharp_term, base_term)


if TORCH_AVAILABLE:  # pragma: no branch

    class SnapPolicy(nn.Module):
        def __init__(
            self,
            config: ModelConfig,
            vocabulary: CardVocab | None = None,
        ):
            super().__init__()
            self.config = config
            self.bind_vocabulary(vocabulary)
            d = config.d_model
            self.card_embed = nn.Embedding(config.vocab_size, d, padding_idx=0)
            self.token_proj = nn.Linear(TOKEN_FEATURES, d)
            layer = nn.TransformerEncoderLayer(
                d_model=d,
                nhead=config.heads,
                dim_feedforward=4 * d,
                dropout=config.dropout,
                batch_first=True,
                norm_first=True,
                activation="gelu",
            )
            self.encoder = nn.TransformerEncoder(
                layer,
                num_layers=config.layers,
                enable_nested_tensor=False,
            )
            self.global_proj = nn.Linear(GLOBAL_FEATURES, d)
            self.norm = nn.LayerNorm(d)
            self.candidate_card = nn.Embedding(config.vocab_size, d, padding_idx=0)
            self.candidate_proj = nn.Linear(CANDIDATE_FEATURES, d)
            self.preview_dim = config.preview_feature_count()
            self.preview_proj = nn.Linear(self.preview_dim, d)
            nn.init.zeros_(self.preview_proj.weight)
            nn.init.zeros_(self.preview_proj.bias)
            self.candidate_attention = nn.MultiheadAttention(
                d,
                config.heads,
                dropout=config.dropout,
                batch_first=True,
            )
            self.candidate_norm = nn.LayerNorm(d)
            self.value_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
            self.power_head = nn.Sequential(
                nn.Linear(d, d),
                nn.GELU(),
                nn.Linear(d, 1),
            )
            self.allocation_head = nn.Sequential(
                nn.Linear(d, d),
                nn.GELU(),
                nn.Linear(d, 1),
                nn.Tanh(),
            )
            self.post_play_power_head = nn.Sequential(
                nn.Linear(d, d),
                nn.GELU(),
                nn.Linear(d, 1),
            )
            self.post_play_allocation_head = nn.Sequential(
                nn.Linear(d, d),
                nn.GELU(),
                nn.Linear(d, 1),
                nn.Tanh(),
            )
            self.candidate_final_power_head = nn.Sequential(
                nn.Linear(d, d),
                nn.GELU(),
                nn.Linear(d, 1),
            )
            self.candidate_final_allocation_head = nn.Sequential(
                nn.Linear(d, d),
                nn.GELU(),
                nn.Linear(d, 1),
                nn.Tanh(),
            )
            self.candidate_terminal_cube_head = nn.Sequential(
                nn.Linear(d, d),
                nn.GELU(),
                nn.Linear(d, 1),
                nn.Tanh(),
            )

        def encode_state(self, batch: Mapping[str, Any]):
            token_ids = batch["token_ids"].long()
            token_features = batch["token_features"].float()
            token_mask = batch["token_mask"].bool()
            globals_ = batch["global_features"].float()
            tokens = self.card_embed(token_ids) + self.token_proj(token_features)
            encoded = self.encoder(tokens, src_key_padding_mask=~token_mask)
            weights = token_mask.float().unsqueeze(-1)
            pooled = (
                encoded * weights
            ).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
            state = self.norm(pooled + self.global_proj(globals_))
            return state, encoded

        def encode_candidates(
            self,
            batch: Mapping[str, Any],
        ):
            token_mask = batch["token_mask"].bool()
            candidate_ids = batch["candidate_ids"].long()
            candidate_features = batch["candidate_features"].float()
            state, encoded = self.encode_state(batch)
            candidates = (
                self.candidate_card(candidate_ids)
                + self.candidate_proj(candidate_features)
            )
            preview_features = batch.get("preview_features")
            if (
                preview_features is not None
                and preview_features.shape[:2] == candidates.shape[:2]
            ):
                candidates = candidates + self.preview_proj(
                    preview_features.float()
                )
            any_visible = token_mask.any(dim=1, keepdim=True)
            safe_token_mask = token_mask | (~any_visible)
            attended_candidates, attention = self.candidate_attention(
                candidates,
                encoded,
                encoded,
                key_padding_mask=~safe_token_mask,
                need_weights=False,
                average_attn_weights=False,
            )
            candidates = self.candidate_norm(
                candidates + attended_candidates
            )
            return state, candidates, attention

        def forward(
            self,
            batch: Mapping[str, Any],
            *,
            return_attention: bool = False,
        ):
            state, candidates, _attention = self.encode_candidates(batch)
            attention = None
            if return_attention:
                token_mask = batch["token_mask"].bool()
                candidate_ids = batch["candidate_ids"].long()
                candidate_features = batch["candidate_features"].float()
                candidates_base = (
                    self.candidate_card(candidate_ids)
                    + self.candidate_proj(candidate_features)
                )
                preview_features = batch.get("preview_features")
                if (
                    preview_features is not None
                    and preview_features.shape[:2]
                    == candidates_base.shape[:2]
                ):
                    candidates_base = candidates_base + self.preview_proj(
                        preview_features.float()
                    )
                _state, encoded = self.encode_state(batch)
                any_visible = token_mask.any(dim=1, keepdim=True)
                safe_token_mask = token_mask | (~any_visible)
                attended, attention = self.candidate_attention(
                    candidates_base,
                    encoded,
                    encoded,
                    key_padding_mask=~safe_token_mask,
                    need_weights=True,
                    average_attn_weights=False,
                )
                candidates = self.candidate_norm(
                    candidates_base + attended
                )
            logits = (state.unsqueeze(1) * candidates).sum(dim=-1) / (self.config.d_model ** 0.5)
            value = self.value_head(state).squeeze(-1)
            if return_attention:
                return logits, value, attention
            return logits, value

        def predict_objectives(
            self,
            batch: Mapping[str, Any],
        ) -> tuple[Any, Any]:
            state, _encoded = self.encode_state(batch)
            return (
                self.power_head(state).squeeze(-1),
                self.allocation_head(state).squeeze(-1),
            )

        def predict_candidate_log_power(
            self,
            batch: Mapping[str, Any],
        ):
            state, candidates, _attention = self.encode_candidates(batch)
            return self.post_play_power_head(
                candidates + state.unsqueeze(1)
            ).squeeze(-1)

        def predict_candidate_power(
            self,
            batch: Mapping[str, Any],
        ):
            log_power = self.predict_candidate_log_power(batch)
            return torch.expm1(F.softplus(log_power))

        def predict_candidate_allocation(
            self,
            batch: Mapping[str, Any],
        ):
            state, candidates, _attention = self.encode_candidates(batch)
            return self.post_play_allocation_head(
                candidates + state.unsqueeze(1)
            ).squeeze(-1)

        def predict_candidate_final_log_power(
            self,
            batch: Mapping[str, Any],
        ):
            log_power, _allocation, _cube = (
                self.predict_candidate_long_horizon(batch)
            )
            return log_power

        def predict_candidate_long_horizon(
            self,
            batch: Mapping[str, Any],
        ):
            state, candidates, _attention = self.encode_candidates(batch)
            fused = candidates + state.unsqueeze(1)
            return (
                self.candidate_final_power_head(fused).squeeze(-1),
                self.candidate_final_allocation_head(fused).squeeze(-1),
                self.candidate_terminal_cube_head(fused).squeeze(-1) * 8.0,
            )

        def predict_candidate_final_power(
            self,
            batch: Mapping[str, Any],
        ):
            log_power = self.predict_candidate_final_log_power(batch)
            return torch.expm1(F.softplus(log_power))

        def predict_candidate_final_allocation(
            self,
            batch: Mapping[str, Any],
        ):
            _log_power, allocation, _cube = (
                self.predict_candidate_long_horizon(batch)
            )
            return allocation

        def predict_candidate_terminal_cube(
            self,
            batch: Mapping[str, Any],
        ):
            _log_power, _allocation, cube = (
                self.predict_candidate_long_horizon(batch)
            )
            return cube

        # -- convenience -------------------------------------------------
        def act(
            self,
            batch: Mapping[str, Any],
            *,
            deterministic: bool = False,
            temperature: float = 1.0,
            mix: float = 0.0,
        ):
            logits, value = self(batch)
            log_probs = temperature_mix_log_softmax(
                logits,
                batch["legal_mask"],
                temperature=temperature,
                mix=mix,
            )
            if deterministic:
                index = masked_log_softmax(
                    logits,
                    batch["legal_mask"],
                ).argmax(dim=-1)
            else:
                index = torch.distributions.Categorical(logits=log_probs).sample()
            sampled_log_prob = log_probs.gather(
                -1,
                index.unsqueeze(-1),
            ).squeeze(-1)
            if deterministic:
                sampled_log_prob = masked_log_softmax(
                    logits,
                    batch["legal_mask"],
                ).gather(-1, index.unsqueeze(-1)).squeeze(-1)
            return index, sampled_log_prob, value

        def evaluate_actions(
            self,
            batch: Mapping[str, Any],
            actions,
            *,
            temperature: float = 1.0,
            mix: float = 0.0,
        ):
            logits, value = self(batch)
            log_probs = temperature_mix_log_softmax(
                logits,
                batch["legal_mask"],
                temperature=temperature,
                mix=mix,
            )
            entropy = -(log_probs.exp() * log_probs).nan_to_num(0.0).sum(dim=-1)
            chosen = log_probs.gather(-1, actions.long().unsqueeze(-1)).squeeze(-1)
            return chosen, entropy, value

        def save(self, path: Path) -> None:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "config": self.config.__dict__,
                    "state_dict": self.state_dict(),
                    "vocabulary": self.vocabulary_metadata(),
                },
                path,
            )

        def bind_vocabulary(
            self,
            vocabulary: CardVocab | None,
        ) -> None:
            if vocabulary is not None and len(vocabulary) > self.config.vocab_size:
                raise ValueError(
                    "checkpoint vocabulary is larger than the embedding table"
                )
            self.vocabulary = vocabulary

        def vocabulary_metadata(self) -> dict[str, Any] | None:
            return (
                self.vocabulary.to_metadata()
                if self.vocabulary is not None
                else None
            )

        @staticmethod
        def load(path: Path) -> "SnapPolicy":
            path = Path(path)
            payload = torch.load(path, map_location="cpu", weights_only=False)
            raw_config = payload.get("model_config")
            if raw_config is None:
                candidate = payload.get("config") or {}
                if "vocab_size" in candidate:
                    raw_config = candidate
                else:
                    state = payload["state_dict"]
                    embedding = state["card_embed.weight"]
                    layers = len(
                        {
                            key.split(".")[2]
                            for key in state
                            if key.startswith("encoder.layers.")
                        }
                    )
                    raw_config = {
                        "vocab_size": int(embedding.shape[0]),
                        "d_model": int(embedding.shape[1]),
                        "layers": layers,
                        "heads": 4,
                    }
            metadata = payload.get("vocabulary")
            vocabulary = (
                CardVocab.from_metadata(metadata)
                if isinstance(metadata, dict)
                else _manifest_vocabulary(path)
            )
            model = SnapPolicy(
                ModelConfig(**raw_config),
                vocabulary=vocabulary,
            )
            load_compatible_state_dict(
                model,
                payload["state_dict"],
            )
            model.eval()
            return model


def _manifest_vocabulary(checkpoint: Path) -> CardVocab | None:
    """Recover the training vocabulary for legacy checkpoints without metadata."""

    manifest_path = checkpoint.with_name("model.json")
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    version = manifest.get("catalog_version")
    if not version:
        return None

    from snapbot.cards import default_registry
    from snapbot.catalog import CatalogStore
    from snapbot.paths import DATA_DIR

    snapshot = CatalogStore(DATA_DIR / "catalog").load_version(str(version))
    if snapshot is None:
        return None
    return CardVocab(default_registry().from_snapshot(snapshot))


def load_compatible_state_dict(
    model: "SnapPolicy",
    state_dict: Mapping[str, Any],
) -> dict[str, Any]:
    """Load a checkpoint while zero-padding newly added input channels."""

    state = dict(state_dict)
    target = model.state_dict()
    for key in (
        "token_proj.weight",
        "candidate_proj.weight",
        "preview_proj.weight",
        "global_proj.weight",
    ):
        source_weight = state.get(key)
        target_weight = target.get(key)
        if (
            source_weight is None
            or target_weight is None
            or source_weight.ndim != 2
            or target_weight.ndim != 2
            or source_weight.shape[0] != target_weight.shape[0]
        ):
            continue
        if source_weight.shape[1] > target_weight.shape[1]:
            selected = torch.zeros_like(target_weight)
            selected[:, : target_weight.shape[1]] = source_weight[
                :, : target_weight.shape[1]
            ]
            state[key] = selected
        elif source_weight.shape[1] < target_weight.shape[1]:
            padded = torch.zeros_like(target_weight)
            padded[:, : source_weight.shape[1]] = source_weight
            state[key] = padded
    model.load_state_dict(state, strict=False)
    return state


def batch_from_samples(samples: list[dict[str, np.ndarray]], device: str = "cpu") -> dict[str, Any]:
    if not TORCH_AVAILABLE:  # pragma: no cover
        raise RuntimeError("torch is not installed")
    keys = [
        "token_ids",
        "token_features",
        "token_mask",
        "global_features",
        "candidate_ids",
        "candidate_features",
        "preview_features",
        "legal_mask",
    ]
    max_candidates = max(len(sample["candidate_ids"]) for sample in samples)
    preview_width = max(
        (
            int(np.asarray(sample["preview_features"]).shape[-1])
            for sample in samples
            if "preview_features" in sample
        ),
        default=ACTION_PREVIEW_FEATURES,
    )
    output: dict[str, Any] = {}
    for key in keys:
        if key == "candidate_ids":
            values = np.zeros((len(samples), max_candidates), dtype=np.int64)
        elif key == "candidate_features":
            values = np.zeros(
                (len(samples), max_candidates, CANDIDATE_FEATURES), dtype=np.float32
            )
        elif key == "preview_features":
            values = np.zeros(
                (len(samples), max_candidates, preview_width),
                dtype=np.float32,
            )
        elif key == "legal_mask":
            values = np.zeros((len(samples), max_candidates), dtype=np.bool_)
        else:
            values = np.stack([sample[key] for sample in samples])
        for index, sample in enumerate(samples):
            if key not in sample:
                continue
            source = np.asarray(sample[key])
            if key in (
                "candidate_ids",
                "candidate_features",
                "preview_features",
                "legal_mask",
            ):
                values[index, : len(source)] = source
            else:
                values[index] = source
        dtype = (
            torch.long
            if key in ("token_ids", "candidate_ids")
            else torch.float32
            if key in (
                "token_features",
                "global_features",
                "candidate_features",
                "preview_features",
            )
            else torch.bool
        )
        output[key] = torch.as_tensor(
            values,
            dtype=dtype,
            device=device,
        )
    return output


def empty_batch(**overrides: Any) -> dict[str, Any]:
    """Build a single dummy batch (used for shape smoke tests)."""

    batch = {
        "token_ids": torch.zeros(1, MAX_TOKENS, dtype=torch.long),
        "token_features": torch.zeros(1, MAX_TOKENS, TOKEN_FEATURES),
        "token_mask": torch.ones(1, MAX_TOKENS, dtype=torch.bool),
        "global_features": torch.zeros(1, GLOBAL_FEATURES),
        "candidate_ids": torch.zeros(1, CANDIDATE_COUNT, dtype=torch.long),
        "candidate_features": torch.zeros(1, CANDIDATE_COUNT, CANDIDATE_FEATURES),
        "preview_features": torch.zeros(
            1,
            CANDIDATE_COUNT,
            ACTION_PREVIEW_FEATURES,
        ),
        "legal_mask": torch.ones(1, CANDIDATE_COUNT, dtype=torch.bool),
    }
    batch.update(overrides)
    return batch
