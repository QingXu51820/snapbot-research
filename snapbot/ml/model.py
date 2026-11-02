"""Entity-transformer policy/value network.

Small by design so it trains on a single 8 GB laptop GPU: ~1-2M parameters at
the default width. Card ids are embedded; unseen cards fall back to the padding
embedding and rely on the numeric/text-free features.
"""

from __future__ import annotations

from dataclasses import dataclass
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
from snapbot.ml.tensorizer import CANDIDATE_FEATURES, GLOBAL_FEATURES, MAX_TOKENS, TOKEN_FEATURES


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


if TORCH_AVAILABLE:  # pragma: no branch

    class SnapPolicy(nn.Module):
        def __init__(self, config: ModelConfig):
            super().__init__()
            self.config = config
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
            self.encoder = nn.TransformerEncoder(layer, num_layers=config.layers)
            self.global_proj = nn.Linear(GLOBAL_FEATURES, d)
            self.norm = nn.LayerNorm(d)
            self.candidate_card = nn.Embedding(config.vocab_size, d, padding_idx=0)
            self.candidate_proj = nn.Linear(CANDIDATE_FEATURES, d)
            self.value_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

        def forward(self, batch: Mapping[str, Any]):
            token_ids = batch["token_ids"].long()
            token_features = batch["token_features"].float()
            token_mask = batch["token_mask"].bool()
            globals_ = batch["global_features"].float()
            candidate_ids = batch["candidate_ids"].long()
            candidate_features = batch["candidate_features"].float()

            tokens = self.card_embed(token_ids) + self.token_proj(token_features)
            encoded = self.encoder(tokens, src_key_padding_mask=~token_mask)
            weights = token_mask.float().unsqueeze(-1)
            pooled = (encoded * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
            state = self.norm(pooled + self.global_proj(globals_))
            candidates = self.candidate_card(candidate_ids) + self.candidate_proj(candidate_features)
            logits = (state.unsqueeze(1) * candidates).sum(dim=-1) / (self.config.d_model ** 0.5)
            value = self.value_head(state).squeeze(-1)
            return logits, value

        # -- convenience -------------------------------------------------
        def act(self, batch: Mapping[str, Any], *, deterministic: bool = False):
            logits, value = self(batch)
            log_probs = masked_log_softmax(logits, batch["legal_mask"])
            if deterministic:
                index = log_probs.argmax(dim=-1)
            else:
                index = torch.distributions.Categorical(logits=log_probs).sample()
            return index, log_probs.gather(-1, index.unsqueeze(-1)).squeeze(-1), value

        def evaluate_actions(self, batch: Mapping[str, Any], actions):
            logits, value = self(batch)
            log_probs = masked_log_softmax(logits, batch["legal_mask"])
            entropy = -(log_probs.exp() * log_probs).nan_to_num(0.0).sum(dim=-1)
            chosen = log_probs.gather(-1, actions.long().unsqueeze(-1)).squeeze(-1)
            return chosen, entropy, value

        def save(self, path: Path) -> None:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"config": self.config.__dict__, "state_dict": self.state_dict()}, path)

        @staticmethod
        def load(path: Path) -> "SnapPolicy":
            payload = torch.load(Path(path), map_location="cpu", weights_only=False)
            model = SnapPolicy(ModelConfig(**payload["config"]))
            model.load_state_dict(payload["state_dict"])
            model.eval()
            return model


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
        "legal_mask",
    ]
    max_candidates = max(len(sample["candidate_ids"]) for sample in samples)
    output: dict[str, Any] = {}
    for key in keys:
        if key == "candidate_ids":
            values = np.zeros((len(samples), max_candidates), dtype=np.int64)
        elif key == "candidate_features":
            values = np.zeros(
                (len(samples), max_candidates, CANDIDATE_FEATURES), dtype=np.float32
            )
        elif key == "legal_mask":
            values = np.zeros((len(samples), max_candidates), dtype=np.bool_)
        else:
            values = np.stack([sample[key] for sample in samples])
        for index, sample in enumerate(samples):
            source = np.asarray(sample[key])
            if key in ("candidate_ids", "candidate_features", "legal_mask"):
                values[index, : len(source)] = source
            else:
                values[index] = source
        output[key] = torch.as_tensor(values, device=device)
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
        "legal_mask": torch.ones(1, CANDIDATE_COUNT, dtype=torch.bool),
    }
    batch.update(overrides)
    return batch
