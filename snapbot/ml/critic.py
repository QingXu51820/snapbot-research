"""Training-only privileged critic for hidden-information self-play.

The actor never consumes these inputs. The critic can see the opponent's hand
and deck order because it exists only in the offline engine and is discarded
after training.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from snapbot.ml.tensorizer import GLOBAL_FEATURES, TOKEN_FEATURES, CardVocab

try:  # pragma: no cover - exercised when torch is installed
    import torch
    import torch.nn as nn

    TORCH_AVAILABLE = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False


CRITIC_CARD_SLOTS = 24
CRITIC_CARD_FEATURES = 5
CRITIC_GLOBAL_FEATURES = 8


def encode_private_state(
    state: Any,
    *,
    player: int,
    vocab: CardVocab,
) -> dict[str, np.ndarray]:
    """Encode the opponent's hidden cards plus public hidden-state aggregates."""

    card_ids = np.zeros(CRITIC_CARD_SLOTS, dtype=np.int64)
    card_rows = np.zeros(
        (CRITIC_CARD_SLOTS, CRITIC_CARD_FEATURES),
        dtype=np.float32,
    )
    global_row = np.zeros(CRITIC_GLOBAL_FEATURES, dtype=np.float32)
    if state is None:
        return {
            "critic_card_ids": card_ids,
            "critic_card_features": card_rows,
            "critic_global_features": global_row,
        }

    opponent_index = 1 - player
    opponent = state.players[opponent_index]
    own = state.players[player]
    entries: list[tuple[str, int]] = [
        ("hand", eid) for eid in opponent.hand
    ]
    entries.extend(("deck", eid) for eid in opponent.deck)
    for index, (zone, eid) in enumerate(entries[:CRITIC_CARD_SLOTS]):
        card = state.cards.get(eid)
        if card is None:
            continue
        card_ids[index] = vocab.get(card.def_id)
        card_rows[index] = [
            1.0,
            min(max(float(state.cost_of(eid)), 0.0), 6.0) / 6.0,
            max(-10.0, min(float(state.card_power(eid)), 20.0)) / 20.0,
            1.0 if zone == "hand" else 0.0,
            index / max(1, CRITIC_CARD_SLOTS - 1),
        ]

    global_row[:] = [
        min(max(float(opponent.energy), 0.0), 6.0) / 6.0,
        len(opponent.hand) / 12.0,
        len(opponent.deck) / 12.0,
        min(opponent.snaps, 2) / 2.0,
        len(own.hand) / 12.0,
        len(own.deck) / 12.0,
        min(max(float(state.turn), 0.0), 7.0) / 7.0,
        min(max(float(state.current_stake()), 1.0), 8.0) / 8.0,
    ]
    return {
        "critic_card_ids": card_ids,
        "critic_card_features": card_rows,
        "critic_global_features": global_row,
    }


def stack_critic_samples(samples: list[Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
    keys = (
        "critic_card_ids",
        "critic_card_features",
        "critic_global_features",
    )
    return {
        key: np.stack([np.asarray(sample[key]) for sample in samples])
        for key in keys
    }


def critic_batch_from_arrays(
    arrays: Mapping[str, np.ndarray],
    indices: np.ndarray,
    *,
    device: str,
) -> dict[str, Any]:
    if not TORCH_AVAILABLE:  # pragma: no cover
        raise RuntimeError("torch is not installed")
    return {
        "critic_card_ids": torch.as_tensor(
            arrays["critic_card_ids"][indices],
            dtype=torch.long,
            device=device,
        ),
        "critic_card_features": torch.as_tensor(
            arrays["critic_card_features"][indices],
            dtype=torch.float32,
            device=device,
        ),
        "critic_global_features": torch.as_tensor(
            arrays["critic_global_features"][indices],
            dtype=torch.float32,
            device=device,
        ),
    }


def explained_variance(target: np.ndarray, prediction: np.ndarray) -> float:
    target = np.asarray(target, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    if target.size == 0:
        return 0.0
    return float(
        1.0
        - np.var(target - prediction)
        / max(float(np.var(target)), 1e-8)
    )


if TORCH_AVAILABLE:  # pragma: no branch

    class SnapCritic(nn.Module):
        """Independent critic sharing the actor's configuration, not its weights."""

        def __init__(self, config: Any):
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
            self.private_card = nn.Embedding(config.vocab_size, d, padding_idx=0)
            self.private_proj = nn.Linear(CRITIC_CARD_FEATURES, d)
            self.private_global = nn.Linear(CRITIC_GLOBAL_FEATURES, d)
            self.norm = nn.LayerNorm(d)
            self.trunk = nn.Sequential(
                nn.Linear(d, d),
                nn.GELU(),
            )
            self.win_head = nn.Linear(d, 1)
            self.cube_head = nn.Linear(d, 1)

        def forward(
            self,
            batch: Mapping[str, Any],
            private: Mapping[str, Any],
        ):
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

            private_ids = private["critic_card_ids"].long()
            private_features = private["critic_card_features"].float()
            private_tokens = (
                self.private_card(private_ids)
                + self.private_proj(private_features)
            )
            present = private_features[..., 0].bool()
            private_weights = present.float().unsqueeze(-1)
            private_pooled = (
                private_tokens * private_weights
            ).sum(dim=1) / private_weights.sum(dim=1).clamp(min=1.0)
            state = self.norm(
                pooled
                + self.global_proj(globals_)
                + private_pooled
                + self.private_global(private["critic_global_features"].float())
            )
            hidden = self.trunk(state)
            return (
                self.win_head(hidden).squeeze(-1),
                self.cube_head(hidden).squeeze(-1),
            )

        def copy_actor_encoder(self, actor: nn.Module) -> None:
            """Initialize the critic trunk from the policy without sharing weights."""

            own = self.state_dict()
            source = actor.state_dict()
            for key, value in source.items():
                if key in own and own[key].shape == value.shape:
                    own[key] = value.detach().clone()
            self.load_state_dict(own)
