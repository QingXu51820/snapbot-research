"""Turn an observation dict into fixed-size numpy arrays.

Pure numpy on purpose: the same code runs in the recorder (no torch), in the
engine workers, and in the live client process.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from snapbot.cards import Registry, default_registry
from snapbot.cards.registry import normalise_id
from snapbot.ml.actions import CANDIDATE_COUNT, HAND_SLOTS, LOCATIONS, legal_mask

TOKEN_FEATURES = 12
GLOBAL_FEATURES = 20
CANDIDATE_FEATURES = 10
MAX_TOKENS = 40


class CardVocab:
    """Stable card -> index mapping derived from the registry."""

    def __init__(self, registry: Registry | None = None):
        registry = registry or default_registry()
        keys = sorted(registry.cards)
        self.index = {key: i + 1 for i, key in enumerate(keys)}  # 0 = padding/unknown
        self.registry = registry

    def __len__(self) -> int:
        return len(self.index) + 1

    def get(self, def_id: str | None) -> int:
        if not def_id:
            return 0
        key = normalise_id(def_id)
        return self.index.get(key, 0)


def _card_row(
    card: Mapping[str, Any],
    *,
    is_mine: bool,
    zone: str,
    turn: int,
    vocab: CardVocab,
    registry: Registry,
) -> tuple[int, list[float]]:
    spec = registry.try_card(str(card.get("def_id", "")))
    cost = float(card.get("cost", spec.cost if spec else 0))
    power = float(card.get("power", spec.power if spec else 0))
    keywords = spec.keywords if spec else ()
    numeric = [
        1.0 if is_mine else 0.0,
        1.0 if zone == "hand" else 0.0,
        1.0 if zone == "board" else 0.0,
        1.0 if card.get("revealed", zone != "board") else 0.0,
        1.0 if "ongoing" in keywords else 0.0,
        1.0 if "on_reveal" in keywords else 0.0,
        min(cost, 6) / 6.0,
        max(-10.0, min(power, 20.0)) / 20.0,
        (float(card.get("turn_resolved") or 0)) / 6.0,
        float(card.get("location", 0)) / 2.0,
        min(turn, 7) / 7.0,
        float(card.get("eid", 0)) % 97 / 97.0,
    ]
    return vocab.get(str(card.get("def_id", ""))), numeric


def encode_observation(
    observation: Mapping[str, Any],
    *,
    vocab: CardVocab | None = None,
    registry: Registry | None = None,
) -> dict[str, np.ndarray]:
    registry = registry or default_registry()
    vocab = vocab or CardVocab(registry)
    turn = int(observation.get("turn", 0))

    token_ids: list[int] = []
    token_rows: list[list[float]] = []

    for card in observation.get("hand", []):
        token_ids.append(0)
        token_rows.append([0.0] * TOKEN_FEATURES)
        card_id, row = _card_row(card, is_mine=True, zone="hand", turn=turn, vocab=vocab, registry=registry)
        token_ids[-1] = card_id
        token_rows[-1] = row

    board = observation.get("board") or [[], []]
    for owner in (0, 1):
        lanes = board[owner] if owner < len(board) else []
        for location, lane in enumerate(lanes):
            for card in lane:
                card = dict(card)
                card.setdefault("location", location)
                card_id, row = _card_row(
                    card,
                    is_mine=owner == 0,
                    zone="board",
                    turn=turn,
                    vocab=vocab,
                    registry=registry,
                )
                token_ids.append(card_id)
                token_rows.append(row)

    # One token for each hidden opponent hand card keeps the count observable.
    hidden = int(observation.get("opponent_hand_count", 0))
    for _ in range(hidden):
        token_ids.append(0)
        row = [0.0] * TOKEN_FEATURES
        row[0] = 0.0
        row[2] = 0.0
        token_rows.append(row)

    if len(token_ids) > MAX_TOKENS:
        token_ids = token_ids[:MAX_TOKENS]
        token_rows = token_rows[:MAX_TOKENS]
    token_mask = [1.0] * len(token_ids) + [0.0] * (MAX_TOKENS - len(token_ids))
    token_mask = token_mask[:MAX_TOKENS]
    token_ids += [0] * (MAX_TOKENS - len(token_ids))
    token_rows += [[0.0] * TOKEN_FEATURES for _ in range(MAX_TOKENS - len(token_rows))]

    lane_power = observation.get("lane_power") or [[0, 0, 0], [0, 0, 0]]
    diff = float(lane_power[0][0] - lane_power[1][0]) if len(lane_power) == 2 else 0.0
    global_row = [
        min(int(observation.get("turn", 0)), 7) / 7.0,
        int(observation.get("energy", 0)) / 6.0,
        int(observation.get("max_energy", 0)) / 6.0,
        int(observation.get("stake", 1)) / 8.0,
        1.0 if observation.get("priority") else 0.0,
        int(observation.get("snaps_left", 0)) / 1.0,
        int(observation.get("hand_count", 0)) / 12.0,
        int(observation.get("deck_count", 0)) / 12.0,
        int(observation.get("opponent_hand_count", 0)) / 12.0,
        int(observation.get("opponent_deck_count", 0)) / 12.0,
        int(observation.get("opponent_snaps", 0)) / 2.0,
        max(-20.0, min(diff, 20.0)) / 20.0,
        len(observation.get("locations", [])) / 3.0,
        sum(1 for loc in observation.get("locations", []) if loc.get("revealed")) / 3.0,
        1.0 if observation.get("finished") else 0.0,
        (1.0 if observation.get("winner") == 0 else 0.0) if observation.get("finished") else 0.0,
        (1.0 if observation.get("winner") == 1 else 0.0) if observation.get("finished") else 0.0,
        len(observation.get("discard", [])) / 12.0,
        len(observation.get("opponent_revealed", [])) / 12.0,
        float(observation.get("turn", 0)) / 7.0,
    ]
    global_row = (global_row + [0.0] * GLOBAL_FEATURES)[:GLOBAL_FEATURES]

    pending = observation.get("pending_choice")
    hand = list(observation.get("hand", []))
    if pending:
        candidate_eids = [int(eid) for eid in pending.get("candidates", ())]
        if pending.get("allow_skip"):
            candidate_eids.append(-1)
        candidate_ids = np.zeros(len(candidate_eids), dtype=np.int64)
        candidate_rows = np.zeros(
            (len(candidate_eids), CANDIDATE_FEATURES), dtype=np.float32
        )
        hand_by_eid = {int(card["eid"]): card for card in hand if "eid" in card}
        for index, eid in enumerate(candidate_eids):
            card = hand_by_eid.get(eid)
            if card is None:
                candidate_rows[index, 1 if eid == -1 else 2] = 1.0
                continue
            candidate_ids[index] = vocab.get(str(card.get("def_id")))
            candidate_rows[index] = [
                1.0,
                0.0,
                0.0,
                0.0,
                index / max(1, len(candidate_eids)),
                0.0,
                min(float(card.get("cost", 0)), 6) / 6.0,
                max(-10.0, min(float(card.get("power", 0)), 20.0)) / 20.0,
                0.0,
                0.0,
            ]
        legal = np.asarray(legal_mask(observation, registry), dtype=np.bool_)
        return {
            "token_ids": np.asarray(token_ids, dtype=np.int64),
            "token_features": np.asarray(token_rows, dtype=np.float32),
            "token_mask": np.asarray(token_mask, dtype=np.bool_),
            "global_features": np.asarray(global_row, dtype=np.float32),
            "candidate_ids": candidate_ids,
            "candidate_features": candidate_rows,
            "legal_mask": legal,
        }

    move_actions = list(observation.get("available_moves", ()))
    candidate_total = CANDIDATE_COUNT + len(move_actions)
    candidate_ids = np.zeros(candidate_total, dtype=np.int64)
    candidate_rows = np.zeros((candidate_total, CANDIDATE_FEATURES), dtype=np.float32)
    for slot, card in enumerate(hand[:HAND_SLOTS]):
        spec = registry.try_card(str(card.get("def_id", "")))
        keywords = spec.keywords if spec else ()
        for location in range(LOCATIONS):
            index = slot * LOCATIONS + location
            candidate_ids[index] = vocab.get(str(card.get("def_id", "")))
            candidate_rows[index] = [
                1.0,
                0.0,
                0.0,
                0.0,
                slot / HAND_SLOTS,
                location / 2.0,
                min(float(card.get("cost", 0)), 6) / 6.0,
                max(-10.0, min(float(card.get("power", 0)), 20.0)) / 20.0,
                1.0 if "ongoing" in keywords else 0.0,
                1.0 if "on_reveal" in keywords else 0.0,
            ]
    candidate_ids[-3] = 0
    candidate_rows[-3] = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    candidate_ids[-2] = 0
    candidate_rows[-2] = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    candidate_ids[-1] = 0
    candidate_rows[-1] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    board_by_eid = {
        int(card.get("eid")): card
        for owner in observation.get("board", ())
        for lane in owner
        for card in lane
        if card.get("eid") is not None
    }
    for offset, move in enumerate(move_actions):
        index = CANDIDATE_COUNT + offset
        card = board_by_eid.get(int(move["eid"]), {})
        candidate_ids[index] = vocab.get(str(card.get("def_id", "")))
        candidate_rows[index] = [
            0.0,
            0.0,
            0.0,
            0.0,
            float(move["eid"]) % 97 / 97.0,
            float(move["location"]) / 2.0,
            0.0,
            max(-10.0, min(float(card.get("power", 0)), 20.0)) / 20.0,
            1.0,
            0.0,
        ]

    legal = np.asarray(legal_mask(observation, registry), dtype=np.bool_)
    return {
        "token_ids": np.asarray(token_ids, dtype=np.int64),
        "token_features": np.asarray(token_rows, dtype=np.float32),
        "token_mask": np.asarray(token_mask, dtype=np.bool_),
        "global_features": np.asarray(global_row, dtype=np.float32),
        "candidate_ids": candidate_ids,
        "candidate_features": candidate_rows,
        "legal_mask": legal,
    }


def stack_batch(samples: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    keys = samples[0].keys()
    return {key: np.stack([sample[key] for sample in samples]) for key in keys}
