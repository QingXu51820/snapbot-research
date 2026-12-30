"""Dataset construction from engine rollouts and recorded human matches."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from snapbot.cards import Registry, default_registry
from snapbot.engine.env import MatchConfig, SnapEnv, default_deck
from snapbot.ml.actions import (
    CANDIDATE_COUNT,
    END_TURN_INDEX,
    HAND_SLOTS,
    LOCATIONS,
    RETREAT_INDEX,
    SNAP_INDEX,
    action_index,
    legal_mask,
)
from snapbot.ml.tensorizer import CardVocab, encode_observation
from snapbot.ml.action_preview import ACTION_PREVIEW_FEATURES
from snapbot.types import Action, ActionType, Episode, MatchState

KEYS = (
    "token_ids",
    "token_features",
    "token_mask",
    "global_features",
    "candidate_ids",
    "candidate_features",
    "preview_features",
    "legal_mask",
)


def stack_sample_arrays(samples: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    """Stack encoded observations, padding ragged pending-choice candidates."""

    if not samples:
        raise ValueError("cannot stack an empty sample list")
    max_candidates = max(len(sample["candidate_ids"]) for sample in samples)
    preview_width = max(
        (
            int(np.asarray(sample["preview_features"]).shape[-1])
            for sample in samples
            if "preview_features" in sample
            and np.asarray(sample["preview_features"]).ndim >= 2
        ),
        default=ACTION_PREVIEW_FEATURES,
    )
    output: dict[str, np.ndarray] = {}
    for key in KEYS:
        first = (
            np.zeros(
                (len(samples[0]["candidate_ids"]), preview_width),
                dtype=np.float16,
            )
            if key == "preview_features"
            else np.asarray(samples[0][key])
        )
        if key == "candidate_ids":
            values = np.zeros((len(samples), max_candidates), dtype=np.int32)
        elif key == "candidate_features":
            values = np.zeros(
                (len(samples), max_candidates, first.shape[-1]), dtype=np.float16
            )
        elif key == "preview_features":
            values = np.zeros(
                (len(samples), max_candidates, preview_width),
                dtype=np.float16,
            )
        elif key == "legal_mask":
            values = np.zeros((len(samples), max_candidates), dtype=np.bool_)
        else:
            values = np.zeros((len(samples), *first.shape), dtype=first.dtype)
        for index, sample in enumerate(samples):
            if key in sample:
                source = np.asarray(sample[key])
            elif key == "preview_features":
                source = np.zeros(
                    (len(sample["candidate_ids"]), preview_width),
                    dtype=np.float16,
                )
            else:
                raise KeyError(key)
            if key in (
                "candidate_ids",
                "candidate_features",
                "preview_features",
                "legal_mask",
            ):
                values[index, : len(source)] = source
            else:
                values[index] = source
        output[key] = values
    return output


@dataclass
class SampleSet:
    arrays: dict[str, np.ndarray]
    actions: np.ndarray
    rewards: np.ndarray
    groups: np.ndarray | None = None
    weights: np.ndarray | None = None

    def __len__(self) -> int:
        return int(self.actions.shape[0])

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        optional = {}
        if self.groups is not None:
            optional["groups"] = self.groups
        if self.weights is not None:
            optional["weights"] = self.weights
        np.savez_compressed(
            path,
            actions=self.actions,
            rewards=self.rewards,
            **optional,
            **self.arrays,
        )
        return path

    @staticmethod
    def load(path: Path) -> "SampleSet":
        data = np.load(Path(path))
        arrays = {key: data[key] for key in KEYS if key in data}
        if "preview_features" not in arrays and "candidate_ids" in arrays:
            arrays["preview_features"] = np.zeros(
                (
                    len(arrays["candidate_ids"]),
                    int(arrays["candidate_ids"].shape[1]),
                    ACTION_PREVIEW_FEATURES,
                ),
                dtype=np.float16,
            )
        return SampleSet(
            arrays=arrays,
            actions=data["actions"],
            rewards=data["rewards"],
            groups=data["groups"] if "groups" in data else None,
            weights=data["weights"] if "weights" in data else None,
        )


def observation_from_match_state(
    state: MatchState,
    *,
    player: int = 0,
    registry: Registry | None = None,
) -> dict[str, Any]:
    """Build an engine-shaped observation from a recorded match state."""

    registry = registry or default_registry()
    opponent = 1 - player
    lanes = state.board.get(player, [[], [], []])
    opp_lanes = state.board.get(opponent, [[], [], []])

    def lane_power(cards) -> int:
        return int(sum(card.power or 0 for card in cards if card.power is not None))

    hand = []
    for def_id in state.hand.get(player, []):
        spec = registry.try_card(def_id)
        hand.append(
            {
                "eid": len(hand) + 1,
                "def_id": def_id,
                "cost": spec.cost if spec else 0,
                "power": spec.power if spec else 0,
            }
        )
    return {
        "match_id": state.match_id,
        "turn": state.turn,
        "total_turns": state.total_turns,
        "player": player,
        "finished": state.winner is not None,
        "winner": state.winner,
        "energy": int(state.energy.get(player, min(state.turn, 6))),
        "max_energy": min(state.turn, 6),
        "stake": state.stake,
        "priority": False,
        "snaps_left": 0 if state.snaps_used.get(player, 0) >= 1 else 1,
        "hand": hand,
        "deck": [],
        "deck_count": int(state.deck_counts.get(player, 0)),
        "hand_count": len(hand),
        "opponent_hand_count": int(state.deck_counts.get(opponent, 12) // 2),
        "opponent_deck_count": int(state.deck_counts.get(opponent, 12)),
        "opponent_snaps": int(state.snaps_used.get(opponent, 0)),
        "board": [
            [
                [
                    {
                        "def_id": card.card_def_id,
                        "power": card.power if card.power is not None else 0,
                        "revealed": True,
                        "turn_resolved": card.turn_resolved,
                    }
                    for card in lane
                ]
                for lane in (lanes if owner == player else opp_lanes)
            ]
            for owner in (0, 1)
        ],
        "lane_power": [
            [lane_power(lane) for lane in (lanes if owner == player else opp_lanes)] for owner in (0, 1)
        ],
        "locations": [
            {"def_id": def_id, "revealed": index < state.turn}
            for index, def_id in enumerate(state.locations)
        ],
        "discard": [],
        "opponent_revealed": [card.card_def_id for lane in opp_lanes for card in lane],
        "history": [],
        "visibility": {
            "opponent_hand_visible": False,
            "opponent_deck_order_visible": False,
            "own_hand_visible": True,
            "own_deck_order_known": False,
        },
    }


def recorded_samples(
    episode: Episode,
    *,
    player: int = 0,
    registry: Registry | None = None,
) -> list[dict[str, Any]]:
    """Human-action samples from a reconstructed episode.

    Entity ids do not survive reconstruction, so actions are matched by card
    definition and location. Samples that cannot be matched are dropped rather
    than guessed.
    """

    registry = registry or default_registry()
    vocab = CardVocab(registry)
    samples: list[dict[str, Any]] = []
    by_turn = {state.turn: state for state in episode.states}
    for transition in episode.transitions:
        if transition.player != player:
            continue
        state = by_turn.get(transition.turn)
        if state is None:
            continue
        observation = observation_from_match_state(state, player=player, registry=registry)
        action = transition.action
        if action.type is ActionType.PLAY:
            index = None
            slot = 0
            for card in observation["hand"]:
                if card["def_id"] == action.card_def_id:
                    index = slot * LOCATIONS + int(action.location or 0)
                    break
                slot += 1
            if index is None:
                continue
            action = Action.play(int(observation["hand"][slot]["eid"]), int(action.location or 0), action.card_def_id)
        elif action.type is ActionType.END_TURN:
            index = END_TURN_INDEX
        elif action.type is ActionType.SNAP:
            index = SNAP_INDEX
        elif action.type is ActionType.RETREAT:
            index = RETREAT_INDEX
        else:  # pragma: no cover
            continue
        encoded = encode_observation(observation, vocab=vocab, registry=registry)
        encoded["meta_observation"] = observation
        encoded["meta_action"] = action
        encoded["meta_index"] = index
        encoded["meta_group"] = episode.match_id
        samples.append(encoded)
    return samples


def expert_rollout_samples(
    agent,
    *,
    episodes: int = 32,
    seed: int = 0,
    registry: Registry | None = None,
    deck0: Sequence[str] | None = None,
    deck1: Sequence[str] | None = None,
    record_both_seats: bool = False,
    location_pool: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Bootstrap samples by running a scripted expert in the engine."""

    registry = registry or default_registry()
    vocab = CardVocab(registry)
    deck0 = tuple(deck0 or default_deck(registry))
    deck1 = tuple(deck1 or deck0)
    samples: list[dict[str, Any]] = []
    for episode_index in range(episodes):
        env = SnapEnv(
            MatchConfig(
                deck0=deck0,
                deck1=deck1,
                seed=seed + episode_index,
                registry=registry,
                location_pool=(
                    tuple(location_pool) if location_pool else None
                ),
            )
        )
        observation = env.reset()
        step = 0
        while step < 256:
            legal = env.legal_actions()
            if not legal:
                break
            player = env.current_player
            if player == 0 or record_both_seats:
                action = agent.act(observation, legal)
                index = action_index(observation, action)
                if index is not None:
                    encoded = encode_observation(observation, vocab=vocab, registry=registry)
                    encoded["meta_index"] = index
                    encoded["meta_action"] = action
                    encoded["meta_observation"] = observation
                    encoded["meta_group"] = f"episode-{seed + episode_index}"
                    samples.append(encoded)
            else:
                action = agent.act(observation, legal)
            result = env.step(action)
            observation = result.observation
            step += 1
            if result.done:
                break
    return samples


def zip_samples(samples: Sequence[Mapping[str, Any]]) -> SampleSet:
    arrays = stack_sample_arrays(samples)
    actions = np.asarray([int(sample["meta_index"]) for sample in samples], dtype=np.int64)
    rewards = np.asarray([float(sample.get("reward", 0.0)) for sample in samples], dtype=np.float32)
    groups = (
        np.asarray(
            [str(sample.get("meta_group", "ungrouped")) for sample in samples],
            dtype=str,
        )
        if any("meta_group" in sample for sample in samples)
        else None
    )
    return SampleSet(
        arrays=arrays,
        actions=actions,
        rewards=rewards,
        groups=groups,
        weights=(
            np.asarray(
                [
                    float(sample.get("meta_weight", 1.0))
                    for sample in samples
                ],
                dtype=np.float32,
            )
            if any("meta_weight" in sample for sample in samples)
            else None
        ),
    )
