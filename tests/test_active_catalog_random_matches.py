import pytest

import json
import random
from pathlib import Path

from snapbot.catalog import CatalogStore
from snapbot.cards import Registry
from snapbot.engine.env import MatchConfig, SnapEnv


ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = CatalogStore(ROOT / "data" / "catalog").load_current()
if SNAPSHOT is None:
    pytest.skip("requires a user-supplied data/catalog snapshot", allow_module_level=True)
REGISTRY = Registry.from_snapshot(SNAPSHOT)
DECK = tuple(
    json.loads(
        (ROOT / "runs" / "fixed-deck.json").read_text(encoding="utf-8")
    )["card_def_ids"]
)


def test_hundred_random_full_pool_matches_terminate_with_legal_state() -> None:
    for seed in range(100):
        env = SnapEnv(
            MatchConfig(
                deck0=DECK,
                deck1=DECK,
                seed=seed,
                registry=REGISTRY,
                max_steps=512,
            )
        )
        env.reset()
        rng = random.Random(10_000 + seed)
        for _ in range(512):
            legal = env.legal_actions()
            if not legal:
                break
            result = env.step(rng.choice(legal))
            if result.done:
                break

        state = env._require_state()
        assert state.finished, seed
        assert state.winner in (0, 1, None), seed
        assert not state.pending_choices, seed
        for eid, card in state.cards.items():
            assert state.cost_of(eid) >= 0, (seed, card.def_id)
            if card.zone == "board":
                assert card.location is not None, (seed, card.def_id)
                assert 0 <= card.location < 3, (seed, card.def_id)
        for player in state.players:
            assert len(player.hand) <= 7, seed
            for lane in player.lanes:
                assert len(lane) == len(set(lane)), seed
