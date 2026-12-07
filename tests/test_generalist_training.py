import json
import random

import pytest

torch = pytest.importorskip("torch")

from snapbot.agents import GreedyAgent
from snapbot.cards import default_registry
from snapbot.engine.env import default_deck
from snapbot.meta.snapcomplete import MetaDeck
from snapbot.ml.decks import (
    build_generalist_deck_pool,
    executable_cards,
)
from snapbot.ml.evaluate import evaluate_deck_panel
from snapbot.ml.ppo import PPOConfig, collect_update, train_ppo
from snapbot.ml.tensorizer import CardVocab


def _meta_decks(registry, count: int = 4) -> list[MetaDeck]:
    cards = executable_cards(registry)
    return [
        MetaDeck(
            def_ids=tuple(
                cards[
                    index * 12 : index * 12 + 12
                ]
            ),
            players=100,
            matches=100,
            wins=55,
            cubes_won=100,
            cubes_lost=80,
        )
        for index in range(count)
    ]


def test_generalist_deck_pool_covers_every_executable_card() -> None:
    registry = default_registry()
    pool = build_generalist_deck_pool(
        registry,
        _meta_decks(registry),
        training_contexts=2,
        evaluation_contexts=1,
    )
    manifest = pool.manifest()
    expected = executable_cards(registry)

    assert manifest["missing_training_cards"] == []
    assert manifest["training_card_coverage"] == len(expected)
    assert set(expected).issubset(
        {
            card
            for deck in pool.evaluation_decks
            for card in deck
        }
    )
    vocab = CardVocab(registry)
    assert all(vocab.get(card) > 0 for card in expected)
    assert all(
        vocab.get(spec.card_def_id) > 0
        for spec in registry.cards.values()
    )
    assert all(len(deck) == 12 for deck in pool.training_decks)
    assert all(len(set(deck)) == 12 for deck in pool.training_decks)


class _EmptyEnv:
    configs = []

    def __init__(self, config):
        self.__class__.configs.append(config)
        self.state = None

    def reset(self):
        return {}

    def legal_actions(self):
        return []


class _League:
    def sample_opponent(self, _rng):
        return object()


def test_collect_update_samples_learner_decks_from_pool(monkeypatch) -> None:
    from snapbot.ml import ppo

    _EmptyEnv.configs.clear()
    monkeypatch.setattr(ppo, "SnapEnv", _EmptyEnv)
    deck_a = [f"A{index}" for index in range(12)]
    deck_b = [f"B{index}" for index in range(12)]

    result = collect_update(
        model=object(),
        registry=object(),
        vocab=object(),
        league=_League(),
        rng=random.Random(3),
        config=PPOConfig(matches_per_update=2),
        deck=deck_a,
        training_decks=[deck_a, deck_b],
        training_deck_weights=[1.0, 1.0],
        opponent_decks=[deck_a, deck_b],
    )

    assert result["samples"] == 0
    assert {
        tuple(config.deck0) for config in _EmptyEnv.configs
    }.issubset({tuple(deck_a), tuple(deck_b)})


def test_deck_panel_evaluation_rotates_candidate_decks() -> None:
    registry = default_registry()
    deck_a = default_deck(registry)
    candidates = [
        card
        for card in executable_cards(registry)
        if card not in deck_a
    ]
    deck_b = deck_a[:-1] + [candidates[0]]

    result = evaluate_deck_panel(
        GreedyAgent(registry=registry),
        GreedyAgent(registry=registry),
        decks=[deck_a, deck_b],
        matches=2,
        seed=7,
        registry=registry,
    )

    assert result["matches"] == 2
    assert result["decks_evaluated"] == 2
    assert {
        row["deck"][0] for row in result["deck_results"]
    } == {deck_a[0], deck_b[0]}


def test_generalist_ppo_smoke_records_pool_metadata(tmp_path) -> None:
    registry = default_registry()
    pool = build_generalist_deck_pool(
        registry,
        _meta_decks(registry),
        training_contexts=1,
        evaluation_contexts=1,
    )
    training_decks = [
        list(deck) for deck in pool.training_decks[:2]
    ]
    evaluation_decks = [
        list(deck) for deck in pool.evaluation_decks[:2]
    ]
    config = PPOConfig(
        updates=1,
        matches_per_update=1,
        parallel_envs=1,
        epochs=1,
        minibatch=16,
        d_model=16,
        layers=1,
        heads=2,
        eval_every=1,
        eval_matches=1,
        separate_critic=False,
        gate_matches=0,
    )

    result = train_ppo(
        config=config,
        output_dir=tmp_path,
        registry=registry,
        deck=training_decks[0],
        training_decks=training_decks,
        training_deck_weights=[1.0, 1.0],
        opponent_decks=training_decks,
        evaluation_decks=evaluation_decks,
        metadata={"deck_pool": pool.manifest()},
    )

    checkpoint = torch.load(
        tmp_path / "latest.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert checkpoint["metadata"]["generalist"] is True
    assert checkpoint["metadata"]["training_deck_count"] == 2
    assert checkpoint["metadata"]["deck_pool"]["missing_training_cards"] == []
    assert result["history"][0]["eval_vs_greedy"]["decks_evaluated"] <= 2
    persisted = json.loads(
        (tmp_path / "metrics.json").read_text(encoding="utf-8")
    )
    assert persisted["updates"] == 1
