import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from snapbot.agents import GreedyAgent  # noqa: E402
from snapbot.cards import default_registry  # noqa: E402
from snapbot.catalog import CatalogStore  # noqa: E402
from snapbot.live.deck_strategy import DeckStrategy  # noqa: E402
from snapbot.ml.dataset import (  # noqa: E402
    SampleSet,
    expert_rollout_samples,
    zip_samples,
)
from snapbot.ml.evaluate import evaluate, play_match  # noqa: E402
from snapbot.ml.hybrid import ConfidenceHybridAgent  # noqa: E402
from snapbot.ml.actions import SNAP_INDEX, action_index  # noqa: E402
from snapbot.ml.il import ILConfig, train_il  # noqa: E402
from snapbot.ml.league import League  # noqa: E402
from snapbot.ml.model import ModelConfig, SnapPolicy, empty_batch, resolve_device  # noqa: E402
from snapbot.ml.policy_agent import (  # noqa: E402
    AllocationGuardAgent,
    GrowthAwareAgent,
    PolicyAgent,
    ProjectedAllocationAgent,
    ProjectedPowerAgent,
    RetreatGuardAgent,
)
from snapbot.ml.tensorizer import (  # noqa: E402
    CANDIDATE_FEATURES,
    TOKEN_FEATURES,
    CardVocab,
    encode_observation,
)
from snapbot.paths import DATA_DIR  # noqa: E402
from snapbot.types import Action, ActionType  # noqa: E402


def test_model_forward_shapes():
    model = SnapPolicy(ModelConfig(vocab_size=70, d_model=32, layers=1, heads=2))
    logits, value = model(empty_batch())
    assert logits.shape == (1, 39)
    assert value.shape == (1,)


def test_play_match_action_trace_records_non_play_actions():
    class SnapOnceAgent:
        name = "snap-once"

        def __init__(self):
            self.used = False

        def reset(self):
            self.used = False

        def act(self, _observation, legal):
            if not self.used and any(
                action.type is ActionType.SNAP for action in legal
            ):
                self.used = True
                return next(
                    action
                    for action in legal
                    if action.type is ActionType.SNAP
                )
            return next(
                action
                for action in legal
                if action.type is ActionType.END_TURN
            )

    class PassiveAgent:
        name = "passive"

        def act(self, _observation, legal):
            return next(
                action
                for action in legal
                if action.type is ActionType.END_TURN
            )

    result = play_match(
        SnapOnceAgent(),
        PassiveAgent(),
        seed=1,
        trace_actions=True,
    )

    assert result["action_trace"][0]["player"] == 0
    assert result["action_trace"][0]["type"] == "snap"
    assert result["snaps"] == [1, 0]


def test_evaluation_reports_candidate_snap_counts():
    class SnapOnceAgent:
        def __init__(self):
            self.used = False

        def reset(self):
            self.used = False

        def act(self, _observation, legal):
            snap = next(
                (
                    action
                    for action in legal
                    if action.type is ActionType.SNAP
                ),
                None,
            )
            if not self.used and snap is not None:
                self.used = True
                return snap
            return next(
                action
                for action in legal
                if action.type is ActionType.END_TURN
            )

    class PassiveAgent:
        def act(self, _observation, legal):
            return next(
                action
                for action in legal
                if action.type is ActionType.END_TURN
            )

    result = evaluate(
        SnapOnceAgent(),
        PassiveAgent(),
        matches=2,
        seed=7,
    )

    assert result["snaps"] == 2
    assert result["snap_rate"] == 1.0
    assert result["opponent_snaps"] == 0


def test_play_match_uses_fixed_location_triplet():
    class PassiveAgent:
        def act(self, _observation, legal):
            return next(
                action
                for action in legal
                if action.type is ActionType.END_TURN
            )

    locations = ("Limbo", "Ruins", "Wakanda")
    result = play_match(
        PassiveAgent(),
        PassiveAgent(),
        seed=3,
        location_def_ids=locations,
    )

    assert result["location_triplet"] == list(locations)


def test_policy_agent_can_require_snap_confidence():
    class LowConfidenceSnapModel:
        def act(self, _batch, **_kwargs):
            return (
                torch.tensor([SNAP_INDEX]),
                torch.tensor([-1.0]),
                torch.tensor([0.0]),
            )

        def __call__(self, batch):
            logits = torch.zeros(
                1,
                int(batch["legal_mask"].shape[1]),
            )
            logits[0, 0] = 1.0
            logits[0, SNAP_INDEX] = 0.0
            return logits, torch.zeros(1)

    observation = {
        "turn": 1,
        "energy": 1,
        "max_energy": 1,
        "snaps_left": 1,
        "hand": [
            {
                "eid": 1,
                "def_id": "AntMan",
                "cost": 1,
                "power": 1,
            }
        ],
        "board": [[[], [], []], [[], [], []]],
        "locations": [
            {"def_id": "Ruins"},
            {"def_id": "Ruins"},
            {"def_id": "Ruins"},
        ],
    }
    play = Action.play(1, 0, "AntMan")
    agent = PolicyAgent(
        LowConfidenceSnapModel(),
        registry=default_registry(),
        device="cpu",
        snap_min_probability=0.5,
    )

    selected = agent.act(
        observation,
        [play, Action.snap()],
    )

    assert selected == play


def test_policy_agent_can_compare_snap_with_best_continue_action():
    class SnapModel:
        def act(self, _batch, **_kwargs):
            return (
                torch.tensor([SNAP_INDEX]),
                torch.tensor([-1.0]),
                torch.tensor([0.0]),
            )

        def __call__(self, batch):
            logits = torch.zeros(
                1,
                int(batch["legal_mask"].shape[1]),
            )
            logits[0, 0] = 2.0
            logits[0, SNAP_INDEX] = 1.0
            return logits, torch.zeros(1)

    observation = {
        "turn": 1,
        "energy": 1,
        "max_energy": 1,
        "snaps_left": 1,
        "hand": [
            {
                "eid": 1,
                "def_id": "AntMan",
                "cost": 1,
                "power": 1,
            }
        ],
        "board": [[[], [], []], [[], [], []]],
        "locations": [
            {"def_id": "Ruins"},
            {"def_id": "Ruins"},
            {"def_id": "Ruins"},
        ],
    }
    play = Action.play(1, 0, "AntMan")
    agent = PolicyAgent(
        SnapModel(),
        registry=default_registry(),
        device="cpu",
        snap_compare_best_continue=True,
    )

    selected = agent.act(
        observation,
        [play, Action.snap()],
    )

    assert selected == play


def test_policy_agent_uses_counterfactual_snap_gate():
    class SnapModel:
        def act(self, _batch, **_kwargs):
            return (
                torch.tensor([SNAP_INDEX]),
                torch.tensor([-1.0]),
                torch.tensor([0.0]),
            )

        def __call__(self, batch):
            logits = torch.zeros(
                1,
                int(batch["legal_mask"].shape[1]),
            )
            logits[0, 0] = 1.0
            logits[0, SNAP_INDEX] = 2.0
            return logits, torch.zeros(1)

        def encode_state(self, _batch):
            return torch.zeros(1, 4), torch.zeros(1, 1, 4)

    class ContinueGate:
        def __call__(self, state):
            assert state.shape == (1, 4)
            return torch.tensor([-5.0])

    observation = {
        "turn": 1,
        "energy": 1,
        "max_energy": 1,
        "snaps_left": 1,
        "hand": [
            {
                "eid": 1,
                "def_id": "AntMan",
                "cost": 1,
                "power": 1,
            }
        ],
        "board": [[[], [], []], [[], [], []]],
        "locations": [
            {"def_id": "Ruins"},
            {"def_id": "Ruins"},
            {"def_id": "Ruins"},
        ],
    }
    play = Action.play(1, 0, "AntMan")
    agent = PolicyAgent(
        SnapModel(),
        registry=default_registry(),
        device="cpu",
        snap_gate=ContinueGate(),
        snap_gate_threshold=0.5,
    )

    selected = agent.act(
        observation,
        [play, Action.snap()],
    )

    assert selected == play


def test_policy_agent_can_temporarily_block_snap():
    class SnapModel:
        def act(self, _batch, **_kwargs):
            return (
                torch.tensor([SNAP_INDEX]),
                torch.tensor([-1.0]),
                torch.tensor([0.0]),
            )

        def __call__(self, batch):
            logits = torch.zeros(
                1,
                int(batch["legal_mask"].shape[1]),
            )
            logits[0, 0] = 2.0
            logits[0, SNAP_INDEX] = 3.0
            return logits, torch.zeros(1)

    observation = {
        "turn": 1,
        "energy": 1,
        "max_energy": 1,
        "snaps_left": 1,
        "hand": [
            {
                "eid": 1,
                "def_id": "AntMan",
                "cost": 1,
                "power": 1,
            }
        ],
        "board": [[[], [], []], [[], [], []]],
        "locations": [
            {"def_id": "Ruins"},
            {"def_id": "Ruins"},
            {"def_id": "Ruins"},
        ],
    }
    play = Action.play(1, 0, "AntMan")
    agent = PolicyAgent(
        SnapModel(),
        registry=default_registry(),
        device="cpu",
        block_snap=True,
    )

    selected = agent.act(observation, [play, Action.snap()])

    assert selected == play
    assert agent.last_decision_trace["snap_blocked"] is True


def test_policy_agent_uses_counterfactual_snap_value_gate():
    class PlayModel:
        def act(self, _batch, **_kwargs):
            return (
                torch.tensor([0]),
                torch.tensor([-1.0]),
                torch.tensor([0.0]),
            )

        def __call__(self, batch):
            logits = torch.zeros(
                1,
                int(batch["legal_mask"].shape[1]),
            )
            logits[0, 0] = 2.0
            return logits, torch.zeros(1)

        def encode_state(self, _batch):
            return torch.zeros(1, 4), torch.zeros(1, 1, 4)

    class PositiveValueGate:
        def __call__(self, state):
            assert state.shape == (1, 4)
            return torch.tensor([1.5])

    observation = {
        "turn": 1,
        "energy": 1,
        "max_energy": 1,
        "snaps_left": 1,
        "hand": [
            {
                "eid": 1,
                "def_id": "AntMan",
                "cost": 1,
                "power": 1,
            }
        ],
        "board": [[[], [], []], [[], [], []]],
        "locations": [
            {"def_id": "Ruins"},
            {"def_id": "Ruins"},
            {"def_id": "Ruins"},
        ],
    }
    play = Action.play(1, 0, "AntMan")
    snap = Action.snap()
    agent = PolicyAgent(
        PlayModel(),
        registry=default_registry(),
        device="cpu",
        snap_gate=PositiveValueGate(),
        snap_gate_threshold=0.5,
        snap_gate_is_value=True,
    )

    selected = agent.act(observation, [play, snap])

    assert selected == snap


def test_model_projects_post_play_power_for_every_candidate():
    model = SnapPolicy(
        ModelConfig(
            vocab_size=70,
            d_model=32,
            layers=1,
            heads=2,
        )
    )

    projected = model.predict_candidate_power(empty_batch())

    assert projected.shape == (1, 39)
    assert torch.isfinite(projected).all()
    assert (projected >= 0).all()


def test_model_projects_post_play_allocation_for_every_candidate():
    model = SnapPolicy(
        ModelConfig(
            vocab_size=70,
            d_model=32,
            layers=1,
            heads=2,
        )
    )

    projected = model.predict_candidate_allocation(empty_batch())

    assert projected.shape == (1, 39)
    assert torch.isfinite(projected).all()
    assert ((projected >= -1) & (projected <= 1)).all()


def test_model_projects_long_horizon_growth_for_every_candidate():
    model = SnapPolicy(
        ModelConfig(
            vocab_size=70,
            d_model=32,
            layers=1,
            heads=2,
        )
    )

    final_power = model.predict_candidate_final_power(empty_batch())
    final_allocation = model.predict_candidate_final_allocation(empty_batch())
    terminal_cube = model.predict_candidate_terminal_cube(empty_batch())

    assert final_power.shape == (1, 39)
    assert final_allocation.shape == (1, 39)
    assert terminal_cube.shape == (1, 39)
    assert torch.isfinite(final_power).all()
    assert torch.isfinite(final_allocation).all()
    assert torch.isfinite(terminal_cube).all()
    assert (final_power >= 0).all()
    assert ((final_allocation >= -1) & (final_allocation <= 1)).all()
    assert ((terminal_cube >= -8) & (terminal_cube <= 8)).all()


def test_load_pads_legacy_observation_feature_widths(tmp_path: Path):
    model = SnapPolicy(
        ModelConfig(
            vocab_size=32,
            d_model=16,
            layers=1,
            heads=2,
        )
    )
    state = model.state_dict()
    state["token_proj.weight"] = state["token_proj.weight"][:, :18].clone()
    state["candidate_proj.weight"] = (
        state["candidate_proj.weight"][:, :10].clone()
    )
    checkpoint = tmp_path / "legacy-features.pt"
    torch.save(
        {
            "model_config": model.config.__dict__,
            "state_dict": state,
        },
        checkpoint,
    )

    loaded = SnapPolicy.load(checkpoint)

    assert tuple(loaded.token_proj.weight.shape) == (
        16,
        TOKEN_FEATURES,
    )
    assert tuple(loaded.candidate_proj.weight.shape) == (
        16,
        CANDIDATE_FEATURES,
    )
    assert torch.equal(
        loaded.token_proj.weight[:, :18],
        state["token_proj.weight"],
    )
    assert torch.equal(
        loaded.candidate_proj.weight[:, :10],
        state["candidate_proj.weight"],
    )


def test_checkpoint_round_trip_preserves_fixed_vocabulary(tmp_path: Path) -> None:
    vocabulary = CardVocab.from_metadata(
        {
            "schema_version": 1,
            "cards": ["strongguy", "antman"],
            "locations": ["zennla"],
        }
    )
    model = SnapPolicy(
        ModelConfig(
            vocab_size=len(vocabulary),
            d_model=16,
            layers=1,
            heads=2,
        ),
        vocabulary=vocabulary,
    )
    checkpoint = tmp_path / "fixed-vocab.pt"

    model.save(checkpoint)
    loaded = SnapPolicy.load(checkpoint)
    agent = PolicyAgent(loaded, registry=default_registry())

    assert loaded.vocabulary_metadata() == vocabulary.to_metadata()
    assert agent.vocab.get("StrongGuy") == 1
    assert agent.vocab.get_location("ZennLa") == 3
    assert agent.vocab.get("DoomWitch") == 0


def test_policy_uses_checkpoint_manifest_training_vocabulary() -> None:
    project_root = Path(__file__).resolve().parents[1]
    model_dir = project_root / "runs" / "models" / "generalist-base-v2"
    manifest = json.loads(
        (model_dir / "model.json").read_text(encoding="utf-8")
    )
    store = CatalogStore(DATA_DIR / "catalog")
    training_snapshot = store.load_version(manifest["catalog_version"])
    assert training_snapshot is not None
    training_vocab = CardVocab(
        default_registry().from_snapshot(training_snapshot)
    )

    model = SnapPolicy.load(model_dir / "best.pt")
    current_snapshot = store.load_current()
    assert current_snapshot is not None
    agent = PolicyAgent(
        model,
        registry=default_registry().from_snapshot(current_snapshot),
    )

    assert model.vocabulary_metadata() == training_vocab.to_metadata()
    assert (
        agent.vocab.get_location("ZennLa")
        < model.card_embed.weight.shape[0]
    )


def test_policy_vocabulary_rejects_ids_beyond_checkpoint_embedding() -> None:
    model = SnapPolicy(
        ModelConfig(vocab_size=2, d_model=8, layers=1, heads=2)
    )

    with pytest.raises(ValueError, match="embedding rows"):
        CardVocab.for_model(model, default_registry())


def test_il_trains_on_expert_samples(tmp_path: Path):
    registry = default_registry()
    samples = expert_rollout_samples(GreedyAgent(), episodes=4, seed=3, registry=registry)
    dataset = zip_samples(samples)
    vocab = CardVocab(registry)
    result = train_il(
        dataset,
        vocab_size=len(vocab),
        vocab=vocab,
        config=ILConfig(epochs=3, batch_size=64, d_model=32, layers=1, heads=2, val_fraction=0.2),
        output_dir=tmp_path,
    )
    assert result["samples"] > 0
    checkpoint = (
        tmp_path / "best.pt"
        if (tmp_path / "best.pt").exists()
        else tmp_path / "last.pt"
    )
    assert checkpoint.exists()
    assert SnapPolicy.load(checkpoint).vocabulary_metadata() == vocab.to_metadata()
    assert 0.0 <= result["best_top1"] <= 1.0
    losses = [entry["train_loss"] for entry in result["history"]]
    assert losses[-1] <= losses[0] + 1e-3


def test_il_can_filter_snap_labels_when_snap_is_blocked(
    tmp_path: Path,
) -> None:
    base = {
        key: value.detach().cpu().numpy().copy()
        for key, value in empty_batch().items()
    }
    arrays = {
        key: np.concatenate([value] * 4, axis=0)
        for key, value in base.items()
    }
    arrays["legal_mask"][:] = False
    arrays["legal_mask"][:, 0] = True
    arrays["legal_mask"][:, SNAP_INDEX] = True
    dataset = SampleSet(
        arrays=arrays,
        actions=np.asarray([0, 0, 0, SNAP_INDEX], dtype=np.int64),
        rewards=np.zeros(4, dtype=np.float32),
        groups=np.asarray(["a", "a", "b", "b"], dtype=str),
        weights=np.asarray([1.0, 1.0, 1.0, 5.0], dtype=np.float32),
    )

    result = train_il(
        dataset,
        vocab_size=32,
        config=ILConfig(
            epochs=1,
            batch_size=2,
            d_model=16,
            layers=1,
            heads=2,
            block_snap=True,
        ),
        output_dir=tmp_path,
    )

    assert result["filtered_invalid_samples"] == 1
    assert result["samples"] == 3


def test_sample_set_round_trip_preserves_weights(tmp_path: Path) -> None:
    base = {
        key: value.detach().cpu().numpy().copy()
        for key, value in empty_batch().items()
    }
    arrays = {
        key: np.concatenate([value, value], axis=0)
        for key, value in base.items()
    }
    dataset = SampleSet(
        arrays=arrays,
        actions=np.asarray([0, 1], dtype=np.int64),
        rewards=np.zeros(2, dtype=np.float32),
        weights=np.asarray([1.0, 5.0], dtype=np.float32),
    )
    path = tmp_path / "weighted.npz"

    dataset.save(path)
    loaded = SampleSet.load(path)

    assert loaded.weights is not None
    assert np.allclose(loaded.weights, [1.0, 5.0])


def test_expert_rollouts_use_requested_fixed_decks(monkeypatch) -> None:
    class FakeEnv:
        configs = []

        def __init__(self, config):
            self.configs.append(config)
            self.current_player = 0
            self.state = None

        def reset(self):
            return {"turn": 1, "hand": [], "board": [[], []]}

        def legal_actions(self):
            from snapbot.types import Action

            return [Action.end_turn()]

        def step(self, action):
            from snapbot.engine.env import StepResult

            return StepResult(
                {"turn": 1, "finished": True, "winner": None},
                0.0,
                True,
                {},
            )

    monkeypatch.setattr("snapbot.ml.dataset.SnapEnv", FakeEnv)
    agent = GreedyAgent()
    deck0 = tuple(f"A{index}" for index in range(12))
    deck1 = tuple(f"B{index}" for index in range(12))

    expert_rollout_samples(
        agent,
        episodes=1,
        deck0=deck0,
        deck1=deck1,
    )

    assert tuple(FakeEnv.configs[0].deck0) == deck0
    assert tuple(FakeEnv.configs[0].deck1) == deck1


def test_expert_rollouts_can_record_both_seats() -> None:
    registry = default_registry()

    samples = expert_rollout_samples(
        GreedyAgent(),
        episodes=1,
        seed=3,
        registry=registry,
        record_both_seats=True,
    )

    assert {
        sample["meta_observation"]["player"] for sample in samples
    } == {0, 1}


def test_policy_agent_acts_legally():
    registry = default_registry()
    model = SnapPolicy(ModelConfig(vocab_size=len(CardVocab(registry)), d_model=32, layers=1, heads=2))
    agent = PolicyAgent(model, registry=registry)
    assert evaluate(agent, GreedyAgent(), matches=2, seed=1, registry=registry)["matches"] == 2


def test_policy_agent_projects_power_for_each_legal_action():
    registry = default_registry()
    model = SnapPolicy(
        ModelConfig(
            vocab_size=len(CardVocab(registry)),
            d_model=32,
            layers=1,
            heads=2,
        )
    )
    agent = PolicyAgent(model, registry=registry)
    observation = {
        "turn": 1,
        "energy": 1,
        "hand": [
            {
                "eid": 1,
                "def_id": "AntMan",
                "cost": 1,
                "power": 1,
            }
        ],
        "board": [[[], [], []], [[], [], []]],
        "lane_power": [[0, 0, 0], [0, 0, 0]],
        "locations": [
            {"def_id": "Ruins"},
            {"def_id": "Wakanda"},
            {"def_id": "Nexus"},
        ],
    }
    legal = [
        Action.play(1, location, "AntMan")
        for location in range(3)
    ]

    projections = agent.project_candidate_power(
        observation,
        legal,
    )

    assert len(projections) == 3
    assert {item["action"].location for item in projections} == {0, 1, 2}
    assert all(item["projected_power"] >= 0 for item in projections)


def test_growth_aware_agent_uses_long_horizon_value_and_hard_filters():
    registry = default_registry()
    strategy = DeckStrategy(
        discard_rules={
            "Blade": {
                "min_turn": 6,
                "position": "rightmost",
                "allow_for_body": False,
            }
        }
    )
    observation = {
        "turn": 2,
        "total_turns": 6,
        "player": 0,
        "energy": 3,
        "hand": [
            {"eid": 1, "def_id": "Blade", "cost": 1, "power": 3},
            {"eid": 2, "def_id": "Bishop", "cost": 3, "power": 2},
        ],
        "board": [[[], [], []], [[], [], []]],
        "lane_power": [[0, 0, 0], [0, 0, 0]],
        "locations": [
            {"def_id": "Ruins"},
            {"def_id": "Krakoa"},
            {"def_id": "WakandanEmbassy"},
        ],
    }
    blade = Action.play(1, 0, "Blade")
    bishop = Action.play(2, 1, "Bishop")
    encoded = encode_observation(
        observation,
        vocab=CardVocab(registry),
        registry=registry,
    )
    candidate_count = len(encoded["candidate_ids"])
    bishop_index = action_index(observation, bishop)
    assert bishop_index is not None

    class Model:
        def eval(self):
            return self

        def __call__(self, batch):
            count = batch["candidate_ids"].shape[1]
            return torch.zeros(1, count), torch.zeros(1)

        def predict_candidate_long_horizon(self, batch):
            count = batch["candidate_ids"].shape[1]
            assert count == candidate_count
            power = torch.zeros(1, count)
            allocation = torch.zeros(1, count)
            cube = torch.zeros(1, count)
            cube[0, bishop_index] = 6.0
            return power, allocation, cube

    class Base:
        def act(self, _observation, _legal):
            return blade

        def reset(self):
            return None

    agent = GrowthAwareAgent(
        Base(),
        Model(),
        registry=registry,
        strategy=strategy,
        device="cpu",
        minimum_gain=0.1,
    )

    chosen = agent.act(observation, [blade, bishop])

    assert chosen == bishop


def test_growth_aware_agent_overrides_immediate_body_for_growth_card():
    registry = default_registry()
    observation = {
        "turn": 3,
        "total_turns": 6,
        "player": 0,
        "energy": 3,
        "hand": [
            {"eid": 1, "def_id": "AntMan", "cost": 1, "power": 1},
            {"eid": 2, "def_id": "Bishop", "cost": 3, "power": 2},
        ],
        "board": [[[], [], []], [[], [], []]],
        "lane_power": [[0, 0, 0], [0, 0, 0]],
        "locations": [
            {"def_id": "Ruins"},
            {"def_id": "Krakoa"},
            {"def_id": "WakandanEmbassy"},
        ],
    }
    ant_man = Action.play(1, 0, "AntMan")
    bishop = Action.play(2, 1, "Bishop")
    bishop_index = action_index(observation, bishop)
    assert bishop_index is not None

    class Model:
        def eval(self):
            return self

        def __call__(self, batch):
            count = batch["candidate_ids"].shape[1]
            return torch.zeros(1, count), torch.zeros(1)

        def predict_candidate_long_horizon(self, batch):
            count = batch["candidate_ids"].shape[1]
            power = torch.zeros(1, count)
            allocation = torch.zeros(1, count)
            cube = torch.zeros(1, count)
            cube[0, bishop_index] = 4.0
            return power, allocation, cube

    class Base:
        def act(self, _observation, _legal):
            return ant_man

        def reset(self):
            return None

    agent = GrowthAwareAgent(
        Base(),
        Model(),
        registry=registry,
        strategy=DeckStrategy(),
        device="cpu",
        minimum_gain=0.1,
    )

    assert agent.act(observation, [ant_man, bishop]) == bishop


def test_projected_power_agent_changes_only_the_play_location():
    registry = default_registry()

    class BaseAgent:
        def __init__(self):
            self.resets = 0

        def reset(self):
            self.resets += 1

        def act(self, observation, legal_actions):
            return Action.play(1, 0, "AntMan")

    class ProjectionModel:
        def predict_candidate_power(self, batch):
            values = torch.zeros(
                (1, 39),
                dtype=torch.float32,
            )
            values[0, 1] = 12.0
            values[0, 0] = 3.0
            return values

    observation = {
        "turn": 1,
        "energy": 1,
        "hand": [
            {
                "eid": 1,
                "def_id": "AntMan",
                "cost": 1,
                "power": 1,
            }
        ],
        "board": [[[], [], []], [[], [], []]],
        "lane_power": [[0, 0, 0], [0, 0, 0]],
        "locations": [
            {"def_id": "Ruins"},
            {"def_id": "Wakanda"},
            {"def_id": "Nexus"},
        ],
    }
    legal = [
        Action.play(1, location, "AntMan")
        for location in range(3)
    ]
    base = BaseAgent()
    agent = ProjectedPowerAgent(
        base,
        ProjectionModel(),
        registry=registry,
    )

    chosen = agent.act(observation, legal)
    agent.reset()

    assert chosen == Action.play(1, 1, "AntMan")
    assert base.resets == 1


def test_projected_allocation_agent_changes_only_the_play_location():
    registry = default_registry()

    class BaseAgent:
        def act(self, observation, legal_actions):
            return Action.play(1, 0, "AntMan")

    class AllocationModel:
        def predict_candidate_allocation(self, batch):
            values = torch.zeros(
                (1, 39),
                dtype=torch.float32,
            )
            values[0, 2] = 0.9
            return values

    observation = {
        "turn": 1,
        "energy": 1,
        "hand": [
            {
                "eid": 1,
                "def_id": "AntMan",
                "cost": 1,
                "power": 1,
            }
        ],
        "board": [[[], [], []], [[], [], []]],
        "lane_power": [[0, 0, 0], [0, 0, 0]],
        "locations": [
            {"def_id": "Ruins"},
            {"def_id": "Wakanda"},
            {"def_id": "Nexus"},
        ],
    }
    legal = [
        Action.play(1, location, "AntMan")
        for location in range(3)
    ]

    agent = ProjectedAllocationAgent(
        BaseAgent(),
        AllocationModel(),
        registry=registry,
    )

    assert agent.act(observation, legal) == Action.play(
        1,
        2,
        "AntMan",
    )


def test_allocation_guard_replaces_overkill_action_when_second_lane_is_safe():
    registry = default_registry()

    class BaseAgent:
        def act(self, observation, legal_actions):
            selected = legal_actions[0]
            self.last_decision_trace = {
                "raw_model_action": selected.to_json(),
                "final_action": selected.to_json(),
            }
            return selected

    observation = {
        "turn": 6,
        "energy": 3,
        "hand": [
            {"eid": 1, "def_id": "SwordMaster", "cost": 3, "power": 7},
            {"eid": 2, "def_id": "BlueMarvel", "cost": 3, "power": 3},
        ],
        "board": [[[], [], []], [[], [], []]],
        "lane_power": [[30, 10, 0], [5, 9, 4]],
        "locations": [
            {"def_id": "Ruins"},
            {"def_id": "Wakanda"},
            {"def_id": "Nexus"},
        ],
    }
    legal = [
        Action.play(1, 0, "SwordMaster"),
        Action.play(1, 1, "SwordMaster"),
        Action.play(2, 2, "BlueMarvel"),
    ]
    agent = AllocationGuardAgent(
        BaseAgent(),
        registry=registry,
        overkill_threshold=5.0,
        max_second_lane_loss=2.0,
    )

    chosen = agent.act(observation, legal)
    trace = getattr(agent, "last_decision_trace", None)

    assert chosen != legal[0]
    assert chosen.location in {1, 2}
    assert trace is not None
    assert trace["raw_model_action"] == legal[0].to_json()
    assert trace["guard_action"] == chosen.to_json()
    assert trace["final_action"] == chosen.to_json()


def test_allocation_guard_can_wait_until_the_late_turns():
    registry = default_registry()

    class BaseAgent:
        def act(self, _observation, legal_actions):
            return legal_actions[0]

    observation = {
        "turn": 3,
        "energy": 3,
        "hand": [
            {"eid": 1, "def_id": "SwordMaster", "cost": 3, "power": 7},
        ],
        "board": [[[], [], []], [[], [], []]],
        "lane_power": [[30, 10, 0], [5, 9, 4]],
        "locations": [
            {"def_id": "Ruins"},
            {"def_id": "Wakanda"},
            {"def_id": "Nexus"},
        ],
    }
    legal = [
        Action.play(1, 0, "SwordMaster"),
        Action.play(1, 1, "SwordMaster"),
    ]
    agent = AllocationGuardAgent(
        BaseAgent(),
        registry=registry,
        min_turn=5,
        overkill_threshold=0.0,
    )

    chosen = agent.act(observation, legal)

    assert chosen == legal[0]
    assert (
        agent.last_decision_trace["guard_layers"][-1]["reason"]
        == "before_allocation_guard_turn"
    )


def test_retreat_guard_blocks_retreat_without_opponent_snap_pressure():
    class BaseAgent:
        def act(self, observation, legal_actions):
            return Action.retreat()

    observation = {
        "turn": 6,
        "energy": 1,
        "hand": [
            {"eid": 1, "def_id": "AntMan", "cost": 1, "power": 1},
        ],
        "board": [[[], [], []], [[], [], []]],
        "lane_power": [[1, 0, 0], [0, 0, 0]],
        "locations": [
            {"def_id": "Ruins"},
            {"def_id": "Wakanda"},
            {"def_id": "Nexus"},
        ],
        "opponent_snaps": 0,
    }
    legal = [
        Action.play(1, 1, "AntMan"),
        Action.retreat(),
    ]
    agent = RetreatGuardAgent(BaseAgent())

    assert agent.act(observation, legal) == legal[0]


def test_policy_agent_invalid_action_falls_back_to_legal_action():
    class IllegalModel:
        def act(self, _batch, *, deterministic):
            return torch.tensor([38]), torch.tensor([0.0]), torch.tensor([0.0])

    observation = {
        "turn": 1,
        "energy": 0,
        "hand": [],
        "board": [[[], [], []], [[], [], []]],
        "lane_power": [[0, 0, 0], [0, 0, 0]],
        "locations": [],
    }
    snap = Action.snap()
    agent = PolicyAgent(IllegalModel(), registry=default_registry())

    assert agent.act(observation, [snap]) == snap


def test_policy_agent_rejects_illegal_strategy_adjustment():
    registry = default_registry()
    model = SnapPolicy(
        ModelConfig(
            vocab_size=len(CardVocab(registry)),
            d_model=32,
            layers=1,
            heads=2,
        )
    )

    class IllegalStrategy:
        def adjust(
            self,
            _observation,
            _legal_actions,
            _default,
            *,
            registry,
        ):
            return Action.end_turn()

    observation = {
        "turn": 1,
        "energy": 0,
        "hand": [],
        "board": [[[], [], []], [[], [], []]],
        "lane_power": [[0, 0, 0], [0, 0, 0]],
        "locations": [],
    }
    snap = Action.snap()
    agent = PolicyAgent(
        model,
        registry=registry,
        strategy=IllegalStrategy(),
    )

    assert agent.act(observation, [snap]) == snap


def test_confidence_hybrid_records_action_provenance():
    registry = default_registry()
    strategy = DeckStrategy.load(
        Path(__file__).resolve().parent.parent / "runs" / "strong-guy.strategy.json"
    )
    observation = {
        "turn": 1,
        "total_turns": 6,
        "player": 0,
        "energy": 1,
        "hand": [
            {"eid": 1, "def_id": "KaZar", "cost": 4, "power": 3},
            {"eid": 2, "def_id": "Blade", "cost": 1, "power": 3},
            {"eid": 3, "def_id": "Angela", "cost": 2, "power": 1},
            {"eid": 4, "def_id": "SwordMaster", "cost": 3, "power": 5},
        ],
        "board": [[[], [], []], [[], [], []]],
        "lane_power": [[0, 0, 0], [0, 0, 0]],
        "locations": [
            {"def_id": "FrontierOutpost"},
            {"def_id": "RevealOn2"},
            {"def_id": "RevealOn3"},
        ],
    }
    legal = [
        Action.play(2, location, "Blade")
        for location in range(3)
    ] + [Action.end_turn()]

    class ZeroModel:
        def eval(self):
            return self

        def __call__(self, batch):
            count = batch["candidate_ids"].shape[1]
            return torch.zeros(1, count), torch.zeros(1)

    agent = ConfidenceHybridAgent(
        ZeroModel(),
        registry=registry,
        strategy=strategy,
        device="cpu",
        margin=0.5,
        block_snap=True,
    )

    chosen = agent.act(observation, legal)
    trace = getattr(agent, "last_decision_trace", None)

    assert chosen.type is ActionType.END_TURN
    assert trace is not None
    assert trace["raw_model_action"] is not None
    assert trace["expert_action"] == chosen.to_json()
    assert trace["strategy_action"] == {
        "type": "end_turn",
        "card_eid": None,
        "card_def_id": None,
        "location": None,
    }
    assert trace["strategy_adjustment_legal"] is True
    assert trace["model_snap_blocked"] is True
    assert trace["admissible_actions"] == [Action.end_turn().to_json()]
    assert trace["final_action"] == chosen.to_json()


def test_evaluate_uses_requested_fixed_decks(monkeypatch) -> None:
    calls = []

    def fake_play_match(
        agent0,
        agent1,
        *,
        deck0=None,
        deck1=None,
        seed=0,
        registry=None,
        max_steps=256,
    ):
        calls.append((tuple(deck0), tuple(deck1)))
        return {
            "seed": seed,
            "winner": None,
            "cubes": 0,
            "retreat_player": None,
            "turns": 6,
            "steps": 10,
        }

    monkeypatch.setattr("snapbot.ml.evaluate.play_match", fake_play_match)
    deck0 = tuple(f"A{index}" for index in range(12))
    deck1 = tuple(f"B{index}" for index in range(12))

    evaluate(
        object(),
        object(),
        matches=2,
        deck0=deck0,
        deck1=deck1,
    )

    assert calls == [(deck0, deck1), (deck0, deck1)]


def test_auto_device_uses_cuda_when_available():
    expected = "cuda" if torch.cuda.is_available() else "cpu"

    assert resolve_device("auto") == expected
    assert resolve_device("cpu") == "cpu"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU is not available")
def test_cuda_matrix_multiplication_smoke():
    left = torch.randn(256, 256, device="cuda")
    right = torch.randn(256, 256, device="cuda")

    result = left @ right
    torch.cuda.synchronize()

    assert result.device.type == "cuda"
    assert torch.isfinite(result).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU is not available")
def test_cuda_league_snapshot_stays_on_cuda():
    registry = default_registry()
    model = SnapPolicy(
        ModelConfig(
            vocab_size=len(CardVocab(registry)),
            d_model=16,
            layers=1,
            heads=2,
        )
    ).to("cuda")
    league = League(model=model, registry=registry, device="cuda")
    league.snapshot()

    agent = league._agent_for_snapshot(league.snapshots[0], 0)

    assert next(agent.model.parameters()).device.type == "cuda"
