from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from snapbot.agents import GreedyAgent  # noqa: E402
from snapbot.cards import default_registry  # noqa: E402
from snapbot.ml.dataset import expert_rollout_samples, zip_samples  # noqa: E402
from snapbot.ml.evaluate import evaluate  # noqa: E402
from snapbot.ml.il import ILConfig, train_il  # noqa: E402
from snapbot.ml.model import ModelConfig, SnapPolicy, empty_batch, resolve_device  # noqa: E402
from snapbot.ml.policy_agent import PolicyAgent  # noqa: E402
from snapbot.ml.tensorizer import CardVocab  # noqa: E402


def test_model_forward_shapes():
    model = SnapPolicy(ModelConfig(vocab_size=70, d_model=32, layers=1, heads=2))
    logits, value = model(empty_batch())
    assert logits.shape == (1, 39)
    assert value.shape == (1,)


def test_il_trains_on_expert_samples(tmp_path: Path):
    registry = default_registry()
    samples = expert_rollout_samples(GreedyAgent(), episodes=4, seed=3, registry=registry)
    dataset = zip_samples(samples)
    vocab = CardVocab(registry)
    result = train_il(
        dataset,
        vocab_size=len(vocab),
        config=ILConfig(epochs=3, batch_size=64, d_model=32, layers=1, heads=2, val_fraction=0.2),
        output_dir=tmp_path,
    )
    assert result["samples"] > 0
    assert (tmp_path / "best.pt").exists() or (tmp_path / "last.pt").exists()
    assert 0.0 <= result["best_top1"] <= 1.0
    losses = [entry["train_loss"] for entry in result["history"]]
    assert losses[-1] <= losses[0] + 1e-3


def test_policy_agent_acts_legally():
    registry = default_registry()
    model = SnapPolicy(ModelConfig(vocab_size=len(CardVocab(registry)), d_model=32, layers=1, heads=2))
    agent = PolicyAgent(model, registry=registry)
    assert evaluate(agent, GreedyAgent(), matches=2, seed=1, registry=registry)["matches"] == 2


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
