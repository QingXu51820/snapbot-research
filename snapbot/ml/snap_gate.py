"""Counterfactual Snap decision head."""

from __future__ import annotations

from pathlib import Path

try:  # pragma: no cover
    import torch
    from torch import nn
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


if torch is not None:

    class SnapDecisionHead(nn.Module):
        def __init__(self, d_model: int):
            super().__init__()
            self.network = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, 1),
            )

        def forward(self, state):
            return self.network(state).squeeze(-1)

        def save(
            self,
            path: Path,
            *,
            base_checkpoint: str,
            threshold: float,
            output_type: str = "probability",
        ) -> Path:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "state_dict": self.state_dict(),
                    "base_checkpoint": base_checkpoint,
                    "threshold": threshold,
                    "output_type": output_type,
                },
                path,
            )
            return path

        @staticmethod
        def load(path: Path, *, device: str = "cpu"):
            payload = torch.load(
                Path(path),
                map_location=device,
                weights_only=False,
            )
            network = payload["state_dict"]["network.0.weight"]
            head = SnapDecisionHead(int(network.shape[1]))
            head.load_state_dict(payload["state_dict"])
            return head.to(device).eval(), payload

else:  # pragma: no cover

    class SnapDecisionHead:  # type: ignore[no-redef]
        def __init__(self, *_args, **_kwargs):
            raise RuntimeError("torch is not installed")
