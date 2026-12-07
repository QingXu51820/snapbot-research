import json
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUPERVISE_SCRIPT = (
    PROJECT_ROOT
    / "tools"
    / "rl_supervisor"
    / "supervise.py"
)


def test_supervisor_accepts_fifty_percent_win_rate(tmp_path: Path) -> None:
    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "history": [
                    {
                        "update": 10,
                        "samples": 128,
                        "train_cube_ev": 0.1,
                        "eval_vs_greedy": {
                            "matches": 100,
                            "win_rate": 0.49,
                            "mean_cubes": 0.1,
                        },
                    },
                    {
                        "update": 20,
                        "samples": 128,
                        "train_cube_ev": 0.1,
                        "eval_vs_greedy": {
                            "matches": 100,
                            "win_rate": 0.50,
                            "mean_cubes": 0.1,
                        },
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    completed = subprocess.run(
        [
            sys.executable,
            str(SUPERVISE_SCRIPT),
            "--metrics",
            str(metrics_path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    result = json.loads(completed.stdout)

    assert result["checkpoint"].get("accepted") is True
    assert result["checkpoint"]["candidate_update"] == 20
