from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.run_model_capacity_ablation import (
    CapacityRunConfig,
    _holdout_evaluation_agent,
    _command_control_fingerprint,
    build_capacity_runs,
    evaluate_existing_pair,
    model_parameter_count,
    run_one,
    run_pair,
    run_holdout_evaluation,
    summarize_run,
    validate_ablation_pair,
)


def test_larger_model_has_more_parameters() -> None:
    baseline = model_parameter_count(
        vocab_size=861,
        d_model=128,
        layers=4,
        heads=4,
    )
    larger = model_parameter_count(
        vocab_size=861,
        d_model=256,
        layers=6,
        heads=8,
    )

    assert larger > baseline


def test_gpu_memory_profile_records_process_owned_peak(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from snapbot.ml import ppo

    seen_devices: list[str] = []
    current = {
        "allocated": 512 * 1024 * 1024,
        "reserved": 768 * 1024 * 1024,
    }

    def allocated(device):
        seen_devices.append(device)
        return current["allocated"]

    def reserved(device):
        seen_devices.append(device)
        return current["reserved"]

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            max_memory_allocated=allocated,
            max_memory_reserved=reserved,
        )
    )
    monkeypatch.setattr(ppo, "TORCH_AVAILABLE", True)
    monkeypatch.setattr(ppo, "torch", fake_torch)

    path = ppo.write_gpu_memory_profile(tmp_path, device="cuda:0")

    assert path is not None
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["device"] == "cuda:0"
    assert payload["max_allocated_mb"] == 512.0
    assert payload["max_reserved_mb"] == 768.0
    assert payload["source"] == "torch.cuda"

    current.update(
        allocated=256 * 1024 * 1024,
        reserved=384 * 1024 * 1024,
    )
    ppo.write_gpu_memory_profile(tmp_path, device="cuda:0")
    preserved = json.loads(path.read_text(encoding="utf-8"))

    assert preserved["process_max_allocated_mb"] == 256.0
    assert preserved["process_max_reserved_mb"] == 384.0
    assert preserved["max_allocated_mb"] == 512.0
    assert preserved["max_reserved_mb"] == 768.0
    assert seen_devices == ["cuda:0"] * 4


def test_holdout_evaluation_uses_training_policy_and_action_rules() -> None:
    from snapbot.cards import default_registry
    from snapbot.ml.model import ModelConfig, SnapPolicy
    from snapbot.ml.policy_agent import SnapRetreatAgent

    model = SnapPolicy(ModelConfig(vocab_size=1024))
    agent = _holdout_evaluation_agent(
        model,
        registry=default_registry(),
        device="cpu",
        min_retreat_turn=5,
        allow_end_turn_with_play=False,
    )

    assert isinstance(agent, SnapRetreatAgent)
    assert agent.min_retreat_turn == 5
    assert agent.allow_end_turn_with_play is False
    assert agent.policy.block_snap is True


def test_holdout_evaluation_uses_requested_catalog_root(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from snapbot import catalog

    seen = []
    config = CapacityRunConfig(
        label="baseline",
        output_dir=tmp_path,
        architecture={"d_model": 128, "layers": 4, "heads": 4},
        control_fingerprint="control",
        command=("train-ppo",),
    )
    (tmp_path / "latest.pt").write_bytes(b"checkpoint")
    catalog_root = tmp_path / "fixed.catalog"

    class FakeCatalogStore:
        def __init__(self, path):
            seen.append(Path(path))

        def load_current(self):
            raise RuntimeError("catalog reached")

    monkeypatch.setattr(catalog, "CatalogStore", FakeCatalogStore)

    with pytest.raises(RuntimeError, match="catalog reached"):
        run_holdout_evaluation(
            config,
            split_name="validation",
            seeds=(1,),
            matches_per_seed=1,
            deck_path=tmp_path / "deck.json",
            opponent_library_path=tmp_path / "library.json",
            project_root=tmp_path,
            device="cpu",
            catalog_root=catalog_root,
        )

    assert seen == [catalog_root]


def test_holdout_evaluation_falls_back_to_stage_checkpoint(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from snapbot import catalog

    config = CapacityRunConfig(
        label="baseline",
        output_dir=tmp_path,
        architecture={"d_model": 128, "layers": 4, "heads": 4},
        control_fingerprint="control",
        command=("train-ppo",),
    )
    (tmp_path / "stage-cube.pt").write_bytes(b"checkpoint")

    class FakeCatalogStore:
        def __init__(self, _path):
            pass

        def load_current(self):
            raise RuntimeError("catalog reached")

    monkeypatch.setattr(catalog, "CatalogStore", FakeCatalogStore)

    with pytest.raises(RuntimeError, match="catalog reached"):
        run_holdout_evaluation(
            config,
            split_name="validation",
            seeds=(1,),
            matches_per_seed=1,
            deck_path=tmp_path / "deck.json",
            opponent_library_path=tmp_path / "library.json",
            project_root=tmp_path,
            device="cpu",
            catalog_root=tmp_path / "fixed.catalog",
        )


def test_evaluate_existing_pair_does_not_run_training(tmp_path: Path) -> None:
    control = ("tool", "--seed", "7")
    fingerprint = _command_control_fingerprint(control)
    baseline = CapacityRunConfig(
        label="baseline",
        output_dir=tmp_path / "baseline",
        architecture={"d_model": 128, "layers": 4, "heads": 4},
        control_fingerprint=fingerprint,
        command=control,
    )
    larger = CapacityRunConfig(
        label="larger",
        output_dir=tmp_path / "larger",
        architecture={"d_model": 256, "layers": 6, "heads": 8},
        control_fingerprint=fingerprint,
        command=control,
    )
    seen: list[str] = []

    def fake_post_runner(config):
        seen.append(config.label)
        return {"exam_matches": 4000}

    results = evaluate_existing_pair(
        baseline,
        larger,
        post_runner=fake_post_runner,
    )

    assert seen == ["baseline", "larger"]
    assert results["baseline"]["status"] == "success"
    assert results["larger"]["post_evaluation"]["exam_matches"] == 4000


def test_capacity_runs_change_only_architecture(tmp_path: Path) -> None:
    baseline, larger = build_capacity_runs(
        output_root=tmp_path / "runs",
        deck="runs/strong-guy.deck.json",
        opponent_library="configs/opponent-libraries/active-models-v1.json",
        seed=20261208,
    )

    assert baseline.output_dir != larger.output_dir
    assert baseline.control_fingerprint == larger.control_fingerprint
    assert baseline.architecture == {"d_model": 128, "layers": 4, "heads": 4}
    assert larger.architecture == {"d_model": 256, "layers": 6, "heads": 8}

    baseline_args = [part for part in baseline.command]
    assert any(part.startswith("--d-model") or part == "128" for part in baseline_args)
    assert "--snap-retreat-only" in larger.command
    assert "--block-snap" in larger.command
    assert "--reset-history" in baseline.command
    assert "--reset-history" in larger.command
    assert "--phase-log" in baseline.command
    assert "--phase-log" in larger.command
    assert "--fresh-init" not in baseline.command
    assert baseline.command[
        baseline.command.index("--resume") + 1
    ] == larger.command[larger.command.index("--resume") + 1]
    assert baseline.command[
        baseline.command.index("--catalog-root") + 1
    ] == larger.command[larger.command.index("--catalog-root") + 1]


def test_capacity_runs_apply_controlled_schedule_to_both(
    tmp_path: Path,
) -> None:
    baseline, larger = build_capacity_runs(
        output_root=tmp_path / "runs",
        deck="runs/strong-guy.deck.json",
        opponent_library="configs/opponent-libraries/active-models-v1.json",
        catalog_root="runs/strong-guy-fixed.catalog",
        seed=20261208,
        matches_per_update=128,
        updates=5_750,
        parallel_envs=8,
        parallel_rollout_workers=0,
        eval_every=80,
        eval_matches=1000,
        validation_seed=20261209,
        critic_device="cuda",
        opponent_device="cpu",
    )

    assert baseline.control_fingerprint == larger.control_fingerprint
    for run in (baseline, larger):
        command = list(run.command)
        assert command[command.index("--matches") + 1] == "128"
        assert command[command.index("--updates") + 1] == "5750"
        assert command[command.index("--parallel-envs") + 1] == "8"
        assert (
            command[command.index("--parallel-rollout-workers") + 1]
            == "0"
        )
        assert command[command.index("--eval-every") + 1] == "80"
        assert command[command.index("--eval-matches") + 1] == "1000"
        assert command[command.index("--validation-seed") + 1] == "20261209"
        assert command[command.index("--critic-device") + 1] == "cuda"
        assert command[command.index("--opponent-device") + 1] == "cpu"


def test_capacity_fingerprint_changes_with_resume_checkpoint(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first.pt"
    second = tmp_path / "second.pt"
    first.write_bytes(b"first checkpoint")
    second.write_bytes(b"second checkpoint")
    command = (
        sys.executable,
        "-m",
        "snapbot.cli",
        "train-ppo",
        "--resume",
        str(first),
        "--seed",
        "7",
    )
    changed = tuple(
        str(second) if part == str(first) else part
        for part in command
    )

    assert _command_control_fingerprint(command) != (
        _command_control_fingerprint(changed)
    )


def test_ablation_pair_rejects_mismatched_controls() -> None:
    left = CapacityRunConfig(
        label="left",
        output_dir=Path("runs/left"),
        architecture={"d_model": 128, "layers": 4, "heads": 4},
        control_fingerprint="a",
        command=("--out", "runs/left"),
    )
    right = CapacityRunConfig(
        label="right",
        output_dir=Path("runs/right"),
        architecture={"d_model": 256, "layers": 6, "heads": 8},
        control_fingerprint="b",
        command=("--out", "runs/right"),
    )

    with pytest.raises(ValueError, match="control fingerprint"):
        validate_ablation_pair(left, right)


def test_ablation_pair_accepts_matching_controls() -> None:
    control = ("tool", "--seed", "7")
    fingerprint = _command_control_fingerprint(control)
    left = CapacityRunConfig(
        label="left",
        output_dir=Path("runs/left"),
        architecture={"d_model": 128, "layers": 4, "heads": 4},
        control_fingerprint=fingerprint,
        command=control,
    )
    right = CapacityRunConfig(
        label="right",
        output_dir=Path("runs/right"),
        architecture={"d_model": 256, "layers": 6, "heads": 8},
        control_fingerprint=fingerprint,
        command=control,
    )

    assert validate_ablation_pair(left, right) is None


def test_summary_derives_rate_and_cost(tmp_path: Path) -> None:
    (tmp_path / "metrics.json").write_text(
        (
            '{"seconds": 100.0,'
                '"experiment": {"learner_decisions": 1000000,'
            '"evidence_eligible": true},'
            '"stage_gate": {"metrics": {"win_rate": 0.55,'
            '"mean_cubes": -0.1, "own_total_power": 45.0}}}'
        ),
        encoding="utf-8",
    )
    (tmp_path / "exam.json").write_text(
        (
            '{"matches": 4000, "seeds": [9, 10, 11, 12],'
            '"candidate_win_rate": 0.55,'
            '"candidate_mean_cubes": -0.1,'
            '"opponent_groups": {},'
            '"candidate_strong_guy_diagnostics": {}}'
        ),
        encoding="utf-8",
    )
    (tmp_path / "validation-loss.json").write_text(
        '{"value_loss": 1.25, "value_samples": 500}',
        encoding="utf-8",
    )

    summary = summarize_run(tmp_path)

    assert summary["decisions_per_second"] == 10_000.0
    assert summary["cost_seconds_per_1m_decisions"] == 100.0
    assert summary["evidence_eligible"] is True
    assert summary["win_rate"] == 0.55
    assert summary["mean_cubes"] == -0.1
    assert summary["exam_matches"] == 4000
    assert summary["validation_value_loss"] == 1.25


def test_summary_uses_resumable_wall_time_and_global_gpu_peak(
    tmp_path: Path,
) -> None:
    (tmp_path / "metrics.json").write_text(
        '{"seconds": 100.0, "experiment": '
        '{"learner_decisions": 1000000}}',
        encoding="utf-8",
    )
    (tmp_path / "supervisor-timings.jsonl").write_bytes(
        b'{"wall_seconds": 600}\n'
        b"\x00\x00\x00\n"
        b'{"wall_seconds": 400}\n'
        b"\x00\x00\x00",
    )
    (tmp_path / "gpu-memory-attempt-1.json").write_text(
        '{"max_allocated_mb": 300}',
        encoding="utf-8",
    )
    (tmp_path / "gpu-memory-attempt-2.json").write_text(
        '{"max_allocated_mb": 500}',
        encoding="utf-8",
    )

    summary = summarize_run(tmp_path)

    assert summary["seconds"] == 100.0
    assert summary["wall_seconds"] == 1000.0
    assert summary["decisions_per_second"] == 1000.0
    assert summary["cost_seconds_per_1m_decisions"] == 1000.0
    assert summary["gpu_memory_mb"] == 500.0


def test_summary_derives_learner_decisions_from_update_history(
    tmp_path: Path,
) -> None:
    (tmp_path / "metrics.json").write_text(
        '{"seconds": 10.0, "history": ['
        '{"samples": 1200}, {"samples": 1800}]}',
        encoding="utf-8",
    )

    summary = summarize_run(tmp_path)

    assert summary["learner_decisions"] == 3000
    assert summary["decisions_per_second"] == 300.0
    assert summary["cost_seconds_per_1m_decisions"] == pytest.approx(
        3333.3333333333335,
    )


def test_command_fingerprint_ignores_only_architecture_and_output() -> None:
    baseline = (
        sys.executable,
        "-m",
        "snapbot.cli",
        "--seed",
        "7",
        "--out",
        "runs/baseline",
        "--d-model",
        "128",
        "--layers",
        "4",
        "--heads",
        "4",
    )
    larger = (
        sys.executable,
        "-m",
        "snapbot.cli",
        "--seed",
        "7",
        "--out",
        "runs/larger",
        "--d-model",
        "256",
        "--layers",
        "6",
        "--heads",
        "8",
    )
    changed = tuple(
        "8" if part == "7" else part
        for part in baseline
    )

    assert _command_control_fingerprint(baseline) == (
        _command_control_fingerprint(larger)
    )
    assert _command_control_fingerprint(baseline) != (
        _command_control_fingerprint(changed)
    )


def test_run_one_records_wall_time_and_persistent_log(tmp_path: Path) -> None:
    config = CapacityRunConfig(
        label="probe",
        output_dir=tmp_path / "probe",
        architecture={"d_model": 16, "layers": 1, "heads": 1},
        control_fingerprint="same",
        command=(
            sys.executable,
            "-c",
            "import time; print('started', flush=True); time.sleep(0.08)",
        ),
    )

    result = run_one(config)

    assert result["status"] == "success"
    assert result["returncode"] == 0
    assert result["wall_seconds"] >= 0.05
    assert "started" in result["stdout_tail"]
    assert Path(result["log_path"]).read_text(encoding="utf-8") == "started\n"


def test_run_one_reports_failure_and_persists_stderr(tmp_path: Path) -> None:
    config = CapacityRunConfig(
        label="failure",
        output_dir=tmp_path / "failure",
        architecture={"d_model": 16, "layers": 1, "heads": 1},
        control_fingerprint="same",
        command=(
            sys.executable,
            "-c",
            "import sys; print('boom', file=sys.stderr); raise SystemExit(3)",
        ),
    )

    result = run_one(config)

    assert result["status"] == "failed"
    assert result["returncode"] == 3
    assert "boom" in Path(result["log_path"]).read_text(encoding="utf-8")


def test_run_pair_skips_larger_after_baseline_failure() -> None:
    control = ("tool", "--seed", "7")
    fingerprint = _command_control_fingerprint(control)
    baseline = CapacityRunConfig(
        label="baseline",
        output_dir=Path("runs/baseline"),
        architecture={"d_model": 128, "layers": 4, "heads": 4},
        control_fingerprint=fingerprint,
        command=control,
    )
    larger = CapacityRunConfig(
        label="larger",
        output_dir=Path("runs/larger"),
        architecture={"d_model": 256, "layers": 6, "heads": 8},
        control_fingerprint=fingerprint,
        command=control,
    )
    seen: list[str] = []

    def fake_runner(config):
        seen.append(config.label)
        return {"status": "failed", "returncode": 1}

    result = run_pair(baseline, larger, runner=fake_runner)

    assert seen == ["baseline"]
    assert result["larger"]["skipped"] is True


def test_run_pair_skips_larger_after_baseline_post_evaluation_failure() -> None:
    control = ("tool", "--seed", "7")
    fingerprint = _command_control_fingerprint(control)
    baseline = CapacityRunConfig(
        label="baseline",
        output_dir=Path("runs/baseline"),
        architecture={"d_model": 128, "layers": 4, "heads": 4},
        control_fingerprint=fingerprint,
        command=control,
    )
    larger = CapacityRunConfig(
        label="larger",
        output_dir=Path("runs/larger"),
        architecture={"d_model": 256, "layers": 6, "heads": 8},
        control_fingerprint=fingerprint,
        command=control,
    )
    seen: list[str] = []

    def fake_runner(config):
        seen.append(config.label)
        return {"status": "success", "returncode": 0}

    def failed_post_runner(config, _result):
        raise RuntimeError("exam evaluation failed")

    result = run_pair(
        baseline,
        larger,
        runner=fake_runner,
        post_runner=failed_post_runner,
    )

    assert seen == ["baseline"]
    assert result["baseline"]["status"] == "failed"
    assert result["larger"]["skipped"] is True


def test_summary_exposes_null_for_missing_metrics(tmp_path: Path) -> None:
    (tmp_path / "metrics.json").write_text(
        '{"seconds": 10.0, "experiment": {"learner_decisions": 100},'
        ' "stage_gate": {"metrics": {}}}',
        encoding="utf-8",
    )

    summary = summarize_run(tmp_path)

    assert summary["tokens_per_sample"] > 0
    assert summary["tokens_per_second"] > 0
    assert summary["gpu_memory_mb"] is None
    assert summary["win_rate"] is None
    assert summary["mean_cubes"] is None
    assert summary["validation_value_loss"] is None
    assert summary["hostile_location_metrics"] is None
    assert summary["final_turn_metrics"] is None


def test_summary_extracts_tokens_subgroups_and_run_resources(
    tmp_path: Path,
) -> None:
    (tmp_path / "metrics.json").write_text(
        (
            '{"seconds": 100.0,'
            '"experiment": {"learner_decisions": 1000000,'
            '"evidence_eligible": true},'
            '"stage_gate": {"metrics": {"win_rate": 0.55,'
            '"mean_cubes": -0.1, "final_turn_win_rate": 0.6}},'
            '"history": [{"samples": 100,'
            '"input_tokens_per_sample": 120,'
            '"input_feature_values_per_sample": 7000,'
            '"opponent_metrics": {"calibrated":'
            '{"win_rate": 0.52, "mean_cubes": 0.08}},'
            '"strong_guy_diagnostics": {"overall":'
            '{"hostile_location_violation_rate": 0.02},'
            '"by_location": {"Knowhere":'
            '{"hostile_location_violation_rate": 0.03}}}}]}'
        ),
        encoding="utf-8",
    )
    (tmp_path / "exam.json").write_text(
        (
            '{"matches": 4000, "seeds": [10, 11, 12, 13],'
            '"candidate_win_rate": 0.57,'
            '"candidate_mean_cubes": 0.12,'
            '"exam_subgroup": {"matches": 4000,'
            '"candidate_win_rate": 0.52, "candidate_mean_cubes": 0.08},'
            '"opponent_groups": {"exam-greedy":'
            '{"candidate_win_rate": 0.5, "candidate_mean_cubes": 0.04}},'
            '"final_turn_metrics": {"matches": 3200, "win_rate": 0.61,'
            '"mean_cubes": 0.18},'
            '"candidate_strong_guy_diagnostics": {"by_location":'
            '{"Knowhere": {"hostile_location_violation_rate": 0.03}}}}'
        ),
        encoding="utf-8",
    )
    (tmp_path / "validation-loss.json").write_text(
        '{"value_loss": 0.75, "value_samples": 800}',
        encoding="utf-8",
    )
    (tmp_path / "gpu-memory.json").write_text(
        '{"max_allocated_mb": 2048.0}',
        encoding="utf-8",
    )

    summary = summarize_run(tmp_path)

    assert summary["tokens_per_sample"] == 120
    assert summary["feature_values_per_sample"] == 7000
    assert summary["tokens_per_second"] == 1_200_000.0
    assert summary["gpu_memory_mb"] == 2048.0
    assert summary["win_rate"] == 0.57
    assert summary["mean_cubes"] == 0.12
    assert summary["validation_value_loss"] == 0.75
    assert summary["calibrated_subgroup"]["win_rate"] == 0.52
    assert summary["exam_subgroup"]["candidate_win_rate"] == 0.52
    assert summary["opponent_groups"]["exam-greedy"][
        "candidate_win_rate"
    ] == 0.5
    assert summary["hostile_location_metrics"]["Knowhere"][
        "hostile_location_violation_rate"
    ] == 0.03
    assert summary["final_turn_metrics"]["win_rate"] == 0.61
