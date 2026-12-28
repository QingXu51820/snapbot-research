from datetime import datetime, timezone
import json

from snapbot.ml.run_layout import RUN_MARKER, prepare_training_run_dir


NOW = datetime(2026, 12, 28, 10, 30, 45, 123456, tzinfo=timezone.utc)


def test_new_training_claims_the_requested_output_directory(tmp_path) -> None:
    requested = tmp_path / "runs" / "demo"

    output = prepare_training_run_dir(
        requested,
        command="train-ppo",
        now=lambda: NOW,
    )

    assert output == requested
    marker = json.loads(
        (output / RUN_MARKER).read_text(encoding="utf-8")
    )
    assert marker["command"] == "train-ppo"
    assert marker["output_dir"] == str(requested)


def test_reusing_out_for_a_new_training_creates_a_distinct_sibling(
    tmp_path,
) -> None:
    requested = tmp_path / "runs" / "demo"
    first = prepare_training_run_dir(
        requested,
        command="train-ppo",
        now=lambda: NOW,
    )
    (first / "latest.pt").write_bytes(b"first")

    second = prepare_training_run_dir(
        requested,
        command="train-ppo",
        now=lambda: NOW,
    )

    assert second == requested.with_name(
        "demo-20261228-103045-123456"
    )
    assert (first / "latest.pt").read_bytes() == b"first"
    assert not (second / "latest.pt").exists()


def test_resuming_a_checkpoint_from_the_same_directory_continues_it(
    tmp_path,
) -> None:
    requested = tmp_path / "runs" / "demo"
    first = prepare_training_run_dir(
        requested,
        command="train-ppo",
        now=lambda: NOW,
    )
    checkpoint = first / "latest.pt"
    checkpoint.write_bytes(b"checkpoint")

    resumed = prepare_training_run_dir(
        requested,
        command="train-ppo",
        resume=checkpoint,
        now=lambda: NOW,
    )

    assert resumed == first


def test_resuming_an_external_checkpoint_does_not_overwrite_old_output(
    tmp_path,
) -> None:
    requested = tmp_path / "runs" / "demo"
    first = prepare_training_run_dir(
        requested,
        command="train-ppo",
        now=lambda: NOW,
    )
    (first / "latest.pt").write_bytes(b"old run")
    external = tmp_path / "runs" / "other" / "latest.pt"
    external.parent.mkdir(parents=True)
    external.write_bytes(b"warm start")

    forked = prepare_training_run_dir(
        requested,
        command="train-ppo",
        resume=external,
        now=lambda: NOW,
    )

    assert forked == requested.with_name(
        "demo-20261228-103045-123456"
    )
    assert (first / "latest.pt").read_bytes() == b"old run"


def test_legacy_training_directory_without_marker_is_not_overwritten(
    tmp_path,
) -> None:
    requested = tmp_path / "runs" / "demo"
    requested.mkdir(parents=True)
    (requested / "best.pt").write_bytes(b"legacy")

    output = prepare_training_run_dir(
        requested,
        command="train-il",
        now=lambda: NOW,
    )

    assert output != requested
    assert (requested / "best.pt").read_bytes() == b"legacy"


def test_existing_log_only_directory_can_own_the_new_run(tmp_path) -> None:
    requested = tmp_path / "runs" / "demo"
    requested.mkdir(parents=True)
    (requested / "run.log").write_text("starting\n", encoding="utf-8")

    output = prepare_training_run_dir(
        requested,
        command="train-ppo",
        now=lambda: NOW,
    )

    assert output == requested
    assert (output / "run.log").read_text(encoding="utf-8") == "starting\n"
