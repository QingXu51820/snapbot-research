"""Allocate one output directory for each new training run."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Callable


RUN_MARKER = ".training-run.json"


def prepare_training_run_dir(
    requested_out: Path,
    *,
    command: str,
    resume: Path | None = None,
    now: Callable[[], datetime] | None = None,
) -> Path:
    """Return the directory owned by this training lineage.

    Resuming a checkpoint from the requested directory continues that run.
    Every other invocation of an already-used directory gets a fresh sibling
    directory instead of overwriting its checkpoints and metrics.
    """

    requested = Path(requested_out)
    timestamp = (now or (lambda: datetime.now().astimezone()))()
    if (
        resume is not None
        and _is_relative_to(Path(resume), requested)
    ):
        requested.mkdir(parents=True, exist_ok=True)
        return requested

    if not _has_training_artifacts(requested) and _claim_directory(
        requested,
        command=command,
        resume=resume,
        timestamp=timestamp,
    ):
        return requested

    stem = requested.name or "training-run"
    stamp = timestamp.strftime("%Y%m%d-%H%M%S-%f")
    for index in range(1, 10_000):
        suffix = "" if index == 1 else f"-{index}"
        candidate = requested.with_name(f"{stem}-{stamp}{suffix}")
        if _claim_directory(
            candidate,
            command=command,
            resume=resume,
            timestamp=timestamp,
        ):
            return candidate
    raise OSError(f"could not allocate a training run directory for {requested}")


def _has_training_artifacts(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    if (directory / RUN_MARKER).exists():
        return True
    return any(directory.glob("*.pt")) or any(
        (directory / name).exists()
        for name in ("metrics.json", "metrics-history.jsonl")
    )


def _is_relative_to(path: Path, directory: Path) -> bool:
    try:
        path.resolve().relative_to(directory.resolve())
        return True
    except ValueError:
        return False


def _claim_directory(
    directory: Path,
    *,
    command: str,
    resume: Path | None,
    timestamp: datetime,
) -> bool:
    try:
        directory.mkdir(parents=True, exist_ok=True)
        marker = directory / RUN_MARKER
        with marker.open("x", encoding="utf-8") as handle:
            json.dump(
                {
                    "version": 1,
                    "command": command,
                    "output_dir": str(directory),
                    "resume": str(resume) if resume is not None else None,
                    "created_at": timestamp.isoformat(),
                },
                handle,
                indent=2,
            )
            handle.write("\n")
        return True
    except FileExistsError:
        return False
