"""Poll the client state directory, archive raw snapshots, emit episodes."""

from __future__ import annotations

import gzip
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from snapbot.collectors.client_state import ClientStateReader, StateFile, json_path
from snapbot.collectors.parser import find_result_message, parse_episode
from snapbot.paths import EPISODE_DIR, RAW_SNAPSHOT_DIR
from snapbot.types import Episode


@dataclass
class RecorderConfig:
    client_root: Path | None = None
    raw_dir: Path = RAW_SNAPSHOT_DIR
    episode_dir: Path = EPISODE_DIR
    interval: float = 0.5
    local_account_id: str | None = None
    archive_every_change: bool = True
    # Files small enough to archive on every change.
    light_files: tuple[str, ...] = (
        "GameState.json",
        "SchemaState.json",
        "PlayState.json",
        "AccountState.json",
    )
    # Large files (the collection is ~2.4 MB) are archived only when a match ends.
    heavy_files: tuple[str, ...] = ("CollectionState.json",)


@dataclass
class RecorderStats:
    polls: int = 0
    snapshots_written: int = 0
    episodes_written: int = 0
    duplicates_skipped: int = 0
    last_match_id: str = ""
    started_at: float = field(default_factory=time.time)


class Recorder:
    """Watches ``GameState.json`` and friends.

    Matches are archived as an :class:`Episode` the first time the client
    result message appears with a new ``GameId``. Raw snapshots are gzipped so
    the rule engine can be calibrated against the exact bytes the client wrote.
    """

    def __init__(self, config: RecorderConfig | None = None):
        self.config = config or RecorderConfig()
        self.reader = ClientStateReader(self.config.client_root)
        self.stats = RecorderStats()
        self._seen_hashes: set[str] = set()
        self._seen_games: set[str] = set()

    def detect_account_id(self, states: dict[str, StateFile]) -> str | None:
        account = states.get("AccountState.json")
        if account is None:
            return None
        value = json_path(account.payload, "ServerState", "Account", "Id", default=None)
        return str(value) if value else None

    # -- archive --------------------------------------------------------
    def _raw_path(self, state: StateFile, when: datetime) -> Path:
        day = when.strftime("%Y%m%d")
        directory = self.config.raw_dir / day
        directory.mkdir(parents=True, exist_ok=True)
        stamp = when.strftime("%H%M%S_%f")[:-3]
        return directory / f"{state.name}.{stamp}.json.gz"

    def archive(self, state: StateFile, when: datetime | None = None) -> Path | None:
        if state.sha256 in self._seen_hashes:
            self.stats.duplicates_skipped += 1
            return None
        self._seen_hashes.add(state.sha256)
        when = when or datetime.now(timezone.utc)
        path = self._raw_path(state, when)
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            json.dump(
                {
                    "file_name": state.name,
                    "captured_at": state.read_at,
                    "sha256": state.sha256,
                    "mtime": state.mtime,
                    "payload": state.payload,
                },
                handle,
                ensure_ascii=False,
            )
        self.stats.snapshots_written += 1
        return path

    # -- episodes -------------------------------------------------------
    def maybe_episode(
        self,
        states: dict[str, StateFile],
        *,
        client_version: str | None = None,
    ) -> Episode | None:
        game_state = states.get("GameState.json")
        if game_state is None or not isinstance(game_state.payload, dict):
            return None
        result = find_result_message(game_state.payload)
        game_id = str(result.get("GameId", "") or "")
        if not game_id or game_id in self._seen_games:
            return None
        self._seen_games.add(game_id)
        episode = parse_episode(
            game_state.payload,
            local_account_id=self.config.local_account_id,
            client_version=client_version,
            source_file=str(game_state.path),
        )
        self.config.episode_dir.mkdir(parents=True, exist_ok=True)
        path = self.config.episode_dir / f"{game_id}.json"
        path.write_text(episode.dumps(), encoding="utf-8")
        self.stats.episodes_written += 1
        self.stats.last_match_id = game_id
        return episode

    # -- loops ----------------------------------------------------------
    def record_once(self) -> dict[str, Any]:
        states = self.reader.read_all()
        if not states:
            return {"ok": False, "reason": "no state files", "root": str(self.reader.root)}
        if self.config.local_account_id is None:
            detected = self.detect_account_id(states)
            if detected:
                self.config.local_account_id = detected
        version = self.reader.schema_version(states)
        for state in states.values():
            if not self.config.archive_every_change:
                continue
            if state.name in self.config.light_files or state.name not in self.config.heavy_files:
                self.archive(state)
        version_string = f"{version.get('major', '')}.{version.get('minor', '')}".strip(".")
        episode = self.maybe_episode(states, client_version=version_string or None)
        if episode is not None:
            for name in self.config.heavy_files:
                if name in states:
                    self.archive(states[name])
        return {
            "ok": True,
            "files": sorted(states),
            "schema": version,
            "account": self.config.local_account_id,
            "episode": episode.match_id if episode else None,
            "stats": self.stats.__dict__,
        }

    def run(
        self,
        *,
        duration: float | None = None,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> RecorderStats:
        deadline = None if duration is None else time.time() + duration
        while deadline is None or time.time() < deadline:
            self.stats.polls += 1
            result = self.record_once()
            if on_event is not None:
                on_event("poll", result)
            time.sleep(self.config.interval)
        return self.stats


def import_episode_file(path: Path, *, local_account_id: str | None = None) -> Episode:
    """Parse an archived ``GameState.json`` (plain or gzipped)."""

    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            data = json.load(handle)
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
    payload = data.get("payload", data) if isinstance(data, dict) else data
    return parse_episode(payload, local_account_id=local_account_id, source_file=str(path))
