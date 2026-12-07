"""Read the client's local state files without touching the game process."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from snapbot.paths import CLIENT_STATE_FILES, default_client_state_dir


@dataclass
class StateFile:
    name: str
    path: Path
    mtime: float
    size: int
    sha256: str
    payload: Any
    read_at: float = field(default_factory=time.time)


def _load_json_tolerant(text: str) -> Any:
    """The client sometimes prefixes its JSON with a log line."""

    text = text.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(text[start : end + 1])


def read_state_file(path: Path) -> StateFile | None:
    if not path.exists():
        return None
    stat = path.stat()
    raw = path.read_bytes()
    payload = _load_json_tolerant(raw.decode("utf-8", errors="replace"))
    return StateFile(
        name=path.name,
        path=path,
        mtime=stat.st_mtime,
        size=stat.st_size,
        sha256=hashlib.sha256(raw).hexdigest(),
        payload=payload,
    )


class ClientStateReader:
    """Reads the persisted client state directory."""

    def __init__(self, root: Path | None = None, files: tuple[str, ...] = CLIENT_STATE_FILES):
        self.root = Path(root) if root is not None else default_client_state_dir()
        self.files = files

    def available(self) -> bool:
        return self.root.exists()

    def read(self, file_name: str) -> StateFile | None:
        return read_state_file(self.root / file_name)

    def read_all(self) -> dict[str, StateFile]:
        result: dict[str, StateFile] = {}
        for name in self.files:
            state = self.read(name)
            if state is not None:
                result[name] = state
        return result

    def schema_version(self, states: dict[str, StateFile] | None = None) -> dict[str, str]:
        states = states or self.read_all()
        schema = states.get("SchemaState.json")
        if schema is None or not isinstance(schema.payload, dict):
            return {}
        record = schema.payload.get("SchemaRecord") or {}
        version = record.get("ApplicationVersion") or {}
        return {
            "major": str(version.get("Major", "")),
            "minor": str(version.get("Minor", "")),
            "data_version": str(record.get("DefDataVersion", "")),
        }

    def iter_changes(self, interval: float = 0.5) -> Iterator[dict[str, StateFile]]:
        """Yield a dict of changed files whenever any of them changes."""

        seen: dict[str, tuple[float, int]] = {}
        while True:
            changed: dict[str, StateFile] = {}
            for name in self.files:
                state = self.read(name)
                if state is None:
                    continue
                marker = (state.mtime, state.size)
                if seen.get(name) != marker:
                    seen[name] = marker
                    changed[name] = state
            if changed:
                yield changed
            time.sleep(interval)


def read_state_dir(root: Path | None = None) -> dict[str, StateFile]:
    return ClientStateReader(root).read_all()


def deref(payload: Any, max_passes: int = 8) -> Any:
    """Resolve the ``$ref``/``$id`` graph without repeated expansion."""

    if not isinstance(payload, (dict, list)):
        return payload
    index: dict[str, Any] = {}
    memo: dict[str, Any] = {}
    resolving: set[str] = set()

    stack = [payload]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            if "$id" in node:
                index[str(node["$id"])] = node
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)

    def resolve(node: Any) -> Any:
        if isinstance(node, dict):
            if set(node.keys()) == {"$ref"}:
                ref = str(node["$ref"])
                if ref in memo:
                    return memo[ref]
                if ref in resolving:
                    return {"$ref": ref}
                target = index.get(ref)
                if target is None:
                    return {"$ref": ref}
                resolving.add(ref)
                try:
                    return resolve(target)
                finally:
                    resolving.discard(ref)

            node_id = str(node["$id"]) if "$id" in node else None
            if node_id is not None and node_id in memo:
                return memo[node_id]
            result: dict[str, Any] = {}
            if node_id is not None:
                memo[node_id] = result
                resolving.add(node_id)
            try:
                for key, value in node.items():
                    result[key] = resolve(value)
            finally:
                if node_id is not None:
                    resolving.discard(node_id)
            return result
        if isinstance(node, list):
            return [resolve(value) for value in node]
        return node

    return resolve(payload)


def json_path(data: Any, *keys: str | int, default: Any = None) -> Any:
    """Small path accessor that also follows ``$ref`` nodes."""

    value = data
    for key in keys:
        if isinstance(value, dict) and set(value.keys()) == {"$ref"}:
            value = value.get("$ref")
        if isinstance(key, int):
            if not isinstance(value, (list, tuple)) or len(value) <= key:
                return default
            value = value[key]
        else:
            if not isinstance(value, dict):
                return default
            if key not in value:
                return default
            value = value[key]
    return value
