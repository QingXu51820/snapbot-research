"""SnapComplete active-location lifecycle data for training and evaluation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from snapbot.cards import Registry
from snapbot.cards.registry import normalise_id
from snapbot.meta.snapcomplete import _urllib_post


ACTIVE_LOCATIONS_PATH = (
    Path(__file__).resolve().parent
    / "data"
    / "snapcomplete_active_locations.json"
)
LOCATION_LIFECYCLE_RPC = "get_location_lifecycle_viewer_v1"
LOCATION_LIFECYCLE_FALLBACK_RPC = "get_location_lifecycle"
SYNTHETIC_LOCATION_IDS = frozenset(
    {
        "revealon1",
        "revealon2",
        "revealon3",
    }
)


@dataclass(frozen=True)
class ActiveLocationSnapshot:
    fetched_at: str
    source_method: str
    source_sha256: str
    records: Mapping[str, Mapping[str, Any]]
    executable_ids: tuple[str, ...]
    missing_engine_ids: tuple[str, ...]
    inactive_engine_ids: tuple[str, ...]

    @property
    def active_ids(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                {
                    str(key)
                    for key, value in self.records.items()
                    if value.get("status") == "active"
                }
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "fetched_at": self.fetched_at,
            "source_method": self.source_method,
            "source_sha256": self.source_sha256,
            "active_count": len(self.active_ids),
            "executable_count": len(self.executable_ids),
            "executable_ids": list(self.executable_ids),
            "missing_engine_ids": list(self.missing_engine_ids),
            "inactive_engine_ids": list(self.inactive_engine_ids),
            "records": dict(self.records),
        }


def build_active_location_snapshot(
    records: Mapping[str, Mapping[str, Any]],
    registry: Registry,
    *,
    fetched_at: str | None = None,
    source_method: str = LOCATION_LIFECYCLE_RPC,
) -> ActiveLocationSnapshot:
    """Resolve active SnapComplete IDs against executable engine locations."""

    source_sha256 = hashlib.sha256(
        json.dumps(
            records,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    active_by_key = {
        normalise_id(name): name
        for name, value in records.items()
        if value.get("status") == "active"
        and normalise_id(name) not in SYNTHETIC_LOCATION_IDS
    }
    executable_ids: list[str] = []
    missing_engine_ids: list[str] = []
    for key, source_id in sorted(active_by_key.items()):
        spec = registry.try_location(source_id)
        if spec is None:
            missing_engine_ids.append(source_id)
        else:
            executable_ids.append(spec.def_id)
    active_keys = set(active_by_key)
    inactive_engine_ids = sorted(
        spec.def_id
        for key, spec in registry.locations.items()
        if key not in active_keys
    )
    return ActiveLocationSnapshot(
        fetched_at=fetched_at
        or datetime.now(UTC).isoformat(timespec="seconds"),
        source_method=source_method,
        source_sha256=source_sha256,
        records={
            str(key): dict(value)
            for key, value in records.items()
            if isinstance(value, Mapping)
        },
        executable_ids=tuple(sorted(set(executable_ids))),
        missing_engine_ids=tuple(sorted(set(missing_engine_ids))),
        inactive_engine_ids=tuple(inactive_engine_ids),
    )


def save_active_location_snapshot(
    snapshot: ActiveLocationSnapshot,
    path: Path = ACTIVE_LOCATIONS_PATH,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(snapshot.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path


def load_active_location_snapshot(
    path: Path = ACTIVE_LOCATIONS_PATH,
) -> ActiveLocationSnapshot:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    records = payload.get("records")
    if not isinstance(records, Mapping):
        raise ValueError("active location snapshot has no lifecycle records")
    return ActiveLocationSnapshot(
        fetched_at=str(payload.get("fetched_at", "")),
        source_method=str(payload.get("source_method", "")),
        source_sha256=str(payload.get("source_sha256", "")),
        records=records,
        executable_ids=tuple(
            str(value) for value in payload.get("executable_ids", ())
        ),
        missing_engine_ids=tuple(
            str(value) for value in payload.get("missing_engine_ids", ())
        ),
        inactive_engine_ids=tuple(
            str(value) for value in payload.get("inactive_engine_ids", ())
        ),
    )


def active_location_ids(registry: Registry) -> tuple[str, ...]:
    """Load the bundled active pool and validate it against a registry."""

    if not ACTIVE_LOCATIONS_PATH.is_file():
        return tuple(sorted(spec.def_id for spec in registry.locations.values()))
    snapshot = load_active_location_snapshot()
    resolved = tuple(
        sorted(
            {
                spec.def_id
                for source_id in snapshot.executable_ids
                if (spec := registry.try_location(source_id)) is not None
            }
        )
    )
    if not resolved:
        raise ValueError("active location snapshot has no executable locations")
    return resolved


class SnapCompleteLocationClient:
    def __init__(
        self,
        post: Callable[[str, dict[str, Any]], Any] | None = None,
    ):
        self.post = post or _urllib_post

    def fetch_lifecycle(self) -> tuple[Mapping[str, Mapping[str, Any]], str]:
        last_error: Exception | None = None
        for method in (
            LOCATION_LIFECYCLE_RPC,
            LOCATION_LIFECYCLE_FALLBACK_RPC,
        ):
            try:
                payload = self.post(method, {})
            except Exception as exc:  # pragma: no cover - transport dependent
                last_error = exc
                continue
            records = _normalise_lifecycle_payload(payload)
            if records:
                return records, method
        if last_error is not None:
            raise last_error
        raise ValueError("SnapComplete returned no location lifecycle records")

    def fetch_executable(
        self,
        registry: Registry,
    ) -> ActiveLocationSnapshot:
        records, method = self.fetch_lifecycle()
        return build_active_location_snapshot(
            records,
            registry,
            source_method=method,
        )


def _normalise_lifecycle_payload(
    payload: Any,
) -> Mapping[str, Mapping[str, Any]]:
    if isinstance(payload, Mapping):
        if isinstance(payload.get("records"), Mapping):
            payload = payload["records"]
        if all(
            isinstance(value, Mapping)
            for value in payload.values()
        ):
            return {
                str(key): dict(value)
                for key, value in payload.items()
            }
    if isinstance(payload, Sequence) and not isinstance(
        payload, (str, bytes, bytearray)
    ):
        records: dict[str, Mapping[str, Any]] = {}
        for row in payload:
            if not isinstance(row, Mapping):
                continue
            key = row.get("def_id") or row.get("id") or row.get("name")
            if key is None:
                continue
            records[str(key)] = dict(row)
        return records
    return {}
