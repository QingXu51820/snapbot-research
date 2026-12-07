"""Persistent evidence for card combinations observed during play."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ComboObservation:
    match_id: str
    turn: int
    source_def_id: str
    target_def_id: str
    mechanism: str
    status: str
    context: dict[str, Any]
    catalog_version: str
    observed_at: float


@dataclass(frozen=True)
class ComboSummary:
    source_def_id: str
    target_def_id: str
    mechanism: str
    attempts: int
    confirmed: int
    failed: int
    stale: bool


class ComboMemory:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(self.path)
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS combo_observations (
                id INTEGER PRIMARY KEY,
                match_id TEXT NOT NULL,
                turn INTEGER NOT NULL,
                source_def_id TEXT NOT NULL,
                target_def_id TEXT NOT NULL,
                mechanism TEXT NOT NULL,
                status TEXT NOT NULL,
                context_json TEXT NOT NULL,
                catalog_version TEXT NOT NULL,
                observed_at REAL NOT NULL,
                stale INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        self._connection.commit()

    def record(self, observation: ComboObservation) -> int:
        cursor = self._connection.execute(
            """
            INSERT INTO combo_observations
            (match_id, turn, source_def_id, target_def_id, mechanism, status,
             context_json, catalog_version, observed_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                observation.match_id,
                observation.turn,
                observation.source_def_id,
                observation.target_def_id,
                observation.mechanism,
                observation.status,
                json.dumps(observation.context, ensure_ascii=False),
                observation.catalog_version,
                observation.observed_at,
            ),
        )
        self._connection.commit()
        return int(cursor.lastrowid)

    def summarize(self, def_ids: list[str]) -> list[ComboSummary]:
        wanted = set(def_ids)
        rows = self._connection.execute(
            """
            SELECT source_def_id, target_def_id, mechanism,
                   COUNT(*) AS attempts,
                   SUM(CASE WHEN status = 'confirmed' THEN 1 ELSE 0 END) AS confirmed,
                   SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS failed,
                   MAX(stale) AS stale
            FROM combo_observations
            GROUP BY source_def_id, target_def_id, mechanism
            ORDER BY attempts DESC, source_def_id, target_def_id
            """
        ).fetchall()
        return [
            ComboSummary(*row)
            for row in rows
            if row[0] in wanted or row[1] in wanted
        ]

    def mark_stale(self, def_ids: set[str]) -> int:
        if not def_ids:
            return 0
        placeholders = ",".join("?" for _ in def_ids)
        cursor = self._connection.execute(
            f"UPDATE combo_observations SET stale = 1 "
            f"WHERE source_def_id IN ({placeholders}) "
            f"OR target_def_id IN ({placeholders})",
            tuple(def_ids) + tuple(def_ids),
        )
        self._connection.commit()
        return cursor.rowcount

    def close(self) -> None:
        self._connection.close()
