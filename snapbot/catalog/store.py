"""Versioned, atomically activated catalogue storage."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

from snapbot.catalog.models import CatalogSnapshot


class CatalogStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.versions = self.root / "versions"
        self.pointer = self.root / "CURRENT"
        self.candidate_pointer = self.root / "CANDIDATE"

    def save(self, snapshot: CatalogSnapshot, *, activate: bool = True) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        self.versions.mkdir(parents=True, exist_ok=True)
        target = self.versions / snapshot.version
        if target.exists():
            if activate:
                self._point_to(snapshot.version)
            else:
                self._point_to(snapshot.version, candidate=True)
            return target
        temp = Path(tempfile.mkdtemp(prefix="catalog-", dir=self.root))
        try:
            for name, records in snapshot.resources.items():
                (temp / f"{name}.json").write_text(
                    json.dumps(list(records), ensure_ascii=False, separators=(",", ":")),
                    encoding="utf-8",
                )
            manifest = {
                "version": snapshot.version,
                "fetched_at": snapshot.fetched_at,
                "verified_at": snapshot.verified_at,
                "etags": snapshot.etags,
                "last_modified": snapshot.last_modified,
                "resources": list(snapshot.resources),
                "compiled_manifest": snapshot.compiled_manifest,
                "candidate": snapshot.candidate,
            }
            (temp / "manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(temp, target)
        except Exception:
            shutil.rmtree(temp, ignore_errors=True)
            raise
        if activate:
            self._point_to(snapshot.version)
        else:
            self._point_to(snapshot.version, candidate=True)
        return target

    def _point_to(self, version: str, *, candidate: bool = False) -> None:
        pointer = self.candidate_pointer if candidate else self.pointer
        temp = pointer.with_suffix(".tmp")
        temp.write_text(version, encoding="utf-8")
        os.replace(temp, pointer)

    def mark_verified(self, snapshot: CatalogSnapshot) -> None:
        path = self.versions / snapshot.version / "manifest.json"
        if not path.exists():
            self.save(snapshot)
            return
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["verified_at"] = snapshot.verified_at
        temp = path.with_suffix(".tmp")
        temp.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(temp, path)

    def update_compiled_manifest(
        self,
        snapshot: CatalogSnapshot,
        *,
        activate: bool = True,
    ) -> Path:
        """Refresh compilation metadata without replacing raw snapshot data."""

        path = self.versions / snapshot.version
        manifest_path = path / "manifest.json"
        if not manifest_path.exists():
            return self.save(snapshot, activate=activate)
        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )
        manifest.update(
            {
                "fetched_at": snapshot.fetched_at,
                "verified_at": snapshot.verified_at,
                "compiled_manifest": snapshot.compiled_manifest,
                "candidate": snapshot.candidate,
            }
        )
        temp = manifest_path.with_suffix(".tmp")
        temp.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(temp, manifest_path)
        if activate:
            self._point_to(snapshot.version)
        return path

    def load_current(self) -> CatalogSnapshot | None:
        if not self.pointer.exists():
            return None
        return self.load_version(self.pointer.read_text(encoding="utf-8").strip())

    def load_candidate(self) -> CatalogSnapshot | None:
        if not self.candidate_pointer.exists():
            return None
        return self.load_version(self.candidate_pointer.read_text(encoding="utf-8").strip())

    def load_version(self, version: str) -> CatalogSnapshot | None:
        path = self.versions / version
        manifest_path = path / "manifest.json"
        if not manifest_path.exists():
            return None
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        resources = {
            name: tuple(json.loads((path / f"{name}.json").read_text(encoding="utf-8")))
            for name in manifest["resources"]
        }
        return CatalogSnapshot(
            version=manifest["version"],
            fetched_at=float(manifest["fetched_at"]),
            etags=dict(manifest.get("etags") or {}),
            last_modified=dict(manifest.get("last_modified") or {}),
            resources=resources,
            verified_at=manifest.get("verified_at"),
            compiled_manifest=manifest.get("compiled_manifest"),
            candidate=bool(manifest.get("candidate", False)),
        )
