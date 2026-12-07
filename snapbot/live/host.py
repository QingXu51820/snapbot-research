"""Windows host lifecycle helpers for the standalone SNAP autoplay app."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from pathlib import Path


SNAP_PROCESS_NAME = "SNAP.exe"


def _steam_roots() -> list[Path]:
    roots: list[Path] = []
    if os.name == "nt":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"Software\Valve\Steam",
            ) as key:
                value, _kind = winreg.QueryValueEx(key, "SteamPath")
                roots.append(Path(str(value)))
        except OSError:
            pass
    for candidate in (
        Path(os.environ.get("PROGRAMFILES(X86)", "")) / "Steam",
        Path(os.environ.get("PROGRAMFILES", "")) / "Steam",
    ):
        if candidate.parent != Path("."):
            roots.append(candidate)
    return list(dict.fromkeys(root for root in roots if root.exists()))


def find_snap_executable(explicit: Path | str | None = None) -> Path:
    if explicit:
        path = Path(explicit)
        if path.is_dir():
            path = path / SNAP_PROCESS_NAME
        if path.is_file():
            return path
        raise FileNotFoundError(f"SNAP executable not found: {path}")

    candidates: list[Path] = []
    for steam in _steam_roots():
        candidates.append(steam / "steamapps" / "common" / "MARVEL SNAP" / SNAP_PROCESS_NAME)
        library_file = steam / "steamapps" / "libraryfolders.vdf"
        if not library_file.exists():
            continue
        try:
            text = library_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for raw in re.findall(r'"path"\s+"([^"]+)"', text):
            candidates.append(
                Path(raw.replace("\\\\", "\\"))
                / "steamapps"
                / "common"
                / "MARVEL SNAP"
                / SNAP_PROCESS_NAME
            )

    for candidate in dict.fromkeys(candidates):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "MARVEL SNAP was not found under the installed Steam libraries; "
        "pass --snap-exe explicitly"
    )


def snap_running() -> bool:
    if os.name != "nt":
        return False
    result = subprocess.run(
        ["tasklist", "/FI", f"IMAGENAME eq {SNAP_PROCESS_NAME}", "/NH"],
        capture_output=True,
        text=True,
        encoding="oem",
        errors="replace",
        check=False,
    )
    return SNAP_PROCESS_NAME.casefold() in (result.stdout or "").casefold()


def stop_snap(*, timeout: float = 15.0) -> None:
    if not snap_running():
        return
    subprocess.run(
        ["taskkill", "/IM", SNAP_PROCESS_NAME, "/T", "/F"],
        capture_output=True,
        check=False,
    )
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not snap_running():
            return
        time.sleep(0.25)
    raise TimeoutError("SNAP did not stop")


def start_snap(path: Path) -> None:
    subprocess.Popen(
        [str(path)],
        cwd=str(path.parent),
        close_fds=True,
    )


def restart_snap(path: Path, *, startup_delay: float = 2.0) -> None:
    stop_snap()
    time.sleep(max(0.0, startup_delay))
    start_snap(path)


def ensure_bridge_plugin(
    snap_exe: Path,
    project_root: Path,
    *,
    deploy: bool = True,
) -> bool:
    configured = os.environ.get("SNAPBOT_BRIDGE_DLL")
    source = (
        Path(configured)
        if configured
        else (
            Path(project_root)
            / "tools"
            / "bepinex-plugin"
            / "SnapDirectBridge"
            / "bin"
            / "Release"
            / "net6.0"
            / "SnapDirectBridge.dll"
        )
    )
    if not source.is_file():
        raise FileNotFoundError(
            f"SnapDirectBridge.dll has not been built: {source}"
        )
    plugins = snap_exe.parent / "BepInEx" / "plugins"
    if not plugins.is_dir():
        raise FileNotFoundError(
            f"BepInEx is not installed next to SNAP: {plugins.parent}"
        )
    target = plugins / "SnapDirectBridge.dll"
    if target.is_file() and source.read_bytes() == target.read_bytes():
        return False
    if deploy:
        shutil.copy2(source, target)
    return True
