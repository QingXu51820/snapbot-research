"""Locate the SNAP window with ctypes (Windows-only)."""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass
from pathlib import Path

from snapbot.live.geometry import Rect


@dataclass
class WindowInfo:
    hwnd: int
    title: str
    pid: int
    rect: Rect


def window_matches_target(
    title: str,
    process_path: str,
    *,
    title_hint: str = "SNAP",
    process_name: str = "SNAP.exe",
) -> bool:
    return (
        title_hint.lower() in title.lower()
        and Path(process_path).name.lower() == process_name.lower()
    )


def _process_path_for_hwnd(hwnd: int) -> str | None:
    process_id = ctypes.c_ulong()
    ctypes.windll.user32.GetWindowThreadProcessId(
        hwnd,
        ctypes.byref(process_id),
    )
    if not process_id.value:
        return None
    process_query_limited_information = 0x1000
    handle = ctypes.windll.kernel32.OpenProcess(
        process_query_limited_information,
        False,
        process_id.value,
    )
    if not handle:
        return None
    try:
        size = ctypes.c_ulong(32768)
        buffer = ctypes.create_unicode_buffer(size.value)
        if not ctypes.windll.kernel32.QueryFullProcessImageNameW(
            handle,
            0,
            buffer,
            ctypes.byref(size),
        ):
            return None
        return buffer.value
    finally:
        ctypes.windll.kernel32.CloseHandle(handle)


def _rect_from_hwnd(hwnd: int) -> Rect:
    class RECT(ctypes.Structure):
        _fields_ = [
            ("left", ctypes.c_long),
            ("top", ctypes.c_long),
            ("right", ctypes.c_long),
            ("bottom", ctypes.c_long),
        ]

    rect = RECT()
    if ctypes.windll.user32.IsIconic(hwnd):
        class POINT(ctypes.Structure):
            _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

        class WINDOWPLACEMENT(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_uint),
                ("flags", ctypes.c_uint),
                ("showCmd", ctypes.c_uint),
                ("ptMinPosition", POINT),
                ("ptMaxPosition", POINT),
                ("rcNormalPosition", RECT),
            ]

        placement = WINDOWPLACEMENT()
        placement.length = ctypes.sizeof(WINDOWPLACEMENT)
        if ctypes.windll.user32.GetWindowPlacement(
            hwnd,
            ctypes.byref(placement),
        ):
            normal = placement.rcNormalPosition
            return Rect(
                normal.left,
                normal.top,
                max(0, normal.right - normal.left),
                max(0, normal.bottom - normal.top),
            )
    ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(rect))
    return Rect(rect.left, rect.top, max(0, rect.right - rect.left), max(0, rect.bottom - rect.top))


def set_dpi_aware() -> None:
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def find_snap_window(title: str = "SNAP") -> WindowInfo | None:
    """Return the visible window whose title matches and whose process is SNAP.exe."""

    if sys.platform != "win32":
        return None
    set_dpi_aware()
    user32 = ctypes.windll.user32
    results: list[WindowInfo] = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def callback(hwnd, _lparam):
        hwnd = int(hwnd)
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buffer = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buffer, length + 1)
        window_title = buffer.value
        if title.lower() not in window_title.lower():
            return True
        process_path = _process_path_for_hwnd(hwnd)
        if process_path is None or not window_matches_target(
            window_title,
            process_path,
            title_hint=title,
        ):
            return True
        pid = ctypes.c_ulong()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        rect = _rect_from_hwnd(hwnd)
        if rect.width < 200 or rect.height < 200:
            return True
        results.append(WindowInfo(hwnd=hwnd, title=window_title, pid=int(pid.value), rect=rect))
        return True

    user32.EnumWindows(callback, 0)
    return results[0] if results else None


def window_rect_or_default(width: int = 1920, height: int = 1080) -> Rect:
    info = find_snap_window()
    if info is not None and info.rect.width > 0 and info.rect.height > 0:
        return info.rect
    return Rect(0, 0, width, height)
