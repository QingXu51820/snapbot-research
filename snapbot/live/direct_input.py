"""Window-targeted pointer input that never moves the system mouse."""

from __future__ import annotations

import ctypes
import math
import random
import sys
import time
from collections.abc import Callable
from ctypes import wintypes

from snapbot.live.geometry import Rect
from snapbot.live.input import InputConfig

WM_MOUSEMOVE = 0x0200
WM_LBUTTONDOWN = 0x0201
WM_LBUTTONUP = 0x0202
MK_LBUTTON = 0x0001
POINTER_FLAG_INRANGE = 0x00000002
POINTER_FLAG_INCONTACT = 0x00000004
POINTER_FLAG_DOWN = 0x00010000
POINTER_FLAG_UPDATE = 0x00020000
POINTER_FLAG_UP = 0x00040000
PT_TOUCH = 2
TOUCH_MASK_CONTACTAREA = 0x00000001
TOUCH_FEEDBACK_NONE = 0x00000001


def _make_lparam(x: int, y: int) -> int:
    return ((int(y) & 0xFFFF) << 16) | (int(x) & 0xFFFF)


class WindowPointerController:
    """Posts pointer messages directly to one window's client area."""

    def __init__(
        self,
        hwnd: int,
        *,
        post_message: Callable[[int, int, int, int], object] | None = None,
        config: InputConfig | None = None,
        rng: random.Random | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if not hwnd:
            raise ValueError("window handle is required")
        self.hwnd = int(hwnd)
        self.config = config or InputConfig()
        self.rng = rng or random.Random()
        self.sleep = sleep
        self.history: list[dict] = []
        if post_message is None:
            if sys.platform != "win32":
                raise RuntimeError("window pointer injection requires Windows")
            user32 = ctypes.windll.user32
            post_message = user32.PostMessageW
        self._post_message = post_message

    def _post(self, message: int, wparam: int, x: int, y: int, rect: Rect) -> None:
        if self.config.dry_run:
            return
        client_x = max(0, min(0xFFFF, int(x - rect.x)))
        client_y = max(0, min(0xFFFF, int(y - rect.y)))
        result = self._post_message(
            self.hwnd,
            int(message),
            int(wparam),
            _make_lparam(client_x, client_y),
        )
        if result == 0 and sys.platform == "win32":
            raise OSError("PostMessageW failed for SNAP window")

    def _pause(self, seconds: float) -> None:
        if not self.config.dry_run:
            self.sleep(max(0.0, seconds))

    def move_to(
        self,
        x: int,
        y: int,
        rect: Rect,
        *,
        duration: float | None = None,
        buttons: int = 0,
    ) -> None:
        duration = (
            duration
            if duration is not None
            else self.rng.uniform(*self.config.duration_range)
        )
        steps = max(2, self.config.steps)
        for step in range(steps + 1):
            fraction = step / steps
            jitter_x = self.rng.uniform(-self.config.jitter, self.config.jitter) * rect.width
            jitter_y = self.rng.uniform(-self.config.jitter, self.config.jitter) * rect.height
            self._post(
                WM_MOUSEMOVE,
                buttons,
                int(x + jitter_x),
                int(y + jitter_y),
                rect,
            )
            self._pause(duration / steps)

    def drag(self, start: tuple[int, int], end: tuple[int, int], rect: Rect) -> None:
        duration = self.rng.uniform(*self.config.duration_range)
        self.move_to(*start, rect, duration=max(0.05, duration * 0.25))
        self._post(WM_LBUTTONDOWN, MK_LBUTTON, *start, rect)
        steps = max(4, self.config.steps)
        control = (
            (start[0] + end[0]) / 2 + self.rng.uniform(-0.02, 0.02) * rect.width,
            (start[1] + end[1]) / 2 - self.rng.uniform(0.01, 0.05) * rect.height,
        )
        for step in range(steps + 1):
            t = step / steps
            x = (
                (1 - t) ** 2 * start[0]
                + 2 * (1 - t) * t * control[0]
                + t**2 * end[0]
            )
            y = (
                (1 - t) ** 2 * start[1]
                + 2 * (1 - t) * t * control[1]
                + t**2 * end[1]
            )
            self._post(WM_MOUSEMOVE, MK_LBUTTON, math.floor(x), math.floor(y), rect)
            self._pause(duration / steps)
        self._post(WM_LBUTTONUP, 0, *end, rect)
        self._pause(self.rng.uniform(*self.config.settle_range))
        self.history.append({"gesture": "drag", "start": start, "end": end})

    def click(self, point: tuple[int, int], rect: Rect) -> None:
        self.move_to(*point, rect)
        self._post(WM_LBUTTONDOWN, MK_LBUTTON, *point, rect)
        self._pause(self.rng.uniform(0.03, 0.09))
        self._post(WM_LBUTTONUP, 0, *point, rect)
        self._pause(self.rng.uniform(*self.config.settle_range))
        self.history.append({"gesture": "click", "point": point})

    def click_client(
        self,
        point: tuple[int, int],
        *,
        client_size: tuple[int, int],
    ) -> None:
        """Click SNAP client coordinates without activating its window."""

        self.click(point, Rect(0, 0, *client_size))


class POINTER_INFO(ctypes.Structure):
    _fields_ = [
        ("pointerType", ctypes.c_uint),
        ("pointerId", ctypes.c_uint),
        ("frameId", ctypes.c_uint),
        ("pointerFlags", ctypes.c_uint),
        ("sourceDevice", ctypes.c_void_p),
        ("hwndTarget", ctypes.c_void_p),
        ("ptPixelLocation", wintypes.POINT),
        ("ptHimetricLocation", wintypes.POINT),
        ("ptPixelLocationRaw", wintypes.POINT),
        ("ptHimetricLocationRaw", wintypes.POINT),
        ("dwTime", ctypes.c_uint),
        ("historyCount", ctypes.c_uint),
        ("InputState", ctypes.c_int),
        ("dwKeyStates", ctypes.c_uint),
        ("PerformanceCount", ctypes.c_ulonglong),
        ("ButtonChangeType", ctypes.c_int),
    ]


class POINTER_TOUCH_INFO(ctypes.Structure):
    _fields_ = [
        ("pointerInfo", POINTER_INFO),
        ("touchFlags", ctypes.c_uint),
        ("touchMask", ctypes.c_uint),
        ("rcContact", wintypes.RECT),
        ("rcContactRaw", wintypes.RECT),
        ("orientation", ctypes.c_uint),
        ("pressure", ctypes.c_uint),
    ]


class _POINTER_TYPE_UNION(ctypes.Union):
    _fields_ = [
        ("touchInfo", POINTER_TOUCH_INFO),
    ]


class POINTER_TYPE_INFO(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_uint),
        ("u", _POINTER_TYPE_UNION),
    ]


class TouchPointerController:
    """Injects touch contacts without emitting mouse or cursor events."""

    def __init__(
        self,
        *,
        inject: Callable[[list[POINTER_TOUCH_INFO]], object] | None = None,
        config: InputConfig | None = None,
        rng: random.Random | None = None,
        sleep: Callable[[float], None] = time.sleep,
        pointer_id: int = 0,
    ):
        self.config = config or InputConfig()
        self.rng = rng or random.Random()
        self.sleep = sleep
        self.pointer_id = int(pointer_id)
        self.history: list[dict] = []
        self._device = None
        self._destroy = None
        if inject is None:
            if sys.platform != "win32":
                raise RuntimeError("touch injection requires Windows")
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            user32.CreateSyntheticPointerDevice.restype = ctypes.c_void_p
            device = user32.CreateSyntheticPointerDevice(
                PT_TOUCH,
                1,
                TOUCH_FEEDBACK_NONE,
            )
            if not device:
                raise OSError(
                    ctypes.get_last_error(),
                    "CreateSyntheticPointerDevice failed",
                )
            self._device = device
            self._destroy = user32.DestroySyntheticPointerDevice

            def inject(batch: list[POINTER_TOUCH_INFO]) -> object:
                pointer = POINTER_TYPE_INFO()
                pointer.type = PT_TOUCH
                pointer.u.touchInfo = batch[0]
                return user32.InjectSyntheticPointerInput(
                    device,
                    ctypes.byref(pointer),
                    1,
                )

        self._inject = inject

    def _contact(self, point: tuple[int, int], flags: int) -> POINTER_TOUCH_INFO:
        x, y = int(point[0]), int(point[1])
        contact = POINTER_TOUCH_INFO()
        contact.pointerInfo.pointerType = PT_TOUCH
        contact.pointerInfo.pointerId = self.pointer_id
        contact.pointerInfo.pointerFlags = flags
        contact.pointerInfo.ptPixelLocation = wintypes.POINT(x, y)
        contact.pointerInfo.ptPixelLocationRaw = wintypes.POINT(x, y)
        contact.touchMask = TOUCH_MASK_CONTACTAREA
        contact.rcContact = wintypes.RECT(x - 2, y - 2, x + 2, y + 2)
        contact.rcContactRaw = wintypes.RECT(x - 2, y - 2, x + 2, y + 2)
        contact.pressure = 320
        return contact

    def _send(self, point: tuple[int, int], flags: int) -> None:
        if self.config.dry_run:
            return
        result = self._inject([self._contact(point, flags)])
        if result is not None and int(result) == 0 and sys.platform == "win32":
            raise OSError("InjectTouchInput failed")

    def _pause(self, seconds: float) -> None:
        if not self.config.dry_run:
            self.sleep(max(0.0, seconds))

    def move_to(
        self,
        x: int,
        y: int,
        rect: Rect,
        *,
        duration: float | None = None,
    ) -> None:
        duration = (
            duration
            if duration is not None
            else self.rng.uniform(*self.config.duration_range)
        )
        steps = max(2, self.config.steps)
        for step in range(steps + 1):
            self._send(
                (
                    int(x),
                    int(y),
                ),
                POINTER_FLAG_INRANGE | POINTER_FLAG_INCONTACT | POINTER_FLAG_UPDATE,
            )
            self._pause(duration / steps)

    def drag(self, start: tuple[int, int], end: tuple[int, int], rect: Rect) -> None:
        duration = self.rng.uniform(*self.config.duration_range)
        self._send(
            start,
            POINTER_FLAG_INRANGE | POINTER_FLAG_INCONTACT | POINTER_FLAG_DOWN,
        )
        steps = max(4, self.config.steps)
        for step in range(steps + 1):
            t = step / steps
            x = int((1 - t) * start[0] + t * end[0])
            y = int((1 - t) * start[1] + t * end[1])
            self._send(
                (x, y),
                POINTER_FLAG_INRANGE
                | POINTER_FLAG_INCONTACT
                | POINTER_FLAG_UPDATE,
            )
            self._pause(duration / steps)
        self._send(end, POINTER_FLAG_UP)
        self._pause(self.rng.uniform(*self.config.settle_range))
        self.history.append({"gesture": "drag", "start": start, "end": end})

    def click(self, point: tuple[int, int], rect: Rect) -> None:
        self._send(
            point,
            POINTER_FLAG_INRANGE | POINTER_FLAG_INCONTACT | POINTER_FLAG_DOWN,
        )
        self._pause(self.rng.uniform(0.03, 0.09))
        self._send(point, POINTER_FLAG_UP)
        self._pause(self.rng.uniform(*self.config.settle_range))
        self.history.append({"gesture": "click", "point": point})

    def close(self) -> None:
        if self._device and self._destroy:
            self._destroy(self._device)
            self._device = None

    def __del__(self) -> None:
        self.close()
