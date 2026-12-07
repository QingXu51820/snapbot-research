import random

from snapbot.live.direct_input import (
    POINTER_FLAG_DOWN,
    POINTER_FLAG_UPDATE,
    POINTER_FLAG_UP,
    WM_LBUTTONDOWN,
    WM_LBUTTONUP,
    WM_MOUSEMOVE,
    TouchPointerController,
    WindowPointerController,
)
from snapbot.live.geometry import Rect
from snapbot.live.input import InputConfig


def _controller(
    messages: list[tuple[int, int, int, int]],
) -> WindowPointerController:
    return WindowPointerController(
        hwnd=123,
        post_message=lambda hwnd, message, wparam, lparam: messages.append(
            (hwnd, message, wparam, lparam)
        ),
        config=InputConfig(
            steps=3,
            duration_range=(0.0, 0.0),
            settle_range=(0.0, 0.0),
            jitter=0.0,
        ),
        rng=random.Random(0),
        sleep=lambda _seconds: None,
    )


def test_window_pointer_click_targets_game_window_without_mouse_api() -> None:
    messages: list[tuple[int, int, int, int]] = []
    controller = _controller(messages)

    controller.click((120, 330), Rect(20, 30, 800, 600))

    assert all(hwnd == 123 for hwnd, _, _, _ in messages)
    assert WM_LBUTTONDOWN in {message for _, message, _, _ in messages}
    assert WM_LBUTTONUP in {message for _, message, _, _ in messages}
    assert any(
        message == WM_LBUTTONDOWN and wparam == 1
        for _, message, wparam, _ in messages
    )


def test_window_pointer_click_client_uses_client_coordinates() -> None:
    messages: list[tuple[int, int, int, int]] = []
    controller = _controller(messages)

    controller.click_client((91, 147), client_size=(252, 310))

    downs = [
        lparam
        for _, message, _, lparam in messages
        if message == WM_LBUTTONDOWN
    ]
    assert downs == [((147 & 0xFFFF) << 16) | (91 & 0xFFFF)]
    assert all(hwnd == 123 for hwnd, _, _, _ in messages)


def test_window_pointer_drag_posts_held_pointer_path() -> None:
    messages: list[tuple[int, int, int, int]] = []
    controller = _controller(messages)

    controller.drag(
        (220, 530),
        (420, 300),
        Rect(20, 30, 800, 600),
    )

    interesting = [
        message
        for _, message, _, _ in messages
        if message in {WM_MOUSEMOVE, WM_LBUTTONDOWN, WM_LBUTTONUP}
    ]
    down = interesting.index(WM_LBUTTONDOWN)
    up = interesting.index(WM_LBUTTONUP)
    assert up > down
    assert any(message == WM_MOUSEMOVE for message in interesting[down + 1 : up])
    assert controller.history == [
        {
            "gesture": "drag",
            "start": (220, 530),
            "end": (420, 300),
        }
    ]


def test_touch_pointer_emits_down_up_without_system_mouse_events() -> None:
    contacts = []
    controller = TouchPointerController(
        inject=lambda batch: contacts.extend(batch),
        config=InputConfig(
            steps=3,
            duration_range=(0.0, 0.0),
            settle_range=(0.0, 0.0),
            jitter=0.0,
        ),
        rng=random.Random(0),
        sleep=lambda _seconds: None,
    )

    controller.drag(
        (220, 530),
        (420, 300),
        Rect(20, 30, 800, 600),
    )

    flags = [
        contact.pointerInfo.pointerFlags
        for contact in contacts
    ]
    assert any(value & POINTER_FLAG_DOWN for value in flags)
    assert any(value & POINTER_FLAG_UPDATE for value in flags)
    assert any(value & POINTER_FLAG_UP for value in flags)
