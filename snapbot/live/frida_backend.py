"""In-process IL2CPP bridge loaded into the running SNAP client."""

from __future__ import annotations

import queue
from pathlib import Path
from typing import Any

try:
    import frida
except Exception:  # pragma: no cover - dependency checked at runtime
    frida = None  # type: ignore[assignment]


BRIDGE_SCRIPT = Path(__file__).with_name("frida_bridge.js")


class FridaSnapBridge:
    def __init__(
        self,
        *,
        process: str = "SNAP.exe",
        script_path: Path = BRIDGE_SCRIPT,
        timeout: float = 10.0,
    ):
        if frida is None:
            raise RuntimeError("frida is not installed")
        self.timeout = timeout
        self.messages: queue.Queue[dict[str, Any]] = queue.Queue()
        self.device = frida.get_local_device()
        self.session = self.device.attach(process)
        self.script = self.session.create_script(
            script_path.read_text(encoding="utf-8")
        )
        self.script.on("message", self._on_message)
        self.script.load()
        self.ready = self._wait_for_type("ready")

    def _on_message(self, message: dict[str, Any], data: Any) -> None:
        payload = message.get("payload")
        if isinstance(payload, dict):
            self.messages.put(payload)
        else:
            self.messages.put({"type": "frida", "message": message})

    def _wait_for_type(self, message_type: str) -> dict[str, Any]:
        while True:
            message = self.messages.get(timeout=self.timeout)
            if message.get("type") == message_type:
                return message

    def request(self, command: str, *args: Any) -> dict[str, Any]:
        method = getattr(self.script.exports_sync, command)
        request_id = int(method(*args))
        while True:
            message = self.messages.get(timeout=self.timeout)
            if (
                message.get("type") == "result"
                and int(message.get("id", -1)) == request_id
            ):
                if "error" in message:
                    raise RuntimeError(str(message["error"]))
                return dict(message.get("result") or {})

    def inspect(self) -> dict[str, Any]:
        return self.request("inspect")

    def locations(self) -> list[dict[str, Any]]:
        return list(self.request("locations").get("locations") or [])

    def close(self) -> None:
        try:
            self.session.detach()
        except Exception:
            pass

    def __enter__(self) -> "FridaSnapBridge":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
