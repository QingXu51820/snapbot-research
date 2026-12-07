"""Small, non-executing parser for SnapComplete's generated JS literals."""

from __future__ import annotations

from typing import Any


class JavaScriptLiteralError(ValueError):
    """Raised when a remote bundle contains an unsupported expression."""


class _Parser:
    def __init__(self, source: str, start: int = 0):
        self.source = source
        self.index = start

    def parse_value(self) -> Any:
        self._skip_whitespace()
        if self.index >= len(self.source):
            raise JavaScriptLiteralError("unexpected end of JS literal")
        char = self.source[self.index]
        if char == "[":
            value = self._parse_array()
        elif char == "{":
            value = self._parse_object()
        elif char in "`\"'":
            value = self._parse_string(char)
        else:
            token = self._read_token()
            if token in ("true", "!0"):
                value = True
            elif token in ("false", "!1"):
                value = False
            elif token == "null":
                value = None
            else:
                try:
                    value = float(token) if any(mark in token for mark in ".eE") else int(token)
                except ValueError as exc:
                    raise JavaScriptLiteralError(f"unsupported literal token: {token!r}") from exc

        self._skip_whitespace()
        if self.source.startswith(".split(", self.index):
            self.index += len(".split(")
            separator = self.parse_value()
            self._skip_whitespace()
            if self.source[self.index : self.index + 1] != ")":
                raise JavaScriptLiteralError("unterminated .split() call")
            self.index += 1
            if not isinstance(separator, str):
                raise JavaScriptLiteralError(".split() separator must be a string")
            value = str(value).split(separator)
        return value

    def _parse_array(self) -> list[Any]:
        self.index += 1
        values: list[Any] = []
        while True:
            self._skip_whitespace()
            if self.source[self.index : self.index + 1] == "]":
                self.index += 1
                return values
            values.append(self.parse_value())
            self._skip_whitespace()
            char = self.source[self.index : self.index + 1]
            if char == ",":
                self.index += 1
                continue
            if char != "]":
                raise JavaScriptLiteralError(
                    f"malformed array near {self.source[self.index:self.index + 40]!r}"
                )

    def _parse_object(self) -> dict[str, Any]:
        self.index += 1
        values: dict[str, Any] = {}
        while True:
            self._skip_whitespace()
            if self.source[self.index : self.index + 1] == "}":
                self.index += 1
                return values
            char = self.source[self.index : self.index + 1]
            key = self._parse_string(char) if char in "`\"'" else self._read_token()
            self._skip_whitespace()
            if self.source[self.index : self.index + 1] != ":":
                raise JavaScriptLiteralError(
                    f"malformed object near {self.source[self.index:self.index + 40]!r}"
                )
            self.index += 1
            values[key] = self.parse_value()
            self._skip_whitespace()
            char = self.source[self.index : self.index + 1]
            if char == ",":
                self.index += 1
                continue
            if char != "}":
                raise JavaScriptLiteralError(
                    f"malformed object near {self.source[self.index:self.index + 40]!r}"
                )

    def _parse_string(self, quote: str) -> str:
        self.index += 1
        result: list[str] = []
        escapes = {
            "n": "\n",
            "r": "\r",
            "t": "\t",
            "b": "\b",
            "f": "\f",
            "v": "\v",
            "0": "\0",
        }
        while self.index < len(self.source):
            char = self.source[self.index]
            self.index += 1
            if char == quote:
                return "".join(result)
            if char != "\\":
                result.append(char)
                continue
            escaped = self.source[self.index]
            self.index += 1
            if escaped == "u":
                code = self.source[self.index : self.index + 4]
                try:
                    result.append(chr(int(code, 16)))
                except ValueError as exc:
                    raise JavaScriptLiteralError(f"invalid unicode escape: {code!r}") from exc
                self.index += 4
            else:
                result.append(escapes.get(escaped, escaped))
        raise JavaScriptLiteralError("unterminated string literal")

    def _read_token(self) -> str:
        start = self.index
        while self.index < len(self.source):
            if self.source[self.index] in " \t\r\n,]}:'":
                break
            self.index += 1
        return self.source[start:self.index]

    def _skip_whitespace(self) -> None:
        while self.index < len(self.source) and self.source[self.index].isspace():
            self.index += 1


def parse_js_literal(source: str, start: int = 0) -> tuple[Any, int]:
    parser = _Parser(source, start)
    value = parser.parse_value()
    return value, parser.index


def extract_assigned_literal(source: str, marker: str) -> Any:
    start = source.index(marker) + len(marker)
    value, _ = parse_js_literal(source, start)
    return value
