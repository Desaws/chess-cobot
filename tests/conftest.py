from __future__ import annotations

import pytest


class FakeSerialPort:
    def __init__(self, responses: list[bytes] | None = None) -> None:
        self._responses = list(responses or [b"OK\n"])
        self.written: list[bytes] = []
        self.closed = False

    def write(self, data: bytes) -> int:
        self.written.append(data)
        return len(data)

    def readline(self) -> bytes:
        if self._responses:
            return self._responses.pop(0)
        return b""

    def reset_input_buffer(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def fake_serial_port_factory():
    def _make(responses: list[bytes] | None = None) -> FakeSerialPort:
        return FakeSerialPort(responses)

    return _make
