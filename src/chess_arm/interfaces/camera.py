from __future__ import annotations

from typing import Protocol, runtime_checkable

from chess_arm.domain.models import Frame


@runtime_checkable
class CameraSource(Protocol):
    def open(self) -> None: ...
    def read_frame(self, timeout_ms: int = 1000) -> Frame: ...
    def close(self) -> None: ...
