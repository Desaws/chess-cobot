from __future__ import annotations

from typing import Protocol, runtime_checkable

from chess_arm.domain.models import BoardObservation, Frame


@runtime_checkable
class VisionPipeline(Protocol):
    def analyze(self, frame: Frame) -> BoardObservation: ...
    def detect_hand_intrusion(self, frame: Frame) -> bool: ...
