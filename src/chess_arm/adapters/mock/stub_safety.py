from __future__ import annotations

from threading import Lock

from chess_arm.domain.errors import EStopActiveError, HandIntrusionError
from chess_arm.domain.models import SafetyState


class ThreadSafeSafetyGuard:
    def __init__(self) -> None:
        self._lock = Lock()
        self._estop = False
        self._estop_reason: str | None = None
        self._hand_in_zone = False

    def state(self) -> SafetyState:
        with self._lock:
            if self._estop:
                return SafetyState.ESTOP
            if self._hand_in_zone:
                return SafetyState.HAND_IN_ZONE
            return SafetyState.OK

    def trigger_estop(self, reason: str) -> None:
        with self._lock:
            self._estop = True
            self._estop_reason = reason

    def clear_estop(self, operator_ack: bool = False) -> None:
        if not operator_ack:
            return
        with self._lock:
            self._estop = False
            self._estop_reason = None

    def update_hand_detected(self, detected: bool) -> None:
        with self._lock:
            self._hand_in_zone = bool(detected)

    def check_motion_allowed(self) -> None:
        with self._lock:
            if self._estop:
                raise EStopActiveError(
                    f"E-STOP активен: {self._estop_reason or 'unknown'}"
                )
            if self._hand_in_zone:
                raise HandIntrusionError(
                    "Движение заблокировано: рука в кадре над доской."
                )
