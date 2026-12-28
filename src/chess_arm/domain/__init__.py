"""Доменные модели и ошибки проекта."""

from chess_arm.domain.errors import (
    AmbiguousMoveError,
    CalibrationError,
    ChessArmError,
    EStopActiveError,
    HandIntrusionError,
    IllegalMoveError,
    MoveVerificationError,
    VisionUncertainError,
)
from chess_arm.domain.models import (
    ArmStatus,
    BoardObservation,
    CellPrediction,
    Frame,
    MotionStep,
    MoveExecutionPlan,
    Pose3D,
    SafetyState,
)

__all__ = [
    "AmbiguousMoveError",
    "ArmStatus",
    "BoardObservation",
    "CalibrationError",
    "CellPrediction",
    "ChessArmError",
    "EStopActiveError",
    "Frame",
    "HandIntrusionError",
    "IllegalMoveError",
    "MotionStep",
    "MoveExecutionPlan",
    "MoveVerificationError",
    "Pose3D",
    "SafetyState",
    "VisionUncertainError",
]
