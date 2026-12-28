from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class SafetyState(str, Enum):
    OK = "ok"
    HAND_IN_ZONE = "hand_in_zone"
    ESTOP = "estop"


@dataclass(frozen=True)
class Frame:
    frame_id: int
    timestamp_ms: int
    image_bgr: object
    width: int
    height: int


@dataclass(frozen=True)
class CellPrediction:
    square: str
    occupancy: float
    piece_label: str | None = None
    confidence: float = 0.0


@dataclass(frozen=True)
class BoardObservation:
    frame_id: int
    homography_ok: bool
    cells: dict[str, CellPrediction]
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class Pose3D:
    x_mm: float
    y_mm: float
    z_mm: float
    yaw_deg: float = 0.0


@dataclass(frozen=True)
class ArmStatus:
    connected: bool
    moving: bool
    gripper_closed: bool
    pose: Pose3D | None
    fault: str | None = None


@dataclass(frozen=True)
class MotionStep:
    action: str  # "move_xy", "move_z", "grip", "release"
    pose: Pose3D | None = None
    speed_mm_s: float = 120.0
    tag: str = ""


@dataclass(frozen=True)
class MoveExecutionPlan:
    uci: str
    steps: tuple[MotionStep, ...]
    requires_discard_zone: bool = False
    metadata: dict[str, str] = field(default_factory=dict)
