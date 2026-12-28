from __future__ import annotations

from dataclasses import dataclass
import math

from chess_arm.domain.models import MoveExecutionPlan, Pose3D


class WorkspaceViolationError(ValueError):
    """Цель движения выходит за пределы безопасной рабочей зоны манипулятора."""


@dataclass(frozen=True)
class WorkspaceEnvelope:
    x_min_mm: float = 80.0
    x_max_mm: float = 550.0
    y_min_mm: float = -260.0
    y_max_mm: float = 260.0
    z_min_mm: float = -2.0
    z_max_mm: float = 280.0
    min_radius_mm: float = 90.0
    max_radius_mm: float = 560.0

    def validate_pose(self, pose: Pose3D, tag: str = "") -> None:
        prefix = f"[{tag}] " if tag else ""
        if not (self.x_min_mm <= pose.x_mm <= self.x_max_mm):
            raise WorkspaceViolationError(
                f"{prefix}X={pose.x_mm:.1f} мм вне [{self.x_min_mm:.1f}, {self.x_max_mm:.1f}]"
            )
        if not (self.y_min_mm <= pose.y_mm <= self.y_max_mm):
            raise WorkspaceViolationError(
                f"{prefix}Y={pose.y_mm:.1f} мм вне [{self.y_min_mm:.1f}, {self.y_max_mm:.1f}]"
            )
        if not (self.z_min_mm <= pose.z_mm <= self.z_max_mm):
            raise WorkspaceViolationError(
                f"{prefix}Z={pose.z_mm:.1f} мм вне [{self.z_min_mm:.1f}, {self.z_max_mm:.1f}]"
            )
        radius = math.hypot(pose.x_mm, pose.y_mm)
        if not (self.min_radius_mm <= radius <= self.max_radius_mm):
            raise WorkspaceViolationError(
                f"{prefix}Радиус={radius:.1f} мм вне [{self.min_radius_mm:.1f}, {self.max_radius_mm:.1f}]"
            )

    def validate_plan(self, plan: MoveExecutionPlan) -> None:
        for step in plan.steps:
            self.validate_pose(
                step.pose, tag=f"{plan.uci}:{step.tag or step.action}")
