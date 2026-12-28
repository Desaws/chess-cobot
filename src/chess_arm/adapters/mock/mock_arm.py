from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time

from chess_arm.adapters.mock.stub_safety import ThreadSafeSafetyGuard
from chess_arm.domain.models import ArmStatus, MotionStep, MoveExecutionPlan, Pose3D


class MockArm:
    def __init__(self, safety: ThreadSafeSafetyGuard, log_path: Path | None = None) -> None:
        self.safety = safety
        self.log_path = log_path
        self.connected = False
        self.gripper_closed = False
        self.pose: Pose3D | None = Pose3D(250.0, 0.0, 120.0)
        self.history: list[dict] = []

    def connect(self) -> None:
        self.connected = True

    def get_status(self) -> ArmStatus:
        return ArmStatus(
            connected=self.connected,
            moving=False,
            gripper_closed=self.gripper_closed,
            pose=self.pose,
            fault=None,
        )

    def execute_step(self, step: MotionStep) -> None:
        self.safety.check_motion_allowed()
        if step.action == "grip":
            self.gripper_closed = True
        elif step.action == "release":
            self.gripper_closed = False
        elif step.pose is not None:
            self.pose = step.pose

        record = {
            "ts_ms": int(time.time() * 1000),
            "step": asdict(step),
            "gripper_closed": self.gripper_closed,
        }
        self.history.append(record)
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def execute_plan(self, plan: MoveExecutionPlan) -> None:
        for step in plan.steps:
            self.execute_step(step)

    def stop_immediate(self) -> None:
        self.safety.trigger_estop("arm_stop_immediate")

    def disconnect(self) -> None:
        self.connected = False
