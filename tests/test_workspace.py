from __future__ import annotations

import pytest

from chess_arm.adapters.mock.stub_safety import ThreadSafeSafetyGuard
from chess_arm.adapters.pi5.serial_arm import SerialArmConfig, SerialArmController
from chess_arm.core.workspace import WorkspaceEnvelope, WorkspaceViolationError
from chess_arm.domain.models import MotionStep, MoveExecutionPlan, Pose3D


def test_workspace_envelope_accepts_valid_plan() -> None:
    env = WorkspaceEnvelope()
    plan = MoveExecutionPlan(
        uci="e2e4",
        steps=(
            MotionStep(action="move_xy", pose=Pose3D(
                250.0, 0.0, 120.0), tag="hover"),
            MotionStep(action="pick", pose=Pose3D(
                250.0, 0.0, 10.0), tag="pick"),
        ),
    )
    env.validate_plan(plan)


@pytest.mark.parametrize(
    "pose",
    [
        # X меньше минимума и радиус меньше min_radius_mm
        Pose3D(10.0, 0.0, 120.0),
        Pose3D(250.0, 400.0, 120.0),    # Y вне коридора
        Pose3D(250.0, 0.0, -20.0),      # Z ниже z_min_mm
        Pose3D(540.0, 200.0, 120.0),    # радиус > max_radius_mm
    ],
)
def test_workspace_envelope_rejects_out_of_bounds(pose: Pose3D) -> None:
    env = WorkspaceEnvelope()
    plan = MoveExecutionPlan(uci="a1h8", steps=(
        MotionStep(action="move_xy", pose=pose),))
    with pytest.raises(WorkspaceViolationError):
        env.validate_plan(plan)


def test_serial_arm_blocks_violation_before_move_and_sends_stop(fake_serial_port_factory) -> None:
    port = fake_serial_port_factory([b"OK\n"])
    arm = SerialArmController(
        safety=ThreadSafeSafetyGuard(),
        config=SerialArmConfig(max_retries=0),
        port_factory=lambda _cfg: port,
        envelope=WorkspaceEnvelope(),
    )
    arm.connect()

    bad_plan = MoveExecutionPlan(
        uci="e2e4",
        steps=(MotionStep(action="move_xy", pose=Pose3D(900.0, 0.0, 120.0)),),
    )
    with pytest.raises(WorkspaceViolationError):
        arm.execute_plan(bad_plan)

    assert port.written == [b"STOP!\n"]
    arm.disconnect()
