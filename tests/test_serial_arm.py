from __future__ import annotations

import pytest

from chess_arm.adapters.mock.stub_safety import ThreadSafeSafetyGuard
from chess_arm.adapters.pi5.serial_arm import SerialArmConfig, SerialArmController
from chess_arm.domain.errors import EStopActiveError, HandIntrusionError
from chess_arm.domain.models import MotionStep, MoveExecutionPlan, Pose3D


def _sample_plan() -> MoveExecutionPlan:
    return MoveExecutionPlan(
        uci="e2e4",
        steps=(MotionStep(action="move_xy", pose=Pose3D(
            250.0, 0.0, 120.0), tag="hover"),),
    )


def test_serial_arm_retry_and_ok(fake_serial_port_factory) -> None:
    port = fake_serial_port_factory([b"ERR\n", b"OK\n"])
    safety = ThreadSafeSafetyGuard()
    arm = SerialArmController(
        safety=safety,
        config=SerialArmConfig(max_retries=2),
        port_factory=lambda _cfg: port,
    )
    arm.connect()
    arm.execute_plan(_sample_plan())
    arm.disconnect()

    assert len(port.written) == 2
    assert port.written[0].startswith(b"MOVE move_xy 250.00 0.00 120.00")
    assert port.closed is True


def test_serial_arm_blocks_on_hand_and_estop(fake_serial_port_factory) -> None:
    port = fake_serial_port_factory([b"OK\n"])
    safety = ThreadSafeSafetyGuard()
    arm = SerialArmController(
        safety=safety,
        config=SerialArmConfig(max_retries=1),
        port_factory=lambda _cfg: port,
    )
    arm.connect()

    safety.update_hand_detected(True)
    with pytest.raises(HandIntrusionError):
        arm.execute_plan(_sample_plan())

    safety.trigger_estop("ui_btn")
    with pytest.raises(EStopActiveError):
        arm.execute_plan(_sample_plan())

    arm.stop_immediate()
    assert b"STOP!\n" in port.written
    arm.disconnect()
