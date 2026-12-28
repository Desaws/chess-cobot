from __future__ import annotations

from dataclasses import dataclass
import logging
import time
from typing import Callable, Protocol

from chess_arm.adapters.mock.stub_safety import ThreadSafeSafetyGuard
from chess_arm.core.workspace import WorkspaceEnvelope, WorkspaceViolationError
from chess_arm.domain.errors import EStopActiveError, HandIntrusionError
from chess_arm.domain.models import MoveExecutionPlan

logger = logging.getLogger(__name__)


class SerialPortLike(Protocol):
    def write(self, data: bytes) -> int: ...
    def readline(self) -> bytes: ...
    def reset_input_buffer(self) -> None: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class SerialArmConfig:
    port: str = "/dev/ttyUSB0"
    baudrate: int = 115200
    timeout_s: float = 1.0
    max_retries: int = 2


class SerialArmController:
    def __init__(
        self,
        safety: ThreadSafeSafetyGuard,
        config: SerialArmConfig | None = None,
        port_factory: Callable[[SerialArmConfig],
                               SerialPortLike] | None = None,
        envelope: WorkspaceEnvelope | None = None,
    ) -> None:
        self.safety = safety
        self.config = config or SerialArmConfig()
        self._port_factory = port_factory
        self.envelope = envelope or WorkspaceEnvelope()
        self._port: SerialPortLike | None = None

    def connect(self) -> None:
        if self._port is not None:
            return
        if self._port_factory is not None:
            self._port = self._port_factory(self.config)
            return
        import serial  # type: ignore[import-not-found]

        self._port = serial.Serial(
            port=self.config.port,
            baudrate=self.config.baudrate,
            timeout=self.config.timeout_s,
        )

    def disconnect(self) -> None:
        if self._port is not None:
            try:
                self._port.close()
            finally:
                self._port = None

    def stop_immediate(self) -> None:
        if self._port is None:
            return
        try:
            self._port.write(b"STOP!\n")
        except Exception as exc:
            logger.warning("Не удалось отправить STOP! в %s: %s",
                           self.config.port, exc)

    def _send_with_retry(self, cmd: str) -> str:
        if self._port is None:
            raise RuntimeError("SerialArmController не подключён.")
        last_err: Exception | None = None
        payload = (cmd.strip() + "\n").encode("utf-8")
        attempts = self.config.max_retries + 1
        for attempt in range(1, attempts + 1):
            self.safety.check_motion_allowed()
            try:
                self._port.reset_input_buffer()
                self._port.write(payload)
                raw_resp = self._port.readline()
                if not raw_resp:
                    raise TimeoutError(
                        f"Пустой ответ/таймаут на {self.config.port}")
                resp = raw_resp.decode("utf-8", errors="replace").strip()
                if resp == "OK":
                    return resp
                last_err = RuntimeError(
                    f"Неожиданный ответ контроллера: {resp!r}")
                logger.warning(
                    "Попытка %d/%d для %s завершилась ответом %r",
                    attempt,
                    attempts,
                    self.config.port,
                    resp,
                )
            except (EStopActiveError, HandIntrusionError):
                self.stop_immediate()
                raise
            except Exception as exc:
                last_err = exc
                logger.warning(
                    "Ошибка связи (%s) на попытке %d/%d для %s: %s",
                    type(exc).__name__,
                    attempt,
                    attempts,
                    self.config.port,
                    exc,
                )
                time.sleep(0.05)
        raise RuntimeError(
            f"Сбой команды {cmd!r} на {self.config.port}: {last_err}")

    def execute_plan(self, plan: MoveExecutionPlan) -> None:
        self.safety.check_motion_allowed()
        try:
            self.envelope.validate_plan(plan)
        except WorkspaceViolationError:
            self.stop_immediate()
            raise

        for step in plan.steps:
            self.safety.check_motion_allowed()
            pose = step.pose
            cmd = (
                f"MOVE {step.action} {pose.x_mm:.2f} {pose.y_mm:.2f} "
                f"{pose.z_mm:.2f} {pose.yaw_deg:.2f}"
            )
            self._send_with_retry(cmd)
