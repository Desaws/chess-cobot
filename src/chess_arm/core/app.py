from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import yaml

from chess_arm.ui.server import SessionState


@dataclass
class EngineConfig:
    binary_path: str = "/usr/games/stockfish"
    skill_level: int = 5
    move_time_s: float = 0.2


@dataclass
class ArmConfig:
    port: str = "/dev/ttyUSB0"
    baudrate: int = 115200
    timeout_s: float = 1.0
    max_retries: int = 2


@dataclass
class CameraConfig:
    width: int = 960
    height: int = 720
    fps: int = 15
    read_timeout_s: float = 2.0
    fallback_device_index: int = 0
    prefer_picamera2: bool = True


@dataclass
class AppContainer:
    ui_state: SessionState
    engine_config: EngineConfig
    arm_config: ArmConfig
    camera_config: CameraConfig


def build_app(config_path: Path) -> AppContainer:
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    eng_raw = raw.get("engine", {}) or {}
    arm_raw = raw.get("arm", {}) or {}
    cam_raw = raw.get("camera", {}) or {}

    engine_config = EngineConfig(
        binary_path=str(eng_raw.get("binary_path", "/usr/games/stockfish")),
        skill_level=int(eng_raw.get("skill_level", 5)),
        move_time_s=float(eng_raw.get("move_time_s", 0.2)),
    )
    arm_config = ArmConfig(
        port=str(arm_raw.get("port", "/dev/ttyUSB0")),
        baudrate=int(arm_raw.get("baudrate", 115200)),
        timeout_s=float(arm_raw.get("timeout_s", 1.0)),
        max_retries=int(arm_raw.get("max_retries", 2)),
    )
    camera_config = CameraConfig(
        width=int(cam_raw.get("width", 960)),
        height=int(cam_raw.get("height", 720)),
        fps=int(cam_raw.get("fps", 15)),
        read_timeout_s=float(cam_raw.get("read_timeout_s", 2.0)),
        fallback_device_index=int(cam_raw.get("fallback_device_index", 0)),
        prefer_picamera2=bool(cam_raw.get("prefer_picamera2", True)),
    )
    ui_state = SessionState(
        mode=str(raw.get("mode", "mock")),
        skill_level=engine_config.skill_level,
        move_time_s=engine_config.move_time_s,
    )
    return AppContainer(
        ui_state=ui_state,
        engine_config=engine_config,
        arm_config=arm_config,
        camera_config=camera_config,
    )
