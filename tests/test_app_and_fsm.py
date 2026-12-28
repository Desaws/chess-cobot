from __future__ import annotations

import importlib.util
from pathlib import Path
import chess

from chess_arm.adapters.mock.mock_arm import MockArm
from chess_arm.adapters.mock.replay_camera import ReplayCamera
from chess_arm.adapters.mock.stub_safety import ThreadSafeSafetyGuard
from chess_arm.core.app import build_app
from chess_arm.core.fsm import GameFSM, GameState
from chess_arm.core.kinematics_planner import BoardGeometry, KinematicsPlanner
from chess_arm.core.move_verifier import MoveVerifier, build_observation_from_fen
from chess_arm.ui.server import SessionState


def _load_script_attr(relative_path: str, attr_name: str):
    script_path = Path(__file__).resolve().parents[1] / relative_path
    spec = importlib.util.spec_from_file_location(
        script_path.stem, script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Не удалось загрузить {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, attr_name)


class DummyEngine:
    def start(self) -> None:
        return None

    def choose_move(self, board: chess.Board) -> chess.Move:
        return next(iter(board.legal_moves))

    def apply_config(self, config: object) -> None:
        return None

    def stop(self) -> None:
        return None


def test_replay_camera_and_charuco_fixtures(tmp_path: Path) -> None:
    generate_fixtures = _load_script_attr(
        "scripts/generate_charuco_fixtures.py", "generate_fixtures")
    fx_dir = tmp_path / "charuco"
    generate_fixtures(fx_dir, squares_x=8, squares_y=8,
                      dictionary_name="DICT_4X4_50")

    cam = ReplayCamera.from_directory(fx_dir)
    cam.open()
    frames = [cam.read_frame() for _ in range(3)]
    cam.close()

    assert len(frames) == 3
    assert frames[0].width == 960


def test_build_app_mock_dev_yaml(tmp_path: Path) -> None:
    cfg_path = tmp_path / "mock_dev.yaml"
    cfg_path.write_text(
        f"""
mode: mock
vision_backend: charuco
board:
  dictionary_name: DICT_4X4_50
  squares_x: 8
  squares_y: 8
  square_length_m: 0.035
  marker_length_m: 0.024
calibration:
  square_size_mm: 45.0
  origin_x_mm: 150.0
  origin_y_mm: -175.0
  board_z_mm: 0.0
  safe_z_mm: 110.0
engine:
  binary_path: /usr/games/stockfish
  skill_level: 5
  move_time_s: 0.2
replay:
  frames_dir: {tmp_path.as_posix()}
  trajectory_log: {(tmp_path / "traj.jsonl").as_posix()}
""",
        encoding="utf-8",
    )
    container = build_app(cfg_path)
    assert container.ui_state.mode == "mock"
    assert container.engine_config.skill_level == 5


def test_fsm_retries_and_trajectory_validation(tmp_path: Path) -> None:
    validate_jsonl = _load_script_attr(
        "scripts/validate_trajectory.py", "validate_jsonl")
    board = chess.Board()
    safety = ThreadSafeSafetyGuard()
    log_path = tmp_path / "traj.jsonl"
    arm = MockArm(safety=safety, log_path=log_path)
    arm.connect()

    fsm = GameFSM(
        board=board,
        verifier=MoveVerifier(),
        engine=DummyEngine(),
        planner=KinematicsPlanner(BoardGeometry()),
        arm=arm,
        safety=safety,
        ui_state=SessionState(),
        max_vision_retries=2,
    )

    obs_start = build_observation_from_fen(board.fen(), 1)
    obs_broken = build_observation_from_fen(board.fen(), 2)
    obs_broken.cells["e2"] = obs_broken.cells["e2"].__class__(
        square="e2", occupancy=0.5, piece_label=None, confidence=0.1
    )

    res1 = fsm.process_human_turn(obs_start, obs_broken)
    assert res1.state == GameState.WAIT_HUMAN

    next_board = board.copy()
    next_board.push(chess.Move.from_uci("e2e4"))
    obs_after = build_observation_from_fen(next_board.fen(), 3)
    res2 = fsm.process_human_turn(obs_start, obs_after)
    assert res2.human_move_uci == "e2e4"
    assert res2.engine_move_uci is not None

    errors = validate_jsonl(log_path, board_z_mm=0.0, min_clearance_mm=0.0)
    assert errors == []
