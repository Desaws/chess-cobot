from __future__ import annotations

from pathlib import Path
import chess
import numpy as np
import pytest

from chess_arm.adapters.mock.mock_arm import MockArm
from chess_arm.adapters.mock.stub_safety import ThreadSafeSafetyGuard
from chess_arm.core.calibration import BoardCalibration, WorkspaceEnvelope
from chess_arm.core.fsm import GameFSM, GameState
from chess_arm.core.kinematics_planner import BoardGeometry, KinematicsPlanner
from chess_arm.core.move_verifier import MoveVerifier, build_observation_from_fen
from chess_arm.domain.errors import (
    AmbiguousMoveError,
    EStopActiveError,
    HandIntrusionError,
    IllegalMoveError,
    VisionUncertainError,
)
from chess_arm.domain.models import MotionStep, MoveExecutionPlan, Pose3D
from chess_arm.ui.server import SessionState


class DummyEngine:
    def start(self) -> None:
        return None

    def choose_move(self, board: chess.Board) -> chess.Move:
        return next(iter(board.legal_moves))

    def apply_config(self, config: object) -> None:
        return None

    def stop(self) -> None:
        return None


def test_verifier_en_passant_and_castling() -> None:
    verifier = MoveVerifier()

    board_ep = chess.Board(
        "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3")
    obs_before = build_observation_from_fen(board_ep.fen(), 1)
    board_ep_after = board_ep.copy()
    board_ep_after.push(chess.Move.from_uci("e5d6"))
    obs_after = build_observation_from_fen(board_ep_after.fen(), 2)

    res_ep = verifier.verify_move(board_ep, obs_before, obs_after)
    assert res_ep.is_en_passant is True
    assert res_ep.captured_square == chess.D5

    board_oo = chess.Board(
        "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1")
    obs_oo_before = build_observation_from_fen(board_oo.fen(), 3)
    board_oo_after = board_oo.copy()
    board_oo_after.push(chess.Move.from_uci("e1g1"))
    obs_oo_after = build_observation_from_fen(board_oo_after.fen(), 4)

    res_oo = verifier.verify_move(board_oo, obs_oo_before, obs_oo_after)
    assert res_oo.is_castling is True


def test_verifier_promotion_ambiguity_and_resolution() -> None:
    verifier = MoveVerifier()
    board = chess.Board("7k/4P3/8/8/8/8/8/7K w - - 0 1")
    obs_before = build_observation_from_fen(board.fen(), 1)
    board_after = board.copy()
    board_after.push(chess.Move.from_uci("e7e8q"))
    obs_after = build_observation_from_fen(board_after.fen(), 2)

    with pytest.raises(AmbiguousMoveError):
        verifier.verify_move(board, obs_before, obs_after)

    res = verifier.verify_move(
        board, obs_before, obs_after, promotion_choice=chess.QUEEN)
    assert res.is_promotion is True
    assert res.move.uci() == "e7e8q"


def test_verifier_illegal_and_uncertain() -> None:
    verifier = MoveVerifier()
    board = chess.Board()
    obs_before = build_observation_from_fen(board.fen(), 1)
    obs_same = build_observation_from_fen(board.fen(), 2)

    with pytest.raises(IllegalMoveError):
        verifier.verify_move(board, obs_before, obs_same)

    obs_low_conf = build_observation_from_fen(board.fen(), 3, confidence=0.1)
    with pytest.raises(VisionUncertainError):
        verifier.verify_move(board, obs_low_conf, obs_same)


def test_calibration_roundtrip_and_envelope(tmp_path: Path) -> None:
    px = [(100.0, 100.0), (500.0, 100.0), (500.0, 500.0), (100.0, 500.0)]
    mm = [(150.0, -100.0), (350.0, -100.0), (350.0, 100.0), (150.0, 100.0)]
    calib, rmse = BoardCalibration.fit_from_pairs(px, mm, board_z_mm=0.0)
    assert rmse < 1e-3

    out_path = tmp_path / "calib.json"
    calib.save(out_path)
    loaded = BoardCalibration.load(out_path)
    pose = loaded.pixel_to_robot(300.0, 300.0)
    assert np.isclose(pose.x_mm, 250.0, atol=1e-2)
    assert np.isclose(pose.y_mm, 0.0, atol=1e-2)

    with pytest.raises(ValueError):
        loaded.validate_pose(
            Pose3D(x_mm=10.0, y_mm=10.0, z_mm=0.0, yaw_deg=0.0))

    _ = WorkspaceEnvelope()


def test_safety_and_mock_arm_errors(tmp_path: Path) -> None:
    safety = ThreadSafeSafetyGuard()
    arm = MockArm(safety=safety, log_path=tmp_path / "arm.jsonl")
    arm.connect()

    plan = MoveExecutionPlan(
        uci="e2e4",
        steps=(MotionStep(action="move_xy", pose=Pose3D(
            200.0, 0.0, 100.0), tag="hover"),),
    )

    safety.update_hand_detected(True)
    with pytest.raises(HandIntrusionError):
        arm.execute_plan(plan)

    safety.update_hand_detected(False)
    safety.trigger_estop("btn")
    with pytest.raises(EStopActiveError):
        arm.execute_plan(plan)


def test_fsm_promotion_flow() -> None:
    board = chess.Board("7k/4P3/8/8/8/8/8/7K w - - 0 1")
    safety = ThreadSafeSafetyGuard()
    arm = MockArm(safety=safety)
    arm.connect()
    ui_state = SessionState()

    fsm = GameFSM(
        board=board,
        verifier=MoveVerifier(),
        engine=DummyEngine(),
        planner=KinematicsPlanner(BoardGeometry()),
        arm=arm,
        safety=safety,
        ui_state=ui_state,
    )

    obs_before = build_observation_from_fen(board.fen(), 1)
    board_after = board.copy()
    board_after.push(chess.Move.from_uci("e7e8q"))
    obs_after = build_observation_from_fen(board_after.fen(), 2)

    res = fsm.process_human_turn(obs_before, obs_after)
    assert res.state == GameState.WAIT_PROMOTION
    assert ui_state.pending_promotion_uci == "e7e8q"

    res_done = fsm.confirm_promotion("e7e8q")
    assert res_done.human_move_uci == "e7e8q"
