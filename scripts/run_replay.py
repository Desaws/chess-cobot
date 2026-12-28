from __future__ import annotations

import argparse
from pathlib import Path
import chess

from chess_arm.adapters.mock.mock_arm import MockArm
from chess_arm.adapters.mock.stub_safety import ThreadSafeSafetyGuard
from chess_arm.core.fsm import GameFSM
from chess_arm.core.kinematics_planner import BoardGeometry, KinematicsPlanner
from chess_arm.core.move_verifier import MoveVerifier, build_observation_from_fen
from chess_arm.ui.server import SessionState


class ReplayEngine:
    def __init__(self, moves_uci: list[str]) -> None:
        self._moves = [chess.Move.from_uci(m) for m in moves_uci]
        self._idx = 0

    def start(self) -> None:
        self._idx = 0

    def choose_move(self, board: chess.Board) -> chess.Move:
        while self._idx < len(self._moves):
            cand = self._moves[self._idx]
            self._idx += 1
            if cand in board.legal_moves:
                return cand
        return next(iter(board.legal_moves))

    def apply_config(self, config: object) -> None:
        return None

    def stop(self) -> None:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Оффлайн-реплей партии с записью траектории.")
    parser.add_argument(
        "--log-path",
        type=Path,
        default=Path("artifacts/replay_trajectory.jsonl"),
    )
    args = parser.parse_args()

    args.log_path.parent.mkdir(parents=True, exist_ok=True)
    if args.log_path.exists():
        args.log_path.unlink()

    board = chess.Board()
    safety = ThreadSafeSafetyGuard()
    arm = MockArm(safety=safety, log_path=args.log_path)
    arm.connect()

    engine = ReplayEngine(["e7e5", "g8f6"])
    fsm = GameFSM(
        board=board,
        verifier=MoveVerifier(),
        engine=engine,
        planner=KinematicsPlanner(BoardGeometry()),
        arm=arm,
        safety=safety,
        ui_state=SessionState(),
    )

    human_moves = ["e2e4", "g1f3"]
    for step_id, uci in enumerate(human_moves, start=1):
        obs_before = build_observation_from_fen(board.fen(), step_id * 2 - 1)
        next_board = board.copy()
        next_board.push(chess.Move.from_uci(uci))
        obs_after = build_observation_from_fen(next_board.fen(), step_id * 2)

        res = fsm.process_human_turn(obs_before, obs_after)
        print(
            f"#{step_id}: state={res.state.value} "
            f"human={res.human_move_uci} engine={res.engine_move_uci} err={res.error}"
        )

    arm.disconnect()


if __name__ == "__main__":
    main()
