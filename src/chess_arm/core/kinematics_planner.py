from __future__ import annotations

from dataclasses import dataclass
import chess

from chess_arm.domain.models import MotionStep, MoveExecutionPlan, Pose3D


@dataclass(frozen=True)
class BoardGeometry:
    square_size_mm: float = 45.0
    origin_x_mm: float = 150.0     # центр a1 в базе робота
    origin_y_mm: float = -175.0    # центр a1 в базе робота
    board_z_mm: float = 0.0
    safe_z_mm: float = 110.0
    discard_slots: tuple[Pose3D, ...] = (
        Pose3D(x_mm=380.0, y_mm=-180.0, z_mm=0.0),
        Pose3D(x_mm=380.0, y_mm=-130.0, z_mm=0.0),
        Pose3D(x_mm=380.0, y_mm=-80.0, z_mm=0.0),
        Pose3D(x_mm=380.0, y_mm=-30.0, z_mm=0.0),
    )
    piece_heights_mm: dict[str, float] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.piece_heights_mm is None:
            object.__setattr__(
                self,
                "piece_heights_mm",
                {"p": 35.0, "n": 48.0, "b": 55.0, "r": 50.0, "q": 65.0, "k": 75.0},
            )

    def square_center_xy(self, square: str) -> tuple[float, float]:
        idx = chess.parse_square(square)
        file_i = chess.square_file(idx)
        rank_i = chess.square_rank(idx)
        return (
            self.origin_x_mm + file_i * self.square_size_mm,
            self.origin_y_mm + rank_i * self.square_size_mm,
        )


class KinematicsPlanner:
    def __init__(self, geometry: BoardGeometry) -> None:
        self.geometry = geometry
        self._discard_idx = 0

    def plan_move(self, board: chess.Board, move: chess.Move) -> MoveExecutionPlan:
        steps: list[MotionStep] = []
        requires_discard = False

        if board.is_castling(move):
            king_from = chess.square_name(move.from_square)
            king_to = chess.square_name(move.to_square)
            rank = chess.square_rank(move.from_square)
            if chess.square_file(move.to_square) == 6:
                rook_from = chess.square_name(chess.square(7, rank))
                rook_to = chess.square_name(chess.square(5, rank))
            else:
                rook_from = chess.square_name(chess.square(0, rank))
                rook_to = chess.square_name(chess.square(3, rank))

            steps.extend(self._pick_and_place(
                board, king_from, king_to, tag="castling_king"))
            steps.extend(self._pick_and_place(
                board, rook_from, rook_to, tag="castling_rook"))
            return MoveExecutionPlan(
                uci=move.uci(),
                steps=tuple(steps),
                requires_discard_zone=False,
                metadata={"type": "castling"},
            )

        captured_sq: str | None = None
        if board.is_en_passant(move):
            ep_rank = chess.square_rank(move.from_square)
            captured_sq = chess.square_name(
                chess.square(chess.square_file(move.to_square), ep_rank)
            )
        elif board.is_capture(move):
            captured_sq = chess.square_name(move.to_square)

        if captured_sq is not None:
            discard_pose = self._next_discard_pose()
            steps.extend(self._pick_to_pose(board, captured_sq,
                         discard_pose, tag="capture_pick"))
            requires_discard = True

        from_sq = chess.square_name(move.from_square)
        to_sq = chess.square_name(move.to_square)
        steps.extend(self._pick_and_place(
            board, from_sq, to_sq, tag="move_piece"))

        return MoveExecutionPlan(
            uci=move.uci(),
            steps=tuple(steps),
            requires_discard_zone=requires_discard,
            metadata={"type": "promotion" if move.promotion else "standard"},
        )

    def _piece_height_for_square(self, board: chess.Board, square: str) -> float:
        piece = board.piece_at(chess.parse_square(square))
        if piece is None:
            return 35.0
        return self.geometry.piece_heights_mm.get(piece.symbol().lower(), 45.0)

    def _pick_and_place(
        self, board: chess.Board, from_sq: str, to_sq: str, *, tag: str
    ) -> list[MotionStep]:
        x1, y1 = self.geometry.square_center_xy(from_sq)
        x2, y2 = self.geometry.square_center_xy(to_sq)
        h = self._piece_height_for_square(board, from_sq)
        z_safe = max(self.geometry.safe_z_mm,
                     self.geometry.board_z_mm + h + 25.0)
        z_grasp = self.geometry.board_z_mm + h * 0.55

        return [
            MotionStep("move_xy", Pose3D(x1, y1, z_safe),
                       speed_mm_s=180.0, tag=f"{tag}_approach"),
            MotionStep("move_z", Pose3D(x1, y1, z_grasp),
                       speed_mm_s=70.0, tag=f"{tag}_descend"),
            MotionStep("grip", tag=f"{tag}_grip"),
            MotionStep("move_z", Pose3D(x1, y1, z_safe),
                       speed_mm_s=90.0, tag=f"{tag}_lift"),
            MotionStep("move_xy", Pose3D(x2, y2, z_safe),
                       speed_mm_s=180.0, tag=f"{tag}_transit"),
            MotionStep("move_z", Pose3D(
                x2, y2, self.geometry.board_z_mm + 4.0), speed_mm_s=70.0, tag=f"{tag}_place"),
            MotionStep("release", tag=f"{tag}_release"),
            MotionStep("move_z", Pose3D(x2, y2, z_safe),
                       speed_mm_s=110.0, tag=f"{tag}_retreat"),
        ]

    def _pick_to_pose(
        self, board: chess.Board, from_sq: str, target: Pose3D, *, tag: str
    ) -> list[MotionStep]:
        x1, y1 = self.geometry.square_center_xy(from_sq)
        h = self._piece_height_for_square(board, from_sq)
        z_safe = max(self.geometry.safe_z_mm,
                     self.geometry.board_z_mm + h + 25.0)
        z_grasp = self.geometry.board_z_mm + h * 0.55

        return [
            MotionStep("move_xy", Pose3D(x1, y1, z_safe),
                       speed_mm_s=180.0, tag=f"{tag}_approach"),
            MotionStep("move_z", Pose3D(x1, y1, z_grasp),
                       speed_mm_s=70.0, tag=f"{tag}_descend"),
            MotionStep("grip", tag=f"{tag}_grip"),
            MotionStep("move_z", Pose3D(x1, y1, z_safe),
                       speed_mm_s=90.0, tag=f"{tag}_lift"),
            MotionStep("move_xy", Pose3D(target.x_mm, target.y_mm,
                       z_safe), speed_mm_s=180.0, tag=f"{tag}_transit"),
            MotionStep("move_z", Pose3D(target.x_mm, target.y_mm,
                       target.z_mm + 4.0), speed_mm_s=70.0, tag=f"{tag}_place"),
            MotionStep("release", tag=f"{tag}_release"),
            MotionStep("move_z", Pose3D(target.x_mm, target.y_mm,
                       z_safe), speed_mm_s=110.0, tag=f"{tag}_retreat"),
        ]

    def _next_discard_pose(self) -> Pose3D:
        slots = self.geometry.discard_slots
        pose = slots[self._discard_idx % len(slots)]
        self._discard_idx += 1
        return pose
