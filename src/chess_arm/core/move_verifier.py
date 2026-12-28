from __future__ import annotations

from dataclasses import dataclass
import chess

from chess_arm.domain.errors import (
    AmbiguousMoveError,
    IllegalMoveError,
    MoveVerificationError,
    VisionUncertainError,
)
from chess_arm.domain.models import BoardObservation, CellPrediction


@dataclass(frozen=True)
class VerifierConfig:
    occupied_threshold: float = 0.55
    empty_threshold: float = 0.25
    min_confidence: float = 0.45


@dataclass(frozen=True)
class VerificationResult:
    move: chess.Move
    is_capture: bool
    is_en_passant: bool
    is_castling: bool
    is_promotion: bool
    captured_square: chess.Square | None


def build_observation_from_fen(fen: str, frame_id: int, confidence: float = 0.99) -> BoardObservation:
    board = chess.Board(fen)
    cells: dict[str, CellPrediction] = {}
    for sq in chess.SQUARES:
        sq_name = chess.SQUARE_NAMES[sq]
        piece = board.piece_at(sq)
        cells[sq_name] = CellPrediction(
            square=sq_name,
            occupancy=1.0 if piece is not None else 0.0,
            piece_label=piece.symbol() if piece is not None else None,
            confidence=confidence,
        )
    return BoardObservation(frame_id=frame_id, homography_ok=True, cells=cells)


class MoveVerifier:
    def __init__(self, config: VerifierConfig | None = None) -> None:
        self.config = config or VerifierConfig()

    def _validate_observation(self, obs: BoardObservation) -> None:
        if not obs.homography_ok or len(obs.cells) != 64:
            raise VisionUncertainError(
                "Некорректная гомография или неполное наблюдение 64 клеток.")
        for sq_name in chess.SQUARE_NAMES:
            cell = obs.cells.get(sq_name)
            if cell is None or cell.confidence < self.config.min_confidence:
                raise VisionUncertainError(
                    f"Низкая уверенность распознавания клетки {sq_name}.")

    def _observed_occupancy_set(self, obs: BoardObservation) -> set[chess.Square]:
        occupied: set[chess.Square] = set()
        for sq in chess.SQUARES:
            cell = obs.cells[chess.SQUARE_NAMES[sq]]
            if cell.occupancy >= self.config.occupied_threshold:
                occupied.add(sq)
        return occupied

    def verify_move(
        self,
        board_before: chess.Board,
        obs_before: BoardObservation,
        obs_after: BoardObservation,
        promotion_choice: chess.PieceType | None = None,
    ) -> VerificationResult:
        self._validate_observation(obs_before)
        self._validate_observation(obs_after)

        expected_before = {
            sq for sq in chess.SQUARES if board_before.piece_at(sq) is not None}
        actual_before = self._observed_occupancy_set(obs_before)
        if expected_before != actual_before:
            raise VisionUncertainError(
                "Начальное состояние доски не совпадает с наблюдением.")

        actual_after = self._observed_occupancy_set(obs_after)
        candidates: list[chess.Move] = []

        for move in board_before.legal_moves:
            test_board = board_before.copy()
            test_board.push(move)
            expected_after = {
                sq for sq in chess.SQUARES if test_board.piece_at(sq) is not None}
            if expected_after == actual_after:
                candidates.append(move)

        if not candidates:
            raise IllegalMoveError(
                "Изменения на доске не соответствуют ни одному легальному ходу.")

        unique_base = {(m.from_square, m.to_square) for m in candidates}
        if len(unique_base) > 1:
            raise AmbiguousMoveError(
                candidates, "Найдено несколько разных ходов под наблюдение.")

        promotions = [m for m in candidates if m.promotion is not None]
        if promotions:
            if promotion_choice is None:
                raise AmbiguousMoveError(
                    promotions, "Требуется выбор фигуры для превращения пешки.")
            selected = next(
                (m for m in promotions if m.promotion == promotion_choice), None)
            if selected is None:
                raise IllegalMoveError(
                    "Выбранная фигура превращения недопустима для этого хода.")
            chosen = selected
        else:
            chosen = candidates[0]

        is_capture = board_before.is_capture(chosen)
        is_en_passant = board_before.is_en_passant(chosen)
        is_castling = board_before.is_castling(chosen)
        is_promotion = chosen.promotion is not None

        captured_square: chess.Square | None = None
        if is_en_passant:
            captured_square = chess.square(
                chess.square_file(chosen.to_square),
                chess.square_rank(chosen.from_square),
            )
        elif is_capture:
            captured_square = chosen.to_square

        return VerificationResult(
            move=chosen,
            is_capture=is_capture,
            is_en_passant=is_en_passant,
            is_castling=is_castling,
            is_promotion=is_promotion,
            captured_square=captured_square,
        )


__all__ = [
    "AmbiguousMoveError",
    "IllegalMoveError",
    "MoveVerificationError",
    "VerificationResult",
    "VerifierConfig",
    "VisionUncertainError",
    "build_observation_from_fen",
    "MoveVerifier",
]
