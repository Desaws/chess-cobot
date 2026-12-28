from __future__ import annotations

import chess


class ChessArmError(Exception):
    """Базовое доменное исключение проекта."""


class VisionUncertainError(ChessArmError):
    """Недостаточная уверенность распознавания клеток или сбой гомографии."""


class MoveVerificationError(ChessArmError):
    """Ошибка сверки хода с правилами шахмат."""


class IllegalMoveError(MoveVerificationError):
    """Изменения на доске не соответствуют ни одному легальному ходу."""


class AmbiguousMoveError(MoveVerificationError):
    """Под изменения подходит несколько легальных ходов (например, промоушен)."""

    def __init__(self, candidates: list[chess.Move], message: str = "") -> None:
        super().__init__(
            message or f"Неоднозначный ход: {[m.uci() for m in candidates]}")
        self.candidates = candidates


class CalibrationError(ChessArmError):
    """Ошибка калибровки камеры, доски или выхода за рабочую зону."""


class SafetyError(ChessArmError):
    """Нарушение условий безопасности."""


class EStopActiveError(SafetyError):
    """Аварийная остановка активна."""


class HandIntrusionError(SafetyError):
    """Рука человека находится в рабочей зоне над доской."""
