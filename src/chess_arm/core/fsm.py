from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import chess

from chess_arm.adapters.mock.stub_safety import ThreadSafeSafetyGuard
from chess_arm.core.kinematics_planner import KinematicsPlanner
from chess_arm.core.move_verifier import MoveVerifier, build_observation_from_fen
from chess_arm.domain.errors import (
    AmbiguousMoveError,
    EStopActiveError,
    HandIntrusionError,
    IllegalMoveError,
    MoveVerificationError,
    VisionUncertainError,
)
from chess_arm.domain.models import BoardObservation, SafetyState
from chess_arm.interfaces.arm import ArmController
from chess_arm.interfaces.engine import ChessEngine
from chess_arm.ui.server import SessionState


class GameState(str, Enum):
    WAIT_HUMAN = "WAIT_HUMAN"
    VERIFY_HUMAN = "VERIFY_HUMAN"
    WAIT_PROMOTION = "WAIT_PROMOTION"
    ENGINE_THINK = "ENGINE_THINK"
    PLAN_ROBOT = "PLAN_ROBOT"
    EXEC_ROBOT = "EXEC_ROBOT"
    HAND_PAUSE = "HAND_PAUSE"
    ERROR_RETRY = "ERROR_RETRY"
    ESTOP = "ESTOP"
    GAME_OVER = "GAME_OVER"


@dataclass(frozen=True)
class TurnResult:
    state: GameState
    human_move_uci: str | None = None
    engine_move_uci: str | None = None
    fen: str = ""
    error: str | None = None


class GameFSM:
    def __init__(
        self,
        board: chess.Board,
        verifier: MoveVerifier,
        engine: ChessEngine,
        planner: KinematicsPlanner,
        arm: ArmController,
        safety: ThreadSafeSafetyGuard,
        ui_state: SessionState,
        max_vision_retries: int = 3,
    ) -> None:
        self.board = board
        self.verifier = verifier
        self.engine = engine
        self.planner = planner
        self.arm = arm
        self.safety = safety
        self.ui_state = ui_state
        self.max_vision_retries = max_vision_retries
        self.state = GameState.WAIT_HUMAN
        self.vision_retries = 0
        self.pending_obs_before: BoardObservation | None = None
        self.pending_obs_after: BoardObservation | None = None
        self._sync_ui()

    def _human_turn_color(self) -> chess.Color:
        return chess.BLACK if self.ui_state.human_color == "black" else chess.WHITE

    def _is_debug_idle_engine(self) -> bool:
        return self.ui_state.engine_backend == "idle"

    def _sync_ui(self, error: str | None = None) -> None:
        self.ui_state.fsm_state = self.state.value
        self.ui_state.safety_state = self.safety.state().value
        self.ui_state.fen = self.board.fen()
        self.ui_state.last_error = error
        self.ui_state.history_uci = [m.uci() for m in self.board.move_stack]
        self.ui_state.last_move_uci = self.board.peek(
        ).uci() if self.board.move_stack else None

    def set_human_color(self, color: str) -> TurnResult:
        if color not in ("white", "black"):
            raise IllegalMoveError(f"Некорректный цвет: {color}")
        if self.safety.state() == SafetyState.ESTOP:
            raise EStopActiveError("E-STOP активен.")
        if self.board.move_stack:
            raise IllegalMoveError(
                "Смена цвета доступна только до начала партии.")
        self.ui_state.human_color = color
        self._sync_ui()
        return TurnResult(state=self.state, fen=self.board.fen())

    def trigger_estop(self, reason: str) -> None:
        self.safety.trigger_estop(reason)
        self.arm.stop_immediate()
        self.state = GameState.ESTOP
        self._sync_ui(error=reason)

    def clear_estop(self) -> None:
        self.safety.clear_estop(operator_ack=True)
        self.state = GameState.WAIT_HUMAN
        self._sync_ui(error=None)

    def process_human_turn(
        self,
        obs_before: BoardObservation,
        obs_after: BoardObservation,
        promotion_choice: chess.PieceType | None = None,
    ) -> TurnResult:
        if self.safety.state() == SafetyState.ESTOP:
            self.state = GameState.ESTOP
            self._sync_ui(error="E-STOP активен.")
            return TurnResult(state=self.state, fen=self.board.fen(), error="E-STOP активен.")

        self.state = GameState.VERIFY_HUMAN
        try:
            ver = self.verifier.verify_move(
                board_before=self.board,
                obs_before=obs_before,
                obs_after=obs_after,
                promotion_choice=promotion_choice,
            )
        except AmbiguousMoveError as exc:
            self.pending_obs_before = obs_before
            self.pending_obs_after = obs_after
            self.state = GameState.WAIT_PROMOTION
            self.ui_state.pending_promotion_uci = exc.candidates[0].uci()
            self._sync_ui(error=str(exc))
            return TurnResult(state=self.state, fen=self.board.fen(), error=str(exc))
        except VisionUncertainError as exc:
            self.vision_retries += 1
            if self.vision_retries >= self.max_vision_retries:
                self.state = GameState.ERROR_RETRY
                self._sync_ui(error=f"Превышен лимит ретраев CV: {exc}")
                return TurnResult(state=self.state, fen=self.board.fen(), error=str(exc))
            self.state = GameState.WAIT_HUMAN
            self._sync_ui(error=f"Ретрай CV #{self.vision_retries}: {exc}")
            return TurnResult(state=self.state, fen=self.board.fen(), error=str(exc))
        except MoveVerificationError as exc:
            self.state = GameState.ERROR_RETRY
            self._sync_ui(error=str(exc))
            return TurnResult(state=self.state, fen=self.board.fen(), error=str(exc))

        self.vision_retries = 0
        self.pending_obs_before = None
        self.pending_obs_after = None
        self.ui_state.pending_promotion_uci = None

        self.board.push(ver.move)
        if self.board.is_game_over(claim_draw=True):
            self.state = GameState.GAME_OVER
            self._sync_ui()
            return TurnResult(state=self.state, human_move_uci=ver.move.uci(), fen=self.board.fen())

        if self._is_debug_idle_engine():
            self.state = GameState.WAIT_HUMAN
            self._sync_ui()
            return TurnResult(state=self.state, human_move_uci=ver.move.uci(), fen=self.board.fen())

        self.state = GameState.ENGINE_THINK
        engine_move = self.engine.choose_move(self.board)

        self.state = GameState.PLAN_ROBOT
        plan = self.planner.plan_move(self.board, engine_move)

        self.state = GameState.EXEC_ROBOT
        try:
            self.arm.execute_plan(plan)
        except HandIntrusionError as exc:
            self.state = GameState.HAND_PAUSE
            self._sync_ui(error=str(exc))
            return TurnResult(
                state=self.state,
                human_move_uci=ver.move.uci(),
                engine_move_uci=engine_move.uci(),
                fen=self.board.fen(),
                error=str(exc),
            )
        except EStopActiveError as exc:
            self.state = GameState.ESTOP
            self._sync_ui(error=str(exc))
            return TurnResult(
                state=self.state,
                human_move_uci=ver.move.uci(),
                engine_move_uci=engine_move.uci(),
                fen=self.board.fen(),
                error=str(exc),
            )

        self.board.push(engine_move)
        self.state = GameState.GAME_OVER if self.board.is_game_over(
            claim_draw=True) else GameState.WAIT_HUMAN
        self._sync_ui()
        return TurnResult(
            state=self.state,
            human_move_uci=ver.move.uci(),
            engine_move_uci=engine_move.uci(),
            fen=self.board.fen(),
        )

    def process_virtual_move(self, move_uci: str) -> TurnResult:
        """Обработка хода человека в mock_dev. В режиме IdleEngine ход разрешён за обе стороны."""
        if self.ui_state.mode not in ("mock", "mock_dev"):
            raise IllegalMoveError(
                "Виртуальные ходы разрешены только в mock_dev.")
        if self.state != GameState.WAIT_HUMAN:
            raise IllegalMoveError(
                f"Игра не ожидает ход человека: {self.state.value}")
        if self.safety.state() == SafetyState.ESTOP:
            raise EStopActiveError("E-STOP активен.")
        if not self._is_debug_idle_engine() and self.board.turn != self._human_turn_color():
            raise IllegalMoveError(
                f"Сейчас ход стороны {self.ui_state.human_color}.")

        try:
            move = chess.Move.from_uci(move_uci.strip().lower())
        except ValueError as exc:
            raise IllegalMoveError(f"Некорректный UCI: {move_uci}") from exc

        if move not in self.board.legal_moves:
            raise IllegalMoveError(f"Недопустимый ход: {move_uci}")

        self.ui_state.pending_promotion_uci = None
        self.board.push(move)

        if self.board.is_game_over(claim_draw=True):
            self.state = GameState.GAME_OVER
            self._sync_ui()
            return TurnResult(state=self.state, human_move_uci=move.uci(), fen=self.board.fen())

        if self._is_debug_idle_engine():
            self.state = GameState.WAIT_HUMAN
            self._sync_ui()
            return TurnResult(state=self.state, human_move_uci=move.uci(), fen=self.board.fen())

        self.state = GameState.ENGINE_THINK
        self._sync_ui()

        try:
            engine_move = self.engine.choose_move(self.board)
            if engine_move not in self.board.legal_moves:
                raise IllegalMoveError(
                    f"Engine returned illegal move: {engine_move}")
            self.board.push(engine_move)
        except Exception as exc:
            self.board.pop()
            self.state = GameState.ERROR_RETRY
            self._sync_ui(error=f"Ошибка Engine: {exc}")
            raise

        self.state = GameState.GAME_OVER if self.board.is_game_over(
            claim_draw=True) else GameState.WAIT_HUMAN
        self._sync_ui()
        return TurnResult(
            state=self.state,
            human_move_uci=move.uci(),
            engine_move_uci=engine_move.uci(),
            fen=self.board.fen(),
        )

    def confirm_promotion(self, promotion_uci: str) -> TurnResult:
        if self.pending_obs_before is None or self.pending_obs_after is None:
            raise IllegalMoveError(
                "Нет сохранённого наблюдения для завершения промоушена.")
        move = chess.Move.from_uci(promotion_uci)
        return self.process_human_turn(
            self.pending_obs_before,
            self.pending_obs_after,
            promotion_choice=move.promotion,
        )

    def sync_observation_fallback(self, fen: str, frame_id: int) -> BoardObservation:
        return build_observation_from_fen(fen, frame_id)
