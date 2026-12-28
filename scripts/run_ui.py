from __future__ import annotations

import argparse
import dataclasses
import inspect
import logging
import os
from pathlib import Path
import shutil
import subprocess
import chess
import uvicorn

from chess_arm.adapters.mock.mock_arm import MockArm
from chess_arm.adapters.mock.stub_safety import ThreadSafeSafetyGuard
from chess_arm.core import kinematics_planner as kp_mod
from chess_arm.core.app import AppContainer, build_app
from chess_arm.core.fsm import GameFSM
from chess_arm.core.kinematics_planner import KinematicsPlanner
from chess_arm.core.move_verifier import MoveVerifier
from chess_arm.interfaces.engine import ChessEngine
from chess_arm.ui.server import create_app

logger = logging.getLogger(__name__)


class IdleEngine(ChessEngine):
    """Отладочный движок: автономные ходы отключены, человек ходит за обе стороны."""

    def configure(self, skill_level: int, move_time_s: float) -> None:
        return None

    def choose_move(self, board: chess.Board) -> chess.Move:
        raise RuntimeError(
            "IdleEngine работает в режиме отладки и не делает ходов за робота.")

    def stop(self) -> None:
        return None


class LocalStockfishEngine(ChessEngine):
    """UCI-адаптер поверх локального бинарника Stockfish."""

    def __init__(self, binary_path: str, skill_level: int = 8, move_time_s: float = 0.5) -> None:
        self.binary_path = binary_path
        self.skill_level = skill_level
        self.move_time_s = move_time_s
        self._proc: subprocess.Popen[str] | None = None

    def _resolve_binary(self) -> str | None:
        candidates = [
            os.environ.get("STOCKFISH_PATH", "").strip(),
            self.binary_path,
            "stockfish",
            "stockfish.exe",
            "/usr/games/stockfish",
            "/usr/bin/stockfish",
            "/usr/local/bin/stockfish",
            r"C:\stockfish\stockfish.exe",
            r"C:\Program Files\Stockfish\stockfish.exe",
        ]
        for raw in candidates:
            if not raw:
                continue
            normalized = raw.replace("/", os.sep).replace("\\", os.sep)
            resolved = shutil.which(normalized) or shutil.which(raw)
            if resolved:
                return resolved
            p = Path(normalized)
            if p.is_file():
                return str(p)
        return None

    def start(self) -> None:
        if self._proc is not None:
            return
        resolved = self._resolve_binary()
        if not resolved:
            raise FileNotFoundError(
                f"Бинарник Stockfish не найден (config={self.binary_path}).")
        self._proc = subprocess.Popen(
            [resolved],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        self._send("uci")
        self._wait_for("uciok")
        self.configure(self.skill_level, self.move_time_s)
        self._send("isready")
        self._wait_for("readyok")

    def _send(self, cmd: str) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("Процесс Stockfish не запущен.")
        self._proc.stdin.write(cmd.strip() + "\n")
        self._proc.stdin.flush()

    def _wait_for(self, token: str) -> list[str]:
        if self._proc is None or self._proc.stdout is None:
            raise RuntimeError("Поток вывода Stockfish недоступен.")
        lines: list[str] = []
        while True:
            line = self._proc.stdout.readline()
            if not line:
                raise RuntimeError(
                    f"Stockfish завершился до получения {token}.")
            stripped = line.strip()
            lines.append(stripped)
            if stripped.startswith(token):
                return lines

    def configure(self, skill_level: int, move_time_s: float) -> None:
        self.skill_level = max(0, min(20, int(skill_level)))
        self.move_time_s = max(0.02, float(move_time_s))
        if self._proc is not None:
            self._send(f"setoption name Skill Level value {self.skill_level}")
            self._send("isready")
            self._wait_for("readyok")

    def choose_move(self, board: chess.Board) -> chess.Move:
        if self._proc is None:
            self.start()
        moves = " ".join(m.uci() for m in board.move_stack)
        self._send(
            f"position startpos moves {moves}" if moves else "position startpos")
        movetime_ms = max(20, int(self.move_time_s * 1000))
        self._send(f"go movetime {movetime_ms}")
        lines = self._wait_for("bestmove")
        best_token = lines[-1].split()[1]
        move = chess.Move.from_uci(best_token)
        if move not in board.legal_moves:
            raise RuntimeError(
                f"Stockfish вернул нелегальный ход: {best_token}")
        return move

    def stop(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write("quit\n")
                    proc.stdin.flush()
                except (OSError, ValueError):
                    pass
            try:
                proc.wait(timeout=1.5)
            except Exception:
                if proc.poll() is None:
                    try:
                        proc.kill()
                        proc.wait(timeout=1.0)
                    except (OSError, ValueError, Exception):
                        pass
        finally:
            for stream in (proc.stdin, proc.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except (OSError, ValueError):
                        pass


def _start_stockfish(container: AppContainer, skill_level: int, move_time_s: float) -> LocalStockfishEngine:
    cfg = container.engine_config
    engine = LocalStockfishEngine(
        binary_path=cfg.binary_path,
        skill_level=skill_level,
        move_time_s=move_time_s,
    )
    engine.start()
    return engine


def _build_initial_engine(container: AppContainer) -> tuple[ChessEngine, str]:
    cfg = container.engine_config
    try:
        engine = _start_stockfish(container, cfg.skill_level, cfg.move_time_s)
        logger.info("Stockfish запущен: %s", cfg.binary_path)
        return engine, "stockfish"
    except Exception as exc:
        logger.warning(
            "Stockfish недоступен при старте (%s), по умолчанию IdleEngine.", exc)
        return IdleEngine(), "idle"


def _build_mock_arm(safety: ThreadSafeSafetyGuard) -> MockArm:
    try:
        return MockArm(safety=safety)
    except TypeError:
        return MockArm()


def _try_construct_geometry(cls: object) -> object | None:
    if not inspect.isclass(cls):
        return None
    try:
        return cls()
    except TypeError:
        pass
    if dataclasses.is_dataclass(cls):
        kwargs: dict[str, object] = {}
        for field_info in dataclasses.fields(cls):
            if field_info.default is not dataclasses.MISSING:
                kwargs[field_info.name] = field_info.default
            elif field_info.default_factory is not dataclasses.MISSING:
                kwargs[field_info.name] = field_info.default_factory()
            elif field_info.type in (float, "float"):
                kwargs[field_info.name] = 0.0
            elif field_info.type in (int, "int"):
                kwargs[field_info.name] = 0
        try:
            return cls(**kwargs)
        except TypeError:
            return None
    return None


def _build_planner(container: AppContainer) -> KinematicsPlanner:
    for attr in ("board_geometry", "geometry", "workspace_geometry"):
        val = getattr(container, attr, None)
        if val is not None:
            return KinematicsPlanner(val)
    sig = inspect.signature(KinematicsPlanner.__init__)
    geom_param = sig.parameters.get("geometry")
    candidates: list[object] = []
    if geom_param is not None and inspect.isclass(geom_param.annotation):
        candidates.append(geom_param.annotation)
    for name in (
        "BoardGeometry",
        "PlannerGeometry",
        "KinematicsGeometry",
        "WorkspaceGeometry",
        "GeometryConfig",
    ):
        cls = getattr(kp_mod, name, None)
        if cls is not None and cls not in candidates:
            candidates.append(cls)
    for cls in candidates:
        geom = _try_construct_geometry(cls)
        if geom is not None:
            return KinematicsPlanner(geom)
    raise RuntimeError(
        "Не удалось автоматически собрать geometry для KinematicsPlanner.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Запуск веб-интерфейса Chess Arm Pi5.")
    parser.add_argument("--config", type=Path,
                        default=Path("config/profiles/mock_dev.yaml"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    container = build_app(args.config)
    board = chess.Board()
    safety = ThreadSafeSafetyGuard()
    engine, engine_backend = _build_initial_engine(container)
    # type: ignore[assignment]
    container.ui_state.engine_backend = engine_backend
    container.ui_state.setup_completed = False
    planner = _build_planner(container)
    verifier = MoveVerifier()
    arm = _build_mock_arm(safety)

    fsm = GameFSM(
        board=board,
        verifier=verifier,
        engine=engine,
        planner=planner,
        arm=arm,
        safety=safety,
        ui_state=container.ui_state,
    )

    def _on_session_start(
        requested_backend: str,
        color: str,
        skill_level: int,
        move_time_s: float,
    ) -> dict[str, object]:
        nonlocal engine

        old_engine = engine
        if requested_backend == "stockfish":
            new_engine = _start_stockfish(container, skill_level, move_time_s)
            engine = new_engine
            container.ui_state.engine_backend = "stockfish"
            old_engine.stop()
        elif requested_backend == "idle":
            engine = IdleEngine()
            container.ui_state.engine_backend = "idle"
            old_engine.stop()
        else:
            raise ValueError(f"Неизвестный движок: {requested_backend}")

        fsm.engine = engine
        container.ui_state.skill_level = skill_level
        container.ui_state.move_time_s = move_time_s
        engine.configure(skill_level, move_time_s)

        board.reset()
        fsm.pending_obs_before = None
        fsm.pending_obs_after = None
        fsm.vision_retries = 0
        container.ui_state.pending_promotion_uci = None
        container.ui_state.human_color = color  # type: ignore[assignment]
        fsm.state = fsm.state.__class__.WAIT_HUMAN
        fsm._sync_ui()

        engine_move_uci: str | None = None
        if requested_backend == "stockfish" and color == "black":
            fsm.state = fsm.state.__class__.ENGINE_THINK
            fsm._sync_ui()
            move = engine.choose_move(board)
            if move not in board.legal_moves:
                raise RuntimeError(f"Stockfish вернул нелегальный ход: {move}")
            board.push(move)
            engine_move_uci = move.uci()
            fsm.state = fsm.state.__class__.WAIT_HUMAN
            fsm._sync_ui()

        return {
            "status": "started",
            "engine_backend": container.ui_state.engine_backend,
            "human_color": container.ui_state.human_color,
            "engine_move_uci": engine_move_uci,
            "fen": board.fen(),
        }

    def _on_virtual_move(uci: str) -> dict[str, object]:
        result = fsm.process_virtual_move(uci)
        return {
            "ok": True,
            "state": result.state.value,
            "human_move_uci": result.human_move_uci,
            "engine_move_uci": result.engine_move_uci,
            "fen": result.fen,
            "error": result.error,
        }

    def _on_side_change(color: str) -> dict[str, object]:
        result = fsm.set_human_color(color)
        return {
            "status": "ok",
            "human_color": container.ui_state.human_color,
            "state": result.state.value,
            "engine_move_uci": result.engine_move_uci,
            "fen": result.fen,
        }

    def _on_engine_update(skill_level: int, move_time_s: float) -> None:
        engine.configure(skill_level, move_time_s)

    app = create_app(
        state=container.ui_state,
        on_estop=fsm.trigger_estop,
        on_clear_estop=fsm.clear_estop,
        on_confirm_promotion=lambda uci: fsm.confirm_promotion(uci),
        on_engine_update=_on_engine_update,
        on_virtual_move=_on_virtual_move,
        on_side_change=_on_side_change,
        on_session_start=_on_session_start,
    )

    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    finally:
        engine.stop()


if __name__ == "__main__":
    main()
