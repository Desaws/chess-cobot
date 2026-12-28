from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import chess
import chess.engine


@dataclass(frozen=True)
class EngineConfig:
    binary_path: Path
    skill_level: int = 10            # 0..20
    elo: int | None = None           # если задан, включает UCI_LimitStrength
    depth: int | None = None         # опциональное ограничение глубины
    move_time_s: float = 1.0         # лимит времени на ход
    threads: int = 2
    hash_mb: int = 128


class ChessEngine(Protocol):
    def start(self) -> None: ...
    def choose_move(self, board: chess.Board) -> chess.Move: ...
    def apply_config(self, config: EngineConfig) -> None: ...
    def stop(self) -> None: ...


class StockfishEngine:
    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        self._engine: chess.engine.SimpleEngine | None = None

    def start(self) -> None:
        if self._engine is not None:
            return
        self._engine = chess.engine.SimpleEngine.popen_uci(
            str(self.config.binary_path))
        self.apply_config(self.config)

    def apply_config(self, config: EngineConfig) -> None:
        self.config = config
        if self._engine is None:
            return

        options: dict[str, object] = {
            "Threads": config.threads,
            "Hash": config.hash_mb,
        }
        if config.elo is not None:
            options["UCI_LimitStrength"] = True
            options["UCI_Elo"] = config.elo
        else:
            options["UCI_LimitStrength"] = False
            options["Skill Level"] = max(0, min(20, config.skill_level))

        supported = self._engine.options
        filtered = {k: v for k, v in options.items() if k in supported}
        if filtered:
            self._engine.configure(filtered)

    def choose_move(self, board: chess.Board) -> chess.Move:
        if self._engine is None:
            self.start()
        assert self._engine is not None

        if self.config.depth is not None:
            limit = chess.engine.Limit(
                time=self.config.move_time_s,
                depth=self.config.depth,
            )
        else:
            limit = chess.engine.Limit(time=self.config.move_time_s)

        result = self._engine.play(board, limit)
        if result.move is None:
            raise RuntimeError("Stockfish не вернул ход.")
        return result.move

    def stop(self) -> None:
        if self._engine is not None:
            self._engine.quit()
            self._engine = None

    def __enter__(self) -> "StockfishEngine":
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.stop()
