from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Literal

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from chess_arm.domain.errors import EStopActiveError, IllegalMoveError


@dataclass
class SessionState:
    mode: str = "mock"
    fen: str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    fsm_state: str = "WAIT_HUMAN"
    safety_state: str = "ok"
    human_color: Literal["white", "black"] = "white"
    engine_backend: Literal["stockfish", "idle"] = "idle"
    setup_completed: bool = False
    last_move_uci: str | None = None
    pending_promotion_uci: str | None = None
    last_error: str | None = None
    history_uci: list[str] = field(default_factory=list)
    skill_level: int = 8
    move_time_s: float = 0.5


class MoveRequest(BaseModel):
    uci: str = Field(min_length=4, max_length=5)


class SideRequest(BaseModel):
    color: Literal["white", "black"]


class SessionStartRequest(BaseModel):
    engine_backend: Literal["stockfish", "idle"]
    color: Literal["white", "black"] = "white"
    skill_level: int = Field(default=8, ge=0, le=20)
    move_time_s: float = Field(default=0.5, gt=0.01, le=10.0)


class EStopRequest(BaseModel):
    reason: str = Field(default="ui_estop", min_length=1, max_length=120)


class PromotionRequest(BaseModel):
    uci: str = Field(min_length=4, max_length=5)


class EngineConfigRequest(BaseModel):
    skill_level: int = Field(ge=0, le=20)
    move_time_s: float = Field(gt=0.01, le=10.0)


_INDEX_HTML = """<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Chess Arm Pi5 Control UI</title>
  <style>
    body { font-family: system-ui, sans-serif; margin: 24px; background: #11151c; color: #e8eef7; }
    .row { display: flex; gap: 24px; flex-wrap: wrap; align-items: flex-start; }
    .board-wrap { display: inline-grid; grid-template-columns: 24px auto; grid-template-rows: auto 24px; gap: 4px; align-items: center; }
    .ranks { display: grid; grid-template-rows: repeat(8, 52px); font-size: 13px; color: #9fb0c7; text-align: center; }
    .ranks div { display: flex; align-items: center; justify-content: center; }
    .files { grid-column: 2; display: grid; grid-template-columns: repeat(8, 52px); font-size: 13px; color: #9fb0c7; text-align: center; }
    .files div { display: flex; align-items: center; justify-content: center; }
    .board { display: grid; grid-template-columns: repeat(8, 52px); border: 2px solid #3c485c; }
    .sq { width: 52px; height: 52px; display: flex; align-items: center; justify-content: center; user-select: none; }
    .light { background: #dce2ec; }
    .dark { background: #5a6d85; }
    .piece {
      display: inline-flex; align-items: center; justify-content: center;
      width: 40px; height: 40px; border-radius: 999px; font-size: 30px; line-height: 1;
      font-family: "Segoe UI Symbol", "Noto Sans Symbols 2", "DejaVu Sans", sans-serif;
    }
    .piece-white { color: #ffffff; background: rgba(20, 24, 32, 0.35); text-shadow: 0 1px 1px #000000; }
    .piece-black { color: #0d1117; background: rgba(255, 255, 255, 0.45); }
    .panel { min-width: 350px; background: #1a212c; padding: 16px; border-radius: 8px; border: 1px solid #2e3a4d; }
    .setup-card { max-width: 440px; background: #1a212c; padding: 20px; border-radius: 10px; border: 1px solid #2e3a4d; }
    .field { margin-top: 12px; display: flex; flex-direction: column; gap: 6px; }
    button { padding: 8px 14px; margin: 4px 6px 4px 0; cursor: pointer; border-radius: 6px; border: 1px solid #485870; background: #263142; color: #fff; }
    button:disabled { opacity: 0.45; cursor: not-allowed; }
    button.primary { background: #2b6cb0; border-color: #4299e1; font-weight: 600; }
    button.danger { background: #9e2a2b; border-color: #c94a4b; }
    input, select { padding: 6px 8px; background: #11151c; color: #fff; border: 1px solid #485870; border-radius: 4px; }
    input:disabled { opacity: 0.5; cursor: not-allowed; }
    input.short { width: 96px; }
    .info { margin-top: 8px; padding: 8px 10px; border-radius: 6px; background: #223044; border: 1px solid #48658a; color: #d8e8ff; font-size: 13px; display: none; }
    pre { white-space: pre-wrap; word-break: break-word; font-size: 12px; background: #11151c; padding: 10px; border-radius: 6px; }
  </style>
</head>
<body>
  <h2>Chess Arm Pi5 Control UI</h2>

  <div id="setupScreen" class="setup-card" style="display:none;">
    <h3>Настройка партии перед запуском</h3>
    <div class="field">
      <label for="setupEngine">Движок</label>
      <select id="setupEngine" onchange="toggleStockfishFields()">
        <option value="stockfish">Stockfish</option>
        <option value="idle">IdleEngine (отладка, оба цвета вручную)</option>
      </select>
    </div>
    <div id="stockfishOptions">
      <div class="field">
        <label for="setupColor">Сторона игрока</label>
        <select id="setupColor">
          <option value="white">Белые</option>
          <option value="black">Чёрные</option>
        </select>
      </div>
      <div class="field">
        <label for="setupSkill">Уровень сложности (Skill 0–20)</label>
        <input id="setupSkill" type="number" min="0" max="20" value="8" />
      </div>
      <div class="field">
        <label for="setupTime">Время на ход (с)</label>
        <input id="setupTime" type="number" step="0.1" min="0.05" max="10" value="0.5" />
      </div>
    </div>
    <div style="margin-top: 16px;">
      <button class="primary" onclick="startSession()">Начать партию</button>
    </div>
  </div>

  <div id="gameScreen" class="row" style="display:none;">
    <div class="board-wrap">
      <div id="ranks" class="ranks"></div>
      <div id="board" class="board"></div>
      <div id="files" class="files"></div>
    </div>
    <div class="panel">
      <div>
        <button class="danger" onclick="triggerEstop()">E-STOP</button>
        <button onclick="clearEstop()">Снять E-STOP</button>
        <button onclick="openSetup()">Сменить настройки</button>
      </div>
      <div id="engineInfo" class="info">
        Режим отладки (IdleEngine): Stockfish не подключён, робот не ходит сам — можно делать ходы за обе стороны.
      </div>
      <div style="margin-top: 10px;">
        <label>Skill: <input id="skill" class="short" type="number" min="0" max="20" value="8" /></label>
        <label>Time (s): <input id="mtime" class="short" type="number" step="0.1" min="0.05" max="10" value="0.5" /></label>
        <button id="applyEngineBtn" onclick="updateEngine()">Применить</button>
      </div>
      <div style="margin-top: 10px;">
        <input id="moveUci" class="short" type="text" placeholder="e2e4" minlength="4" maxlength="5" onkeydown="if(event.key==='Enter')submitMove()" />
        <button onclick="submitMove()">Сделать ход</button>
      </div>
      <div style="margin-top: 10px;">
        <input id="promoUci" class="short" type="text" placeholder="e7e8q" minlength="4" maxlength="5" />
        <button onclick="confirmPromo()">Подтвердить промоушен</button>
      </div>
      <pre id="stateBox">Загрузка...</pre>
    </div>
  </div>

  <script>
    const GLYPHS = {
      K: "♔", Q: "♕", R: "♖", B: "♗", N: "♘", P: "♙",
      k: "♚", q: "♛", r: "♜", b: "♝", n: "♞", p: "♟",
    };
    let forceSetup = false;
    let engineEditing = false;

    const skillInput = document.getElementById("skill");
    const mtimeInput = document.getElementById("mtime");
    skillInput.addEventListener("focus", () => { engineEditing = true; });
    skillInput.addEventListener("blur", () => { engineEditing = false; });
    mtimeInput.addEventListener("focus", () => { engineEditing = true; });
    mtimeInput.addEventListener("blur", () => { engineEditing = false; });

    function toggleStockfishFields() {
      const eng = document.getElementById("setupEngine").value;
      document.getElementById("stockfishOptions").style.display = eng === "stockfish" ? "block" : "none";
    }

    function openSetup() {
      forceSetup = true;
      document.getElementById("setupScreen").style.display = "block";
      document.getElementById("gameScreen").style.display = "none";
      toggleStockfishFields();
    }

    function renderCoords(flip) {
      const ranks = flip ? ["1","2","3","4","5","6","7","8"] : ["8","7","6","5","4","3","2","1"];
      const files = flip ? ["h","g","f","e","d","c","b","a"] : ["a","b","c","d","e","f","g","h"];
      document.getElementById("ranks").innerHTML = ranks.map(r => `<div>${r}</div>`).join("");
      document.getElementById("files").innerHTML = files.map(f => `<div>${f}</div>`).join("");
    }

    function renderBoard(fen, humanColor) {
      const flip = humanColor === "black";
      renderCoords(flip);
      const rows = fen.split(" ")[0].split("/");
      const orderedRows = flip ? [...rows].reverse() : rows;
      const el = document.getElementById("board");
      el.innerHTML = "";
      orderedRows.forEach((row, r) => {
        const squares = [];
        for (const ch of row) {
          if (/[1-8]/.test(ch)) {
            const n = Number(ch);
            for (let i = 0; i < n; i++) squares.push(null);
          } else {
            squares.push(ch);
          }
        }
        const orderedSq = flip ? [...squares].reverse() : squares;
        orderedSq.forEach((ch, f) => {
          const sq = document.createElement("div");
          sq.className = "sq " + ((r + f) % 2 === 0 ? "light" : "dark");
          if (ch) {
            const span = document.createElement("span");
            span.textContent = GLYPHS[ch] || ch;
            const isWhite = ch === ch.toUpperCase();
            span.className = "piece " + (isWhite ? "piece-white" : "piece-black");
            sq.appendChild(span);
          }
          el.appendChild(sq);
        });
      });
    }

    async function startSession() {
      const payload = {
        engine_backend: document.getElementById("setupEngine").value,
        color: document.getElementById("setupColor").value,
        skill_level: Number(document.getElementById("setupSkill").value),
        move_time_s: Number(document.getElementById("setupTime").value),
      };
      const resp = await fetch("/api/session/start", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(payload)
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        alert(data.detail || "Не удалось запустить партию");
        return;
      }
      forceSetup = false;
      engineEditing = false;
      await refresh();
    }

    async function refresh() {
      const resp = await fetch("/api/state");
      const data = await resp.json();
      const showSetup = forceSetup || !data.setup_completed;
      document.getElementById("setupScreen").style.display = showSetup ? "block" : "none";
      document.getElementById("gameScreen").style.display = showSetup ? "none" : "flex";
      if (!showSetup) {
        renderBoard(data.fen, data.human_color || "white");
        const isIdle = data.engine_backend === "idle";
        document.getElementById("engineInfo").style.display = isIdle ? "block" : "none";
        if (!engineEditing) {
          if (typeof data.skill_level === "number") skillInput.value = data.skill_level;
          if (typeof data.move_time_s === "number") mtimeInput.value = data.move_time_s;
        }
        skillInput.disabled = isIdle;
        mtimeInput.disabled = isIdle;
        document.getElementById("applyEngineBtn").disabled = isIdle;
      }
      document.getElementById("stateBox").textContent = JSON.stringify(data, null, 2);
    }

    async function triggerEstop() {
      await fetch("/api/estop", { method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({reason: "ui_button"}) });
      await refresh();
    }
    async function clearEstop() {
      await fetch("/api/clear-estop", { method: "POST" });
      await refresh();
    }
    async function submitMove() {
      const input = document.getElementById("moveUci");
      const uci = input.value.trim().toLowerCase();
      if (!/^[a-h][1-8][a-h][1-8][qrbn]?$/.test(uci)) {
        alert("Введите корректный UCI-ход, например e2e4");
        return;
      }
      const resp = await fetch("/api/move", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({uci})
      });
      const result = await resp.json();
      if (!resp.ok) {
        alert(result.detail || "Ошибка выполнения хода");
        return;
      }
      input.value = "";
      await refresh();
    }
    async function confirmPromo() {
      const input = document.getElementById("promoUci");
      const uci = input.value.trim().toLowerCase();
      if (!/^[a-h][1-8][a-h][1-8][qrbn]$/.test(uci)) {
        alert("Введите корректный UCI промоушена, например e7e8q");
        return;
      }
      const resp = await fetch("/api/promotion", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({uci})
      });
      const result = await resp.json();
      if (!resp.ok) {
        alert(result.detail || "Ошибка подтверждения промоушена");
        return;
      }
      input.value = "";
      await refresh();
    }
    async function updateEngine() {
      const skill_level = Number(skillInput.value);
      const move_time_s = Number(mtimeInput.value);
      const resp = await fetch("/api/engine", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({skill_level, move_time_s})
      });
      const result = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        alert(result.detail || "Не удалось обновить настройки движка");
        return;
      }
      engineEditing = false;
      await refresh();
    }
    toggleStockfishFields();
    refresh();
    setInterval(refresh, 1500);
  </script>
</body>
</html>
"""


def create_app(
    state: SessionState,
    on_estop: Callable[[str], None] | None = None,
    on_clear_estop: Callable[[], None] | None = None,
    on_confirm_promotion: Callable[[str], None] | None = None,
    on_engine_update: Callable[[int, float], None] | None = None,
    on_virtual_move: Callable[[str], dict[str, object]] | None = None,
    on_side_change: Callable[[str], dict[str, object]] | None = None,
    on_session_start: Callable[[str, str, int, float],
                               dict[str, object]] | None = None,
) -> FastAPI:
    app = FastAPI(title="Chess Arm Pi5 Control UI")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return _INDEX_HTML

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> Response:
        return Response(status_code=204)

    @app.get("/api/state")
    def get_state() -> dict[str, object]:
        return {
            "mode": state.mode,
            "fen": state.fen,
            "fsm_state": state.fsm_state,
            "safety_state": state.safety_state,
            "human_color": state.human_color,
            "engine_backend": state.engine_backend,
            "setup_completed": state.setup_completed,
            "last_move_uci": state.last_move_uci,
            "pending_promotion_uci": state.pending_promotion_uci,
            "last_error": state.last_error,
            "history_uci": list(state.history_uci),
            "skill_level": state.skill_level,
            "move_time_s": state.move_time_s,
        }

    @app.post("/api/session/start")
    def post_session_start(req: SessionStartRequest) -> dict[str, object]:
        if state.mode == "live":
            raise HTTPException(
                status_code=403, detail="В LIVE-режиме настройка сессии через UI недоступна.")
        try:
            if on_session_start is not None:
                res = on_session_start(
                    req.engine_backend, req.color, req.skill_level, req.move_time_s)
                state.setup_completed = True
                return res
            state.engine_backend = req.engine_backend
            state.human_color = req.color
            state.skill_level = req.skill_level
            state.move_time_s = req.move_time_s
            state.setup_completed = True
            return {"status": "started", "engine_backend": state.engine_backend, "human_color": state.human_color}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/side")
    def post_side(req: SideRequest) -> dict[str, object]:
        if state.mode == "live":
            raise HTTPException(
                status_code=403, detail="В LIVE-режиме смена стороны недоступна.")
        if state.history_uci:
            raise HTTPException(
                status_code=409, detail="Смена цвета доступна только до первого хода.")
        try:
            if on_side_change is not None:
                return on_side_change(req.color)
            state.human_color = req.color
            return {"status": "ok", "human_color": state.human_color}
        except IllegalMoveError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except EStopActiveError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/estop")
    def post_estop(req: EStopRequest) -> dict[str, str]:
        if on_estop is not None:
            on_estop(req.reason)
        else:
            state.safety_state = "estop"
            state.fsm_state = "ESTOP"
            state.last_error = req.reason
        return {"status": "estop", "reason": req.reason}

    @app.post("/api/clear-estop")
    def post_clear_estop() -> dict[str, str]:
        if on_clear_estop is not None:
            on_clear_estop()
        else:
            state.safety_state = "ok"
            state.fsm_state = "WAIT_HUMAN"
            state.last_error = None
        return {"status": "ok"}

    @app.post("/api/promotion")
    def post_promotion(req: PromotionRequest) -> dict[str, str]:
        if state.pending_promotion_uci is None:
            raise HTTPException(
                status_code=409, detail="Нет ожидающего промоушена.")
        if on_confirm_promotion is not None:
            on_confirm_promotion(req.uci)
        state.pending_promotion_uci = None
        return {"status": "confirmed", "uci": req.uci}

    @app.post("/api/move")
    def post_move(req: MoveRequest) -> dict[str, object]:
        if state.mode == "live":
            raise HTTPException(
                status_code=403, detail="В LIVE-режиме ходы выполняются физически.")
        if on_virtual_move is None:
            raise HTTPException(
                status_code=503, detail="Обработчик виртуальных ходов не подключён.")
        uci = req.uci.strip().lower()
        try:
            return on_virtual_move(uci)
        except IllegalMoveError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except EStopActiveError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"Ошибка обработки хода: {exc}") from exc

    @app.post("/api/engine")
    def post_engine(req: EngineConfigRequest) -> dict[str, object]:
        if state.engine_backend == "idle":
            raise HTTPException(
                status_code=409,
                detail="В режиме IdleEngine настройки сложности и времени недоступны.",
            )
        state.skill_level = req.skill_level
        state.move_time_s = req.move_time_s
        if on_engine_update is not None:
            on_engine_update(req.skill_level, req.move_time_s)
        return {
            "status": "updated",
            "skill_level": state.skill_level,
            "move_time_s": state.move_time_s,
            "engine_backend": state.engine_backend,
        }

    return app


def create_default_app() -> FastAPI:
    return create_app(SessionState())
