from __future__ import annotations

from fastapi.testclient import TestClient

from chess_arm.ui.server import SessionState, create_app


def test_ui_state_estop_clear_and_engine_update() -> None:
    calls: list[tuple[str, object]] = []
    state = SessionState(mode="mock")

    app = create_app(
        state=state,
        on_estop=lambda reason: calls.append(("estop", reason)),
        on_clear_estop=lambda: calls.append(("clear_estop", None)),
        on_engine_update=lambda skill, move_time: calls.append(
            ("engine", (skill, move_time))),
    )
    client = TestClient(app)

    r0 = client.get("/api/state")
    assert r0.status_code == 200
    body0 = r0.json()
    assert body0["fsm_state"] == "WAIT_HUMAN"
    assert body0["safety_state"] == "ok"
    assert body0["history_uci"] == []

    r_estop = client.post("/api/estop", json={"reason": "test_btn"})
    assert r_estop.status_code == 200
    assert r_estop.json()["status"] == "estop"
    assert ("estop", "test_btn") in calls

    r_eng = client.post(
        "/api/engine", json={"skill_level": 12, "move_time_s": 0.5})
    assert r_eng.status_code == 200
    assert state.skill_level == 12
    assert state.move_time_s == 0.5
    assert ("engine", (12, 0.5)) in calls

    r_clear = client.post("/api/clear-estop")
    assert r_clear.status_code == 200
    assert ("clear_estop", None) in calls


def test_ui_promotion_409_and_confirm() -> None:
    confirmed: list[str] = []
    state = SessionState()
    app = create_app(state=state, on_confirm_promotion=confirmed.append)
    client = TestClient(app)

    r_conflict = client.post("/api/promotion", json={"uci": "e7e8q"})
    assert r_conflict.status_code == 409

    state.pending_promotion_uci = "e7e8q"
    r_ok = client.post("/api/promotion", json={"uci": "e7e8q"})
    assert r_ok.status_code == 200
    assert state.pending_promotion_uci is None
    assert confirmed == ["e7e8q"]


def test_ui_index_and_favicon() -> None:
    app = create_app(SessionState())
    client = TestClient(app)

    r_html = client.get("/")
    assert r_html.status_code == 200
    assert "Chess Arm Pi5 Control UI" in r_html.text

    r_fav = client.get("/favicon.ico")
    assert r_fav.status_code == 204
