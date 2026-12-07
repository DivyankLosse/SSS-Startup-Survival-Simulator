"""Tests for per-visitor sessions and the health endpoint."""

from fastapi.testclient import TestClient

import sessions
from api import app
from sessions import SessionStore

client = TestClient(app)


def _new_session() -> str:
    response = client.post("/sessions")
    assert response.status_code == 200
    return response.json()["session_id"]


def test_health_endpoint_reports_ok() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_sessions_do_not_share_state() -> None:
    first = _new_session()
    second = _new_session()
    assert first != second

    client.post("/reset", json={"seed": 7}, headers={"X-Session-Id": first})
    client.post("/step", json={"action": "increase_marketing"}, headers={"X-Session-Id": first})
    client.post("/reset", json={"seed": 7}, headers={"X-Session-Id": second})

    first_state = client.get("/state", headers={"X-Session-Id": first}).json()
    second_state = client.get("/state", headers={"X-Session-Id": second}).json()
    assert first_state["time_step"] == 1
    assert second_state["time_step"] == 0


def test_unknown_session_is_rejected_with_clear_error() -> None:
    response = client.get("/state", headers={"X-Session-Id": "a" * 30})
    assert response.status_code == 404
    assert "Start a new run" in response.json()["detail"]


def test_malformed_session_id_is_rejected() -> None:
    response = client.post("/step", json={"action": "do_nothing"}, headers={"X-Session-Id": "bad id!"})
    assert response.status_code == 404


def test_invalid_action_on_session_returns_422() -> None:
    session_id = _new_session()
    response = client.post("/step", json={"action": "not_real"}, headers={"X-Session-Id": session_id})
    assert response.status_code == 422


def test_store_evicts_oldest_sessions_past_capacity(monkeypatch) -> None:
    monkeypatch.setattr(sessions, "MAX_SESSIONS", 2)
    store = SessionStore()
    first = store.create()
    store.create()
    store.create()
    assert store.get(first) is None


def test_store_expires_idle_sessions() -> None:
    now = [0.0]
    store = SessionStore(clock=lambda: now[0])
    session_id = store.create()
    now[0] = sessions.SESSION_TTL_SECONDS + 1
    assert store.get(session_id) is None
