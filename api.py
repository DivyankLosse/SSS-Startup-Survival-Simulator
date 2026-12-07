"""FastAPI application for the Startup Survival Simulator."""

import os
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles

from baseline import run_baseline
from env import StartupEnv
from grader import grade
from models import ResetRequest, StepRequest
from sessions import SessionStore
from tasks import get_tasks

app = FastAPI(
    title="Startup Survival Simulator",
    description="OpenEnv-style startup decision environment for robust agent evaluation.",
    version="1.0.0",
)

ALLOWED_ORIGINS = [origin.strip() for origin in os.getenv("ALLOWED_ORIGINS", "").split(",") if origin.strip()]
if ALLOWED_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=ALLOWED_ORIGINS,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-Session-Id"],
    )

# Requests without an X-Session-Id header keep using this shared env (legacy API behaviour).
env = StartupEnv(seed=42)
sessions = SessionStore()


def _env_for(session_id: Optional[str]) -> StartupEnv:
    if session_id is None:
        return env
    found = sessions.get(session_id)
    if found is None:
        raise HTTPException(status_code=404, detail="Unknown or expired session. Start a new run.")
    return found


@app.get("/health")
def health() -> dict:
    """Liveness check for the hosting platform."""
    return {"status": "ok"}


@app.post("/sessions")
def create_session() -> dict:
    """Create a per-visitor simulation session and return its id."""
    return {"session_id": sessions.create()}


WEB_DIST = Path(__file__).resolve().parent / "web" / "dist"
if (WEB_DIST / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")


@app.get("/", response_class=HTMLResponse)
def root() -> Response:
    """Serve the built run console, or a static landing page when the frontend is not built."""
    index = WEB_DIST / "index.html"
    if index.is_file():
        return FileResponse(index)
    return HTMLResponse(content=LANDING_PAGE)


LANDING_PAGE = """
    <!DOCTYPE html>
    <html lang="en">
      <head>
        <meta charset="UTF-8" />
        <meta name="viewport" content="width=device-width, initial-scale=1.0" />
        <title>Startup Survival Simulator</title>
        <style>
          body {
            margin: 0;
            font-family: Georgia, 'Times New Roman', serif;
            background: linear-gradient(135deg, #f7f1e3 0%, #dff3e4 100%);
            color: #1f2a1f;
          }
          main {
            max-width: 760px;
            margin: 48px auto;
            padding: 32px;
            background: rgba(255, 255, 255, 0.88);
            border-radius: 20px;
            box-shadow: 0 18px 50px rgba(48, 76, 56, 0.15);
          }
          h1 {
            margin-top: 0;
            font-size: 2.5rem;
          }
          p, li {
            line-height: 1.6;
            font-size: 1rem;
          }
          .links a {
            display: inline-block;
            margin: 0 12px 12px 0;
            padding: 10px 16px;
            border-radius: 999px;
            text-decoration: none;
            background: #264653;
            color: #fff;
          }
          code {
            background: #edf6f9;
            padding: 2px 6px;
            border-radius: 6px;
          }
        </style>
      </head>
      <body>
        <main>
          <h1>Startup Survival Simulator</h1>
          <p>
            An OpenEnv-style startup management environment where an AI agent learns to balance
            growth, burn, churn, morale, and revenue through a standard <code>reset()</code> /
            <code>step()</code> / <code>state()</code> interface.
          </p>
          <p>
            This deployment is judge-friendly out of the box: no setup, no secrets, and all core
            evaluation endpoints are live.
          </p>
          <div class="links">
            <a href="/docs">Open API Docs</a>
            <a href="/tasks">View Tasks</a>
            <a href="/baseline">Run Baseline</a>
            <a href="/state">Current State</a>
          </div>
          <h2>Quick Start</h2>
          <ul>
            <li>Send <code>POST /reset</code> to start a fresh episode.</li>
            <li>Send <code>POST /step</code> with an action like <code>increase_marketing</code>.</li>
            <li>Use <code>GET /grader?task_name=survival</code> to score the current run.</li>
          </ul>
        </main>
      </body>
    </html>
    """


@app.post("/reset")
def reset_environment(
    request: ResetRequest | None = None,
    x_session_id: Optional[str] = Header(default=None),
) -> dict:
    """Reset the environment and return the initial state."""
    seed = request.seed if request else None
    return _env_for(x_session_id).reset(seed=seed).model_dump()


@app.post("/step")
def step_environment(request: StepRequest, x_session_id: Optional[str] = Header(default=None)) -> dict:
    """Execute one environment step."""
    try:
        return _env_for(x_session_id).step(request.action.value)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/state")
def get_state(x_session_id: Optional[str] = Header(default=None)) -> dict:
    """Return the current state."""
    return _env_for(x_session_id).state().model_dump()


@app.get("/tasks")
def list_tasks() -> dict:
    """Return task metadata and action schema."""
    return get_tasks()


@app.get("/grader")
def run_grader(task_name: str, x_session_id: Optional[str] = Header(default=None)) -> dict:
    """Grade the current environment state for a task."""
    try:
        return grade(task_name, _env_for(x_session_id).state().model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/baseline")
def execute_baseline(seed: int = 42) -> dict:
    """Run the deterministic baseline policy for all tasks."""
    return run_baseline(seed=seed)
