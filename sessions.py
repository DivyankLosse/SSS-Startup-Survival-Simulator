"""Per-visitor simulation sessions kept in process memory."""

import re
import secrets
import threading
import time
from collections import OrderedDict
from typing import Optional

from env import StartupEnv

SESSION_TTL_SECONDS = 30 * 60
MAX_SESSIONS = 1000
SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{22,64}$")


class SessionStore:
    """Holds one StartupEnv per visitor. Oldest sessions are evicted first."""

    def __init__(self, clock=time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._sessions: "OrderedDict[str, tuple[StartupEnv, float]]" = OrderedDict()

    def create(self) -> str:
        session_id = secrets.token_urlsafe(24)
        with self._lock:
            self._evict_expired()
            while len(self._sessions) >= MAX_SESSIONS:
                self._sessions.popitem(last=False)
            self._sessions[session_id] = (StartupEnv(seed=None), self._clock())
        return session_id

    def get(self, session_id: Optional[str]) -> Optional[StartupEnv]:
        """Return the env for a session id, or None if the id is unknown or expired."""
        if session_id is None or not SESSION_ID_PATTERN.match(session_id):
            return None
        with self._lock:
            self._evict_expired()
            entry = self._sessions.get(session_id)
            if entry is None:
                return None
            env, _ = entry
            self._sessions[session_id] = (env, self._clock())
            self._sessions.move_to_end(session_id)
            return env

    def _evict_expired(self) -> None:
        cutoff = self._clock() - SESSION_TTL_SECONDS
        while self._sessions:
            session_id, (_, last_used) = next(iter(self._sessions.items()))
            if last_used >= cutoff:
                break
            self._sessions.popitem(last=False)
