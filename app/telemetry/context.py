"""Ambient run-correlation for telemetry emitters outside the engine (M7).

MCP adapters/managers emit supplemental telemetry while a Run executes a
tool, but the ``BaseTool`` interface carries no task/run identity.  The
engine publishes the active correlation here (§29); emitters read it so
events land on the correct Run timeline.  Events emitted with no active
Run (e.g. startup discovery) fall back to the reserved ``system`` scope so
they remain inspectable without weakening the M5 schema.
"""

from __future__ import annotations

from contextvars import ContextVar, Token
from typing import Optional

SYSTEM_SCOPE = ("system", "system")

_current: ContextVar[Optional[tuple[str, str, Optional[int]]]] = ContextVar(
    "huginn_run_correlation", default=None
)


def set_run_correlation(
    task_id: str, run_id: str, step_number: Optional[int] = None
) -> Token:
    return _current.set((task_id, run_id, step_number))


def reset_run_correlation(token: Token) -> None:
    _current.reset(token)


def get_run_correlation() -> tuple[str, str, Optional[int]]:
    value = _current.get()
    if value is None:
        return SYSTEM_SCOPE[0], SYSTEM_SCOPE[1], None
    return value
