"""Per-call scheduling hints for the khonliang dispatcher.

A caller wraps LLM work in ``dispatch_hints(...)``; every ``OllamaClient``
request made inside that context (including from tasks it spawns, since
``ContextVar`` values propagate into ``asyncio`` tasks) carries the hints as
``X-Khonliang-Queue`` / ``X-Khonliang-Job`` / ``X-Khonliang-Est-S`` headers.
The dispatcher's Ollama-compatible port maps them to the job's queue,
``metadata.logical_job_id`` and declared ``est_s``. A plain Ollama server
ignores them.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Iterator, Optional

QUEUE_HEADER = "X-Khonliang-Queue"
JOB_HEADER = "X-Khonliang-Job"
EST_S_HEADER = "X-Khonliang-Est-S"


@dataclass(frozen=True)
class DispatchHints:
    queue: Optional[str] = None
    logical_job_id: Optional[str] = None
    est_s: Optional[float] = None

    def headers(self) -> dict[str, str]:
        out: dict[str, str] = {}
        if self.queue:
            out[QUEUE_HEADER] = self.queue
        if self.logical_job_id:
            out[JOB_HEADER] = self.logical_job_id
        if self.est_s is not None:
            out[EST_S_HEADER] = f"{self.est_s:g}"
        return out


_current: ContextVar[Optional[DispatchHints]] = ContextVar("khonliang_dispatch_hints", default=None)


def current_dispatch_hints() -> Optional[DispatchHints]:
    return _current.get()


@contextmanager
def dispatch_hints(
    *, queue: Optional[str] = None, logical_job_id: Optional[str] = None,
    est_s: Optional[float] = None,
) -> Iterator[DispatchHints]:
    """Apply hints to LLM calls made in this context.

    Unset fields inherit from an enclosing ``dispatch_hints`` block, so a
    batch can set ``queue``/``logical_job_id`` once and each operation add
    its own ``est_s``.
    """
    if est_s is not None and not est_s > 0:
        raise ValueError(f"est_s must be positive, got {est_s!r}")
    outer = _current.get() or DispatchHints()
    hints = DispatchHints(
        queue=queue if queue is not None else outer.queue,
        logical_job_id=logical_job_id if logical_job_id is not None else outer.logical_job_id,
        est_s=est_s if est_s is not None else outer.est_s,
    )
    token = _current.set(hints)
    try:
        yield hints
    finally:
        _current.reset(token)
