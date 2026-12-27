"""Lets the app stop an analysis that is running.

A request that was already sent can't be taken back, but no new ones are made.
"""

from contextvars import ContextVar
from threading import Event

# Each run has its own event, so stopping one doesn't affect another.
stop_event: ContextVar[Event | None] = ContextVar("stop_event", default=None)


class Stopped(Exception):
    """The user stopped the analysis."""


def check() -> None:
    """Call before every request."""
    event = stop_event.get()
    if event and event.is_set():
        raise Stopped
