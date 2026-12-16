"""The current time, in the one representation the database uses."""

from __future__ import annotations

from datetime import UTC, datetime


def utcnow() -> datetime:
    """Now in UTC, as a naive datetime.

    Every naive ``DateTime`` column holds UTC, so this returns exactly what
    ``datetime.utcnow()`` returned before Python 3.12 deprecated it. Use it as a value and as a
    column ``default=`` / ``onupdate=``.
    """
    return datetime.now(UTC).replace(tzinfo=None)
