"""Execution: the layer that does not trust the guard.

Opening the database with ``mode=ro`` is the obvious move and it is not enough.
A read-only connection still accepts:

*   ``ATTACH DATABASE '/some/other.db' AS x`` -- the attachment is opened with
    its own permissions, so this is a route out of the read-only database and
    into a writable one;
*   ``CREATE TEMP TABLE`` -- temp storage is not the main database;
*   ``PRAGMA`` -- including ``writable_schema``.

All three are confirmed in ``benchmarks/guard_bench.py`` against the installed
SQLite. The authorizer closes them at the engine, where no amount of creative
quoting reaches.

The authorizer also does column redaction, by answering ``SQLITE_IGNORE`` to a
read of a denied column, which substitutes NULL. That is strictly stronger than
the guard's name check -- it cannot be evaded by aliasing or by ``SELECT *`` --
and it has a sharp edge: a redacted column in a WHERE clause compares as NULL,
so the query returns the wrong answer instead of an error. Which is exactly why
the static check in :mod:`sqlcopilot.guard` is still worth running: it turns
that silent wrong answer into a refusal.
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

__all__ = ["Limits", "QueryTimeout", "Result", "open_read_only", "restrict", "run"]

_BLOCKED_ACTIONS = (
    "SQLITE_ATTACH",
    "SQLITE_DETACH",
    "SQLITE_PRAGMA",
    "SQLITE_CREATE_TEMP_TABLE",
    "SQLITE_CREATE_TEMP_VIEW",
    "SQLITE_CREATE_TEMP_TRIGGER",
    "SQLITE_CREATE_TEMP_INDEX",
)


class QueryTimeout(RuntimeError):
    """Raised when a query is interrupted for running past its deadline."""


@dataclass(frozen=True)
class Limits:
    timeout_seconds: float = 5.0
    max_rows: int = 1_000
    #: How many VM steps between deadline checks. Smaller is a tighter deadline
    #: and more overhead; the benchmark measures the trade.
    check_every: int = 1_000

    def __post_init__(self) -> None:
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if self.max_rows < 1:
            raise ValueError("max_rows must be at least 1")
        if self.check_every < 1:
            raise ValueError("check_every must be at least 1")


@dataclass(frozen=True)
class Result:
    columns: tuple[str, ...]
    rows: tuple[tuple, ...]
    truncated: bool
    elapsed: float
    redacted: tuple[str, ...] = field(default=())

    def __len__(self) -> int:
        return len(self.rows)


def open_read_only(path: str) -> sqlite3.Connection:
    """Open a database file read-only. Does not create it if it is missing."""
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    conn.row_factory = None
    return conn


def restrict(
    conn: sqlite3.Connection,
    *,
    denied_columns: Sequence[str] = (),
    denied_tables: Sequence[str] = (),
    allow_pragma: bool = False,
) -> None:
    """Install an authorizer that closes the holes a read-only connection leaves.

    Call with no denials to get the structural protections alone. Pass
    ``allow_pragma=True`` only for a connection used to read the catalog, which
    needs ``PRAGMA table_info``; never for one that runs generated SQL.
    """
    denied_cols = {c.lower() for c in denied_columns}
    denied_tabs = {t.lower() for t in denied_tables}
    blocked = {
        getattr(sqlite3, name)
        for name in _BLOCKED_ACTIONS
        if hasattr(sqlite3, name) and not (allow_pragma and name == "SQLITE_PRAGMA")
    }

    def authorize(action, arg1, arg2, _db, _source):
        if action in blocked:
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_READ:
            if arg1 and arg1.lower() in denied_tabs:
                return sqlite3.SQLITE_DENY
            if arg2 and arg2.lower() in denied_cols:
                return sqlite3.SQLITE_IGNORE
        return sqlite3.SQLITE_OK

    conn.set_authorizer(authorize)


def run(
    conn: sqlite3.Connection,
    sql: str,
    *,
    limits: Limits | None = None,
    parameters: Sequence | None = None,
) -> Result:
    """Execute one statement under a deadline and a row cap.

    The deadline is a progress handler, which SQLite calls every
    ``check_every`` virtual-machine steps; returning non-zero interrupts the
    statement. That is the only way to stop a query that is spinning inside a
    single ``execute`` -- a thread with a timer cannot, because the GIL is held
    by the C call it is waiting on.

    One extra row is fetched beyond the cap, so ``truncated`` distinguishes
    "exactly max_rows rows" from "at least max_rows rows", which the caller
    needs in order to say so honestly.
    """
    limits = limits or Limits()
    deadline = time.perf_counter() + limits.timeout_seconds

    def on_progress() -> int:
        return 1 if time.perf_counter() > deadline else 0

    conn.set_progress_handler(on_progress, limits.check_every)
    start = time.perf_counter()
    try:
        cursor = conn.execute(sql, tuple(parameters or ()))
        rows = cursor.fetchmany(limits.max_rows + 1)
        columns = tuple(d[0] for d in cursor.description or ())
    except sqlite3.OperationalError as exc:
        if "interrupted" in str(exc).lower():
            raise QueryTimeout(
                f"query exceeded {limits.timeout_seconds}s and was interrupted"
            ) from exc
        raise
    finally:
        conn.set_progress_handler(None, 0)

    elapsed = time.perf_counter() - start
    truncated = len(rows) > limits.max_rows
    return Result(
        columns=columns,
        rows=tuple(tuple(r) for r in rows[: limits.max_rows]),
        truncated=truncated,
        elapsed=elapsed,
    )
