"""The front door: schema in, guarded execution out.

What this is not is a prompt. There is no model here and no prompt template,
because the useful half of a text-to-SQL system is everything around the
generation step, and that half should not be coupled to whichever model is
current. :meth:`Copilot.schema_prompt` renders the context to send; what sends
it is the caller's business. :meth:`Copilot.ask` takes the SQL that comes back
and is responsible for it from there.

The repair path is the part that pays for itself. A model handed "no such
column: customer_email" will guess again, and often guess the same thing. A
model handed "no such column: customer_email; did you mean email, customer_id?"
usually gets it on the next try, and the hint costs an edit-distance scan of
names already in memory.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass

from .analyse import aliases as table_aliases
from .catalog import Catalog
from .guard import GuardPolicy, Reason, Verdict, check
from .plan import Estimate, estimate, explain
from .runner import Limits, Result, open_read_only, restrict, run
from .tokens import tokenize

__all__ = ["Copilot", "Outcome", "repair_hint"]

_NO_COLUMN = re.compile(r"no such column:\s*(\S+)", re.IGNORECASE)
_NO_TABLE = re.compile(r"no such table:\s*(\S+)", re.IGNORECASE)


@dataclass(frozen=True)
class Outcome:
    """What happened to one query: refused, failed, or a result."""

    sql: str
    verdict: Verdict
    result: Result | None = None
    cost: Estimate | None = None
    error: str | None = None
    hint: str | None = None

    @property
    def ok(self) -> bool:
        return self.result is not None

    def report(self) -> str:
        if self.result is not None:
            note = " (truncated)" if self.result.truncated else ""
            return (
                f"{len(self.result)} rows in {self.result.elapsed * 1000:.0f}ms{note}"
            )
        if self.error:
            return f"error: {self.error}" + (f"  hint: {self.hint}" if self.hint else "")
        return f"refused: {self.verdict.why()}"


def repair_hint(error: str, catalog: Catalog) -> str | None:
    """Turn a SQLite error into something a model can act on."""
    match = _NO_COLUMN.search(error)
    if match:
        name = match.group(1).strip("\"'`[]").split(".")[-1]
        near = catalog.nearest_column(name)
        if near:
            return f"no column {name!r}; did you mean {', '.join(near)}?"
        return f"no column {name!r}; the schema has none like it"
    match = _NO_TABLE.search(error)
    if match:
        name = match.group(1).strip("\"'`[]").split(".")[-1]
        near = catalog.nearest_table(name)
        if near:
            return f"no table {name!r}; did you mean {', '.join(near)}?"
        return f"no table {name!r}; tables are {', '.join(catalog.names()[:8])}"
    return None


class Copilot:
    """Guarded, read-only access to one SQLite database."""

    def __init__(
        self,
        path: str,
        *,
        policy: GuardPolicy | None = None,
        limits: Limits | None = None,
        max_estimated_rows: int = 5_000_000,
    ) -> None:
        self.policy = policy or GuardPolicy()
        self.limits = limits or Limits()
        self.max_estimated_rows = max_estimated_rows

        # The catalog needs PRAGMA, so it is read on a separate connection that
        # never sees generated SQL. The query connection has PRAGMA denied.
        reader = open_read_only(path)
        try:
            self.catalog = Catalog.from_connection(reader)
        finally:
            reader.close()

        self._conn = open_read_only(path)
        restrict(
            self._conn,
            denied_columns=tuple(self.policy.denied_columns),
            denied_tables=tuple(self.policy.denied_tables),
        )

    # -- prompt side -------------------------------------------------------

    def schema_prompt(self, question: str, *, budget: int = 2_000) -> str:
        return self.catalog.render(question=question, budget=budget)

    # -- query side --------------------------------------------------------

    def validate(self, sql: str) -> Verdict:
        return check(sql, policy=self.policy, catalog=self.catalog)

    def cost(self, sql: str) -> Estimate | None:
        """Estimate from EXPLAIN QUERY PLAN; ``None`` if SQLite will not plan it."""
        try:
            return estimate(
                explain(self._conn, sql),
                self.catalog,
                aliases=table_aliases(tokenize(sql)),
            )
        except sqlite3.Error:
            return None

    def ask(self, sql: str) -> Outcome:
        """Validate, cost, and run -- stopping at the first thing that says no."""
        verdict = self.validate(sql)
        if not verdict.allowed:
            return Outcome(sql=sql, verdict=verdict)

        cost = self.cost(verdict.sql)
        if cost is not None and (
            cost.cartesian or cost.rows > self.max_estimated_rows
        ):
            refused = Verdict(
                allowed=False,
                sql=verdict.sql,
                reasons=(Reason("too_expensive", cost.describe()),),
            )
            return Outcome(sql=sql, verdict=refused, cost=cost)

        try:
            result = run(self._conn, verdict.sql, limits=self.limits)
        except Exception as exc:
            message = str(exc)
            return Outcome(
                sql=verdict.sql,
                verdict=verdict,
                cost=cost,
                error=message,
                hint=repair_hint(message, self.catalog),
            )
        return Outcome(sql=verdict.sql, verdict=verdict, result=result, cost=cost)

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Copilot:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
