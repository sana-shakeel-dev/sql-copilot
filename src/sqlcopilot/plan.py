"""Reading EXPLAIN QUERY PLAN, so an expensive query is refused before it runs.

A timeout stops a bad query after it has already spent the time. The plan is
available beforehand, costs a parse, and says the two things worth knowing: which
tables are being scanned rather than searched, and whether the joins have a
condition holding them together.

The estimate is deliberately crude -- the product of the row counts of the
scanned tables -- because the decision it feeds is also crude. Ten thousand or
ten million is the distinction that matters, and a cardinality estimator good
enough to tell forty thousand from sixty would be a far larger thing to maintain
than the question deserves.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass

from .catalog import Catalog

__all__ = ["Estimate", "PlanStep", "estimate", "explain"]

_SCAN = re.compile(r"^SCAN\s+(?:TABLE\s+)?([^\s]+)", re.IGNORECASE)
_SEARCH = re.compile(r"^SEARCH\s+(?:TABLE\s+)?([^\s]+)", re.IGNORECASE)


@dataclass(frozen=True)
class PlanStep:
    id: int
    parent: int
    detail: str

    @property
    def scanned_table(self) -> str | None:
        match = _SCAN.match(self.detail.strip())
        return match.group(1).strip('"`[]') if match else None

    @property
    def searched_table(self) -> str | None:
        match = _SEARCH.match(self.detail.strip())
        return match.group(1).strip('"`[]') if match else None

    @property
    def uses_index(self) -> bool:
        return "USING INDEX" in self.detail.upper() or (
            "USING COVERING INDEX" in self.detail.upper()
        )

    @property
    def uses_temp_btree(self) -> bool:
        return "TEMP B-TREE" in self.detail.upper()


def explain(conn: sqlite3.Connection, sql: str) -> list[PlanStep]:
    """Run EXPLAIN QUERY PLAN. Parsing, not execution: no rows are read."""
    rows = conn.execute(f"EXPLAIN QUERY PLAN {sql}").fetchall()
    return [PlanStep(id=row[0], parent=row[1], detail=row[3]) for row in rows]


@dataclass(frozen=True)
class Estimate:
    """What the plan says the query will cost."""

    scanned: tuple[str, ...]
    searched: tuple[str, ...]
    rows: int
    temp_btrees: int
    cartesian: bool

    @property
    def expensive(self) -> bool:
        return self.cartesian or self.rows > 1_000_000

    def describe(self) -> str:
        bits = []
        if self.cartesian:
            bits.append("joins without a usable condition")
        if self.scanned:
            bits.append("full scan of " + ", ".join(self.scanned))
        if self.temp_btrees:
            bits.append(f"{self.temp_btrees} temporary b-tree(s)")
        bits.append(f"~{self.rows:,} rows examined")
        return "; ".join(bits)


def _rows_for(name: str, catalog: Catalog, aliases: dict[str, str], fallback: int) -> int:
    """Row count for a name in a plan, resolving aliases, failing pessimistic.

    The fallback is the largest table in the schema rather than a small
    constant. A name the estimator cannot resolve could be any table, and for
    a check whose job is to refuse expensive queries, guessing small is the
    failure that costs something.
    """
    found = catalog.table(name) or catalog.table(aliases.get(name.lower(), ""))
    if found is None:
        return fallback
    return max(1, found.row_count)


def estimate(
    plan: list[PlanStep],
    catalog: Catalog,
    *,
    aliases: dict[str, str] | None = None,
) -> Estimate:
    """Combine the plan with row counts into something worth refusing on.

    "Cartesian" here means two or more tables scanned under the same parent
    step with no index on either: SQLite nests those loops, so the work is the
    product. One scan plus an indexed search is an ordinary join and is not
    flagged, however large the scanned side is -- that is what the row estimate
    is for.
    """
    scanned: list[str] = []
    searched: list[str] = []
    temp_btrees = 0
    by_parent: dict[int, int] = {}

    for step in plan:
        if step.uses_temp_btree:
            temp_btrees += 1
        table = step.scanned_table
        if table is not None:
            scanned.append(table)
            if not step.uses_index:
                by_parent[step.parent] = by_parent.get(step.parent, 0) + 1
            continue
        table = step.searched_table
        if table is not None:
            searched.append(table)

    alias_map = aliases or {}
    fallback = max((t.row_count for t in catalog.tables.values()), default=1_000)
    fallback = max(fallback, 1_000)

    rows = 1
    for name in scanned:
        rows *= _rows_for(name, catalog, alias_map, fallback)
    for name in searched:
        # An indexed search touches a slice, not the table. A square root is not
        # right either, but it is much closer than the row count.
        count = _rows_for(name, catalog, alias_map, fallback)
        if count > 1:
            rows *= max(1, int(count**0.5))

    return Estimate(
        scanned=tuple(scanned),
        searched=tuple(searched),
        rows=rows if scanned or searched else 0,
        temp_btrees=temp_btrees,
        cartesian=any(count > 1 for count in by_parent.values()),
    )
