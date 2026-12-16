"""The schema, as the model sees it and as the guard checks against.

Two jobs that pull in opposite directions. The guard wants every table and
column, exactly. The prompt wants as few as will answer the question, because a
schema dump is the single largest thing in a text-to-SQL prompt and most of it
is irrelevant to any one question.

So the catalog is complete, and :meth:`Catalog.render` takes a character budget
and a question, scores tables for relevance, and emits what fits -- in full,
never half a table, because a truncated column list makes a model invent the
rest.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field

__all__ = ["Catalog", "Column", "ForeignKey", "Table", "edit_distance"]

_WORD = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class Column:
    name: str
    type: str
    not_null: bool = False
    primary_key: bool = False

    def render(self) -> str:
        bits = [self.name, self.type or "ANY"]
        if self.primary_key:
            bits.append("PK")
        elif self.not_null:
            bits.append("NOT NULL")
        return " ".join(bits)


@dataclass(frozen=True)
class ForeignKey:
    column: str
    references_table: str
    references_column: str


@dataclass(frozen=True)
class Table:
    name: str
    columns: tuple[Column, ...]
    row_count: int = 0
    foreign_keys: tuple[ForeignKey, ...] = ()

    def column(self, name: str) -> Column | None:
        lowered = name.lower()
        for column in self.columns:
            if column.name.lower() == lowered:
                return column
        return None

    def render(self) -> str:
        lines = [f"TABLE {self.name}  -- {self.row_count:,} rows"]
        lines += [f"  {c.render()}" for c in self.columns]
        lines += [
            f"  FK {fk.column} -> {fk.references_table}.{fk.references_column}"
            for fk in self.foreign_keys
        ]
        return "\n".join(lines)

    def terms(self) -> set[str]:
        words = set(_WORD.findall(self.name.lower()))
        for column in self.columns:
            words |= set(_WORD.findall(column.name.lower()))
        return words


@dataclass
class Catalog:
    tables: dict[str, Table] = field(default_factory=dict)

    @classmethod
    def from_connection(
        cls, conn: sqlite3.Connection, *, count_rows: bool = True
    ) -> Catalog:
        """Read the schema out of a live connection.

        ``count_rows`` is optional because a full count on a large table is not
        free, and the counts are only used for cost estimates and for ordering
        the prompt. Zero everywhere degrades those, not correctness.
        """
        catalog = cls()
        names = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table','view')"
                " AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]
        for name in names:
            columns = tuple(
                Column(
                    name=row[1],
                    type=(row[2] or "").upper(),
                    not_null=bool(row[3]),
                    primary_key=bool(row[5]),
                )
                for row in conn.execute(f'PRAGMA table_info("{name}")')
            )
            keys = tuple(
                ForeignKey(
                    column=row[3],
                    references_table=row[2],
                    references_column=row[4],
                )
                for row in conn.execute(f'PRAGMA foreign_key_list("{name}")')
                if row[4] is not None
            )
            count = 0
            if count_rows:
                count = conn.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
            catalog.tables[name.lower()] = Table(
                name=name, columns=columns, row_count=count, foreign_keys=keys
            )
        return catalog

    # -- lookups ----------------------------------------------------------

    def table(self, name: str) -> Table | None:
        return self.tables.get(name.lower())

    def names(self) -> tuple[str, ...]:
        return tuple(t.name for t in self.tables.values())

    def columns_named(self, name: str) -> list[tuple[str, Column]]:
        lowered = name.lower()
        return [
            (table.name, column)
            for table in self.tables.values()
            for column in table.columns
            if column.name.lower() == lowered
        ]

    # -- prompt rendering --------------------------------------------------

    def relevance(self, question: str) -> list[tuple[str, float]]:
        """Score each table against a question by term overlap, best first.

        Lexical, not semantic, and that is a deliberate limit rather than an
        oversight: it has no model to call, no index to keep warm and no way to
        be stale, and on schemas where column names are English words it picks
        the right tables often enough to pay for the prompt it saves. Ties
        break on the table name so a prompt is reproducible.
        """
        asked = set(_WORD.findall(question.lower()))
        scored = []
        for table in self.tables.values():
            terms = table.terms()
            hits = asked & terms
            # Normalise by table size so a wide table does not win on volume.
            score = len(hits) / (len(terms) ** 0.5) if terms else 0.0
            if table.name.lower() in asked:
                score += 1.0
            scored.append((table.name, score))
        return sorted(scored, key=lambda pair: (-pair[1], pair[0]))

    def render(
        self,
        *,
        question: str | None = None,
        budget: int | None = None,
        tables: list[str] | None = None,
        pack: str = "greedy",
    ) -> str:
        """Render the schema, whole tables only, inside a character budget.

        ``pack`` decides what happens when the next table does not fit.
        ``"greedy"`` skips it and keeps trying smaller ones, which fills the
        budget better; ``"prefix"`` stops, which keeps the output a strict
        relevance ranking. Greedy packs more in, and is *not* monotone in the
        budget -- raising it can admit one large table that crowds out two
        smaller ones -- so when the budget is near the size of the tables that
        matter, prefix is the one that behaves predictably.
        """
        if pack not in {"greedy", "prefix"}:
            raise ValueError(f"pack must be 'greedy' or 'prefix', got {pack!r}")
        if tables is not None:
            chosen = [self.table(n) for n in tables]
            chosen = [t for t in chosen if t is not None]
        elif question is not None:
            chosen = [self.table(name) for name, _ in self.relevance(question)]
            chosen = [t for t in chosen if t is not None]
        else:
            chosen = sorted(self.tables.values(), key=lambda t: t.name)

        parts: list[str] = []
        used = 0
        for table in chosen:
            block = table.render()
            cost = len(block) + 2
            if budget is not None and used + cost > budget:
                if pack == "prefix" or (question is None and tables is None):
                    break
                continue
            parts.append(block)
            used += cost
        return "\n\n".join(parts)

    # -- repair hints ------------------------------------------------------

    def nearest_table(self, name: str, *, limit: int = 3) -> list[str]:
        return _nearest(name, [t.name for t in self.tables.values()], limit)

    def nearest_column(
        self, name: str, *, table: str | None = None, limit: int = 3
    ) -> list[str]:
        if table is not None:
            found = self.table(table)
            candidates = [c.name for c in found.columns] if found else []
        else:
            candidates = sorted(
                {c.name for t in self.tables.values() for c in t.columns}
            )
        return _nearest(name, candidates, limit)


def edit_distance(a: str, b: str, *, cap: int = 100) -> int:
    """Levenshtein distance, two rows, with an early exit at ``cap``.

    The cap matters on a wide schema: suggestions are only useful when they are
    close, so a candidate that has already exceeded the cap can stop being
    measured instead of being measured precisely and then discarded.
    """
    a, b = a.lower(), b.lower()
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        best = i
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            value = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost)
            current.append(value)
            best = min(best, value)
        if best > cap:
            return cap + 1
        previous = current
    return previous[-1]


def _nearest(name: str, candidates: list[str], limit: int) -> list[str]:
    cap = max(2, len(name) // 2)
    scored = [(edit_distance(name, c, cap=cap), c) for c in candidates]
    return [c for distance, c in sorted(scored) if distance <= cap][:limit]
