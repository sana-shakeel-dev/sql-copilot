"""The policy: what a generated query is allowed to be before anything runs it.

Static checks only. Nothing here opens a database, which is the point -- a
query that fails the guard never reaches a connection, and the checks can be
run in a test, in CI, or on a log of what a model produced last week.

The guard is one layer. :mod:`sqlcopilot.runner` is the other, and the division
is deliberate: this module can be fooled by SQL it parses shallowly, so the
engine-level controls there do not trust it, and vice versa. The measurements
in ``benchmarks/guard_bench.py`` are about what each layer catches alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from .analyse import Statement, cte_names, references, split_statements
from .catalog import Catalog
from .tokens import Token, strip_noise

__all__ = ["GuardPolicy", "Reason", "Verdict", "check"]


@dataclass(frozen=True)
class Reason:
    code: str
    message: str

    def __str__(self) -> str:
        return f"{self.code}: {self.message}"


@dataclass(frozen=True)
class Verdict:
    """The outcome, and the SQL that is safe to run if there is one."""

    allowed: bool
    sql: str
    reasons: tuple[Reason, ...] = ()
    rewritten: bool = False

    @property
    def codes(self) -> tuple[str, ...]:
        return tuple(r.code for r in self.reasons)

    def why(self) -> str:
        return "; ".join(str(r) for r in self.reasons) or "ok"


@dataclass(frozen=True)
class GuardPolicy:
    """What is permitted. Defaults are what a read-only reporting tool wants."""

    allowed_kinds: frozenset[str] = frozenset({"select"})
    allow_multiple_statements: bool = False
    allowed_tables: frozenset[str] | None = None
    denied_tables: frozenset[str] = field(default_factory=frozenset)
    denied_columns: frozenset[str] = field(default_factory=frozenset)
    require_known_tables: bool = True
    deny_system_tables: bool = True
    require_limit: bool = True
    max_limit: int = 1_000
    max_joins: int | None = 4

    def allows_table(self, name: str) -> bool:
        lowered = name.lower()
        # sqlite_master and friends are readable on any connection and leak the
        # whole schema, so they are denied by name rather than by catalog -- the
        # catalog deliberately does not list them, and "unknown table" is the
        # wrong thing to say about a table that definitely exists.
        if self.deny_system_tables and lowered.startswith("sqlite_"):
            return False
        if lowered in {t.lower() for t in self.denied_tables}:
            return False
        if self.allowed_tables is None:
            return True
        return lowered in {t.lower() for t in self.allowed_tables}


def check(
    sql: str, *, policy: GuardPolicy | None = None, catalog: Catalog | None = None
) -> Verdict:
    """Decide whether ``sql`` may run, rewriting the row limit if it has to."""
    policy = policy or GuardPolicy()
    reasons: list[Reason] = []

    statements = split_statements(sql)
    if not statements:
        return Verdict(False, sql, (Reason("empty", "no statement to run"),))

    if len(statements) > 1 and not policy.allow_multiple_statements:
        reasons.append(
            Reason(
                "multiple_statements",
                f"{len(statements)} statements; only one is allowed",
            )
        )

    rewritten = False
    out: list[str] = []
    for statement in statements:
        if statement.has_unterminated():
            reasons.append(
                Reason(
                    "unterminated",
                    "an unterminated string or comment: the rest of the query "
                    "cannot be read, so none of it is trusted",
                )
            )
            out.append(statement.sql)
            continue

        kind = statement.kind
        if kind not in policy.allowed_kinds:
            reasons.append(
                Reason("statement_kind", f"{kind} is not an allowed statement")
            )

        reasons.extend(_table_reasons(statement, policy, catalog))
        reasons.extend(_column_reasons(statement, policy))

        if policy.max_joins is not None:
            joins = _count(statement, "JOIN")
            if joins > policy.max_joins:
                reasons.append(
                    Reason(
                        "too_many_joins",
                        f"{joins} joins, limit is {policy.max_joins}",
                    )
                )

        text, changed = _apply_limit(statement, policy)
        rewritten = rewritten or changed
        out.append(text)

    allowed = not reasons
    final = ";\n".join(out) if allowed else sql
    return Verdict(
        allowed=allowed,
        sql=final,
        reasons=tuple(reasons),
        rewritten=rewritten and allowed,
    )


def _table_reasons(
    statement: Statement, policy: GuardPolicy, catalog: Catalog | None
) -> list[Reason]:
    reasons = []
    # A CTE name is not a table. Leaving them in refuses almost every real
    # analytics query; taking them out opens nothing, because whatever the CTE
    # body reads is collected by references() in its own right.
    declared = cte_names(list(statement.tokens))
    for name in sorted(references(list(statement.tokens)) - declared):
        if not policy.allows_table(name):
            reasons.append(Reason("table_denied", f"table {name!r} is not allowed"))
            continue
        if catalog is not None and policy.require_known_tables:
            if catalog.table(name) is None:
                hint = catalog.nearest_table(name)
                suffix = f"; did you mean {', '.join(hint)}?" if hint else ""
                reasons.append(
                    Reason("unknown_table", f"no table named {name!r}{suffix}")
                )
    return reasons


def _column_reasons(statement: Statement, policy: GuardPolicy) -> list[Reason]:
    if not policy.denied_columns:
        return []
    denied = {c.lower() for c in policy.denied_columns}
    seen = {
        token.text.lower()
        for token in strip_noise(list(statement.tokens))
        if token.kind == "word"
    }
    hit = sorted(denied & seen)
    return [Reason("column_denied", f"column {c!r} is not readable") for c in hit]


def _count(statement: Statement, word: str) -> int:
    return sum(1 for t in strip_noise(list(statement.tokens)) if t.is_word(word))


def _top_level_limit(tokens: list[Token]) -> int | None:
    """Index of the LIMIT keyword that applies to the whole statement.

    Depth matters. ``SELECT * FROM (SELECT * FROM big LIMIT 10)`` has a LIMIT
    in it and no limit on it -- the inner one caps the subquery and the outer
    select can still return the lot. A substring search for "limit" calls that
    query capped, which is how an unbounded result set reaches a browser.
    """
    depth = 0
    for index, token in enumerate(tokens):
        if token.kind == "punctuation":
            if token.text == "(":
                depth += 1
            elif token.text == ")":
                depth -= 1
        elif depth == 0 and token.is_word("LIMIT"):
            return index
    return None


def _apply_limit(statement: Statement, policy: GuardPolicy) -> tuple[str, bool]:
    """Return the statement text with the row limit enforced."""
    if not policy.require_limit or statement.kind != "select":
        return statement.sql, False

    tokens = [t for t in strip_noise(list(statement.tokens)) if t.kind != "unterminated"]
    index = _top_level_limit(tokens)
    if index is None:
        return f"{statement.sql.rstrip()}\nLIMIT {policy.max_limit}", True

    # LIMIT n | LIMIT n OFFSET m | LIMIT offset, n  -- in the comma form the
    # second number is the row count, which is the opposite way round from the
    # OFFSET spelling and an easy thing to clamp the wrong half of.
    numbers = [t for t in tokens[index + 1 :][:4] if t.kind == "number"]
    comma = any(t.text == "," for t in tokens[index + 1 :][:4])
    if comma and len(numbers) > 1:
        target = numbers[1]
    else:
        target = numbers[0] if numbers else None
    if target is None:
        return statement.sql, False
    try:
        value = int(target.text)
    except ValueError:
        return statement.sql, False
    if value <= policy.max_limit:
        return statement.sql, False
    text = statement.sql
    start = target.start - statement.tokens[0].start
    end = target.end - statement.tokens[0].start
    return text[:start] + str(policy.max_limit) + text[end:], True


def tighten(policy: GuardPolicy, **changes) -> GuardPolicy:
    """A copy of a policy with some fields changed."""
    return replace(policy, **changes)
