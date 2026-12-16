"""Reading structure out of a token stream: statements, kinds, and references.

The one thing here that is not obvious is :func:`statement_kind`. The natural
allowlist for a reporting tool is "SELECT, and WITH for common table
expressions", and it is wrong, because SQLite accepts a CTE in front of DML:

    WITH victims AS (SELECT id FROM users) DELETE FROM users

That parses, runs, and deletes. Every statement starting with ``WITH`` has to be
followed through its CTE list -- balancing parentheses, since a CTE body
contains its own ``SELECT`` -- to find the keyword that says what the statement
actually does. ``benchmarks/guard_bench.py`` runs the whole bypass corpus
against the naive checks for comparison; this one is the reason the file exists.
"""

from __future__ import annotations

from dataclasses import dataclass

from .tokens import Token, strip_noise, tokenize, unquote

__all__ = [
    "Statement",
    "aliases",
    "cte_names",
    "references",
    "split_statements",
    "statement_kind",
]

_DML = {"INSERT", "UPDATE", "DELETE", "REPLACE"}
_DDL = {"CREATE", "DROP", "ALTER", "TRUNCATE", "REINDEX", "VACUUM", "ANALYZE"}
_TRANSACTION = {"BEGIN", "COMMIT", "ROLLBACK", "SAVEPOINT", "RELEASE", "END"}
_SOURCE_KEYWORDS = {"FROM", "JOIN", "INTO", "UPDATE", "TABLE"}
#: Words that can follow a table name without being an alias for it.
_NOT_AN_ALIAS = {
    "ON", "USING", "WHERE", "GROUP", "ORDER", "HAVING", "LIMIT", "OFFSET",
    "WINDOW", "UNION", "INTERSECT", "EXCEPT", "JOIN", "INNER", "LEFT", "RIGHT",
    "FULL", "CROSS", "NATURAL", "OUTER", "SET", "VALUES", "SELECT", "AS",
    "INDEXED", "NOT", "RETURNING", "WITH",
}


@dataclass(frozen=True)
class Statement:
    """One statement, with the tokens it was built from."""

    sql: str
    tokens: tuple[Token, ...]

    @property
    def kind(self) -> str:
        return statement_kind(list(self.tokens))

    @property
    def is_empty(self) -> bool:
        return not strip_noise(list(self.tokens))

    def has_unterminated(self) -> bool:
        return any(t.kind == "unterminated" for t in self.tokens)


def split_statements(sql: str) -> list[Statement]:
    """Split on semicolons that are actually separators.

    A semicolon inside a string literal, an identifier or a comment is data,
    and the substring check people write instead of this rejects
    ``WHERE note = 'a;b'`` while still admitting the things it was meant to
    stop.
    """
    tokens = tokenize(sql)
    statements: list[Statement] = []
    current: list[Token] = []
    start = 0
    for token in tokens:
        if token.kind == "punctuation" and token.text == ";":
            statements.append(Statement(sql[start : token.start], tuple(current)))
            current = []
            start = token.end
            continue
        current.append(token)
    statements.append(Statement(sql[start:], tuple(current)))
    return [s for s in statements if not s.is_empty]


def statement_kind(tokens: list[Token]) -> str:
    """What a statement does: select, insert, delete, pragma, attach, ...

    Returns ``"empty"`` for nothing but whitespace and comments, and
    ``"unknown"`` when the leading token is not a keyword -- which the guard
    treats as a refusal, because a thing it cannot name is a thing it cannot
    reason about.
    """
    words = [t for t in strip_noise(tokens) if t.kind != "unterminated"]
    if not words:
        return "empty"
    first = words[0]
    if first.kind != "word":
        return "unknown"
    head = first.upper

    if head == "WITH":
        return _kind_after_cte(words)
    if head in _DML:
        return head.lower()
    if head in _DDL:
        return head.lower()
    if head in _TRANSACTION:
        return "transaction"
    if head in {"SELECT", "VALUES"}:
        return "select"
    if head in {"PRAGMA", "ATTACH", "DETACH", "EXPLAIN"}:
        return head.lower()
    return "unknown"


def _kind_after_cte(words: list[Token]) -> str:
    """Walk past ``WITH [RECURSIVE] name AS ( ... ) [, ...]`` to the real verb.

    Parentheses have to be balanced rather than counted, because a CTE body is
    a full SELECT and contains its own keywords; the first ``SELECT`` after
    ``WITH`` is almost always inside the CTE and says nothing about the
    statement.
    """
    depth = 0
    index = 1
    while index < len(words):
        token = words[index]
        if token.kind == "punctuation":
            if token.text == "(":
                depth += 1
            elif token.text == ")":
                depth -= 1
        elif depth == 0 and token.kind == "word":
            head = token.upper
            if head in _DML:
                return head.lower()
            if head in {"SELECT", "VALUES"}:
                return "select"
            if head in _DDL:
                return head.lower()
        index += 1
    return "unknown"


def references(tokens: list[Token]) -> set[str]:
    """Names used as tables, lowercased.

    Collected positionally -- the name after FROM, JOIN, INTO, UPDATE or TABLE
    -- which is a shallow read and over-collects: a CTE name looks like a table
    here. Failing closed on an unrecognised name is the right default for a
    guard, but applied to CTE names it refuses most real analytics SQL, so
    :func:`cte_names` is used to subtract them. What a CTE body itself
    references is collected here as usual, which is why subtracting the names
    opens no hole.
    """
    found: set[str] = set()
    clean = [t for t in strip_noise(tokens) if t.kind != "unterminated"]
    for index, token in enumerate(clean[:-1]):
        if token.kind == "word" and token.upper in _SOURCE_KEYWORDS:
            nxt = clean[index + 1]
            if nxt.kind == "word" and nxt.upper in {"SELECT", "VALUES", "ONLY"}:
                continue
            if nxt.kind in {"word", "identifier"}:
                name = unquote(nxt.text).lower()
                # schema.table: keep the table part, flag the schema separately
                if index + 3 < len(clean) and clean[index + 2].text == ".":
                    found.add(name)
                    found.add(unquote(clean[index + 3].text).lower())
                else:
                    found.add(name)
    return found


def aliases(tokens: list[Token]) -> dict[str, str]:
    """Map each alias to the table it stands for, lowercased.

    ``EXPLAIN QUERY PLAN`` names tables by their alias -- ``SCAN o``, not
    ``SCAN orders`` -- so a cost estimate that looks row counts up by the name
    in the plan finds nothing for any aliased table and falls back to a guess.
    On a schema where the large tables are the ones people alias, that guess is
    the difference between refusing a query and running it for an hour.
    """
    found: dict[str, str] = {}
    clean = [t for t in strip_noise(tokens) if t.kind != "unterminated"]
    for index, token in enumerate(clean):
        if not (token.kind == "word" and token.upper in {"FROM", "JOIN", "UPDATE"}):
            continue
        cursor = index + 1
        if cursor >= len(clean) or clean[cursor].kind not in {"word", "identifier"}:
            continue
        if clean[cursor].kind == "word" and clean[cursor].upper in _NOT_AN_ALIAS:
            continue
        table = unquote(clean[cursor].text).lower()
        cursor += 1
        # schema.table
        if cursor + 1 < len(clean) and clean[cursor].text == ".":
            table = unquote(clean[cursor + 1].text).lower()
            cursor += 2
        if cursor < len(clean) and clean[cursor].is_word("AS"):
            cursor += 1
        if cursor < len(clean) and clean[cursor].kind in {"word", "identifier"}:
            candidate = clean[cursor]
            if not (candidate.kind == "word" and candidate.upper in _NOT_AN_ALIAS):
                found[unquote(candidate.text).lower()] = table
    return found


def cte_names(tokens: list[Token]) -> set[str]:
    """Names declared by a WITH clause, lowercased.

    Only the top-level declarations: ``WITH a AS (...), b AS (...)``. Names
    declared inside a CTE body belong to that body's own scope, and a guard
    that hoisted them would subtract a name the outer query cannot legally use.
    """
    clean = [t for t in strip_noise(tokens) if t.kind != "unterminated"]
    if not clean or not clean[0].is_word("WITH"):
        return set()
    names: set[str] = set()
    depth = 0
    index = 1
    if index < len(clean) and clean[index].is_word("RECURSIVE"):
        index += 1
    expecting_name = True
    while index < len(clean):
        token = clean[index]
        if token.kind == "punctuation":
            if token.text == "(":
                depth += 1
            elif token.text == ")":
                depth -= 1
            elif token.text == "," and depth == 0:
                expecting_name = True
            index += 1
            continue
        if depth == 0:
            if expecting_name and token.kind in {"word", "identifier"}:
                if token.kind == "word" and token.upper in {"SELECT", "VALUES"}:
                    break
                names.add(unquote(token.text).lower())
                expecting_name = False
                index += 1
                continue
            if token.kind == "word" and token.upper not in {"AS"}:
                # The CTE list is over; this is the statement's own verb.
                if not expecting_name and token.upper not in {"MATERIALIZED", "NOT"}:
                    break
        index += 1
    return names
