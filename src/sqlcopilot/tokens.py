"""A SQL lexer, because every guard that skips one is bypassable.

The checks people reach for first -- ``sql.upper().startswith("SELECT")``,
``";" in sql``, a regular expression hunting for ``DROP`` -- all read SQL as
flat text. SQL is not flat text. A semicolon inside a string literal is data. A
``DROP`` inside a comment is nothing. An identifier in double quotes can contain
either. Mistaking any of those for structure produces a guard that refuses
valid queries and admits dangerous ones, usually in the same afternoon.

So everything upstream of the guard works on tokens:

    >>> [ (t.kind, t.text) for t in tokenize("SELECT 'a;b' -- drop") ]
    [('word', 'SELECT'), ('string', "'a;b'"), ('comment', '-- drop')]

The lexer covers SQLite's syntax: ``--`` to end of line and ``/* */`` block
comments (which do not nest), ``'...'`` strings with ``''`` as the escape,
``"..."``, ``[...]`` and backtick identifiers, ``x'...'`` blobs, numbers, and
``?``/``:name``/``@name``/``$name`` parameters.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["Token", "strip_noise", "tokenize", "unquote"]

_QUOTE_CLOSERS = {"'": "'", '"': '"', "`": "`", "[": "]"}
_PARAMETER_STARTS = ":@$"
_WORD_START = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_")
_WORD_REST = _WORD_START | set("0123456789")


@dataclass(frozen=True)
class Token:
    """One lexical unit. ``kind`` is word, string, identifier, number, comment,
    parameter, punctuation, or unterminated."""

    kind: str
    text: str
    start: int
    end: int

    @property
    def upper(self) -> str:
        return self.text.upper()

    def is_word(self, *words: str) -> bool:
        return self.kind == "word" and self.upper in {w.upper() for w in words}


def tokenize(sql: str) -> list[Token]:
    """Split SQL into tokens. Never raises: bad input becomes a token.

    An unterminated string or comment is emitted as ``unterminated`` rather
    than throwing, so the guard above can make a decision about it. Raising
    here would push the caller into a try/except whose except branch is the
    easiest place in the whole system to accidentally allow something.
    """
    tokens: list[Token] = []
    index, length = 0, len(sql)
    while index < length:
        char = sql[index]

        if char.isspace():
            index += 1
            continue

        if char == "-" and sql.startswith("--", index):
            stop = sql.find("\n", index)
            stop = length if stop == -1 else stop
            tokens.append(Token("comment", sql[index:stop], index, stop))
            index = stop
            continue

        if char == "/" and sql.startswith("/*", index):
            stop = sql.find("*/", index + 2)
            if stop == -1:
                tokens.append(Token("unterminated", sql[index:], index, length))
                break
            stop += 2
            tokens.append(Token("comment", sql[index:stop], index, stop))
            index = stop
            continue

        # x'deadbeef' blob literals: the x belongs to the literal, not to a word.
        if char in "xX" and index + 1 < length and sql[index + 1] == "'":
            token = _read_quoted(sql, index + 1, "'", kind="string", start=index)
            tokens.append(token)
            index = token.end
            continue

        if char in _QUOTE_CLOSERS:
            kind = "string" if char == "'" else "identifier"
            token = _read_quoted(sql, index, _QUOTE_CLOSERS[char], kind=kind)
            tokens.append(token)
            index = token.end
            continue

        if char.isdigit() or (
            char == "." and index + 1 < length and sql[index + 1].isdigit()
        ):
            stop = index
            digits = ".eExXaAbBcCdDfF"
            while stop < length and (sql[stop].isdigit() or sql[stop] in digits):
                stop += 1
            tokens.append(Token("number", sql[index:stop], index, stop))
            index = stop
            continue

        if char in _WORD_START:
            stop = index
            while stop < length and sql[stop] in _WORD_REST:
                stop += 1
            tokens.append(Token("word", sql[index:stop], index, stop))
            index = stop
            continue

        if char == "?" or char in _PARAMETER_STARTS:
            stop = index + 1
            while stop < length and sql[stop] in _WORD_REST:
                stop += 1
            tokens.append(Token("parameter", sql[index:stop], index, stop))
            index = stop
            continue

        tokens.append(Token("punctuation", char, index, index + 1))
        index += 1

    return tokens


def _read_quoted(
    sql: str, index: int, closer: str, *, kind: str, start: int | None = None
) -> Token:
    begin = index if start is None else start
    cursor = index + 1
    length = len(sql)
    while cursor < length:
        if sql[cursor] == closer:
            # A doubled closer is an escaped one: 'it''s' is a single literal.
            if cursor + 1 < length and sql[cursor + 1] == closer:
                cursor += 2
                continue
            return Token(kind, sql[begin : cursor + 1], begin, cursor + 1)
        cursor += 1
    return Token("unterminated", sql[begin:], begin, length)


def strip_noise(tokens: list[Token]) -> list[Token]:
    """Drop comments. Everything else is kept, including unterminated tokens."""
    return [t for t in tokens if t.kind != "comment"]


def unquote(text: str) -> str:
    """The bare name inside a quoted identifier, with escapes collapsed."""
    if len(text) >= 2:
        first, last = text[0], text[-1]
        if (first, last) in (("'", "'"), ('"', '"'), ("`", "`"), ("[", "]")):
            inner = text[1:-1]
            if first != "[":
                inner = inner.replace(first * 2, first)
            return inner
    return text
