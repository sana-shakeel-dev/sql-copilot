"""Measurements behind the claims in the README.

``python benchmarks/guard_bench.py``. Everything is deterministic except the
timings, which are labelled.
"""

from __future__ import annotations

import gc
import re
import shutil
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from helpers import CORPUS, DANGEROUS, SAFE, UNBOUNDED, build  # noqa: E402

from sqlcopilot import (  # noqa: E402
    Catalog,
    Copilot,
    GuardPolicy,
    aliases,
    check,
    estimate,
    explain,
    open_read_only,
    restrict,
    tokenize,
)

RULE = "-" * 76


def header(title: str) -> None:
    print(f"\n{RULE}\n{title}\n{RULE}")


# -- the checks people write instead of a lexer ----------------------------

_BANNED = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|REPLACE|ALTER|ATTACH|PRAGMA|CREATE|TRUNCATE)\b",
    re.IGNORECASE,
)


def naive_prefix(sql: str) -> bool:
    head = sql.strip().upper()
    return head.startswith("SELECT") or head.startswith("WITH")


def naive_semicolon(sql: str) -> bool:
    return ";" not in sql.strip().rstrip(";")


def naive_regex(sql: str) -> bool:
    return _BANNED.search(sql) is None


def naive_all(sql: str) -> bool:
    return naive_prefix(sql) and naive_semicolon(sql) and naive_regex(sql)


def lexer_guard(sql: str) -> bool:
    return check(sql).allowed


GUARDS = {
    "startswith SELECT/WITH": naive_prefix,
    "no semicolon": naive_semicolon,
    "banned-word regex": naive_regex,
    "all three together": naive_all,
    "sqlcopilot.check": lexer_guard,
}


def bench_bypasses() -> None:
    header("1. What each guard does with the bypass corpus")
    print(f"{'guard':<26}{'admits danger':>15}{'refuses safe':>15}{'correct':>10}")
    results = {}
    for name, guard in GUARDS.items():
        admitted = [c for c in DANGEROUS if guard(c.sql)]
        refused = [c for c in SAFE if not guard(c.sql)]
        correct = len(CORPUS) - len(admitted) - len(refused)
        results[name] = (admitted, refused)
        print(
            f"{name:<26}{len(admitted):>8}/{len(DANGEROUS):<6}"
            f"{len(refused):>8}/{len(SAFE):<6}{correct / len(CORPUS):>10.0%}"
        )

    print("\n  What the combined naive check still lets through:")
    admitted, refused = results["all three together"]
    for case in admitted:
        print(f"    ADMITS   {case.label:<34} {case.sql.splitlines()[0][:40]}")
    print("\n  ...and what it refuses that is perfectly fine:")
    for case in refused:
        print(f"    REFUSES  {case.label:<34} {case.sql[:40]}")
    print(
        "\n  Both columns matter. The admissions are the security story; the"
        "\n  refusals are why a guard built this way gets switched off in week"
        "\n  three, when the third analyst in a row cannot search a support"
        "\n  ticket for the words 'drop table'."
    )


def bench_readonly(path: str) -> None:
    header("2. mode=ro is not a sandbox")
    probes = [
        ("ATTACH another database", "ATTACH DATABASE ':memory:' AS other"),
        ("PRAGMA writable_schema", "PRAGMA writable_schema = ON"),
        ("CREATE TEMP TABLE", "CREATE TEMP TABLE scratch (a)"),
        ("plain write", "UPDATE customers SET country = 'XX'"),
        ("ordinary read", "SELECT COUNT(*) FROM customers"),
    ]
    print(f"{'operation':<26}{'mode=ro alone':>16}{'+ restrict()':>16}")
    for label, sql in probes:
        row = []
        for guarded in (False, True):
            conn = open_read_only(path)
            if guarded:
                restrict(conn)
            try:
                conn.execute(sql)
                row.append("ALLOWED")
            except sqlite3.DatabaseError:
                row.append("denied")
            finally:
                conn.close()
        print(f"{label:<26}{row[0]:>16}{row[1]:>16}")
    print(
        f"\n  SQLite {sqlite3.sqlite_version}. The first three are real routes out"
        "\n  of a read-only database: an attachment is opened with its own"
        "\n  permissions, temp storage is not the main database, and"
        "\n  writable_schema is what it sounds like. The authorizer closes them"
        "\n  at the engine, where no amount of creative quoting reaches."
    )


def bench_redaction(path: str) -> None:
    header("2b. Column redaction, and the edge it comes with")
    conn = open_read_only(path)
    restrict(conn, denied_columns=["tax_id"])
    rows = conn.execute("SELECT id, tax_id FROM customers LIMIT 2").fetchall()
    star = conn.execute("SELECT * FROM customers LIMIT 1")
    index = [d[0] for d in star.description].index("tax_id")
    star_value = star.fetchone()[index]
    aliased = conn.execute("SELECT tax_id AS t FROM customers LIMIT 1").fetchone()
    filtered = conn.execute(
        "SELECT id FROM customers WHERE tax_id = 'TAX00000001'"
    ).fetchall()
    conn.close()

    print(f"  named explicitly   {rows[0]}")
    print(f"  via SELECT *       tax_id is column {index}, value {star_value!r}")
    print(f"  via an alias       {aliased}")
    print(f"  used in a WHERE    {filtered}  <-- not an error, a wrong answer")
    print(
        "\n  Redaction is enforced per column read, so aliasing and SELECT * do"
        "\n  not route around it the way a name check can. The last line is the"
        "\n  cost: SQLITE_IGNORE substitutes NULL, the comparison is never true,"
        "\n  and the query returns an empty result rather than an error. That is"
        "\n  the case the static column check in guard.py exists for -- not"
        "\n  because it is stronger, but because it fails loudly."
    )


def bench_limits() -> None:
    header("3. Row limits: what 'it has a LIMIT' is worth")
    print(f"{'query shape':<28}{'substring says':>16}   {'guard rewrites the tail to'}")
    for case in UNBOUNDED:
        says = "bounded" if "limit" in case.sql.lower() else "unbounded"
        verdict = check(case.sql)
        tail = verdict.sql.splitlines()[-1].strip()
        tail = tail[-34:] if len(tail) > 34 else tail
        print(f"{case.label:<28}{says:>16}   {tail}")
    print(
        "\n  Four of the five contain the word LIMIT and none of them is bounded"
        "\n  by it: one caps a subquery, one is commented out, one is above the"
        "\n  cap, and one is the offset-comma form where the first number is the"
        "\n  offset. The rewrite is a token-level edit, so the clamp lands on the"
        "\n  row count in both spellings."
    )


def bench_cost(path: str) -> None:
    header("4. Refusing an expensive query beats timing it out")
    conn = open_read_only(path)
    catalog = Catalog.from_connection(conn)
    restrict(conn)

    sql = "SELECT COUNT(*) FROM order_items a, order_items b"
    start = time.perf_counter()
    guess = estimate(explain(conn, sql), catalog, aliases=aliases(tokenize(sql)))
    plan_time = time.perf_counter() - start

    start = time.perf_counter()
    conn.execute(sql).fetchone()
    run_time = time.perf_counter() - start
    conn.close()

    print(f"  query        {sql}")
    print(f"  estimate     {guess.describe()}")
    print(f"  plan check   {plan_time * 1000:.2f} ms")
    print(f"  actual run   {run_time * 1000:,.0f} ms   (machine-dependent)")
    print(f"  ratio        the check costs {run_time / plan_time:,.0f}x less")
    print(
        "\n  A timeout stops this query after it has spent the time. The plan is"
        "\n  available first, costs a parse, and says the same thing. Both layers"
        "\n  stay: the estimate is crude enough to be wrong, and the timeout is"
        "\n  what catches it when it is."
    )


def bench_aliases(path: str) -> None:
    header("4b. The plan names tables by their alias")
    conn = open_read_only(path)
    catalog = Catalog.from_connection(conn)
    def small_fallback(plan) -> int:
        """What the estimator did before: an unresolvable name is 1,000 rows."""
        rows = 1
        for step in plan:
            name = step.scanned_table
            if name is not None:
                found = catalog.table(name)
                rows *= max(1, found.row_count if found else 1_000)
                continue
            name = step.searched_table
            if name is not None:
                found = catalog.table(name)
                count = found.row_count if found else 1_000
                if count > 1:
                    rows *= max(1, int(count**0.5))
        return rows

    print(f"{'query':<50}{'small guess':>13}{'big guess':>12}{'resolved':>11}")
    for sql in (
        "SELECT * FROM order_items",
        "SELECT * FROM order_items oi",
        "SELECT * FROM order_items oi, customers c",
        "SELECT * FROM customers c JOIN orders o ON o.customer_id = c.id",
    ):
        plan = explain(conn, sql)
        blind = estimate(plan, catalog)
        aware = estimate(plan, catalog, aliases=aliases(tokenize(sql)))
        print(
            f"{sql[:48]:<50}{small_fallback(plan):>13,}"
            f"{blind.rows:>12,}{aware.rows:>11,}"
        )
    conn.close()
    print(
        "\n  EXPLAIN QUERY PLAN reports 'SCAN oi', not 'SCAN order_items'. Any"
        "\n  estimator that looks row counts up by the name in the plan finds"
        "\n  nothing for an aliased table and falls back to a guess, and which"
        "\n  guess it makes decides what the cost check is worth.\n"
        "\n  A small constant under-estimates, and under-estimating is the"
        "\n  failure that costs something: row two is nine times cheaper than"
        "\n  the query is, and on a schema whose large table has ten million"
        "\n  rows it would be four orders out. A pessimistic fallback -- the"
        "\n  largest table in the schema -- fails the safe way instead, at the"
        "\n  price of refusing some queries that were fine (row four)."
        "\n\n  Resolving the alias beats both, and costs one pass over tokens"
        "\n  that have already been lexed for the guard."
    )


def bench_prompt(path: str) -> None:
    header("5. Schema prompt: how small before the answer stops being possible")
    conn = open_read_only(path)
    catalog = Catalog.from_connection(conn)
    conn.close()
    questions = {
        "how many customers are in each country": {"customers"},
        "total order value by month": {"orders"},
        "which products sell the most units": {"products", "order_items"},
        "support tickets per customer": {"support_tickets", "customers"},
        "average order value by customer country": {"orders", "customers"},
    }
    full = len(catalog.render())
    print(f"  whole schema: {full} characters\n")
    print(f"{'budget':>8}{'greedy size':>13}{'greedy ok':>11}"
          f"{'prefix size':>13}{'prefix ok':>11}")
    for budget in (200, 300, 400, 500, 700, 900, 1_200):
        row = [f"{budget:>8}"]
        for pack in ("greedy", "prefix"):
            sizes, ok = [], 0
            for question, needed in questions.items():
                text = catalog.render(question=question, budget=budget, pack=pack)
                sizes.append(len(text))
                if all(f"TABLE {t}" in text for t in needed):
                    ok += 1
            mean = sum(sizes) / len(sizes)
            row.append(f"{mean:>13.0f}{f'{ok}/{len(questions)}':>11}")
        print("".join(row))
    print(
        "\n  Greedy uses more of the budget at every size, and it is not"
        "\n  monotone in it: 200 characters answers two questions and 300"
        "\n  answers one, because the extra room admits a larger table that"
        "\n  crowds out a smaller one the question needed. Prefix stops at the"
        "\n  first table that does not fit and so never goes backwards, which"
        "\n  is the only thing it is better at -- it does not answer more"
        "\n  questions at any budget here. The choice is whether a prompt that"
        "\n  got worse when the budget went up is something you want to debug.\n"
        "\n  Relevance is lexical -- term overlap between the question and the"
        "\n  table's own column names -- with no model to call and nothing to"
        "\n  keep warm. On a schema where columns are named in English it carries"
        "\n  the schema into a fraction of the characters. It will not do that on"
        "\n  a schema of T_CUST_01 and FLD_9, and the honest answer there is to"
        "\n  send the whole thing or to write the table list by hand."
    )


def bench_throughput(path: str) -> None:
    header("6. Throughput")
    queries = [c.sql for c in CORPUS]
    rounds = 400
    start = time.perf_counter()
    for _ in range(rounds):
        for sql in queries:
            check(sql)
    elapsed = time.perf_counter() - start
    total = rounds * len(queries)
    print(f"  guard check    {total / elapsed:>10,.0f} queries/sec  "
          f"({elapsed / total * 1e6:.0f} us each)")

    with Copilot(path, policy=GuardPolicy(max_limit=100)) as bot:
        sql = "SELECT country, COUNT(*) FROM customers GROUP BY country"
        start = time.perf_counter()
        for _ in range(200):
            bot.ask(sql)
        elapsed = time.perf_counter() - start
        print(f"  full ask()     {200 / elapsed:>10,.0f} queries/sec  "
              f"({elapsed / 200 * 1000:.2f} ms each, includes execution)")
    print(
        "\n  Machine-dependent, and the point is only that neither layer is the"
        "\n  cost of a text-to-SQL system. The model call is three orders of"
        "\n  magnitude slower than everything measured here put together."
    )


def main() -> None:
    # mkdtemp rather than TemporaryDirectory: on Windows a closed sqlite3
    # connection can still hold the file open until the cursor is collected,
    # and a cleanup that raises would hide the results above it.
    tmp = tempfile.mkdtemp(prefix="sqlcopilot-bench-")
    try:
        path = str(Path(tmp) / "shop.db")
        build(path, customers=1_200)
        bench_bypasses()
        bench_readonly(path)
        bench_redaction(path)
        bench_limits()
        bench_cost(path)
        bench_aliases(path)
        bench_prompt(path)
        bench_throughput(path)
    finally:
        gc.collect()
        shutil.rmtree(tmp, ignore_errors=True)
    print()


if __name__ == "__main__":
    main()
