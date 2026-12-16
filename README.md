# sql-copilot

Guardrails for SQL a language model wrote.

Not a text-to-SQL model, and not a prompt. This is the layer around the
generation step: deciding what the query is allowed to be, costing it before it
runs, executing it somewhere it cannot do damage, and turning the error into
something the model can act on. That layer outlives whichever model is current,
and it is where the failures actually are.

Pure standard library. Python 3.10+. No runtime dependencies.

```python
from sqlcopilot import Copilot, GuardPolicy

bot = Copilot("shop.db", policy=GuardPolicy(max_limit=200))

prompt = bot.schema_prompt("revenue by country last month", budget=1500)
# ... send prompt to a model, get SQL back ...

outcome = bot.ask(generated_sql)
outcome.report()
# '14 rows in 3ms'
# or 'refused: statement_kind: delete is not an allowed statement'
# or 'error: no such column: emial  hint: did you mean email, full_name?'
```

## What the measurements found

From `python benchmarks/guard_bench.py`, against the installed SQLite 3.50.4.
Four of the findings below are things the tests caught in this code, not
hypotheticals.

### The checks people write instead of a lexer

A corpus of 23 queries: 13 that must be refused, 10 that must be allowed. Each
dangerous one defeats at least one popular check; each safe one is wrongly
refused by at least one.

| guard | admits danger | refuses safe | correct |
|---|---:|---:|---:|
| `startswith("SELECT")` or `"WITH"` | 6/13 | 0/10 | 74% |
| `";" not in sql` | 11/13 | 1/10 | 48% |
| banned-word regular expression | 2/13 | 4/10 | 74% |
| all three together | 2/13 | 5/10 | 70% |
| `sqlcopilot.check` | **0/13** | **0/10** | **100%** |

The headline bypass is that **SQLite accepts a CTE in front of DML**:

```sql
WITH victims AS (SELECT id FROM users) DELETE FROM users
```

That starts with `WITH`, contains no semicolon, and runs. An allowlist of
`{SELECT, WITH}` — which is what you write the moment someone needs a CTE — is
a hole. `analyse.statement_kind` walks past the CTE list with balanced
parentheses to find the verb that actually applies, because the first `SELECT`
after `WITH` is almost always inside the CTE and says nothing about the
statement.

The right-hand column matters as much as the left. A banned-word regex refuses
four queries out of ten that are completely fine: searching a support ticket for
the words `drop table`, a comment reading `-- insert more columns later`, a
status value of `'update pending'`. That is why a guard built this way gets
switched off in week three.

### `mode=ro` is not a sandbox

| operation | `mode=ro` alone | `+ restrict()` |
|---|---|---|
| `ATTACH DATABASE ':memory:' AS other` | **allowed** | denied |
| `PRAGMA writable_schema = ON` | **allowed** | denied |
| `CREATE TEMP TABLE scratch (a)` | **allowed** | denied |
| `UPDATE customers SET country = 'XX'` | denied | denied |
| `SELECT COUNT(*) FROM customers` | allowed | allowed |

Opening the file read-only stops writes to *that file*. An attachment is opened
with its own permissions, so `ATTACH` is a route out of the read-only database
and into a writable one; temp storage is not the main database; and
`writable_schema` is what it sounds like. `runner.restrict()` installs a SQLite
authorizer, which closes all three at the engine, where no amount of creative
quoting reaches.

### Column redaction is stronger than a name check, and quieter

Answering `SQLITE_IGNORE` to a read of a denied column substitutes NULL. It is
enforced per column read, so neither `SELECT *` nor an alias routes around it —
both of which defeat a check that looks for the column's name.

```
named explicitly   (1, None)
via SELECT *       tax_id is column 4, value None
via an alias       (None,)
used in a WHERE    []            <-- not an error, a wrong answer
```

That last line is the edge. A redacted column in a predicate compares as NULL,
so the query comes back empty instead of failing. Which is exactly why the
static column check in `guard.py` is still worth running: not because it is
stronger, but because it fails loudly.

### "It has a LIMIT" is worth very little

| query shape | substring check says | what the guard runs |
|---|---|---|
| `SELECT * FROM order_items` | unbounded | `LIMIT 1000` |
| `SELECT * FROM (SELECT * FROM order_items LIMIT 5)` | bounded | `... LIMIT 1000` |
| `... LIMIT 50000` | bounded | `... LIMIT 1000` |
| `... -- LIMIT 10` | bounded | `... LIMIT 1000` |
| `... LIMIT 20, 50000` | bounded | `... LIMIT 20, 1000` |

Four of the five contain the word LIMIT and none is bounded by it: one caps a
subquery while the outer select returns everything, one is commented out, one is
above the cap, and one is the offset-comma form — where `LIMIT 20, 50000` means
*offset 20, fifty thousand rows*, the opposite way round from the `OFFSET`
spelling. The rewrite is a token-level edit, so the clamp lands on the row count
in both.

### Refusing an expensive query beats timing it out

```
query        SELECT COUNT(*) FROM order_items a, order_items b
estimate     full scan of a, b; ~77,228,944 rows examined
plan check   0.10 ms
actual run   764 ms
```

Four orders of magnitude, and the gap grows with the data. A timeout stops the
query after it has already spent the time; `EXPLAIN QUERY PLAN` says the same
thing beforehand for the cost of a parse. Both layers stay — the estimate is
crude enough to be wrong, and the timeout is what catches it when it is.

### The plan names tables by their alias

This one was a bug here, found by a test that expected `SEARCH orders` and got
`SEARCH c`.

| query | small fallback | large fallback | alias-resolved |
|---|---:|---:|---:|
| `SELECT * FROM order_items` | 8,788 | 8,788 | 8,788 |
| `SELECT * FROM order_items oi` | **1,000** | 8,788 | 8,788 |
| `SELECT * FROM order_items oi, customers c` | **1,000,000** | 77,228,944 | 77,228,944 |
| `... customers c JOIN orders o ON o.customer_id = c.id` | 31,000 | 817,284 | 119,102 |

`EXPLAIN QUERY PLAN` reports `SCAN oi`, not `SCAN order_items`. An estimator
that looks row counts up by the name in the plan finds nothing for any aliased
table and falls back to a guess — and which guess it makes decides whether the
cost check is worth anything. A small constant under-estimates by 9x on row two
and would be four orders out on a ten-million-row table; the pessimistic
fallback fails the safe way, at the price of refusing some queries that were
fine. Resolving the alias beats both and costs one pass over tokens the guard
has already lexed.

### Greedy schema packing is not monotone in the budget

Five questions with known required tables, rendered under a character budget:

| budget | greedy size | greedy answerable | prefix size | prefix answerable |
|-------:|------------:|------------------:|------------:|------------------:|
|    200 |         166 |           **2/5** |          95 |               1/5 |
|    300 |         241 |           **1/5** |         214 |               1/5 |
|    400 |         359 |               1/5 |         295 |               1/5 |
|    500 |         429 |               2/5 |         367 |               2/5 |
|    700 |         664 |               4/5 |         637 |               4/5 |
|    900 |         879 |               5/5 |         879 |               5/5 |

Greedy fills the budget better at every size and goes *backwards* from 200 to
300: the extra room admits a larger table that crowds out a smaller one the
question needed. `pack="prefix"` stops at the first table that does not fit, so
the set it emits only ever grows — which is the only thing it is better at; it
does not answer more questions at any budget here. The choice is whether a
prompt that got worse when you raised the budget is something you want to debug
at 2am.

Relevance is lexical: term overlap between the question and the table's own
column names. No model to call, nothing to keep warm, nothing to go stale. It
will not work on a schema of `T_CUST_01` and `FLD_9`, and the honest answer
there is to send the whole thing or name the tables by hand.

### Throughput

```
guard check     30,732 queries/sec   (33 us each)
full ask()       2,459 queries/sec   (0.41 ms each, includes execution)
```

Neither layer is the cost of a text-to-SQL system. The model call is three
orders of magnitude slower than everything measured here put together.

## Design decisions

**Two layers that do not trust each other.** The guard is static and can be
fooled by SQL it reads shallowly; the authorizer is structural and cannot say
anything useful about *why*. Each one closes cases the other misses, and the
benchmark measures them alone for exactly that reason.

**The lexer never raises.** An unterminated string becomes an `unterminated`
token rather than an exception. Raising would push the caller into a
`try/except`, and the `except` branch of a security check is the easiest place
in a system to accidentally allow something. The guard refuses unterminated
input explicitly instead.

**Table references are over-collected, then corrected.** `references()` takes
the name after `FROM`/`JOIN`/`INTO`/`UPDATE` positionally, which is shallow and
also catches CTE names. Failing closed on a name it does not recognise is right
for a guard — but applied to CTE names it refuses most real analytics SQL, so
`cte_names()` subtracts the ones the statement declared. What a CTE body reads
is still collected in its own right, so subtracting them opens nothing. (This
was found by an end-to-end test, not by reading the code.)

**Unknown names estimate pessimistically.** The fallback row count is the
largest table in the schema, not a small constant. A name the estimator cannot
resolve could be any table, and for a check whose job is to refuse expensive
queries, guessing small is the failure that costs something.

**System tables are denied by name, not by catalog.** `sqlite_master` is
readable on any connection and leaks the whole schema. The catalog deliberately
does not list it, and "unknown table" would be the wrong thing to say about a
table that definitely exists.

**Repair hints, not just errors.** A model handed `no such column:
customer_email` guesses again, often identically. A model handed `no such
column: customer_email; did you mean email, customer_id?` usually gets it next
try. The hint costs an edit-distance scan over names already in memory, with an
early exit once a candidate is too far to be useful.

**No prompt template anywhere.** `schema_prompt` renders context; sending it is
the caller's business. Coupling this to a particular model's prompt format would
date the useful half of the library to the model it was written for.

## Layout

| module | what it holds |
|---|---|
| `tokens.py` | the lexer: strings, both comment styles, four identifier quotings, blobs, parameters |
| `analyse.py` | statement splitting, `statement_kind` (including the CTE walk), table references, aliases, CTE names |
| `guard.py` | `GuardPolicy`, `check()`, the LIMIT rewrite |
| `catalog.py` | schema introspection, relevance-ranked rendering under a budget, edit-distance suggestions |
| `plan.py` | `EXPLAIN QUERY PLAN` parsing, cartesian detection, row estimates |
| `runner.py` | read-only connections, the authorizer, deadline and row cap |
| `copilot.py` | the front door: validate, cost, run, hint |

## Running it

```bash
pip install -e ".[dev]"
pytest -q                            # 271 tests
ruff check .
python benchmarks/guard_bench.py     # ~5 seconds
```

CI runs the tests on 3.10, 3.11 and 3.12 and the benchmarks on 3.12.

## Scope

SQLite, deliberately. The authorizer, `EXPLAIN QUERY PLAN` and the progress
handler are SQLite-specific and are the most valuable things here, so pretending
to be portable would mean giving them up. The lexer and the statement allowlist
are dialect-agnostic enough to port; `catalog.py` and `runner.py` are not, and
the Postgres equivalents are a role with `pg_catalog` access, `EXPLAIN` without
`ANALYZE`, and `statement_timeout`.

There is no HTTP layer and no model client. Adding either would make this a
service rather than a library, and the guard is more useful as something you can
run over a log of what a model produced last week.

MIT licensed.
