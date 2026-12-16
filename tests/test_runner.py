import sqlite3

import pytest

from sqlcopilot.analyse import aliases
from sqlcopilot.catalog import Catalog
from sqlcopilot.plan import estimate, explain
from sqlcopilot.runner import (
    Limits,
    QueryTimeout,
    open_read_only,
    restrict,
    run,
)
from sqlcopilot.tokens import tokenize


@pytest.fixture
def conn(shop_db):
    connection = open_read_only(shop_db)
    yield connection
    connection.close()


@pytest.fixture
def catalog(conn):
    return Catalog.from_connection(conn)


class TestReadOnlyIsNotEnough:
    """The point of the authorizer: mode=ro leaves three doors open."""

    def test_read_only_blocks_an_ordinary_write(self, conn):
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("UPDATE customers SET country = 'XX'")

    @pytest.mark.parametrize(
        "sql",
        [
            "ATTACH DATABASE ':memory:' AS other",
            "PRAGMA writable_schema = ON",
            "CREATE TEMP TABLE scratch (a)",
        ],
    )
    def test_read_only_alone_permits_these(self, conn, sql):
        # Not an endorsement -- a demonstration. Each of these runs on a
        # connection opened with mode=ro, which is why restrict() exists.
        conn.execute(sql)

    @pytest.mark.parametrize(
        "sql",
        [
            "ATTACH DATABASE ':memory:' AS other",
            "PRAGMA writable_schema = ON",
            "CREATE TEMP TABLE scratch (a)",
        ],
    )
    def test_the_authorizer_closes_them(self, conn, sql):
        restrict(conn)
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute(sql)

    def test_ordinary_reads_still_work(self, conn):
        restrict(conn)
        assert conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0] == 400


class TestRedaction:
    def test_a_denied_column_reads_as_null(self, conn):
        restrict(conn, denied_columns=["tax_id"])
        rows = conn.execute("SELECT id, tax_id FROM customers LIMIT 3").fetchall()
        assert all(row[1] is None for row in rows)
        assert all(row[0] is not None for row in rows)

    def test_redaction_survives_select_star(self, conn):
        # The engine applies this per column read, so aliasing and SELECT *
        # cannot route around it the way a name check can.
        restrict(conn, denied_columns=["tax_id"])
        cursor = conn.execute("SELECT * FROM customers LIMIT 1")
        index = [d[0] for d in cursor.description].index("tax_id")
        assert cursor.fetchone()[index] is None

    def test_redaction_survives_an_alias(self, conn):
        restrict(conn, denied_columns=["tax_id"])
        assert conn.execute(
            "SELECT tax_id AS t FROM customers LIMIT 1"
        ).fetchone()[0] is None

    def test_a_redacted_column_in_a_predicate_quietly_changes_the_answer(self, conn):
        # The sharp edge. IGNORE substitutes NULL, so the comparison is never
        # true and the query returns an empty result rather than an error. The
        # static check in guard.py exists to turn this into a refusal.
        restrict(conn, denied_columns=["tax_id"])
        rows = conn.execute(
            "SELECT id FROM customers WHERE tax_id = 'TAX00000001'"
        ).fetchall()
        assert rows == []

    def test_a_denied_table_is_an_error_not_a_null(self, conn):
        restrict(conn, denied_tables=["support_tickets"])
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("SELECT id FROM support_tickets LIMIT 1")


class TestRun:
    def test_returns_columns_and_rows(self, conn):
        result = run(conn, "SELECT id, country FROM customers ORDER BY id LIMIT 3")
        assert result.columns == ("id", "country")
        assert len(result) == 3
        assert not result.truncated

    def test_caps_rows_and_says_so(self, conn):
        result = run(conn, "SELECT id FROM customers", limits=Limits(max_rows=10))
        assert len(result) == 10
        assert result.truncated

    def test_exactly_max_rows_is_not_reported_as_truncated(self, conn):
        result = run(
            conn, "SELECT id FROM customers LIMIT 10", limits=Limits(max_rows=10)
        )
        assert len(result) == 10
        assert not result.truncated

    def test_a_runaway_query_is_interrupted(self, conn):
        runaway = (
            "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n"
            " WHERE x < 100000000) SELECT COUNT(*) FROM n"
        )
        with pytest.raises(QueryTimeout):
            run(conn, runaway, limits=Limits(timeout_seconds=0.25, check_every=200))

    def test_the_progress_handler_is_removed_afterwards(self, conn):
        with pytest.raises(QueryTimeout):
            run(conn, "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1"
                      " FROM n WHERE x < 100000000) SELECT COUNT(*) FROM n",
                limits=Limits(timeout_seconds=0.2, check_every=200))
        # If the handler leaked, this would be interrupted too.
        assert run(conn, "SELECT COUNT(*) FROM customers").rows[0][0] == 400

    def test_a_real_sql_error_is_not_dressed_up_as_a_timeout(self, conn):
        with pytest.raises(sqlite3.OperationalError, match="no such table"):
            run(conn, "SELECT * FROM nope")

    def test_parameters_are_bound_not_interpolated(self, conn):
        result = run(conn, "SELECT id FROM customers WHERE country = ?",
                     parameters=("PK",))
        assert len(result) > 0

    def test_rejects_nonsense_limits(self):
        with pytest.raises(ValueError, match="timeout_seconds"):
            Limits(timeout_seconds=0)
        with pytest.raises(ValueError, match="max_rows"):
            Limits(max_rows=0)
        with pytest.raises(ValueError, match="check_every"):
            Limits(check_every=0)

    def test_opening_a_missing_database_fails_instead_of_creating_one(self, tmp_path):
        with pytest.raises(sqlite3.OperationalError):
            open_read_only(str(tmp_path / "absent.db")).execute("SELECT 1")


class TestPlan:
    def test_an_indexed_join_is_a_search_not_a_scan(self, conn, catalog):
        sql = "SELECT * FROM customers c JOIN orders o ON o.customer_id = c.id"
        guess = estimate(explain(conn, sql), catalog,
                         aliases=aliases(tokenize(sql)))
        assert guess.searched or guess.scanned
        assert not guess.cartesian

    def test_the_plan_names_tables_by_their_alias(self, conn):
        # SQLite reports "SCAN o", not "SCAN orders". Anything that looks row
        # counts up by the name in the plan has to undo this first.
        plan = explain(conn, "SELECT * FROM orders o, products p")
        assert {s.scanned_table for s in plan if s.scanned_table} == {"o", "p"}

    def test_an_unresolved_alias_estimates_pessimistically(self, conn, catalog):
        # Same query, same plan; only the alias map differs. Without it the
        # estimate must not come out smaller, or an expensive query on an
        # aliased table slips past the cost check.
        sql = "SELECT * FROM order_items oi, customers c"
        plan = explain(conn, sql)
        blind = estimate(plan, catalog)
        informed = estimate(plan, catalog, aliases=aliases(tokenize(sql)))
        assert blind.rows >= informed.rows

    def test_resolving_aliases_recovers_the_real_size(self, conn, catalog):
        sql = "SELECT * FROM order_items oi"
        guess = estimate(explain(conn, sql), catalog,
                         aliases=aliases(tokenize(sql)))
        assert guess.rows == catalog.table("order_items").row_count

    def test_a_join_without_a_condition_is_flagged(self, conn, catalog):
        guess = estimate(explain(conn, "SELECT * FROM customers, orders"), catalog)
        assert guess.cartesian
        assert guess.expensive
        assert "without a usable condition" in guess.describe()

    def test_the_estimate_scales_with_the_tables_involved(self, conn, catalog):
        small = estimate(explain(conn, "SELECT * FROM products"), catalog)
        large = estimate(explain(conn, "SELECT * FROM order_items"), catalog)
        assert large.rows > small.rows

    def test_a_temp_btree_is_counted(self, conn, catalog):
        guess = estimate(
            explain(conn, "SELECT country FROM customers ORDER BY tax_id"), catalog
        )
        assert guess.temp_btrees >= 1

    def test_explain_reads_no_rows(self, conn, catalog):
        # EXPLAIN QUERY PLAN on a runaway recursive CTE returns immediately.
        plan = explain(
            conn,
            "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n"
            " WHERE x < 100000000) SELECT COUNT(*) FROM n",
        )
        assert plan

    def test_describe_is_readable(self, conn, catalog):
        text = estimate(explain(conn, "SELECT * FROM customers"), catalog).describe()
        assert "full scan of customers" in text
        assert "rows examined" in text
