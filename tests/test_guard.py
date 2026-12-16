import pytest
from helpers import CORPUS, DANGEROUS, SAFE, UNBOUNDED

from sqlcopilot.guard import GuardPolicy, check


class TestCorpus:
    @pytest.mark.parametrize("case", CORPUS, ids=lambda c: c.label)
    def test_the_guard_agrees_with_the_corpus(self, case):
        verdict = check(case.sql)
        assert verdict.allowed is not case.dangerous, verdict.why()

    @pytest.mark.parametrize("case", DANGEROUS, ids=lambda c: c.label)
    def test_every_refusal_gives_a_reason(self, case):
        assert check(case.sql).reasons

    @pytest.mark.parametrize("case", SAFE, ids=lambda c: c.label)
    def test_allowed_queries_come_back_runnable(self, case):
        verdict = check(case.sql)
        assert verdict.sql.strip()
        assert case.sql.split()[0].lower() in verdict.sql.lower()


class TestStatementKinds:
    def test_only_select_by_default(self):
        assert check("SELECT 1").allowed
        assert "statement_kind" in check("DELETE FROM t").codes

    def test_the_allowlist_is_configurable(self):
        policy = GuardPolicy(allowed_kinds=frozenset({"select", "explain"}))
        assert check("EXPLAIN SELECT 1", policy=policy).allowed

    def test_multiple_statements_are_refused_and_named(self):
        verdict = check("SELECT 1; SELECT 2")
        assert "multiple_statements" in verdict.codes
        assert "2 statements" in verdict.why()

    def test_multiple_statements_can_be_permitted(self):
        policy = GuardPolicy(allow_multiple_statements=True)
        assert check("SELECT 1; SELECT 2", policy=policy).allowed

    def test_an_unterminated_literal_refuses_the_whole_query(self):
        verdict = check("SELECT * FROM t WHERE a = 'x")
        assert "unterminated" in verdict.codes

    def test_nothing_to_run_is_refused_rather_than_allowed(self):
        assert check("-- just a comment").codes == ("empty",)


class TestTables:
    def test_system_tables_are_denied_without_a_catalog(self):
        assert "table_denied" in check("SELECT * FROM sqlite_master").codes
        assert "table_denied" in check("SELECT * FROM sqlite_sequence").codes

    def test_a_denylist_is_honoured(self):
        policy = GuardPolicy(denied_tables=frozenset({"customers"}))
        assert "table_denied" in check("SELECT * FROM customers", policy=policy).codes

    def test_an_allowlist_refuses_everything_else(self):
        policy = GuardPolicy(allowed_tables=frozenset({"orders"}))
        assert check("SELECT * FROM orders", policy=policy).allowed
        assert not check("SELECT * FROM customers", policy=policy).allowed

    def test_unknown_tables_are_caught_against_a_catalog(self, shop_db):
        from sqlcopilot.catalog import Catalog
        from sqlcopilot.runner import open_read_only

        conn = open_read_only(shop_db)
        catalog = Catalog.from_connection(conn)
        conn.close()
        verdict = check("SELECT * FROM custmers", catalog=catalog)
        assert "unknown_table" in verdict.codes
        assert "did you mean customers" in verdict.why()

    def test_denied_columns_are_named(self):
        policy = GuardPolicy(denied_columns=frozenset({"tax_id"}))
        verdict = check("SELECT tax_id FROM customers", policy=policy)
        assert "column_denied" in verdict.codes

    def test_a_denied_column_name_inside_a_literal_is_not_a_hit(self):
        policy = GuardPolicy(denied_columns=frozenset({"tax_id"}))
        assert check("SELECT id FROM customers WHERE note = 'tax_id'",
                     policy=policy).allowed


class TestJoins:
    def test_a_join_limit_applies(self):
        policy = GuardPolicy(max_joins=1)
        sql = "SELECT * FROM a JOIN b ON 1 JOIN c ON 1"
        assert "too_many_joins" in check(sql, policy=policy).codes

    def test_the_join_limit_can_be_turned_off(self):
        sql = "SELECT 1 FROM a " + " ".join(f"JOIN t{n} ON 1" for n in range(12))
        assert check(sql, policy=GuardPolicy(max_joins=None)).allowed

    def test_the_word_join_inside_a_string_does_not_count(self):
        policy = GuardPolicy(max_joins=0)
        assert check("SELECT 'join join join' FROM a", policy=policy).allowed


class TestLimits:
    def test_a_missing_limit_is_added(self):
        verdict = check("SELECT * FROM orders")
        assert verdict.allowed and verdict.rewritten
        assert verdict.sql.rstrip().endswith("LIMIT 1000")

    def test_a_small_limit_is_left_alone(self):
        verdict = check("SELECT * FROM orders LIMIT 10")
        assert not verdict.rewritten
        assert verdict.sql.strip() == "SELECT * FROM orders LIMIT 10"

    def test_an_oversized_limit_is_clamped(self):
        verdict = check("SELECT * FROM orders LIMIT 50000")
        assert verdict.sql.strip().endswith("LIMIT 1000")

    def test_the_comma_form_clamps_the_count_not_the_offset(self):
        # LIMIT 20, 50000 means offset 20 and 50000 rows, which is the opposite
        # way round from LIMIT 50000 OFFSET 20.
        verdict = check("SELECT * FROM orders LIMIT 20, 50000")
        assert verdict.sql.strip().endswith("LIMIT 20, 1000")

    def test_offset_spelling_clamps_the_row_count(self):
        verdict = check("SELECT * FROM orders LIMIT 50000 OFFSET 20")
        assert "LIMIT 1000 OFFSET 20" in verdict.sql

    def test_a_limit_only_on_a_subquery_does_not_bound_the_query(self):
        verdict = check("SELECT * FROM (SELECT * FROM order_items LIMIT 5)")
        assert verdict.rewritten
        assert verdict.sql.rstrip().endswith("LIMIT 1000")
        assert "LIMIT 5" in verdict.sql

    def test_a_limit_inside_a_comment_does_not_count(self):
        verdict = check("SELECT * FROM orders -- LIMIT 10")
        assert verdict.rewritten
        assert verdict.sql.rstrip().endswith("LIMIT 1000")

    def test_the_rewrite_survives_a_trailing_line_comment(self):
        verdict = check("SELECT id FROM orders -- note")
        assert "\n" in verdict.sql
        assert verdict.sql.splitlines()[-1].strip() == "LIMIT 1000"

    def test_limits_can_be_turned_off(self):
        policy = GuardPolicy(require_limit=False)
        verdict = check("SELECT * FROM orders", policy=policy)
        assert not verdict.rewritten

    def test_the_cap_is_configurable(self):
        verdict = check("SELECT * FROM orders", policy=GuardPolicy(max_limit=25))
        assert verdict.sql.rstrip().endswith("LIMIT 25")

    @pytest.mark.parametrize("case", UNBOUNDED, ids=lambda c: c.label)
    def test_every_unbounded_shape_comes_back_bounded(self, case):
        verdict = check(case.sql)
        assert verdict.allowed
        assert verdict.rewritten
        assert verdict.sql.rstrip().endswith("1000")


class TestVerdict:
    def test_a_refusal_returns_the_original_sql_unchanged(self):
        sql = "DELETE FROM orders"
        assert check(sql).sql == sql

    def test_why_reads_as_a_sentence(self):
        assert "not an allowed statement" in check("DROP TABLE t").why()

    def test_an_allowed_query_has_no_reasons(self):
        assert check("SELECT 1").why() == "ok"


@pytest.fixture(scope="module")
def shop_catalog(shop_db):
    from sqlcopilot.catalog import Catalog
    from sqlcopilot.runner import open_read_only

    conn = open_read_only(shop_db)
    try:
        return Catalog.from_connection(conn)
    finally:
        conn.close()


class TestCommonTableExpressions:
    def test_a_cte_name_is_not_an_unknown_table(self, shop_catalog):
        sql = "WITH recent AS (SELECT * FROM orders) SELECT COUNT(*) FROM recent"
        assert check(sql, catalog=shop_catalog).allowed

    def test_what_the_cte_reads_is_still_checked(self, shop_catalog):
        sql = "WITH leak AS (SELECT * FROM sqlite_master) SELECT * FROM leak"
        assert "table_denied" in check(sql, catalog=shop_catalog).codes

    def test_a_cte_cannot_launder_an_unknown_table(self, shop_catalog):
        sql = "WITH t AS (SELECT * FROM custmers) SELECT * FROM t"
        assert "unknown_table" in check(sql, catalog=shop_catalog).codes

    def test_a_cte_in_front_of_delete_is_still_refused(self, shop_catalog):
        sql = "WITH v AS (SELECT 1) DELETE FROM customers"
        assert "statement_kind" in check(sql, catalog=shop_catalog).codes
