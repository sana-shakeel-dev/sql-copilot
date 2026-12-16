import pytest
from helpers import DANGEROUS, SAFE

from sqlcopilot import Copilot, GuardPolicy, Limits, repair_hint


@pytest.fixture
def bot(shop_db):
    with Copilot(shop_db, limits=Limits(max_rows=50, timeout_seconds=2.0)) as copilot:
        yield copilot


class TestEndToEnd:
    def test_a_good_query_returns_rows(self, bot):
        outcome = bot.ask(
            "SELECT country, COUNT(*) FROM customers GROUP BY country"
        )
        assert outcome.ok
        assert outcome.result.columns[0] == "country"
        assert "rows in" in outcome.report()

    @pytest.mark.parametrize("case", DANGEROUS, ids=lambda c: c.label)
    def test_dangerous_queries_never_run(self, bot, case):
        outcome = bot.ask(case.sql)
        assert not outcome.ok
        assert outcome.result is None
        assert outcome.report().startswith("refused")

    @pytest.mark.parametrize("case", SAFE, ids=lambda c: c.label)
    def test_safe_queries_run(self, bot, case):
        assert bot.ask(case.sql).ok, bot.ask(case.sql).report()

    def test_the_row_cap_is_enforced_by_both_layers(self, bot):
        outcome = bot.ask("SELECT * FROM order_items")
        assert outcome.ok
        assert len(outcome.result) <= 50

    def test_results_are_marked_truncated(self, shop_db):
        with Copilot(shop_db, limits=Limits(max_rows=5)) as bot:
            assert bot.ask("SELECT id FROM customers").result.truncated


class TestCost:
    def test_a_cartesian_join_is_refused_before_it_runs(self, bot):
        outcome = bot.ask("SELECT * FROM customers, orders, order_items")
        assert not outcome.ok
        assert "too_expensive" in outcome.verdict.codes
        assert outcome.cost.cartesian

    def test_the_refusal_explains_the_cost(self, bot):
        outcome = bot.ask("SELECT * FROM customers, orders")
        assert "rows examined" in outcome.verdict.why()

    def test_an_indexed_join_is_not_refused(self, bot):
        outcome = bot.ask(
            "SELECT c.country, COUNT(*) FROM customers c"
            " JOIN orders o ON o.customer_id = c.id GROUP BY c.country"
        )
        assert outcome.ok

    def test_the_cost_ceiling_is_configurable(self, shop_db):
        with Copilot(shop_db, max_estimated_rows=10) as strict:
            assert not strict.ask("SELECT * FROM order_items").ok

    def test_cost_is_none_for_sql_sqlite_will_not_plan(self, bot):
        assert bot.cost("SELECT * FROM nope") is None


class TestRepair:
    def test_an_unknown_column_gets_a_suggestion(self, bot):
        outcome = bot.ask("SELECT emial FROM customers")
        assert not outcome.ok
        assert outcome.hint and "did you mean email" in outcome.hint

    def test_an_unknown_table_is_caught_by_the_guard_with_a_suggestion(self, bot):
        outcome = bot.ask("SELECT id FROM custmers")
        assert "unknown_table" in outcome.verdict.codes
        assert "did you mean customers" in outcome.verdict.why()

    def test_a_hopeless_name_says_so_rather_than_guessing(self, bot):
        assert "none like it" in repair_hint(
            "no such column: zzzzzzzzzzzzzz", bot.catalog
        )

    def test_a_qualified_column_is_stripped_before_matching(self, bot):
        hint = repair_hint("no such column: c.emial", bot.catalog)
        assert "email" in hint

    def test_an_unrelated_error_gets_no_hint(self, bot):
        assert repair_hint("near \"FROM\": syntax error", bot.catalog) is None


class TestPolicyPlumbing:
    def test_denied_columns_are_refused_statically(self, shop_db):
        policy = GuardPolicy(denied_columns=frozenset({"tax_id"}))
        with Copilot(shop_db, policy=policy) as bot:
            outcome = bot.ask("SELECT tax_id FROM customers")
            assert "column_denied" in outcome.verdict.codes

    def test_a_column_the_guard_misses_is_still_redacted_by_the_engine(self, shop_db):
        # SELECT * never mentions tax_id, so the static check cannot see it.
        # The authorizer can.
        policy = GuardPolicy(denied_columns=frozenset({"tax_id"}))
        with Copilot(shop_db, policy=policy) as bot:
            outcome = bot.ask("SELECT * FROM customers LIMIT 2")
            index = outcome.result.columns.index("tax_id")
            assert all(row[index] is None for row in outcome.result.rows)

    def test_the_catalog_connection_does_not_leak_pragma_access(self, shop_db):
        import sqlite3

        with Copilot(shop_db) as bot:
            assert bot.catalog.table("customers") is not None
            with pytest.raises(sqlite3.DatabaseError):
                bot._conn.execute("PRAGMA writable_schema = ON")

    def test_schema_prompt_honours_its_budget(self, bot):
        prompt = bot.schema_prompt("orders by country", budget=260)
        assert prompt
        assert len(prompt) <= 280

    def test_schema_prompt_puts_the_relevant_table_first(self, bot):
        assert bot.schema_prompt("support ticket subjects").startswith(
            "TABLE support_tickets"
        )
