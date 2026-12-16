import pytest

from sqlcopilot.catalog import Catalog, edit_distance
from sqlcopilot.runner import open_read_only


@pytest.fixture(scope="module")
def catalog(shop_db):
    conn = open_read_only(shop_db)
    try:
        return Catalog.from_connection(conn)
    finally:
        conn.close()


class TestIntrospection:
    def test_finds_every_table(self, catalog):
        assert set(catalog.names()) == {
            "customers", "orders", "order_items", "products", "support_tickets"
        }

    def test_skips_sqlite_internal_tables(self, catalog):
        assert not any(n.startswith("sqlite_") for n in catalog.names())

    def test_reads_column_types_and_constraints(self, catalog):
        customers = catalog.table("customers")
        assert customers.column("id").primary_key
        assert customers.column("email").not_null
        assert customers.column("tax_id").not_null is False
        assert customers.column("price") is None

    def test_reads_foreign_keys(self, catalog):
        keys = catalog.table("orders").foreign_keys
        assert any(
            k.column == "customer_id" and k.references_table == "customers"
            for k in keys
        )

    def test_counts_rows(self, catalog):
        assert catalog.table("customers").row_count == 400
        assert catalog.table("orders").row_count > 0

    def test_counting_can_be_skipped(self, shop_db):
        conn = open_read_only(shop_db)
        try:
            cheap = Catalog.from_connection(conn, count_rows=False)
        finally:
            conn.close()
        assert cheap.table("customers").row_count == 0
        assert len(cheap.table("customers").columns) == 6

    def test_lookup_is_case_insensitive(self, catalog):
        assert catalog.table("CUSTOMERS") is catalog.table("customers")

    def test_columns_named_finds_the_same_name_across_tables(self, catalog):
        tables = {name for name, _ in catalog.columns_named("customer_id")}
        assert {"orders", "support_tickets"} <= tables


class TestRendering:
    def test_renders_tables_columns_and_keys(self, catalog):
        text = catalog.render(tables=["orders"])
        assert "TABLE orders" in text
        assert "customer_id INTEGER" in text
        assert "FK customer_id -> customers.id" in text
        assert "1,196 rows" in text or "rows" in text

    def test_relevance_puts_the_asked_about_table_first(self, catalog):
        best = catalog.relevance("total value of orders by country")[0][0]
        assert best in {"orders", "customers"}
        assert catalog.relevance("support ticket subjects")[0][0] == "support_tickets"

    def test_relevance_is_deterministic(self, catalog):
        once = catalog.relevance("orders")
        assert once == catalog.relevance("orders")

    def test_a_budget_drops_whole_tables_never_half_of_one(self, catalog):
        text = catalog.render(question="orders by country", budget=300)
        assert len(text) <= 320
        for block in text.split("\n\n"):
            name = block.splitlines()[0].split()[1]
            table = catalog.table(name)
            assert len(block.splitlines()) == 1 + len(table.columns) + len(
                table.foreign_keys
            )

    def test_a_generous_budget_includes_everything(self, catalog):
        text = catalog.render(budget=100_000)
        assert all(f"TABLE {n}" in text for n in catalog.names())

    def test_an_impossible_budget_renders_nothing_rather_than_a_fragment(self, catalog):
        assert catalog.render(question="orders", budget=10) == ""

    def test_explicit_tables_win_over_relevance(self, catalog):
        text = catalog.render(tables=["products"], question="customers")
        assert "TABLE products" in text and "TABLE customers" not in text

    def test_an_unknown_table_name_is_skipped_not_fatal(self, catalog):
        assert catalog.render(tables=["nope", "products"]).startswith("TABLE products")


class TestSuggestions:
    def test_distance_counts_single_edits(self):
        assert edit_distance("email", "emial") == 2
        assert edit_distance("abc", "abc") == 0
        assert edit_distance("", "abc") == 3

    def test_distance_is_case_insensitive(self):
        assert edit_distance("Email", "email") == 0

    def test_the_cap_short_circuits_without_changing_close_answers(self):
        assert edit_distance("email", "emial", cap=2) == 2
        assert edit_distance("email", "completely_different", cap=2) > 2

    def test_near_misses_are_suggested(self, catalog):
        assert "customers" in catalog.nearest_table("custmers")
        assert "email" in catalog.nearest_column("emial")

    def test_suggestions_can_be_scoped_to_one_table(self, catalog):
        assert catalog.nearest_column("totl", table="orders") == ["total"]
        assert catalog.nearest_column("totl", table="customers") == []

    def test_nothing_close_gives_nothing(self, catalog):
        assert catalog.nearest_table("zzzzzzzzzzzz") == []


class TestPacking:
    def test_prefix_is_monotone_in_the_budget(self, catalog):
        # Greedy is not: a larger budget can admit one big table that crowds
        # out two small ones. Prefix stops at the first table that does not
        # fit, so the set it emits only ever grows.
        question = "which products sell the most units"
        seen: set[str] = set()
        for budget in range(100, 1_200, 50):
            text = catalog.render(question=question, budget=budget, pack="prefix")
            names = {line.split()[1] for line in text.splitlines()
                     if line.startswith("TABLE ")}
            assert seen <= names
            seen = names

    def test_greedy_uses_at_least_as_much_of_the_budget(self, catalog):
        question = "average order value by customer country"
        for budget in (200, 400, 700):
            greedy = catalog.render(question=question, budget=budget)
            prefix = catalog.render(question=question, budget=budget, pack="prefix")
            assert len(greedy) >= len(prefix)

    def test_both_strategies_respect_the_budget(self, catalog):
        for pack in ("greedy", "prefix"):
            for budget in (150, 400, 900):
                text = catalog.render(
                    question="orders by country", budget=budget, pack=pack
                )
                assert len(text) <= budget + 2

    def test_an_unknown_strategy_is_rejected(self, catalog):
        with pytest.raises(ValueError, match="greedy"):
            catalog.render(pack="clever")
