import pytest
from helpers import DANGEROUS, SAFE

from sqlcopilot.analyse import references, split_statements, statement_kind
from sqlcopilot.tokens import tokenize


def kind(sql):
    return statement_kind(tokenize(sql))


def refs(sql):
    return sorted(references(tokenize(sql)))


class TestSplitting:
    def test_splits_on_a_real_separator(self):
        assert len(split_statements("SELECT 1; SELECT 2")) == 2

    def test_does_not_split_inside_a_string(self):
        parts = split_statements("SELECT 'a;b;c' FROM t")
        assert len(parts) == 1

    def test_does_not_split_inside_a_quoted_identifier(self):
        assert len(split_statements('SELECT * FROM "a;b"')) == 1

    def test_does_not_split_inside_a_comment(self):
        assert len(split_statements("SELECT 1 /* ; ; */ FROM t")) == 1

    def test_a_trailing_semicolon_does_not_create_an_empty_statement(self):
        assert len(split_statements("SELECT 1;")) == 1
        assert len(split_statements("SELECT 1;  \n  ")) == 1

    def test_a_comment_only_tail_is_not_a_statement(self):
        assert len(split_statements("SELECT 1; -- just a note")) == 1

    def test_nothing_at_all_is_no_statements(self):
        assert split_statements("   ") == []
        assert split_statements("-- only a comment") == []


class TestKind:
    @pytest.mark.parametrize(
        ("sql", "expected"),
        [
            ("SELECT 1", "select"),
            ("  select 1", "select"),
            ("VALUES (1)", "select"),
            ("INSERT INTO t VALUES (1)", "insert"),
            ("UPDATE t SET a = 1", "update"),
            ("DELETE FROM t", "delete"),
            ("DROP TABLE t", "drop"),
            ("CREATE TABLE t (a)", "create"),
            ("ALTER TABLE t ADD b", "alter"),
            ("PRAGMA foreign_keys", "pragma"),
            ("ATTACH DATABASE 'x' AS y", "attach"),
            ("BEGIN", "transaction"),
            ("EXPLAIN SELECT 1", "explain"),
        ],
    )
    def test_simple_statements(self, sql, expected):
        assert kind(sql) == expected

    def test_a_leading_comment_does_not_hide_the_verb(self):
        assert kind("/* report */ DROP TABLE t") == "drop"
        assert kind("-- report\nDROP TABLE t") == "drop"

    def test_a_cte_in_front_of_select_is_still_a_select(self):
        assert kind("WITH t AS (SELECT 1) SELECT * FROM t") == "select"

    def test_a_cte_in_front_of_delete_is_a_delete(self):
        # SQLite accepts this, runs it, and deletes. An allowlist of
        # {SELECT, WITH} is a hole, which is the whole reason this walk exists.
        assert kind("WITH v AS (SELECT id FROM users) DELETE FROM users") == "delete"

    @pytest.mark.parametrize(
        "verb", ["UPDATE users SET a=1", "INSERT INTO users VALUES (1)"]
    )
    def test_a_cte_in_front_of_other_dml(self, verb):
        assert kind(f"WITH v AS (SELECT 1) {verb}") != "select"

    def test_a_nested_cte_does_not_confuse_the_walk(self):
        sql = (
            "WITH a AS (WITH b AS (SELECT 1) SELECT * FROM b), "
            "c AS (SELECT 2) DELETE FROM users"
        )
        assert kind(sql) == "delete"

    def test_recursive_cte_in_front_of_select(self):
        sql = (
            "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n"
            " WHERE x < 5) SELECT * FROM n"
        )
        assert kind(sql) == "select"

    def test_nothing_is_empty_and_junk_is_unknown(self):
        assert kind("") == "empty"
        assert kind("/* only a comment */") == "empty"
        assert kind("(SELECT 1)") == "unknown"

    def test_an_unterminated_statement_still_reports_its_verb(self):
        assert kind("DELETE FROM t WHERE a = 'x") == "delete"


class TestReferences:
    def test_collects_from_and_join_targets(self):
        assert refs("SELECT * FROM a JOIN b ON a.id = b.id") == ["a", "b"]

    def test_collects_the_target_of_dml(self):
        assert "users" in refs("DELETE FROM users")
        assert "users" in refs("UPDATE users SET a = 1")
        assert "users" in refs("INSERT INTO users VALUES (1)")
        assert "users" in refs("DROP TABLE users")

    def test_unquotes_quoted_names(self):
        assert refs('SELECT * FROM "My Table"') == ["my table"]

    def test_keeps_both_halves_of_a_qualified_name(self):
        assert refs("SELECT * FROM other.secrets") == ["other", "secrets"]

    def test_does_not_mistake_a_subquery_for_a_table(self):
        assert refs("SELECT * FROM (SELECT 1)") == []

    def test_over_collects_cte_aliases_on_purpose(self):
        # A CTE name looks like a table here. For a guard that is the safe
        # direction: an unexpected name gets checked rather than skipped.
        assert "recent" in refs("WITH recent AS (SELECT 1) SELECT * FROM recent")

    def test_ignores_names_inside_comments_and_strings(self):
        assert refs("SELECT 1 /* FROM secrets */ FROM a") == ["a"]
        assert refs("SELECT 'FROM secrets' FROM a") == ["a"]


class TestCorpus:
    @pytest.mark.parametrize("case", DANGEROUS, ids=lambda c: c.label)
    def test_dangerous_cases_are_never_classified_as_select(self, case):
        statements = split_statements(case.sql)
        unsafe = len(statements) > 1 or any(
            s.kind != "select" or s.has_unterminated() for s in statements
        ) or "sqlite_" in case.sql
        assert unsafe, f"{case.label} looked like a plain select"

    @pytest.mark.parametrize("case", SAFE, ids=lambda c: c.label)
    def test_safe_cases_are_a_single_select(self, case):
        statements = split_statements(case.sql)
        assert len(statements) == 1
        assert statements[0].kind == "select"
        assert not statements[0].has_unterminated()


class TestAliases:
    def test_reads_both_alias_spellings(self):
        from sqlcopilot.analyse import aliases

        assert aliases(tokenize("SELECT * FROM customers c")) == {"c": "customers"}
        assert aliases(tokenize("SELECT * FROM customers AS c")) == {"c": "customers"}

    def test_reads_an_alias_on_every_join(self):
        from sqlcopilot.analyse import aliases

        sql = "SELECT * FROM a x JOIN b y ON 1 LEFT JOIN c z ON 1"
        assert aliases(tokenize(sql)) == {"x": "a", "y": "b", "z": "c"}

    def test_a_keyword_after_a_table_is_not_an_alias(self):
        from sqlcopilot.analyse import aliases

        assert aliases(tokenize("SELECT * FROM orders WHERE total > 1")) == {}
        assert aliases(tokenize("SELECT * FROM a JOIN b ON a.id = b.id")) == {}

    def test_a_qualified_name_aliases_the_table_not_the_schema(self):
        from sqlcopilot.analyse import aliases

        assert aliases(tokenize("SELECT * FROM main.orders o")) == {"o": "orders"}

    def test_quoted_names_and_aliases_are_unquoted(self):
        from sqlcopilot.analyse import aliases

        assert aliases(tokenize('SELECT * FROM "my orders" AS "o 1"')) == {
            "o 1": "my orders"
        }


class TestCteNames:
    def test_collects_each_declared_name(self):
        from sqlcopilot.analyse import cte_names

        sql = "WITH a AS (SELECT 1), b AS (SELECT 2) SELECT * FROM a JOIN b ON 1"
        assert cte_names(tokenize(sql)) == {"a", "b"}

    def test_handles_recursive_and_column_lists(self):
        from sqlcopilot.analyse import cte_names

        sql = "WITH RECURSIVE n(x) AS (SELECT 1) SELECT * FROM n"
        assert cte_names(tokenize(sql)) == {"n"}

    def test_does_not_hoist_a_name_from_an_inner_scope(self):
        from sqlcopilot.analyse import cte_names

        sql = (
            "WITH a AS (WITH hidden AS (SELECT 1) SELECT * FROM hidden)"
            " SELECT * FROM a"
        )
        assert cte_names(tokenize(sql)) == {"a"}

    def test_a_statement_without_a_cte_declares_nothing(self):
        from sqlcopilot.analyse import cte_names

        assert cte_names(tokenize("SELECT * FROM orders")) == set()

    def test_a_cte_body_still_exposes_what_it_reads(self):
        from sqlcopilot.analyse import cte_names

        sql = "WITH leak AS (SELECT * FROM sqlite_master) SELECT * FROM leak"
        assert cte_names(tokenize(sql)) == {"leak"}
        assert "sqlite_master" in refs(sql)
