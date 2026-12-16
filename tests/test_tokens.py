import pytest

from sqlcopilot.tokens import strip_noise, tokenize, unquote


def kinds(sql):
    return [(t.kind, t.text) for t in tokenize(sql)]


class TestLiterals:
    def test_a_semicolon_inside_a_string_is_one_token(self):
        assert kinds("SELECT 'a;b'") == [("word", "SELECT"), ("string", "'a;b'")]

    def test_doubled_quote_is_an_escape_not_a_close(self):
        assert kinds("'it''s'") == [("string", "'it''s'")]

    def test_a_keyword_inside_a_string_is_not_a_keyword(self):
        tokens = tokenize("WHERE body LIKE '%drop table%'")
        assert [t.kind for t in tokens if t.kind == "word"] == ["word", "word", "word"]
        assert any(t.kind == "string" and "drop" in t.text for t in tokens)

    def test_blob_literals_keep_their_prefix(self):
        assert kinds("x'deadbeef'") == [("string", "x'deadbeef'")]

    def test_an_unterminated_string_is_reported_not_raised(self):
        tokens = tokenize("SELECT * FROM t WHERE a = 'oops")
        assert tokens[-1].kind == "unterminated"

    def test_numbers_are_not_split_on_their_decimal_point(self):
        assert kinds("1.5") == [("number", "1.5")]


class TestIdentifiers:
    @pytest.mark.parametrize(
        "text", ['"my table"', "[my table]", "`my table`"]
    )
    def test_every_quoting_style_is_one_identifier(self, text):
        assert kinds(f"FROM {text}")[1] == ("identifier", text)

    def test_a_quoted_identifier_may_contain_a_semicolon(self):
        assert kinds('FROM "a;b"')[1] == ("identifier", '"a;b"')

    def test_unquote_strips_the_quotes_and_collapses_escapes(self):
        assert unquote('"a""b"') == 'a"b'
        assert unquote("[plain]") == "plain"
        assert unquote("bare") == "bare"

    def test_unquote_leaves_a_lone_quote_alone(self):
        assert unquote('"') == '"'


class TestComments:
    def test_line_comments_run_to_the_newline(self):
        tokens = tokenize("SELECT 1 -- drop table t\nFROM x")
        assert [t.kind for t in tokens] == [
            "word", "number", "comment", "word", "word",
        ]

    def test_block_comments_do_not_nest(self):
        # SQLite closes at the first */, and a lexer that pretends otherwise
        # will treat live SQL as commented out.
        tokens = tokenize("/* a /* b */ SELECT 1")
        assert tokens[0].kind == "comment"
        assert tokens[0].text == "/* a /* b */"
        assert tokens[1].text == "SELECT"

    def test_an_unterminated_block_comment_is_reported(self):
        assert tokenize("SELECT 1 /* never closed")[-1].kind == "unterminated"

    def test_strip_noise_drops_comments_and_keeps_the_rest(self):
        tokens = strip_noise(tokenize("SELECT /* x */ 1 -- y"))
        assert [t.text for t in tokens] == ["SELECT", "1"]

    def test_a_comment_marker_inside_a_string_is_not_a_comment(self):
        assert kinds("'-- not a comment'") == [("string", "'-- not a comment'")]


class TestMisc:
    def test_parameters_are_their_own_kind(self):
        assert [t.kind for t in tokenize("WHERE a = ? AND b = :name")] == [
            "word", "word", "punctuation", "parameter",
            "word", "word", "punctuation", "parameter",
        ]

    def test_offsets_point_back_into_the_source(self):
        sql = "SELECT  name FROM t"
        for token in tokenize(sql):
            assert sql[token.start : token.end] == token.text

    def test_empty_input_gives_no_tokens(self):
        assert tokenize("") == []
        assert tokenize("   \n\t ") == []

    def test_is_word_is_case_insensitive(self):
        assert tokenize("select")[0].is_word("SELECT")
        assert not tokenize("'select'")[0].is_word("SELECT")
