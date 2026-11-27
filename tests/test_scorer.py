"""Tests for score parsing."""

from __future__ import annotations

import pytest

from judge.scorer import parse_score, ScoreParseError


class TestParseScore:
    def test_json_output(self):
        result = parse_score('{"score": 4, "reason": "good answer"}')
        assert result["score"] == 4
        assert result["reason"] == "good answer"

    def test_json_with_extra_whitespace(self):
        result = parse_score('  {  "score" : 3 , "reason" : "ok"  }  ')
        assert result["score"] == 3
        assert result["reason"] == "ok"

    def test_markdown_json(self):
        result = parse_score('```json\n{"score": 5, "reason": "excellent"}\n```')
        assert result["score"] == 5
        assert result["reason"] == "excellent"

    def test_plain_number(self):
        result = parse_score("The score is 3.")
        assert result["score"] == 3

    def test_score_with_colon(self):
        result = parse_score("Score: 2")
        assert result["score"] == 2

    def test_score_with_equals(self):
        result = parse_score("rating = 4")
        assert result["score"] == 4

    def test_fallback_to_first_number(self):
        result = parse_score("I think the answer is between 1 and 5, so maybe 2.")
        assert result["score"] == 2

    def test_no_valid_score_raises(self):
        with pytest.raises(ScoreParseError, match="Could not parse score"):
            parse_score("I don't know the answer at all.")

    def test_empty_output_raises(self):
        with pytest.raises(ScoreParseError):
            parse_score("")

    def test_json_score_as_list(self):
        result = parse_score("[4]")
        assert result["score"] == 4
