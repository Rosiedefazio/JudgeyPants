"""Tests for JudgePrompter."""

from __future__ import annotations

import pytest

from judge.prompter import JudgePrompter


@pytest.fixture
def prompter():
    config = {
        "system_prompt": "You are a judge. Rubric:\n{rubric}",
        "output_format": "json",
        "rubric": [
            {"criteria": "accuracy", "description": "Factual correctness"},
            {"criteria": "style", "description": "Good writing"},
        ],
    }
    return JudgePrompter(config)


class TestJudgePrompter:
    def test_build_basic(self, prompter):
        system, user = prompter.build({
            "context": "What is 2+2?",
            "text": "It is 4.",
        })
        assert "You are a judge" in system
        assert "What is 2+2?" in user
        assert "It is 4." in user
        assert "accuracy" in system
        assert "Factual correctness" in system

    def test_build_with_order(self, prompter):
        _, user = prompter.build({
            "context": "Q",
            "text": "A",
        }, order="BA")
        assert "appears second" in user

    def test_build_with_extra_context(self, prompter):
        _, user = prompter.build({
            "context": "Q",
            "text": "A",
        }, extra_context="Extra info")
        assert "Extra info" in user

    def test_build_comparison(self, prompter):
        item_a = {"id": "a", "context": "Q", "text": "Answer A"}
        item_b = {"id": "b", "context": "Q", "text": "Answer B"}
        system, user = prompter.build_comparison(item_a, item_b)
        assert "comparing" in system.lower()
        assert "Response A" in user
        assert "Response B" in user
        assert "Answer A" in user
        assert "Answer B" in user

    def test_from_config(self):
        config = {
            "system_prompt": "Test",
            "rubric": [],
        }
        prompter = JudgePrompter.from_config(config)
        assert prompter.system_template == "Test"
        assert prompter.rubric_items == []
