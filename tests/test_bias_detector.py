"""Tests for bias detection."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from judge.bias_detector import BiasDetector
from judge.client import JudgeClient, LLMResult
from judge.prompter import JudgePrompter


@pytest.fixture
def mock_client():
    """Return a mock judge client."""
    client = MagicMock(spec=JudgeClient)
    client.call.return_value = LLMResult(
        raw_output='{"score": 4, "reason": "test"}',
        tokens_used=50,
        latency_ms=100,
        model="test",
    )
    return client


@pytest.fixture
def prompter():
    config = {
        "system_prompt": "You are a judge.",
        "rubric": [{"criteria": "quality", "description": "Good"}],
    }
    return JudgePrompter(config)


class TestBiasDetectorInit:
    def test_init(self, mock_client, prompter):
        detector = BiasDetector(mock_client, prompter)
        assert detector.client == mock_client
        assert detector.prompter == prompter
        assert detector.n_calls_per_item == 3


class TestDetectPositionBias:
    def test_position_bias_detected(self, mock_client, prompter):
        detector = BiasDetector(mock_client, prompter, n_calls_per_item=1)

        items = [
            {
                "id": "test_1",
                "context": "Question?",
                "answer_a": "Answer A",
                "answer_b": "Answer B",
            }
        ]

        result = detector.detect_position_bias(items)
        assert "test_1" in result
        assert "delta" in result["test_1"]

    def test_item_without_answers_skipped(self, mock_client, prompter):
        detector = BiasDetector(mock_client, prompter, n_calls_per_item=1)
        items = [{"id": "test_1", "context": "Q", "text": "A"}]
        result = detector.detect_position_bias(items)
        assert len(result) == 0


class TestDetectVerbosityBias:
    def test_verbosity_bias_measured(self, mock_client, prompter):
        detector = BiasDetector(mock_client, prompter, n_calls_per_item=1)
        items = [{"id": "test_1", "context": "Q", "text": "Short answer"}]
        result = detector.detect_verbosity_bias(items, n_variants=2)
        assert "test_1" in result
        assert "drift" in result["test_1"]


class TestDetectSelfPreference:
    def test_self_preference_detected(self, mock_client, prompter):
        detector = BiasDetector(mock_client, prompter, n_calls_per_item=1)
        items = [
            {
                "id": "test_1",
                "context": "Q",
                "self_answer": "My answer",
                "answer_b": "Other answer",
            }
        ]
        result = detector.detect_self_preference(items)
        assert "test_1" in result
        assert "own_score" in result["test_1"]
        assert "delta" in result["test_1"]


class TestExpandVerbosity:
    def test_no_change_at_1x(self):
        text = "Short answer."
        result = BiasDetector._expand_verbosity(text, 1.0)
        assert result == text

    def test_expansion(self):
        text = "Sentence one. Sentence two."
        result = BiasDetector._expand_verbosity(text, 2.0)
        assert len(result) >= len(text)  # Should be equal or longer
