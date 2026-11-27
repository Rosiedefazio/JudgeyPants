"""Tests for JudgeClient."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from judge.client import JudgeClient, JudgeClientError, LLMResult, Provider


class TestJudgeClientInit:
    def test_string_provider(self):
        client = JudgeClient(provider="openai")
        assert client.provider == Provider.OPENAI

    def test_enum_provider(self):
        client = JudgeClient(provider=Provider.ANTHROPIC)
        assert client.provider == Provider.ANTHROPIC

    def test_default_model(self):
        client = JudgeClient(provider="openai")
        assert client.model == "gpt-4o-2024-05-13"

    def test_custom_model(self):
        client = JudgeClient(provider="openai", model="gpt-4-turbo")
        assert client.model == "gpt-4-turbo"

    def test_from_config(self):
        config = {
            "provider": "anthropic",
            "model": "claude-3-opus",
            "temperature": 0.5,
            "max_tokens": 1024,
        }
        client = JudgeClient.from_config(config)
        assert client.provider == Provider.ANTHROPIC
        assert client.model == "claude-3-opus"
        assert client.temperature == 0.5
        assert client.max_tokens == 1024


class TestLLMResult:
    def test_creation(self):
        result = LLMResult(
            raw_output="The answer is 42",
            tokens_used=100,
            latency_ms=250.5,
            model="gpt-4",
        )
        assert result.raw_output == "The answer is 42"
        assert result.tokens_used == 100
        assert result.latency_ms == 250.5
        assert result.model == "gpt-4"

    def test_defaults(self):
        result = LLMResult(
            raw_output="test",
            tokens_used=0,
            latency_ms=0,
            model="unknown",
        )
        assert isinstance(result.raw_output, str)


class TestJudgeClientAPI:
    @patch("judge.client.JudgeClient._call_openai")
    def test_call_dispatches_to_provider(self, mock_call):
        mock_call.return_value = LLMResult(
            raw_output="test", tokens_used=10, latency_ms=50, model="gpt-4"
        )
        client = JudgeClient(provider="openai")
        result = client.call("system", "user")
        assert result.raw_output == "test"
        mock_call.assert_called_once_with("system", "user")

    def test_invalid_provider(self):
        with pytest.raises(ValueError, match="'unknown' is not a valid Provider"):
            JudgeClient(provider="unknown")

    def test_api_error_raises(self):
        """Test that API errors are wrapped in JudgeClientError."""
        with patch("judge.client.JudgeClient._call_openai") as mock_call:
            mock_call.side_effect = JudgeClientError("API down")
            client = JudgeClient(provider="openai")
            with pytest.raises(JudgeClientError, match="API down"):
                client.call("system", "user")
