"""Unified API client for LLM-as-a-judge evaluations."""

from __future__ import annotations

import time
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, SecretStr


class Provider(Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    COHERE = "cohere"


class LLMResult(BaseModel):
    raw_output: str
    reasoning_content: str = ""
    tokens_used: int
    latency_ms: float
    model: str


class JudgeClientError(Exception):
    """Raised when the judge API call fails."""


class JudgeClient:
    """Thin wrapper so the rest of the codebase is provider-agnostic."""

    MODELS: dict[Provider, str] = {
        Provider.OPENAI: "gpt-4o-2024-05-13",
        Provider.ANTHROPIC: "claude-3-5-sonnet-20241022",
        Provider.COHERE: "command-r-plus",
    }

    def __init__(
        self,
        provider: Provider | str,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        base_url: Optional[str] = None,
    ) -> None:
        if isinstance(provider, str):
            provider = Provider(provider.lower())

        self.provider = provider
        self.model = model or self.MODELS[provider]
        self.api_key = api_key
        self.base_url = base_url
        self.temperature = temperature
        self.max_tokens = max_tokens

    def call(self, system_prompt: str, user_message: str) -> LLMResult:
        """Call the judge model and return the result."""
        if self.provider == Provider.OPENAI:
            return self._call_openai(system_prompt, user_message)
        elif self.provider == Provider.ANTHROPIC:
            return self._call_anthropic(system_prompt, user_message)
        elif self.provider == Provider.COHERE:
            return self._call_cohere(system_prompt, user_message)
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")

    def _call_openai(self, system_prompt: str, user_message: str) -> LLMResult:
        import openai as openai_lib  # noqa: local import for optional dep

        kwargs: dict[str, Any] = {}
        if self.api_key:
            kwargs["api_key"] = self.api_key
        if self.base_url:
            kwargs["base_url"] = self.base_url

        client = openai_lib.OpenAI(**kwargs)
        start = time.perf_counter()

        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            latency_ms = (time.perf_counter() - start) * 1000
            msg = response.choices[0].message
            reasoning = getattr(msg, "reasoning_content", None) or ""
            return LLMResult(
                raw_output=msg.content or "",
                reasoning_content=reasoning,
                tokens_used=response.usage.total_tokens if response.usage else 0,
                latency_ms=latency_ms,
                model=response.model or self.model,
            )
        except Exception as e:
            raise JudgeClientError(f"OpenAI API call failed: {e}") from e

    def _call_anthropic(
        self, system_prompt: str, user_message: str
    ) -> LLMResult:
        import anthropic  # noqa: local import for optional dep

        if self.api_key:
            anthropic_anthropic_key = self.api_key
            client = anthropic.Anthropic(api_key=anthropic_anthropic_key)
        else:
            client = anthropic.Anthropic()

        start = time.perf_counter()

        try:
            response = client.messages.create(
                model=self.model,
                system=system_prompt,
                messages=[{"role": "user", "content": user_message}],
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )
            latency_ms = (time.perf_counter() - start) * 1000
            content = response.content[0].text if response.content else ""
            return LLMResult(
                raw_output=content,
                tokens_used=response.usage.input_tokens + response.usage.output_tokens
                if response.usage
                else 0,
                latency_ms=latency_ms,
                model=response.model or self.model,
            )
        except Exception as e:
            raise JudgeClientError(f"Anthropic API call failed: {e}") from e

    def _call_cohere(
        self, system_prompt: str, user_message: str
    ) -> LLMResult:
        import cohere  # noqa: local import for optional dep

        if self.api_key:
            client = cohere.Client(api_key=self.api_key)
        else:
            client = cohere.Client()

        start = time.perf_counter()

        try:
            response = client.chat(
                message=user_message,
                preamble=system_prompt,
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )
            latency_ms = (time.perf_counter() - start) * 1000
            text = response.text if hasattr(response, "text") else str(response)
            return LLMResult(
                raw_output=text,
                tokens_used=0,
                latency_ms=latency_ms,
                model=response.meta.model_id if hasattr(response, "meta") else self.model,
            )
        except Exception as e:
            raise JudgeClientError(f"Cohere API call failed: {e}") from e

    @staticmethod
    def from_config(config: dict[str, Any]) -> "JudgeClient":
        """Build a client from a config dict (e.g. loaded from YAML)."""
        return JudgeClient(
            provider=config["provider"],
            model=config.get("model"),
            api_key=config.get("api_key"),
            temperature=config.get("temperature", 0.0),
            max_tokens=config.get("max_tokens", 512),
            base_url=config.get("base_url"),
        )

    @staticmethod
    def from_model_config(model_cfg: dict[str, Any]) -> "JudgeClient":
        """Build a client from a single model entry in the models list."""
        return JudgeClient(
            provider="openai",  # local models use OpenAI-compatible API
            model=model_cfg["model_name"],
            api_key=model_cfg.get("api_key"),
            base_url=model_cfg["api_url"],
            temperature=model_cfg.get("temperature", 0.0),
            max_tokens=model_cfg.get("max_tokens", 512),
        )
