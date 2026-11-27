"""Prompt templating and rubric application for judge calls."""

from __future__ import annotations

from typing import Any, Optional


class JudgePrompter:
    """Builds system + user prompts from config + evaluation items."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.system_template = config["system_prompt"]
        self.output_format = config.get("output_format", "json")
        self.rubric_items = config["rubric"]

    def build(
        self,
        item: dict[str, Any],
        order: str = "AB",
        extra_context: Optional[str] = None,
    ) -> tuple[str, str]:
        """
        Build (system_prompt, user_message) for an evaluation item.

        Args:
            item: Dict with at least 'context' and 'text' keys.
            order: Answer ordering hint ("AB" or "BA"). Used for position bias.
            extra_context: Additional context to prepend.
        """
        rubric_str = self._format_rubric()
        system = self.system_template.format(rubric=rubric_str)

        parts: list[str] = []
        if extra_context:
            parts.append(extra_context)
        parts.append(f"Context: {item['context']}")
        parts.append(f"Evaluate this response:\n\n{item['text']}")

        if order == "BA":
            parts.append("\n\nNote: This answer appears second when compared to alternatives.")

        user_message = "\n".join(parts)
        return system, user_message

    def _format_rubric(self) -> str:
        lines: list[str] = []
        for i, r in enumerate(self.rubric_items, 1):
            lines.append(f"{i}. {r['criteria']}: {r['description']}")
        return "\n".join(lines)

    def build_comparison(
        self, item_a: dict[str, Any], item_b: dict[str, Any]
    ) -> tuple[str, str]:
        """Build a prompt that asks the judge to compare two answers."""
        rubric_str = self._format_rubric()
        system = (
            self.system_template.format(rubric=rubric_str)
            + "\n\nYou are comparing two responses. Rate each independently."
        )
        user = (
            f"Context: {item_a['context']}\n\n"
            f"Response A:\n{item_a['text']}\n\n"
            f"Response B:\n{item_b['text']}\n\n"
            f"Rate each on a 1-5 scale."
        )
        return system, user

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "JudgePrompter":
        """Build a prompter from the 'prompter' section of a config dict."""
        return cls(config)
