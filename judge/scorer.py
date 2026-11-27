"""Score extraction from LLM judge outputs."""

from __future__ import annotations

import json
import re


class ScoreParseError(Exception):
    """Raised when judge output cannot be parsed into a score."""


def parse_score(raw_output: str, reasoning_content: str = "") -> dict:
    """
    Extract a score (int) and optional reason from raw model output.

    Supports:
    - Clean JSON: {"score": 4, "reason": "good"}
    - Markdown JSON: ```json\n{...}\n```
    - Truncated JSON (Beam models sometimes cut off)
    - Score-like patterns: score: 4, "score" = 3
    - Fallback: last integer 1-5 found in text

    For models that return empty content but populate reasoning_content
    (e.g. Qwen deep-thinking), also tries reasoning_content.

    Returns:
        {"score": int, "reason": str}

    Raises:
        ScoreParseError: If score cannot be extracted.
    """
    text = raw_output.strip()

    # If raw_output is empty, try reasoning_content
    if not text and reasoning_content.strip():
        text = reasoning_content

    # If raw_output starts with { but is truncated, prefer reasoning_content
    if text.startswith("{") and not text.rstrip("}").rstrip().endswith("}"):
        if reasoning_content.strip():
            text = reasoning_content

    # Try to find JSON in markdown code blocks
    json_match = re.search(r"```(?:json)?\s*\n?([\s\S]*?)\n?```", text)
    if json_match:
        text = json_match.group(1).strip()

    # Try to parse as JSON
    try:
        data = json.loads(text)
        if "score" in data:
            return {"score": int(data["score"]), "reason": str(data.get("reason", ""))}
        if isinstance(data, list) and len(data) == 1:
            return {"score": int(data[0]), "reason": ""}
    except (json.JSONDecodeError, ValueError, TypeError):
        pass

    # Try to find JSON-like object in the text
    json_match = re.search(r"\{[^}]*\"score\"\s*:\s*(\d+)[^}]*\}", text)
    if json_match:
        return {"score": int(json_match.group(1)), "reason": text}

    # Try score-like patterns: score: 4, "score"=3, rating = 5
    score_match = re.search(
        r'"?score"?\s*[:=]?\s*"?(?:score|rating|grade)?\s*[:=]?\s*(\d+)',
        text, re.IGNORECASE,
    )
    if score_match:
        reason = re.sub(
            r'.*?"?score"?\s*[:=]?\s*(?:score|rating|grade)?\s*[:=]?\s*\d+\s*[,.:]?\s*',
            '', text, flags=re.IGNORECASE).strip('"\' ')
        return {"score": int(score_match.group(1)), "reason": reason}

    # Fallback: last integer 1-5 in text
    numbers = re.findall(r"\b([1-5])\b", text)
    if numbers:
        return {"score": int(numbers[-1]), "reason": text[:200]}

    # Last resort: any integer 1-9, prefer 1-5
    all_numbers = re.findall(r"\b([1-9])\b", text)
    if all_numbers:
        val = int(all_numbers[-1])
        if 1 <= val <= 5:
            return {"score": val, "reason": text[:200]}
        return {"score": 1, "reason": text[:200]}

    raise ScoreParseError(
        f"Could not parse score from output:\n"
        f"raw_output={raw_output[:100]}\nreasoning={reasoning_content[:200]}"
    )


def parse_score_batch(raw_outputs: list[str]) -> list[dict]:
    """Parse scores from a list of raw model outputs."""
    results = []
    for raw in raw_outputs:
        try:
            results.append(parse_score(raw))
        except ScoreParseError:
            results.append({"score": -1, "reason": f"PARSE_ERROR: {raw[:100]}"})
    return results
