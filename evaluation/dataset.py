"""Dataset loading for judge evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_dataset(path: str | Path) -> list[dict[str, Any]]:
    """
    Load evaluation items from a JSONL file.

    Each line is a dict with at least:
    - id: unique identifier
    - context: the prompt/task context
    - text: the response being evaluated

    Optional fields:
    - answer_a, answer_b: for position bias testing
    - self_answer: for self-preference testing
    """
    items: list[dict[str, Any]] = []
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset not found: {p}")

    with open(p, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                if "id" not in item:
                    item["id"] = f"item_{line_num}"
                if "context" not in item or "text" not in item:
                    raise ValueError(f"Missing 'context' or 'text' in line {line_num}")
                items.append(item)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON on line {line_num}: {e}")

    return items


def load_human_ratings(path: str | Path) -> list[dict[str, Any]]:
    """
    Load human rater annotations from a JSONL file.

    Each line is a dict with:
    - item_id: matches an evaluation item
    - rater_id: e.g. "rater_1", "rater_2"
    - score: integer 1-5
    - comments: optional free-text (default "")
    """
    ratings: list[dict[str, Any]] = []
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Human ratings not found: {p}")

    with open(p, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                entry.setdefault("comments", "")
                ratings.append(entry)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON on line {line_num}: {e}")

    return ratings
