"""Human rater interface for collecting annotations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class HumanRater:
    """
    CLI interface for human annotators.

    Usage:
        # Present items to a rater (interactive CLI)
        rater = HumanRater(dataset_path="data/eval_items.jsonl", rubric=rubric)
        rater.present()

        # Save ratings to JSONL
        rater.save(rater_id="rater_1", output_path="data/human_ratings.jsonl")
    """

    def __init__(
        self,
        items: list[dict[str, Any]],
        rubric: list[dict[str, str]] | None = None,
    ) -> None:
        self.items = items
        self.rubric = rubric or []
        self.ratings: list[dict[str, Any]] = []

    def present(self) -> None:
        """Interactive CLI to collect ratings."""
        for i, item in enumerate(self.items):
            print(f"\n{'=' * 60}")
            print(f"Item {i + 1}/{len(self.items)}: {item['id']}")
            print(f"{'=' * 60}")
            print(f"\nContext: {item['context']}\n")
            print(f"Response to rate:\n{item['text']}")

            if self.rubric:
                print("\n--- Rubric ---")
                for j, r in enumerate(self.rubric, 1):
                    print(f"  {j}. {r['criteria']}: {r['description']}")

            while True:
                try:
                    score = int(input("\nScore (1-5): "))
                    if 1 <= score <= 5:
                        break
                    print("Please enter 1-5.")
                except ValueError:
                    print("Please enter a valid number.")

            comments = input("Comments (optional, press Enter to skip): ").strip()
            self.ratings.append({
                "item_id": item["id"],
                "score": score,
                "comments": comments,
            })

    def save(self, rater_id: str, output_path: str | Path) -> None:
        """Save ratings to a JSONL file."""
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)

        with open(p, "w", encoding="utf-8") as f:
            for r in self.ratings:
                entry = {"rater_id": rater_id, **r}
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        print(f"Saved {len(self.ratings)} ratings to {p}")
