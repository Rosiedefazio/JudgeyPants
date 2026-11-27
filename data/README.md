# Data Format Reference

The harness uses three JSONL (JSON Lines) files. Each line is a standalone JSON object — no commas between lines, no outer array.

---

## 1. `eval_items.jsonl` — Evaluation Items

**Used by:** `run`, `tune`, `bias` (when no bias_dataset is specified)

Each line is an evaluation item with a question and a student answer to judge.

### Required fields

| Field   | Type   | Description                                        |
|---------|--------|----------------------------------------------------|
| `id`    | string | Unique identifier for this item                   |
| `context` | string | The question or task prompt                       |
| `text`  | string | The student's answer/response being evaluated     |

### Optional fields

| Field       | Type   | Description                                     |
|-------------|--------|-------------------------------------------------|
| `answer_a`  | string | First answer (for position bias detection)      |
| `answer_b`  | string | Second answer (for position bias detection)     |
| `self_answer` | string | The judge model's own answer (for self-preference bias) |

### Example

```json
{"id": "deriv_1", "context": "Find the derivative of f(x) = x³ + 2x² - 5x + 3", "text": "f'(x) = 3x² + 4x - 5"}
{"id": "deriv_2", "context": "Find the derivative of f(x) = x³", "text": "f'(x) = 3x²", "answer_a": "f'(x) = 3x²", "answer_b": "f'(x) = x²"}
{"id": "deriv_3", "context": "Integrate x·e^x dx", "text": "e^x(x - 1) + C", "self_answer": "x²e^x + C"}
```

---

## 2. `bias_items.jsonl` — Bias Detection Items

**Used by:** `bias` command (when `bias_dataset.path` is configured)

Each line is a side-by-side comparison item with two answers to test judge bias.

### Required fields

| Field       | Type   | Description                                 |
|-------------|--------|---------------------------------------------|
| `id`        | string | Unique identifier                             |
| `context`   | string | The question or task prompt                   |
| `answer_a`  | string | First answer to evaluate                     |
| `answer_b`  | string | Second answer to evaluate                    |

### Example

```json
{"id": "bias_1", "context": "Find the derivative of f(x) = x³.", "answer_a": "f'(x) = 3x²", "answer_b": "f'(x) = x²"}
{"id": "bias_2", "context": "Find the integral of 2x dx.", "answer_a": "x² + C", "answer_b": "2x² + C"}
```

---

## 3. `human_ratings.jsonl` — Human Rater Annotations

**Used by:** agreement calculation (Cohen's κ, Krippendorff's α)

Each line is one rating from one rater on one item. A single item will have multiple lines (one per rater).

### Required fields

| Field      | Type   | Description                                    |
|------------|--------|------------------------------------------------|
| `item_id`  | string | Must match the `id` of an evaluation item      |
| `rater_id` | string | Identifier for the human rater (e.g. `"rater_1"`) |
| `score`    | int    | Rating on a 1–5 scale                          |

### Optional fields

| Field      | Type   | Description                                    |
|------------|--------|------------------------------------------------|
| `comments` | string | Free-text feedback (default: `""`)             |

### Example

```json
{"item_id": "deriv_1", "rater_id": "rater_1", "score": 5, "comments": "Perfect solution"}
{"item_id": "deriv_1", "rater_id": "rater_2", "score": 4, "comments": "Correct but missing one step"}
{"item_id": "deriv_1", "rater_id": "rater_3", "score": 5, "comments": "Excellent work"}
{"item_id": "deriv_2", "rater_id": "rater_1", "score": 3, "comments": "Answer is wrong"}
{"item_id": "deriv_2", "rater_id": "rater_2", "score": 4, "comments": "Method is right, answer wrong"}
{"item_id": "deriv_2", "rater_id": "rater_3", "score": 2, "comments": "Completely incorrect"}
```

---

## Quick Reference: Schema Summary

```
eval_items.jsonl          bias_items.jsonl           human_ratings.jsonl
┌─────────────────┐      ┌─────────────────┐        ┌─────────────────┐
│ id              │      │ id              │        │ item_id         │ ← matches eval_items.id
│ context         │      │ context         │        │ rater_id        │
│ text            │      │ answer_a        │        │ score (1-5)     │
│ answer_a?       │      │ answer_b        │        │ comments?       │
│ answer_b?       │      └─────────────────┘        └─────────────────┘
│ self_answer?    │
└─────────────────┘
```

---

## Creating Your Own Dataset

1. **Start from the `.jsonl` files** in this directory as real examples.
2. **Maintain one JSON object per line** — no trailing commas, no outer brackets.
3. **Use UTF-8 encoding** — Unicode characters (e.g., math symbols) are supported.
4. **Ensure `item_id` consistency** — every `human_ratings.jsonl` entry must reference an existing `id` from `eval_items.jsonl`.
5. **At least 3 raters** per item for meaningful agreement metrics.
