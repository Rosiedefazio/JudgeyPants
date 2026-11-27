# JudgeyPants

A fun, reliable evaluation framework for auditing LLM judges — with human rater comparison, bias detection, and reproducible results. Because every judge needs some pants.

## Features

- **Unified API client** for OpenAI, Anthropic, and Cohere models
- **Human agreement baseline**: Cohen's κ and Krippendorff's α across 3 raters
- **Judge tuning**: grid search over prompt variants to maximize human agreement
- **Bias detection**: position bias, verbosity bias, self-preference
- **Disagreement set**: automatically exports items where judge disagrees with human consensus
- **Single config file**: `config/main.yaml` drives all experiments
- **CI on every commit**: tests, linting, type checking

## Installation

```bash
cd judgeypants
pip install -e ".[dev]"
```

## Usage

### Run evaluation

```bash
python cli.py run --config config/main.yaml
```

### Tune prompts

```bash
python cli.py tune --config config/tuning_config.yaml
```

### Run bias study

```bash
python cli.py bias --config config/main.yaml
```

### Collect human ratings

```bash
python cli.py human --dataset data/eval_items.jsonl --output data/human_ratings.jsonl
```

## Project Structure

```
judgeypants/
├── config/main.yaml                    # Single-file reproducible config
├── judge/
│   ├── client.py                       # Unified API wrapper
│   ├── prompter.py                     # Prompt templating + rubric
│   ├── scorer.py                       # Score extraction
│   ├── agreement.py                    # Cohen's κ, Krippendorff's α
│   └── bias_detector.py                # Position/verbosity/self-preference
├── evaluation/
│   ├── dataset.py                      # JSONL loading
│   ├── rater.py                        # Human rater CLI
│   └── judge_eval.py                   # Full evaluation pipeline
├── experiments/
│   ├── tune_prompts.py                 # Prompt grid search
│   └── run_bias_study.py               # Bias measurement
├── tests/                              # pytest, mocked API calls
├── cli.py                              # Main entry point
└── pyproject.toml
```

## Config Schema

See `config/main.yaml` for a complete example. Required keys:

| Key | Description |
|---|---|
| `judge.provider` | `openai`, `anthropic`, or `cohere` |
| `judge.model` | Model name (defaults to best-known version) |
| `prompter.system_prompt` | Jinja-style `{rubric}` template |
| `prompter.rubric` | List of `{criteria, description}` |
| `dataset.path` | JSONL file with evaluation items |
| `human_ratings.path` | JSONL file with `{item_id, rater_id, score}` |
| `output.directory` | Where to write results |

## Running Tests

```bash
pytest -v
pytest --cov=judge --cov=evaluation
```
