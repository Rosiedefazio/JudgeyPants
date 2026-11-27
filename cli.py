"""CLI entry point for LLM judge harness."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

from evaluation.judge_eval import run_evaluation
from experiments.tune_prompts import tune_prompts
from experiments.run_bias_study import run_bias_study


def load_config(config_path: str) -> dict:
    """Load and validate a YAML config file."""
    p = Path(config_path)
    if not p.exists():
        print(f"Error: Config not found: {p}", file=sys.stderr)
        sys.exit(1)

    with open(p, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Validate required keys
    required = ["judge", "prompter", "dataset", "human_ratings", "output"]
    for key in required:
        if key not in config:
            print(f"Error: Missing required config key: {key}", file=sys.stderr)
            sys.exit(1)

    return config


def cmd_run(args: argparse.Namespace) -> None:
    """Run the full evaluation pipeline."""
    config = load_config(args.config)
    results = run_evaluation(config)

    # Handle both single-model and multi-model results
    models = results.get("models", [])
    if len(models) == 1:
        m = models[0]
        print(json.dumps({
            "n_items": m["n_items"],
            "model": m["model_name"],
            "human_human_kappa": m["agreement"].get("human_human_kappa"),
            "kripp_alpha": m["agreement"].get("kripp_alpha"),
            "judge_human_within_1": m["agreement"].get("judge_human_within_1"),
            "disagreements": m["disagreement_n"],
            "avg_latency_ms": m["avg_latency_ms"],
        }, indent=2))
    else:
        print(f"\nResults for {len(models)} models:")
        print(json.dumps({
            "n_models": len(models),
            "human_human_kappa": models[0]["agreement"].get("human_human_kappa"),
            "kripp_alpha": models[0]["agreement"].get("kripp_alpha"),
            "models": [{
                "name": m["model_name"],
                "n_items": m["n_items"],
                "kappa": m["agreement"].get("human_human_kappa"),
                "alpha": m["agreement"].get("kripp_alpha"),
                "mae": m["agreement"].get("judge_human_mean_abs_error"),
                "within_1": m["agreement"].get("judge_human_within_1"),
                "disagreements": m["disagreement_n"],
                "avg_latency_ms": m["avg_latency_ms"],
            } for m in models],
        }, indent=2))


def cmd_tune(args: argparse.Namespace) -> None:
    """Run prompt tuning grid search."""
    config = load_config(args.config)
    best = tune_prompts(config)
    print(f"Best variant: {best['variant_name']}")


def cmd_bias(args: argparse.Namespace) -> None:
    """Run bias detection."""
    config = load_config(args.config)
    from evaluation.dataset import load_dataset
    items = load_dataset(config["dataset"]["path"])
    from judge.client import JudgeClient
    from judge.prompter import JudgePrompter
    from judge.bias_detector import BiasDetector

    prompter = JudgePrompter(config["prompter"])
    model_configs = config.get("judge", {}).get("models", [])
    bs = config.get("bias_study", {})

    all_results: dict[str, Any] = {}

    if not model_configs:
        # Single model mode
        client = JudgeClient.from_config(config["judge"])
        detector = BiasDetector(client, prompter)
        all_results = detector.detect_all(
            items,
            run_position=bs.get("run_position_bias", False),
            run_verbosity=bs.get("run_verbosity_bias", False),
            run_self_pref=bs.get("run_self_preference", False),
        )
    else:
        # Multi-model mode
        for mc in model_configs:
            model_name = mc.get("name", mc.get("model_name", "unnamed"))
            print(f"\nRunning bias on: {mc.get('model_name')}...")
            client = JudgeClient.from_model_config(mc)
            detector = BiasDetector(client, prompter)
            results = detector.detect_all(
                items,
                run_position=bs.get("run_position_bias", False),
                run_verbosity=bs.get("run_verbosity_bias", False),
                run_self_pref=bs.get("run_self_preference", False),
            )
            all_results[model_name] = results

    from typing import Any
    out = {model: r for model, r in all_results.items()}
    print(json.dumps(out, indent=2, default=str))


def cmd_human(args: argparse.Namespace) -> None:
    """Run human rater interface."""
    from evaluation.dataset import load_dataset
    from evaluation.rater import HumanRater

    items = load_dataset(args.dataset)
    print(f"Loaded {len(items)} items. Starting rater session...")
    rater = HumanRater(items)
    rater.present()
    rater_id = input("\nRater ID: ").strip() or "rater_1"
    output_path = args.output or f"data/human_ratings_{rater_id}.jsonl"
    rater.save(rater_id, output_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="LLM-as-a-Judge Reliability Harness"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # run
    run_parser = subparsers.add_parser("run", help="Run full evaluation")
    run_parser.add_argument("--config", "-c", default="config/main.yaml")
    run_parser.set_defaults(func=cmd_run)

    # tune
    tune_parser = subparsers.add_parser("tune", help="Tune prompts")
    tune_parser.add_argument("--config", "-c", default="config/main.yaml")
    tune_parser.set_defaults(func=cmd_tune)

    # bias
    bias_parser = subparsers.add_parser("bias", help="Run bias detection")
    bias_parser.add_argument("--config", "-c", default="config/main.yaml")
    bias_parser.set_defaults(func=cmd_bias)

    # human
    human_parser = subparsers.add_parser("human", help="Human rater interface")
    human_parser.add_argument("--dataset", "-d", required=True)
    human_parser.add_argument("--output", "-o")
    human_parser.set_defaults(func=cmd_human)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
