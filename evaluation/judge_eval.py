"""Main evaluation pipeline: judge vs human comparison + bias detection."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from judge.agreement import compute_agreement, find_disagreements
from judge.bias_detector import BiasDetector
from judge.client import JudgeClient
from judge.prompter import JudgePrompter
from judge.scorer import parse_score, parse_score_batch
from evaluation.dataset import load_dataset, load_human_ratings


def run_single_model(
    client: JudgeClient,
    prompter: JudgePrompter,
    items: list[dict],
    human_ratings: list[dict],
    model_name: str,
    config: dict,
) -> dict[str, Any]:
    """Run evaluation for a single model."""
    output_dir = Path(config["output"]["directory"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Run judge on all items
    judge_scores = []
    latencies = []
    for item in items:
        system, user = prompter.build(item)
        start = time.perf_counter()
        result = client.call(system, user)
        latency_ms = (time.perf_counter() - start) * 1000
        parsed = parse_score(result.raw_output, result.reasoning_content)
        judge_scores.append({"item_id": item["id"], "score": parsed["score"]})
        latencies.append(latency_ms)
        print(f"  [{model_name}] {item['id']}: score={parsed['score']} ({latency_ms:.0f}ms)")

    avg_latency = sum(latencies) / len(latencies) if latencies else 0

    # Compute agreement
    agreement = compute_agreement(judge_scores, human_ratings)

    # Find disagreements
    disagreements = find_disagreements(judge_scores, human_ratings)

    return {
        "model_name": model_name,
        "n_items": len(items),
        "agreement": agreement,
        "disagreements": disagreements,
        "disagreement_n": len(disagreements),
        "avg_latency_ms": round(avg_latency, 1),
        "judge_scores": judge_scores,
    }


def run_evaluation(config: dict[str, Any]) -> dict[str, Any]:
    """
    Run the full evaluation pipeline for all configured models.

    Args:
        config: Full config dict (e.g. loaded from main.yaml).

    Returns:
        Dict with results for each model.
    """
    # Load data
    items = load_dataset(config["dataset"]["path"])
    human_ratings = load_human_ratings(config["human_ratings"]["path"])
    print(f"Loaded {len(items)} items, {len(human_ratings)} human ratings")

    prompter = JudgePrompter(config["prompter"])

    # Determine which models to run
    model_configs = config.get("judge", {}).get("models", [])

    if not model_configs:
        # Fallback to single-model config
        client = JudgeClient.from_config(config["judge"])
        results = run_single_model(
            client, prompter, items, human_ratings,
            model_name=config["judge"].get("model", "unknown"),
            config=config,
        )
        results["agreement"]["human_human_kappa"] = \
            results["agreement"].get("human_human_kappa")
        return {"models": [results]}

    # Multi-model mode
    all_results: list[dict[str, Any]] = []
    for mc in model_configs:
        model_name = mc.get("name", mc.get("model_name", "unnamed"))
        print(f"\n{'='*60}")
        print(f"Running model: {mc.get('model_name')} (api: {mc.get('api_url')})")
        print(f"{'='*60}")

        client = JudgeClient.from_model_config(mc)
        model_result = run_single_model(
            client, prompter, items, human_ratings,
            model_name=model_name,
            config=config,
        )
        all_results.append(model_result)

        # Bias detection per model (optional)
        bs = config.get("bias_study", {})
        if bs.get("run_position_bias") or bs.get("run_verbosity_bias"):
            detector = BiasDetector(client, prompter)
            bias_results = detector.detect_all(
                items,
                run_position=bs.get("run_position_bias", False),
                run_verbosity=bs.get("run_verbosity_bias", False),
                run_self_pref=bs.get("run_self_preference", False),
            )
            model_result["bias"] = bias_results
            print(f"  Bias detection complete for {model_name}")

    # Write per-model results
    output_dir = Path(config["output"]["directory"])
    output_dir.mkdir(parents=True, exist_ok=True)

    results_path = output_dir / "results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults saved to {results_path}")

    # Export disagreement sets (one per model)
    if config["output"].get("export_disagreement_set"):
        for mresult in all_results:
            dis_path = output_dir / f"disagreements_{mresult['model_name']}.jsonl"
            with open(dis_path, "w", encoding="utf-8") as f:
                for d in mresult["disagreements"]:
                    f.write(json.dumps(d, default=str) + "\n")
            print(f"Disagreement set for {mresult['model_name']}: {dis_path}")

    # Print summary
    print(f"\n{'='*60}")
    print(f"{'Model':<20} {'κ':>6} {'α':>6} {'|error|':>7} {'within-1':>9} {'disagree':>9}")
    print(f"{'='*60}")
    for m in all_results:
        agg = m["agreement"]
        print(
            f"{m['model_name']:<20} "
            f"{agg.get('human_human_kappa') or 0:>6.3} "
            f"{agg.get('kripp_alpha') or 0:>6.3} "
            f"{agg.get('judge_human_mean_abs_error') or 0:>7.3} "
            f"{agg.get('judge_human_within_1') or 0:>9.3} "
            f"{m['disagreement_n']:>9}"
        )

    return {"models": all_results}
