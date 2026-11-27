"""Grid search over prompt variants to tune for human agreement."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from judge.client import JudgeClient
from judge.prompter import JudgePrompter
from judge.scorer import parse_score_batch
from evaluation.dataset import load_dataset, load_human_ratings
from judge.agreement import compute_agreement


def tune_prompts(config: dict[str, Any]) -> dict[str, Any]:
    """
    Try multiple prompt variants and select the one with highest agreement.

    Args:
        config: Config with 'prompter_variants' key containing a list of
                alternative prompter configs to try.

    Returns:
        Dict with best prompt variant and its agreement score.
    """
    items = load_dataset(config["dataset"]["path"])
    human_ratings = load_human_ratings(config["human_ratings"]["path"])
    judge_config = config["judge"]

    # Extract variant configs
    variants = config.get("prompter_variants", [])
    if not variants:
        raise ValueError("'prompter_variants' not found in config")

    results: list[dict[str, Any]] = []

    for i, variant in enumerate(variants):
        print(f"\n--- Testing variant {i + 1}/{len(variants)} ---")
        prompter = JudgePrompter(variant)
        client = JudgeClient.from_config(judge_config)

        judge_scores = []
        for item in items:
            system, user = prompter.build(item)
            result = client.call(system, user)
            parsed = parse_score(result.raw_output)
            judge_scores.append({"item_id": item["id"], "score": parsed["score"]})

        agreement = compute_agreement(judge_scores, human_ratings)
        entry = {
            "variant_index": i,
            "variant_name": variant.get("name", f"variant_{i}"),
            "agreement": agreement,
        }
        results.append(entry)
        print(f"  κ={agreement.get('human_human_kappa')}, "
              f"α={agreement.get('kripp_alpha')}, "
              f"MAE={agreement.get('judge_human_mean_abs_error')}")

    # Find best variant (highest kappa, then highest alpha)
    best = max(results, key=lambda r: (
        r["agreement"]["human_human_kappa"] or -1,
        r["agreement"]["kripp_alpha"] or -1,
    ))

    print(f"\nBest variant: {best['variant_name']} "
          f"(κ={best['agreement']['human_human_kappa']}, "
          f"α={best['agreement']['kripp_alpha']})")

    # Save results
    out_path = Path(config["output"]["directory"]) / "tuning_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "results": results,
            "best_variant": best,
        }, f, indent=2)

    return best
