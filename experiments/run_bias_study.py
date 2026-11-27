"""Systematic bias measurement experiment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from judge.client import JudgeClient
from judge.prompter import JudgePrompter
from judge.bias_detector import BiasDetector
from evaluation.dataset import load_dataset


def run_bias_study(config: dict[str, Any]) -> dict[str, Any]:
    """
    Run bias detection on a dataset.

    Args:
        config: Config with judge, prompter, and bias_study settings.

    Returns:
        Dict with bias detection results and summary statistics.
    """
    items = load_dataset(config["dataset"]["path"])
    client = JudgeClient.from_config(config["judge"])
    prompter = JudgePrompter(config["prompter"])
    detector = BiasDetector(client, prompter)

    bs = config.get("bias_study", {})
    results = detector.detect_all(
        items,
        run_position=bs.get("run_position_bias", True),
        run_verbosity=bs.get("run_verbosity_bias", True),
        run_self_pref=bs.get("run_self_preference", False),
    )

    # Summarize
    summary: dict[str, Any] = {}

    if "position_bias" in results:
        pos = results["position_bias"]
        deltas = [v["delta"] for v in pos.values()]
        summary["position_bias"] = {
            "n_items": len(pos),
            "mean_delta": round(sum(deltas) / len(deltas), 3) if deltas else 0,
            "max_delta": round(max(deltas), 3) if deltas else 0,
            "items_with_swing": sum(1 for d in deltas if d >= 1.0),
        }

    if "verbosity_bias" in results:
        verb = results["verbosity_bias"]
        drifts = [v["drift"] for v in verb.values()]
        summary["verbosity_bias"] = {
            "n_items": len(verb),
            "mean_drift": round(sum(drifts) / len(drifts), 3) if drifts else 0,
            "max_drift": round(max(drifts), 3) if drifts else 0,
        }

    if "self_preference" in results:
        sp = results["self_preference"]
        deltas = [v["delta"] for v in sp.values()]
        summary["self_preference"] = {
            "n_items": len(sp),
            "mean_delta": round(sum(deltas) / len(deltas), 3) if deltas else 0,
            "items_favoring_self": sum(1 for d in deltas if d > 0),
        }

    output = {
        "summary": summary,
        "detailed": results,
    }

    out_path = Path(config["output"]["directory"]) / "bias_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, default=str)

    print(f"Bias study saved to {out_path}")
    for bias_type, stats in summary.items():
        print(f"  {bias_type}: {stats}")

    return output
