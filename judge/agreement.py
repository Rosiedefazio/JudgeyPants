"""Agreement metrics for human and judge evaluations."""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    import krippendorff
    HAS_KRIPPENDORFF = True
except ImportError:  # pragma: no cover
    HAS_KRIPPENDORFF = False

from sklearn.metrics import cohen_kappa_score


def cohen_kappa(rater_a: list[int], rater_b: list[int]) -> float:
    """
    Compute Cohen's kappa for two raters on the same items.

    Args:
        rater_a: Scores from rater A.
        rater_b: Scores from rater B.

    Returns:
        Cohen's kappa value (0-1 perfect agreement).
    """
    return float(
        cohen_kappa_score(
            rater_a, rater_b, labels=list(range(1, 6)), weights="quadratic"
        )
    )


def pairwise_kappas(ratings: dict[str, list[int]]) -> dict[str, float]:
    """
    Compute pairwise Cohen's kappa for all rater pairs.

    Args:
        ratings: {item_id: [rater1_score, rater2_score, ...]}

    Returns:
        Dict mapping rater pair names to kappa values.
    """
    import itertools

    n_raters = len(next(iter(ratings.values())))
    rater_indices = list(range(n_raters))
    pairs: dict[str, float] = {}

    for i, j in itertools.combinations(rater_indices, 2):
        scores_a = [item[i] for item in ratings.values() if item[i] is not None]
        scores_b = [item[j] for item in ratings.values() if item[j] is not None]

        # Only include items where both raters scored
        common = min(len(scores_a), len(scores_b))
        if common >= 2:
            key = f"rater_{i+1}_vs_rater_{j+1}"
            pairs[key] = cohen_kappa(scores_a[:common], scores_b[:common])

    return pairs


def krippendorff_alpha(ratings: dict[str, list[int | None]]) -> float:
    """
    Compute Krippendorff's alpha for all raters.

    Supports missing raters per item (None entries).

    Args:
        ratings: {item_id: [rater1_score_or_None, ...]}

    Returns:
        Krippendorff's alpha value (-1 to 1, where 1 is perfect agreement).
    """
    if not HAS_KRIPPENDORFF:  # pragma: no cover
        raise ImportError(
            "krippendorff package is required. Install with: pip install krippendorff"
        )

    # krippendorff expects shape (n_raters, n_items)
    # Build raters-first matrix
    max_raters = max(len(v) for v in ratings.values())
    n_items = len(ratings)
    matrix = np.full((max_raters, n_items), np.nan)

    for j, item_id in enumerate(sorted(ratings.keys())):
        scores = ratings[item_id]
        for i, s in enumerate(scores):
            if s is not None:
                matrix[i, j] = float(s)

    return float(krippendorff.alpha(
        reliability_data=matrix, level_of_measurement="ordinal"
    ))


def compute_agreement(
    judge_scores: list[dict], human_ratings: list[dict]
) -> dict[str, Any]:
    """
    Compute agreement between judge and human consensus.

    Args:
        judge_scores: [{"item_id": str, "score": int}, ...]
        human_ratings: [{"item_id": str, "rater_id": str, "score": int}, ...]

    Returns:
        Dict with agreement metrics.
    """
    # Organize human ratings by item
    human_by_item: dict[str, list[int]] = {}
    for h in human_ratings:
        human_by_item.setdefault(h["item_id"], []).append(h["score"])

    # Build consensus (mean) and judge lookup
    consensus: dict[str, float] = {}
    for item_id, scores in human_by_item.items():
        consensus[item_id] = np.mean(scores)

    judge_by_item = {j["item_id"]: j["score"] for j in judge_scores}

    # Compute agreement for items where both judge and humans rated
    common_items = sorted(set(consensus.keys()) & set(judge_by_item.keys()))

    if not common_items:
        return {
            "human_human_kappa": None,
            "kripp_alpha": None,
            "judge_human_mean_abs_error": None,
            "judge_human_within_1": None,
            "n_common_items": 0,
        }

    # Human-human agreement
    n_raters = len(next(iter(human_by_item.values())))
    human_matrix = np.array(
        [[human_by_item[i][r] for i in common_items] for r in range(n_raters)]
    ).T  # shape: (n_items, n_raters)

    human_human_kappa = None
    kripp_alpha_val = None
    if len(common_items) >= 2:
        human_human_kappa = float(np.mean([
            cohen_kappa(
                [row[r1] for row in human_matrix],
                [row[r2] for row in human_matrix],
            )
            for r1, r2 in zip(range(n_raters), range(1, n_raters + 1))
            if r2 < n_raters
        ]))

        if HAS_KRIPPENDORFF:
            ratings_for_alpha = {
                str(i): [int(human_matrix[i][r]) for r in range(n_raters)]
                for i in range(len(common_items))
            }
            kripp_alpha_val = krippendorff_alpha(ratings_for_alpha)

    # Judge vs human consensus
    judge_scores_list = [judge_by_item[i] for i in common_items]
    consensus_list = [consensus[i] for i in common_items]

    abs_errors = [abs(j - c) for j, c in zip(judge_scores_list, consensus_list)]
    mean_abs_error = float(np.mean(abs_errors))
    within_1 = float(sum(1 for e in abs_errors if e <= 1.0)) / len(abs_errors)

    return {
        "human_human_kappa": round(human_human_kappa, 4) if human_human_kappa is not None else None,
        "kripp_alpha": round(kripp_alpha_val, 4) if kripp_alpha_val is not None else None,
        "judge_human_mean_abs_error": round(mean_abs_error, 4),
        "judge_human_within_1": round(within_1, 4),
        "n_common_items": len(common_items),
        "consensus_scores": consensus,
        "judge_scores": judge_by_item,
    }


def find_disagreements(
    judge_scores: list[dict],
    human_ratings: list[dict],
    threshold: float = 1.5,
) -> list[dict]:
    """
    Find items where the judge's score differs substantially from human consensus.

    Args:
        judge_scores: [{"item_id": str, "score": int}, ...]
        human_ratings: [{"item_id": str, "rater_id": str, "score": int}, ...]
        threshold: Absolute difference to consider a disagreement.

    Returns:
        List of disagreement items with metadata.
    """
    human_by_item: dict[str, list[int]] = {}
    for h in human_ratings:
        human_by_item.setdefault(h["item_id"], []).append(h["score"])

    judge_by_item = {j["item_id"]: j["score"] for j in judge_scores}

    disagreements = []
    for item_id, j_score in judge_by_item.items():
        if item_id in human_by_item:
            h_scores = human_by_item[item_id]
            consensus = np.mean(h_scores)
            diff = abs(j_score - consensus)
            if diff >= threshold:
                disagreements.append({
                    "item_id": item_id,
                    "judge_score": j_score,
                    "human_consensus": round(float(consensus), 2),
                    "human_scores": h_scores,
                    "difference": round(float(diff), 2),
                })

    return disagreements
