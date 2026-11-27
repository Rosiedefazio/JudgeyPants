"""Tests for agreement metrics."""

from __future__ import annotations

import numpy as np
import pytest

from judge.agreement import (
    cohen_kappa,
    compute_agreement,
    find_disagreements,
    krippendorff_alpha,
    pairwise_kappas,
)


class TestCohenKappa:
    def test_perfect_agreement(self):
        r = [5, 4, 3, 2, 1]
        k = cohen_kappa(r, r)
        assert k == pytest.approx(1.0, abs=1e-10)

    def test_no_agreement(self):
        k = cohen_kappa([1, 2, 3, 4, 5], [5, 4, 3, 2, 1])
        assert k < 0.5  # Should be low, but depends on quadratic weights

    def test_partial_agreement(self):
        r1 = [5, 5, 3, 2, 1]
        r2 = [5, 4, 3, 3, 1]
        k = cohen_kappa(r1, r2)
        assert 0 <= k <= 1


class TestPairwiseKappas:
    def test_three_raters_perfect(self):
        ratings = {
            "item_1": [5, 5, 5],
            "item_2": [4, 4, 4],
            "item_3": [3, 3, 3],
        }
        result = pairwise_kappas(ratings)
        for key, val in result.items():
            assert val == pytest.approx(1.0, abs=1e-10)

    def test_three_raters_partial(self):
        ratings = {
            "item_1": [5, 4, 5],
            "item_2": [3, 4, 3],
            "item_3": [4, 3, 4],
        }
        result = pairwise_kappas(ratings)
        assert len(result) == 3  # 3 pairs for 3 raters


class TestKrippendorffAlpha:
    @pytest.mark.skipif(
        not __import__("judge.agreement").agreement.HAS_KRIPPENDORFF,
        reason="krippendorff package not installed",
    )
    def test_perfect_agreement(self):
        ratings = {
            "item_1": [5, 5, 5],
            "item_2": [4, 4, 4],
        }
        alpha = krippendorff_alpha(ratings)
        assert alpha == pytest.approx(1.0, abs=1e-10)

    def test_missing_raters(self):
        ratings = {
            "item_1": [5, None, 5],
            "item_2": [4, 4, None],
        }
        try:
            alpha = krippendorff_alpha(ratings)
            # If it runs, should be between -1 and 1
            assert -1 <= alpha <= 1
        except ImportError:
            pytest.skip("krippendorff not installed")


class TestComputeAgreement:
    def test_perfect_judge_agreement(self):
        judge_scores = [
            {"item_id": "item_1", "score": 5},
            {"item_id": "item_2", "score": 4},
            {"item_id": "item_3", "score": 3},
        ]
        human_ratings = [
            {"item_id": "item_1", "rater_id": "rater_1", "score": 5},
            {"item_id": "item_1", "rater_id": "rater_2", "score": 5},
            {"item_id": "item_2", "rater_id": "rater_1", "score": 4},
            {"item_id": "item_2", "rater_id": "rater_2", "score": 4},
            {"item_id": "item_3", "rater_id": "rater_1", "score": 3},
            {"item_id": "item_3", "rater_id": "rater_2", "score": 3},
        ]
        result = compute_agreement(judge_scores, human_ratings)
        assert result["judge_human_within_1"] == 1.0
        assert result["n_common_items"] == 3
        assert result["judge_human_mean_abs_error"] == 0.0

    def test_disagreement(self):
        judge_scores = [
            {"item_id": "item_1", "score": 1},
        ]
        human_ratings = [
            {"item_id": "item_1", "rater_id": "rater_1", "score": 5},
            {"item_id": "item_1", "rater_id": "rater_2", "score": 5},
        ]
        result = compute_agreement(judge_scores, human_ratings)
        assert result["judge_human_mean_abs_error"] == 4.0
        assert result["judge_human_within_1"] == 0.0


class TestFindDisagreements:
    def test_no_disagreements(self):
        judge_scores = [{"item_id": "item_1", "score": 4}]
        human_ratings = [
            {"item_id": "item_1", "rater_id": "rater_1", "score": 4},
            {"item_id": "item_1", "rater_id": "rater_2", "score": 4},
        ]
        result = find_disagreements(judge_scores, human_ratings)
        assert len(result) == 0

    def test_disagreement_found(self):
        judge_scores = [{"item_id": "item_1", "score": 1}]
        human_ratings = [
            {"item_id": "item_1", "rater_id": "rater_1", "score": 5},
            {"item_id": "item_1", "rater_id": "rater_2", "score": 5},
        ]
        result = find_disagreements(judge_scores, human_ratings)
        assert len(result) == 1
        assert result[0]["judge_score"] == 1
        assert result[0]["human_consensus"] == 5.0
        assert result[0]["difference"] == 4.0

    def test_custom_threshold(self):
        judge_scores = [{"item_id": "item_1", "score": 3}]
        human_ratings = [
            {"item_id": "item_1", "rater_id": "rater_1", "score": 5},
            {"item_id": "item_1", "rater_id": "rater_2", "score": 5},
        ]
        result = find_disagreements(judge_scores, human_ratings, threshold=1.0)
        assert len(result) == 1
        result = find_disagreements(judge_scores, human_ratings, threshold=3.0)
        assert len(result) == 0
