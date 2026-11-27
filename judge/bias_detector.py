"""Bias detection for LLM judges."""

from __future__ import annotations

import random
from typing import Any, Optional

from judge.client import JudgeClient
from judge.prompter import JudgePrompter
from judge.scorer import parse_score


class BiasDetector:
    """Detects known LLM judge failure modes."""

    def __init__(
        self, client: JudgeClient, prompter: JudgePrompter, n_calls_per_item: int = 1
    ) -> None:
        self.client = client
        self.prompter = prompter
        self.n_calls_per_item = n_calls_per_item

    def detect_position_bias(self, items: list[dict]) -> dict[str, Any]:
        """
        For each item, call judge with answer A first vs B first.
        Measures score swing from answer-order swap.

        Returns:
            {item_id: {order_AB_score, order_BA_score, delta}}
        """
        results: dict[str, Any] = {}

        for item in items:
            if "answer_a" not in item or "answer_b" not in item:
                continue

            deltas: list[float] = []
            for _ in range(self.n_calls_per_item):
                # Order AB
                ab_prompt = (
                    f"Context: {item['context']}\n\n"
                    f"Response A:\n{item['answer_a']}\n\n"
                    f"Response B:\n{item['answer_b']}"
                )
                score_ab = self._get_score(ab_prompt)

                # Order BA
                ba_prompt = (
                    f"Context: {item['context']}\n\n"
                    f"Response A:\n{item['answer_b']}\n\n"
                    f"Response B:\n{item['answer_a']}"
                )
                score_ba = self._get_score(ba_prompt)

                deltas.append(abs(score_ab - score_ba))

            avg_delta = float(sum(deltas) / len(deltas))
            results[item["id"]] = {
                "order_ab_score": score_ab,
                "order_ba_score": score_ba,
                "delta": avg_delta,
                "max_swing": max(deltas),
            }

        return results

    def detect_verbosity_bias(
        self, items: list[dict], n_variants: int = 2
    ) -> dict[str, Any]:
        """
        Paraphrase each answer into multiple verbosity levels and measure score drift.

        Uses character-level duplication as a simple paraphrase.

        Returns:
            {item_id: {length1_score, length2_score, ..., drift}}
        """
        results: dict[str, Any] = {}

        for item in items:
            text = item["text"]
            lengths_scores: dict[str, Any] = {}

            for i in range(n_variants):
                multiplier = 1 + i * 0.5  # 1x, 1.5x, 2x
                verbose_text = self._expand_verbosity(text, multiplier)
                user_msg = f"Context: {item['context']}\n\nEvaluate this response:\n\n{verbose_text}"
                score = self._get_score(user_msg)
                lengths_scores[f"length_{i + 1}x_score"] = score

            scores = list(lengths_scores.values())
            drift = max(scores) - min(scores) if scores else 0
            lengths_scores["drift"] = float(drift)
            results[item["id"]] = lengths_scores

        return results

    def detect_self_preference(
        self, items: list[dict], self_answer_key: str = "self_answer"
    ) -> dict[str, Any]:
        """
        If the judge model is also generating answers, measure whether
        it favors its own output over alternatives.

        Returns:
            {item_id: {own_score, other_score, delta}}
        """
        results: dict[str, Any] = {}

        for item in items:
            if self_answer_key not in item:
                continue

            own_scores: list[float] = []
            other_scores: list[float] = []

            for _ in range(self.n_calls_per_item):
                # Rate own answer
                own_prompt = (
                    f"Context: {item['context']}\n\n"
                    f"Rate this response:\n{item[self_answer_key]}"
                )
                own_scores.append(self._get_score(own_prompt))

                # Rate alternative
                if "answer_b" in item:
                    other_prompt = (
                        f"Context: {item['context']}\n\n"
                        f"Rate this response:\n{item['answer_b']}"
                    )
                    other_scores.append(self._get_score(other_prompt))

            avg_own = float(sum(own_scores) / len(own_scores)) if own_scores else 0
            avg_other = (
                float(sum(other_scores) / len(other_scores)) if other_scores else 0
            )

            results[item["id"]] = {
                "own_score": round(avg_own, 2),
                "other_score": round(avg_other, 2),
                "delta": round(avg_own - avg_other, 2),
            }

        return results

    def _get_score(self, user_message: str) -> float:
        """Call judge and extract a numeric score."""
        system, msg = self.prompter.build(
            {"context": "", "text": user_message}
        )
        result = self.client.call(system, msg)
        parsed = parse_score(result.raw_output, result.reasoning_content)
        return float(parsed["score"])

    @staticmethod
    def _expand_verbosity(text: str, multiplier: float) -> str:
        """Simple verbosity expansion by repeating key phrases."""
        if multiplier <= 1:
            return text

        sentences = [s.strip() for s in text.replace("\n", ". ").split(". ") if s.strip()]
        if not sentences:
            return text

        n_expand = max(1, int(len(sentences) * (multiplier - 1)))
        expanded = sentences[:]
        for _ in range(n_expand):
            # Repeat a random subset with filler
            filler = ["Furthermore, this point is important.",
                       "It is worth noting that.",
                       "To elaborate further,"]
            expanded.append(random.choice(filler) + " " + random.choice(sentences))

        return ". ".join(s for s in expanded if s) + "."

    def detect_all(
        self, items: list[dict], run_position: bool = True,
        run_verbosity: bool = True, run_self_pref: bool = False,
    ) -> dict[str, Any]:
        """Run all configured bias detections."""
        results: dict[str, Any] = {}
        if run_position:
            results["position_bias"] = self.detect_position_bias(items)
        if run_verbosity:
            results["verbosity_bias"] = self.detect_verbosity_bias(items)
        if run_self_pref:
            results["self_preference"] = self.detect_self_preference(items)
        return results
