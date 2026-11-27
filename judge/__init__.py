"""LLM-as-a-judge evaluation library."""

from judge.agreement import (
    find_disagreements,
    compute_agreement,
    cohen_kappa,
    krippendorff_alpha,
    pairwise_kappas,
)
from judge.bias_detector import BiasDetector
from judge.client import JudgeClient, JudgeClientError, LLMResult, Provider
from judge.prompter import JudgePrompter
from judge.scorer import parse_score, parse_score_batch

__all__ = [
    "JudgeClient",
    "JudgeClientError",
    "LLMResult",
    "Provider",
    "JudgePrompter",
    "BiasDetector",
    "parse_score",
    "parse_score_batch",
    "cohen_kappa",
    "krippendorff_alpha",
    "pairwise_kappas",
    "compute_agreement",
    "find_disagreements",
]
