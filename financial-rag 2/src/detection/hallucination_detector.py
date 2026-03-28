"""
src/detection/hallucination_detector.py
----------------------------------------
Lightweight hallucination detector based on cosine similarity between
the generated answer and the retrieved context passages.

How it works:
  • Embed the answer and each context passage.
  • Compute cosine similarity between the answer and each context.
  • Take the maximum similarity across all contexts.
  • Flag as a potential hallucination if max_similarity < threshold.

A low similarity score means the answer is semantically far from the
retrieved passages — i.e. the LLM likely made something up.

Usage:
    from src.detection.hallucination_detector import HallucinationDetector

    detector = HallucinationDetector(threshold=0.75)
    result = detector.detect(answer="...", contexts=["...", "..."])
    print(result.max_similarity, result.is_hallucination)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List

from dotenv import load_dotenv

load_dotenv()


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class DetectionResult:
    answer: str
    contexts: List[str]
    similarities: List[float]          # per-context cosine similarity
    max_similarity: float              # highest similarity across contexts
    threshold: float                   # the configured threshold
    is_hallucination: bool             # True if max_similarity < threshold
    reasoning: str = ""               # human-readable explanation


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------

class HallucinationDetector:
    """
    Detects hallucinations by checking whether the generated answer is
    semantically grounded in the retrieved context passages.

    Args:
        threshold: Cosine similarity below this value is flagged as a
                   potential hallucination.  Start at 0.75 and tune.
        model:     OpenAI embedding model to use.
    """

    def __init__(
        self,
        threshold: float = 0.75,
        model: str = "text-embedding-ada-002",
    ) -> None:
        self.threshold = threshold
        self.model = model
        self._client = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, answer: str, contexts: List[str]) -> DetectionResult:
        """
        Compute similarities and return a DetectionResult.

        Args:
            answer:   The generated LLM answer.
            contexts: List of retrieved context passages.

        Returns:
            DetectionResult with is_hallucination flag.
        """
        if not contexts:
            return DetectionResult(
                answer=answer,
                contexts=[],
                similarities=[],
                max_similarity=0.0,
                threshold=self.threshold,
                is_hallucination=True,
                reasoning="No contexts provided — cannot verify grounding.",
            )

        answer_vec = self._embed([answer])[0]
        context_vecs = self._embed(contexts)

        similarities = [
            float(_cosine(answer_vec, ctx_vec)) for ctx_vec in context_vecs
        ]
        max_sim = max(similarities)
        is_hallucination = max_sim < self.threshold

        best_idx = similarities.index(max_sim)
        reasoning = (
            f"Max similarity {max_sim:.3f} vs threshold {self.threshold:.3f} "
            f"(best context [{best_idx+1}]). "
            + ("⚠ Possible hallucination." if is_hallucination else "✓ Answer appears grounded.")
        )

        return DetectionResult(
            answer=answer,
            contexts=contexts,
            similarities=similarities,
            max_similarity=max_sim,
            threshold=self.threshold,
            is_hallucination=is_hallucination,
            reasoning=reasoning,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        return self._client

    def _embed(self, texts: List[str]):
        """Return a list of embedding vectors (as lists of floats)."""
        import numpy as np

        client = self._get_client()
        response = client.embeddings.create(model=self.model, input=texts)
        return [item.embedding for item in response.data]


def _cosine(a: list, b: list) -> float:
    """Cosine similarity between two plain lists of floats."""
    import math

    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)
