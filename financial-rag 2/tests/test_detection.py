"""
tests/test_detection.py
-----------------------
Tests for the hallucination detector.
All OpenAI calls are mocked — no API key required.
"""

import math
from unittest.mock import MagicMock, patch

import pytest

from src.detection.hallucination_detector import (
    DetectionResult,
    HallucinationDetector,
    _cosine,
)


# ---------------------------------------------------------------------------
# _cosine helper
# ---------------------------------------------------------------------------

class TestCosine:
    def test_identical_vectors(self):
        v = [1.0, 0.0, 0.0]
        assert _cosine(v, v) == pytest.approx(1.0)

    def test_orthogonal_vectors(self):
        a = [1.0, 0.0]
        b = [0.0, 1.0]
        assert _cosine(a, b) == pytest.approx(0.0)

    def test_zero_vector(self):
        assert _cosine([0.0, 0.0], [1.0, 0.0]) == 0.0


# ---------------------------------------------------------------------------
# HallucinationDetector
# ---------------------------------------------------------------------------

def _make_embedding(value: float, size: int = 4) -> list:
    """Create a unit vector with a controlled direction for testing."""
    raw = [value] * size
    norm = math.sqrt(sum(x * x for x in raw))
    return [x / norm for x in raw]


class TestHallucinationDetector:
    """Tests for the HallucinationDetector class (OpenAI calls are mocked)."""

    def _make_mock_embedding_response(self, vectors: list):
        """Build a mock OpenAI embeddings response."""
        mock_response = MagicMock()
        mock_response.data = [
            MagicMock(embedding=v) for v in vectors
        ]
        return mock_response

    # -- No contexts --------------------------------------------------------

    def test_no_contexts_flags_hallucination(self):
        detector = HallucinationDetector(threshold=0.75)
        result = detector.detect("Some answer.", contexts=[])
        assert result.is_hallucination is True
        assert result.max_similarity == 0.0

    # -- High similarity → not a hallucination ------------------------------

    def test_high_similarity_is_not_hallucination(self):
        detector = HallucinationDetector(threshold=0.75)

        # Answer and context embed to nearly identical vectors → similarity ~1.0
        high_sim_vec = _make_embedding(1.0)

        with patch.object(detector, "_embed") as mock_embed:
            mock_embed.side_effect = [[high_sim_vec], [high_sim_vec]]

            result = detector.detect(
                answer="Interest rates affect bond prices.",
                contexts=["Interest rates affect bond prices."],
            )

        assert result.is_hallucination is False
        assert result.max_similarity == pytest.approx(1.0, abs=1e-4)

    # -- Low similarity → hallucination -------------------------------------

    def test_low_similarity_is_hallucination(self):
        detector = HallucinationDetector(threshold=0.75)

        answer_vec = _make_embedding(1.0, size=4)       # direction A
        context_vec = _make_embedding(-1.0, size=4)     # direction B (opposite)

        # _embed is called twice: once for the answer, once for the contexts.
        # Use side_effect to return different values for each call.
        with patch.object(detector, "_embed") as mock_embed:
            mock_embed.side_effect = [[answer_vec], [context_vec]]

            result = detector.detect(
                answer="An unrelated claim.",
                contexts=["A completely different financial topic."],
            )

        assert result.is_hallucination is True

    # -- Multiple contexts: picks highest -----------------------------------

    def test_picks_max_similarity_across_contexts(self):
        detector = HallucinationDetector(threshold=0.75)

        answer_vec = _make_embedding(1.0, size=4)
        low_ctx = _make_embedding(-1.0, size=4)
        high_ctx = _make_embedding(1.0, size=4)

        with patch.object(detector, "_embed") as mock_embed:
            # First call: embed the answer → [answer_vec]
            # Second call: embed both contexts → [low_ctx, high_ctx]
            mock_embed.side_effect = [[answer_vec], [low_ctx, high_ctx]]

            result = detector.detect(
                answer="Answer.",
                contexts=["Low relevance context.", "High relevance context."],
            )

        assert result.max_similarity == pytest.approx(1.0, abs=1e-4)
        assert result.is_hallucination is False

    # -- Result structure ---------------------------------------------------

    def test_result_contains_expected_fields(self):
        detector = HallucinationDetector(threshold=0.75)
        vec = _make_embedding(1.0)

        with patch.object(detector, "_embed") as mock_embed:
            mock_embed.side_effect = [[vec], [vec]]

            result = detector.detect("Answer.", contexts=["Context."])

        assert isinstance(result, DetectionResult)
        assert isinstance(result.similarities, list)
        assert isinstance(result.reasoning, str)
        assert len(result.reasoning) > 0
