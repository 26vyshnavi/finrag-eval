"""
tests/test_pipeline.py
----------------------
Integration-level tests for the LLMGenerator and FinancialRAGPipeline.
All OpenAI and FAISS calls are mocked — no API key required.
"""

from unittest.mock import MagicMock, patch

import pytest

from src.generation.generator import GenerationResult, LLMGenerator


# ---------------------------------------------------------------------------
# LLMGenerator — baseline mode
# ---------------------------------------------------------------------------

class TestLLMGeneratorBaseline:
    def _make_mock_completion(self, content: str):
        """Build a minimal mock of an OpenAI chat completion response."""
        mock_choice = MagicMock()
        mock_choice.message.content = content
        mock_response = MagicMock()
        mock_response.choices = [mock_choice]
        return mock_response

    def test_generate_baseline_returns_result(self):
        gen = LLMGenerator(model="gpt-4o-mini")
        mock_answer = "Interest rates inversely affect bond prices."

        with patch.object(gen, "_chat", return_value=mock_answer):
            result = gen.generate_baseline("What is interest rate risk?")

        assert isinstance(result, GenerationResult)
        assert result.answer == mock_answer
        assert result.mode == "baseline"
        assert result.contexts == []

    def test_baseline_uses_correct_mode_label(self):
        gen = LLMGenerator()
        with patch.object(gen, "_chat", return_value="Some answer."):
            result = gen.generate_baseline("Question?")
        assert result.mode == "baseline"

    def test_baseline_stores_question(self):
        question = "What is goodwill impairment?"
        gen = LLMGenerator()
        with patch.object(gen, "_chat", return_value="An answer."):
            result = gen.generate_baseline(question)
        assert result.question == question


# ---------------------------------------------------------------------------
# LLMGenerator — RAG mode
# ---------------------------------------------------------------------------

class TestLLMGeneratorRAG:
    def test_generate_rag_includes_contexts(self):
        gen = LLMGenerator()
        contexts = ["Context passage A.", "Context passage B."]

        with patch.object(gen, "_chat", return_value="RAG answer."):
            result = gen.generate("Question?", contexts=contexts)

        assert result.mode == "rag"
        assert result.contexts == contexts
        assert result.answer == "RAG answer."

    def test_generate_rag_passes_context_to_chat(self):
        gen = LLMGenerator()
        contexts = ["Bonds lose value when interest rates rise."]

        captured_messages = []

        def fake_chat(messages):
            captured_messages.extend(messages)
            return "Mocked answer."

        with patch.object(gen, "_chat", side_effect=fake_chat):
            gen.generate("How do rates affect bonds?", contexts=contexts)

        # The context block should appear somewhere in the user message
        user_content = next(m["content"] for m in captured_messages if m["role"] == "user")
        assert "Bonds lose value" in user_content


# ---------------------------------------------------------------------------
# FinancialRAGPipeline — end-to-end
# ---------------------------------------------------------------------------

class TestFinancialRAGPipeline:
    """
    Tests the full pipeline with all external dependencies mocked.
    Verifies the orchestration logic without touching FAISS or OpenAI.
    """

    def _make_pipeline(self):
        """
        Build a FinancialRAGPipeline with FAISS index loading mocked out
        so the constructor succeeds without real data files.
        """
        from src.detection.hallucination_detector import HallucinationDetector
        from src.generation.generator import LLMGenerator
        from src.pipeline import FinancialRAGPipeline
        from src.retrieval.retriever import FAISSRetriever, RetrievedChunk

        # Mock the retriever so it doesn't need a real index
        mock_retriever = MagicMock(spec=FAISSRetriever)
        mock_retriever.retrieve.return_value = [
            RetrievedChunk(
                text="Bonds lose value when interest rates rise.",
                score=0.82,
                source="fiqa/test",
                chunk_id=0,
                metadata={},
            ),
            RetrievedChunk(
                text="Duration measures a bond's sensitivity to rate changes.",
                score=0.75,
                source="fiqa/test",
                chunk_id=1,
                metadata={},
            ),
        ]

        mock_gen = MagicMock(spec=LLMGenerator)
        mock_gen.generate.return_value = GenerationResult(
            answer="When rates rise, bond prices fall.",
            model="gpt-4o-mini",
            question="What is interest rate risk?",
            contexts=["Bonds lose value when interest rates rise."],
            mode="rag",
        )

        from src.detection.hallucination_detector import DetectionResult

        mock_detector = MagicMock(spec=HallucinationDetector)
        mock_detector.detect.return_value = DetectionResult(
            answer="When rates rise, bond prices fall.",
            contexts=["Bonds lose value when interest rates rise."],
            similarities=[0.88],
            max_similarity=0.88,
            threshold=0.75,
            is_hallucination=False,
            reasoning="✓ Answer appears grounded.",
        )

        # Build pipeline and inject mocks directly (bypassing __init__ file loading)
        pipeline = object.__new__(FinancialRAGPipeline)
        pipeline.retriever = mock_retriever
        pipeline.generator = mock_gen
        pipeline.detector = mock_detector
        pipeline.k = 3
        return pipeline

    def test_pipeline_run_returns_result(self):
        from src.pipeline import PipelineResult

        pipeline = self._make_pipeline()
        result = pipeline.run("What is interest rate risk?")

        assert isinstance(result, PipelineResult)
        assert result.answer == "When rates rise, bond prices fall."
        assert result.is_hallucination is False

    def test_pipeline_calls_retriever_with_question(self):
        pipeline = self._make_pipeline()
        question = "What is interest rate risk?"
        pipeline.run(question)
        pipeline.retriever.retrieve.assert_called_once_with(question, k=3)

    def test_pipeline_passes_retrieved_contexts_to_generator(self):
        pipeline = self._make_pipeline()
        pipeline.run("What is interest rate risk?")
        call_args = pipeline.generator.generate.call_args
        contexts_arg = call_args[0][1] if call_args[0] else call_args[1].get("contexts", [])
        assert len(contexts_arg) > 0

    def test_pipeline_result_has_retrieval_scores(self):
        pipeline = self._make_pipeline()
        result = pipeline.run("What is interest rate risk?")
        assert isinstance(result.retrieval_scores, list)
        assert all(isinstance(s, float) for s in result.retrieval_scores)
