"""
src/pipeline.py
---------------
End-to-end Financial RAG pipeline.

Orchestrates: retriever → generator → hallucination detector.

Usage:
    from src.pipeline import FinancialRAGPipeline

    pipeline = FinancialRAGPipeline(source="fiqa")
    result = pipeline.run("What is the impact of interest rates on bond prices?")
    print(result.answer)
    print("Hallucination:", result.is_hallucination)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from dotenv import load_dotenv

load_dotenv()


# ---------------------------------------------------------------------------
# Data structure
# ---------------------------------------------------------------------------

@dataclass
class PipelineResult:
    question: str
    answer: str
    contexts: List[str]
    retrieval_scores: List[float]
    max_similarity: float
    is_hallucination: bool
    detection_reasoning: str
    model: str


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class FinancialRAGPipeline:
    """
    Full RAG pipeline:
      1. Retrieve top-k relevant chunks from FAISS.
      2. Generate an answer grounded in those chunks.
      3. Detect potential hallucinations.
    """

    def __init__(
        self,
        source: str = "fiqa",
        k: int = 3,
        model: str = "gpt-4o-mini",
        hallucination_threshold: float = 0.75,
    ) -> None:
        from src.detection.hallucination_detector import HallucinationDetector
        from src.generation.generator import LLMGenerator
        from src.retrieval.retriever import FAISSRetriever

        self.retriever = FAISSRetriever(source)
        self.generator = LLMGenerator(model=model)
        self.detector = HallucinationDetector(threshold=hallucination_threshold)
        self.k = k

    def run(self, question: str) -> PipelineResult:
        """Run the full pipeline for a single question."""
        # 1. Retrieve
        chunks = self.retriever.retrieve(question, k=self.k)
        contexts = [c.text for c in chunks]
        scores = [c.score for c in chunks]

        # 2. Generate
        gen_result = self.generator.generate(question, contexts)

        # 3. Detect hallucinations
        det_result = self.detector.detect(gen_result.answer, contexts)

        return PipelineResult(
            question=question,
            answer=gen_result.answer,
            contexts=contexts,
            retrieval_scores=scores,
            max_similarity=det_result.max_similarity,
            is_hallucination=det_result.is_hallucination,
            detection_reasoning=det_result.reasoning,
            model=gen_result.model,
        )
