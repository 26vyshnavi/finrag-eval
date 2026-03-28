"""
src/api/main.py
---------------
FastAPI application exposing the RAG pipeline as a REST API.

Endpoints:
  POST /query   — run a question through the full RAG pipeline
  GET  /health  — liveness check

Run locally:
    uvicorn src.api.main:app --reload --port 8000

Example request:
    curl -X POST http://localhost:8000/query \
         -H "Content-Type: application/json" \
         -d '{"question": "What is the impact of interest rates on bond prices?"}'
"""

from __future__ import annotations

from typing import List

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

load_dotenv()

app = FastAPI(
    title="Financial RAG API",
    description="Retrieval-Augmented Generation for financial Q&A with hallucination detection.",
    version="1.0.0",
)


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    question: str
    k: int = 3                            # number of chunks to retrieve
    model: str = "gpt-4o-mini"
    hallucination_threshold: float = 0.75


class QueryResponse(BaseModel):
    question: str
    answer: str
    contexts: List[str]
    retrieval_scores: List[float]
    max_similarity: float
    is_hallucination: bool
    detection_reasoning: str
    model: str


class HealthResponse(BaseModel):
    status: str


# ---------------------------------------------------------------------------
# Lazy pipeline init (avoids loading FAISS at import time)
# ---------------------------------------------------------------------------

_pipeline = None


def _get_pipeline():
    global _pipeline
    if _pipeline is None:
        from src.pipeline import FinancialRAGPipeline

        _pipeline = FinancialRAGPipeline()
    return _pipeline


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    """Run a question through the full Financial RAG pipeline."""
    try:
        pipeline = _get_pipeline()
        result = pipeline.run(request.question)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pipeline error: {e}")

    return QueryResponse(
        question=result.question,
        answer=result.answer,
        contexts=result.contexts,
        retrieval_scores=result.retrieval_scores,
        max_similarity=result.max_similarity,
        is_hallucination=result.is_hallucination,
        detection_reasoning=result.detection_reasoning,
        model=result.model,
    )
