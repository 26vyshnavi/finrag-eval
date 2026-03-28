"""
src/generation/generator.py
---------------------------
LLM-based answer generator.  Supports two modes:

  1. Baseline — raw question with no retrieved context (Week 1 comparison baseline).
  2. RAG      — question + retrieved context passages (Week 2+).

Usage:
    from src.generation.generator import LLMGenerator

    gen = LLMGenerator(model="gpt-4o-mini")

    # Baseline (no context):
    result = gen.generate_baseline("What is goodwill impairment?")
    print(result.answer)

    # RAG (with context):
    result = gen.generate("What is goodwill impairment?", contexts=["...passage..."])
    print(result.answer)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class GenerationResult:
    answer: str
    model: str
    question: str
    contexts: List[str] = field(default_factory=list)   # empty for baseline
    mode: str = "baseline"                               # "baseline" or "rag"


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_BASELINE_SYSTEM = (
    "You are a knowledgeable financial analyst. "
    "Answer the user's question accurately and concisely."
)

_RAG_SYSTEM = (
    "You are a knowledgeable financial analyst. "
    "Answer the user's question using ONLY the provided context passages. "
    "If the context does not contain enough information, say so clearly. "
    "Do not fabricate facts."
)

_RAG_USER_TEMPLATE = """\
Context passages:
{context_block}

Question: {question}

Answer:"""


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

class LLMGenerator:
    """Wraps the OpenAI chat completion API for both baseline and RAG generation."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = None  # lazy init

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_baseline(self, question: str) -> GenerationResult:
        """Generate an answer with NO retrieved context (baseline / Week 1)."""
        messages = [
            {"role": "system", "content": _BASELINE_SYSTEM},
            {"role": "user", "content": question},
        ]
        answer = self._chat(messages)
        return GenerationResult(
            answer=answer,
            model=self.model,
            question=question,
            contexts=[],
            mode="baseline",
        )

    def generate(self, question: str, contexts: List[str]) -> GenerationResult:
        """Generate an answer grounded in *contexts* (RAG mode / Week 2+)."""
        context_block = "\n\n".join(
            f"[{i+1}] {ctx}" for i, ctx in enumerate(contexts)
        )
        user_content = _RAG_USER_TEMPLATE.format(
            context_block=context_block, question=question
        )
        messages = [
            {"role": "system", "content": _RAG_SYSTEM},
            {"role": "user", "content": user_content},
        ]
        answer = self._chat(messages)
        return GenerationResult(
            answer=answer,
            model=self.model,
            question=question,
            contexts=contexts,
            mode="rag",
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        return self._client

    def _chat(self, messages: list) -> str:
        client = self._get_client()
        response = client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content.strip()
