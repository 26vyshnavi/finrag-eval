"""
src/retrieval/retriever.py
--------------------------
FAISS-backed retriever: converts a query to a vector and returns the
top-k most similar chunks from the index.

Usage:
    from src.retrieval.retriever import FAISSRetriever

    r = FAISSRetriever("fiqa")
    chunks = r.retrieve("What is the impact of interest rates on bond prices?", k=3)
    for c in chunks:
        print(c.score, c.text[:120])
"""

from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import List

from dotenv import load_dotenv

load_dotenv()


# ---------------------------------------------------------------------------
# Data structure
# ---------------------------------------------------------------------------

@dataclass
class RetrievedChunk:
    text: str
    score: float          # cosine similarity (0–1, higher = more relevant)
    source: str
    chunk_id: int
    metadata: dict


# ---------------------------------------------------------------------------
# Retriever
# ---------------------------------------------------------------------------

class FAISSRetriever:
    """
    Loads a FAISS index + metadata from data/processed/<source>.faiss and
    data/processed/<source>_meta.pkl, then answers queries in real time.
    """

    def __init__(self, source: str = "fiqa", processed_dir: str = "data/processed") -> None:
        import faiss

        index_path = Path(processed_dir) / f"{source}.faiss"
        meta_path = Path(processed_dir) / f"{source}_meta.pkl"

        if not index_path.exists():
            raise FileNotFoundError(
                f"FAISS index not found at {index_path}.\n"
                "Run `python src/ingestion/ingest.py --source fiqa` first."
            )

        self.index = faiss.read_index(str(index_path))
        with open(meta_path, "rb") as f:
            self._chunks = pickle.load(f)  # List[TextChunk]

        self._source = source
        self._client = None  # lazy init to avoid import cost at module level

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def retrieve(self, query: str, k: int = 3) -> List[RetrievedChunk]:
        """Return the top-k chunks most similar to *query*."""
        import faiss
        import numpy as np

        query_vec = self._embed(query)
        faiss.normalize_L2(query_vec)

        scores, indices = self.index.search(query_vec, k)
        scores = scores[0]
        indices = indices[0]

        results = []
        for score, idx in zip(scores, indices):
            if idx == -1:
                continue
            chunk = self._chunks[idx]
            results.append(
                RetrievedChunk(
                    text=chunk.text,
                    score=float(score),
                    source=chunk.source,
                    chunk_id=chunk.chunk_id,
                    metadata=chunk.metadata,
                )
            )
        return results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        return self._client

    def _embed(self, text: str):
        import numpy as np

        client = self._get_client()
        response = client.embeddings.create(
            model="text-embedding-ada-002",
            input=[text],
        )
        vec = response.data[0].embedding
        return np.array([vec], dtype="float32")
