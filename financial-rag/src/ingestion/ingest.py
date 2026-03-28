"""
src/ingestion/ingest.py
-----------------------
Ingestion pipeline: raw text → clean → chunk → embed → FAISS index.

Usage:
    python src/ingestion/ingest.py --source fiqa
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class TextChunk:
    text: str
    source: str          # e.g. "fiqa/train"
    chunk_id: int
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """Remove junk characters, collapse whitespace, strip non-ASCII."""
    # Remove non-ASCII characters
    text = text.encode("ascii", errors="ignore").decode("ascii")
    # Collapse multiple whitespace / newlines
    text = re.sub(r"\s+", " ", text)
    # Strip leading/trailing whitespace
    text = text.strip()
    return text


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def chunk_text(
    text: str,
    chunk_size: int = 512,
    overlap: int = 64,
) -> List[str]:
    """
    Split text into overlapping word-level chunks.

    chunk_size and overlap are measured in characters (a rough proxy for
    tokens — good enough for FiQA contexts which are already short).
    """
    if len(text) <= chunk_size:
        return [text]

    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        # Try to break on a word boundary
        if end < len(text):
            last_space = chunk.rfind(" ")
            if last_space > 0:
                chunk = chunk[:last_space]
                end = start + last_space
        chunks.append(chunk.strip())
        start = end - overlap
    return [c for c in chunks if c]


def build_chunks_from_fiqa(data_dir: Path) -> List[TextChunk]:
    """Read FiQA JSON files and produce TextChunk objects."""
    chunks: List[TextChunk] = []
    chunk_id = 0

    for split in ("train", "test"):
        json_path = data_dir / f"{split}.json"
        if not json_path.exists():
            print(f"  [skip] {json_path} not found")
            continue

        records = json.loads(json_path.read_text())
        print(f"  Processing {split}: {len(records)} records …")

        for record in tqdm(records, desc=f"  chunking {split}", unit="rec"):
            contexts = record.get("contexts", [])
            for ctx in contexts:
                cleaned = clean_text(ctx)
                if not cleaned:
                    continue
                for piece in chunk_text(cleaned):
                    chunks.append(
                        TextChunk(
                            text=piece,
                            source=f"fiqa/{split}",
                            chunk_id=chunk_id,
                            metadata={"question": record.get("question", "")},
                        )
                    )
                    chunk_id += 1

    return chunks


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------

def embed_chunks(chunks: List[TextChunk], batch_size: int = 100):
    """
    Embed all chunks with OpenAI text-embedding-ada-002.
    Returns a (N, D) numpy array of float32 embeddings.
    """
    import numpy as np
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    all_embeddings = []

    texts = [c.text for c in chunks]
    print(f"  Embedding {len(texts)} chunks in batches of {batch_size} …")

    for i in tqdm(range(0, len(texts), batch_size), desc="  embedding", unit="batch"):
        batch = texts[i : i + batch_size]
        response = client.embeddings.create(
            model="text-embedding-ada-002",
            input=batch,
        )
        batch_embeddings = [item.embedding for item in response.data]
        all_embeddings.extend(batch_embeddings)

    return np.array(all_embeddings, dtype="float32")


# ---------------------------------------------------------------------------
# FAISS index
# ---------------------------------------------------------------------------

def build_faiss_index(embeddings):
    """Build a flat inner-product FAISS index (cosine similarity via L2 norm)."""
    import faiss
    import numpy as np

    # Normalise so inner product == cosine similarity
    faiss.normalize_L2(embeddings)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_ingestion(source: str = "fiqa") -> None:
    raw_dir = Path("data/raw") / source
    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Ingestion pipeline: {source} ===\n")

    # 1. Build chunks
    print("[1/4] Loading and chunking …")
    if source == "fiqa":
        chunks = build_chunks_from_fiqa(raw_dir)
    else:
        raise ValueError(f"Unknown source: {source}")
    print(f"  → {len(chunks)} chunks produced\n")

    # 2. Embed
    print("[2/4] Embedding …")
    embeddings = embed_chunks(chunks)
    print(f"  → embeddings shape: {embeddings.shape}\n")

    # 3. Build FAISS index
    print("[3/4] Building FAISS index …")
    index = build_faiss_index(embeddings)
    print(f"  → index contains {index.ntotal} vectors\n")

    # 4. Persist
    print("[4/4] Saving to disk …")
    import faiss

    faiss.write_index(index, str(processed_dir / f"{source}.faiss"))

    with open(processed_dir / f"{source}_meta.pkl", "wb") as f:
        pickle.dump(chunks, f)

    chunk_dicts = [
        {"chunk_id": c.chunk_id, "text": c.text, "source": c.source, **c.metadata}
        for c in chunks
    ]
    (processed_dir / f"{source}_chunks.json").write_text(
        json.dumps(chunk_dicts, indent=2)
    )

    print(f"  → {processed_dir}/{source}.faiss")
    print(f"  → {processed_dir}/{source}_meta.pkl")
    print(f"  → {processed_dir}/{source}_chunks.json")
    print("\nIngestion complete ✓\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the ingestion pipeline.")
    parser.add_argument("--source", default="fiqa", help="Dataset source (default: fiqa)")
    args = parser.parse_args()
    run_ingestion(args.source)
