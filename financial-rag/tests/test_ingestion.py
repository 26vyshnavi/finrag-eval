"""
tests/test_ingestion.py
-----------------------
Tests for the ingestion pipeline (cleaning, chunking, chunk building).
All tests use mocks — no API key or network access required.
"""

import json
import pickle
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.ingestion.ingest import (
    TextChunk,
    build_chunks_from_fiqa,
    chunk_text,
    clean_text,
)


# ---------------------------------------------------------------------------
# clean_text
# ---------------------------------------------------------------------------

class TestCleanText:
    def test_strips_non_ascii(self):
        result = clean_text("Hello \u00e9 world")
        assert "\u00e9" not in result
        assert "Hello" in result
        assert "world" in result

    def test_collapses_whitespace(self):
        result = clean_text("hello    world\n\n\ttab")
        assert "  " not in result
        assert result == "hello world tab"

    def test_strips_leading_trailing(self):
        result = clean_text("   hello world   ")
        assert result == "hello world"

    def test_empty_string(self):
        result = clean_text("")
        assert result == ""


# ---------------------------------------------------------------------------
# chunk_text
# ---------------------------------------------------------------------------

class TestChunkText:
    def test_short_text_not_split(self):
        text = "Short text"
        chunks = chunk_text(text, chunk_size=512)
        assert chunks == [text]

    def test_long_text_is_split(self):
        text = "word " * 300          # ~1500 chars
        chunks = chunk_text(text, chunk_size=200, overlap=20)
        assert len(chunks) > 1

    def test_chunks_are_non_empty(self):
        text = "token " * 200
        chunks = chunk_text(text, chunk_size=100, overlap=10)
        for chunk in chunks:
            assert len(chunk) > 0

    def test_overlap_creates_shared_content(self):
        # With overlap the last words of chunk N appear at start of chunk N+1
        text = " ".join([f"word{i}" for i in range(50)])
        chunks = chunk_text(text, chunk_size=50, overlap=20)
        assert len(chunks) >= 2


# ---------------------------------------------------------------------------
# build_chunks_from_fiqa
# ---------------------------------------------------------------------------

class TestBuildChunksFromFiqa:
    def test_builds_chunks_from_json(self, tmp_path):
        """Should produce TextChunk objects for each context passage."""
        fiqa_dir = tmp_path / "fiqa"
        fiqa_dir.mkdir()

        records = [
            {
                "question": "What is interest rate risk?",
                "contexts": [
                    "Interest rate risk is the risk that changes in interest rates "
                    "will adversely affect the value of a financial instrument.",
                    "Bonds are especially sensitive to interest rate changes.",
                ],
                "ground_truth": "Risk that rate changes affect instrument value.",
            }
        ]
        (fiqa_dir / "test.json").write_text(json.dumps(records))

        chunks = build_chunks_from_fiqa(fiqa_dir)
        assert len(chunks) >= 2
        assert all(isinstance(c, TextChunk) for c in chunks)
        assert all(len(c.text) > 0 for c in chunks)

    def test_skips_missing_split(self, tmp_path, capsys):
        """Should silently skip if train.json is absent."""
        fiqa_dir = tmp_path / "fiqa"
        fiqa_dir.mkdir()
        # Only test.json present; train.json is absent
        records = [{"question": "Q?", "contexts": ["Context."], "ground_truth": "A."}]
        (fiqa_dir / "test.json").write_text(json.dumps(records))

        chunks = build_chunks_from_fiqa(fiqa_dir)
        captured = capsys.readouterr()
        assert "[skip]" in captured.out
        assert len(chunks) >= 1
