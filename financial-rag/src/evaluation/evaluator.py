"""
src/evaluation/evaluator.py
---------------------------
RAGAS-based evaluation for the financial RAG pipeline.

Metrics computed:
  • faithfulness        — is the answer grounded in the retrieved context?
  • answer_correctness  — does the answer match the ground truth?

Usage:
    # From the command line (Week 1 baseline):
    python src/evaluation/evaluator.py --methods baseline --samples 10

    # From Python:
    from src.evaluation.evaluator import load_eval_dataset, run_evaluation
    records = load_eval_dataset(max_samples=10)
    results = run_evaluation(records, methods=["baseline"])
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv

load_dotenv()


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class EvalRecord:
    question: str
    contexts: List[str]       # ideal source passages (from FiQA ground truth)
    ground_truth: str


@dataclass
class BenchmarkRow:
    method: str               # e.g. "baseline" or "rag"
    faithfulness: float
    answer_correctness: float


# ---------------------------------------------------------------------------
# Dataset loader
# ---------------------------------------------------------------------------

def load_eval_dataset(
    source: str = "fiqa",
    split: str = "test",
    max_samples: Optional[int] = None,
) -> List[EvalRecord]:
    """
    Load the evaluation dataset from data/raw/<source>/<split>.json.

    Returns a list of EvalRecord objects ready for RAGAS.
    """
    path = Path("data/raw") / source / f"{split}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}.\n"
            "Run `python scripts/download_data.py --source fiqa` first."
        )

    records = json.loads(path.read_text())

    if max_samples is not None:
        records = records[:max_samples]

    return [
        EvalRecord(
            question=r["question"],
            contexts=r.get("contexts", []),
            ground_truth=r.get("ground_truth", ""),
        )
        for r in records
    ]


# ---------------------------------------------------------------------------
# Answer generation helpers
# ---------------------------------------------------------------------------

def _baseline_answers(records: List[EvalRecord]) -> List[str]:
    """Generate answers using the LLM with no context (baseline mode)."""
    from src.generation.generator import LLMGenerator

    gen = LLMGenerator()
    answers = []
    for i, rec in enumerate(records):
        print(f"  Baseline [{i+1}/{len(records)}]: {rec.question[:60]}…")
        result = gen.generate_baseline(rec.question)
        answers.append(result.answer)
    return answers


def _rag_answers(records: List[EvalRecord]) -> tuple[List[str], List[List[str]]]:
    """Generate RAG answers using retrieved contexts (for Week 2+)."""
    from src.generation.generator import LLMGenerator
    from src.retrieval.retriever import FAISSRetriever

    gen = LLMGenerator()
    retriever = FAISSRetriever("fiqa")
    answers: List[str] = []
    retrieved_contexts: List[List[str]] = []

    for i, rec in enumerate(records):
        print(f"  RAG [{i+1}/{len(records)}]: {rec.question[:60]}…")
        chunks = retriever.retrieve(rec.question, k=3)
        ctxs = [c.text for c in chunks]
        result = gen.generate(rec.question, ctxs)
        answers.append(result.answer)
        retrieved_contexts.append(ctxs)

    return answers, retrieved_contexts


# ---------------------------------------------------------------------------
# RAGAS evaluation
# ---------------------------------------------------------------------------

def _run_ragas(
    questions: List[str],
    answers: List[str],
    contexts: List[List[str]],
    ground_truths: List[str],
) -> dict:
    """Run RAGAS and return a dict of metric -> float."""
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import answer_correctness, faithfulness

    dataset = Dataset.from_dict(
        {
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": ground_truths,
        }
    )

    result = evaluate(dataset, metrics=[faithfulness, answer_correctness])
    return dict(result)


# ---------------------------------------------------------------------------
# Main evaluation runner
# ---------------------------------------------------------------------------

def run_evaluation(
    records: List[EvalRecord],
    methods: Optional[List[str]] = None,
) -> List[BenchmarkRow]:
    """
    Run evaluation for one or more methods and return BenchmarkRow objects.

    Args:
        records:  Eval records from load_eval_dataset().
        methods:  List of methods to run, e.g. ["baseline", "rag"].
                  Defaults to ["baseline"].
    """
    if methods is None:
        methods = ["baseline"]

    questions = [r.question for r in records]
    ground_truths = [r.ground_truth for r in records]
    rows: List[BenchmarkRow] = []

    for method in methods:
        print(f"\n── Evaluating: {method} ({len(records)} samples) ──")

        if method == "baseline":
            answers = _baseline_answers(records)
            # For baseline, use the *ideal* contexts from the dataset so RAGAS
            # can compute faithfulness (it will be low because the LLM never saw them).
            contexts = [r.contexts for r in records]
        elif method == "rag":
            answers, contexts = _rag_answers(records)
        else:
            raise ValueError(f"Unknown method: {method}")

        print(f"\n  Running RAGAS metrics …")
        scores = _run_ragas(questions, answers, contexts, ground_truths)

        row = BenchmarkRow(
            method=method,
            faithfulness=round(scores.get("faithfulness", 0.0), 3),
            answer_correctness=round(scores.get("answer_correctness", 0.0), 3),
        )
        rows.append(row)

    return rows


def _print_and_save_results(rows: List[BenchmarkRow]) -> None:
    """Pretty-print results and save to results/benchmark_table.csv."""
    import csv

    print("\n" + "=" * 44)
    print("BENCHMARK RESULTS")
    print("=" * 44)
    header = f"{'method':<20} {'faithfulness':>12} {'answer_correctness':>18}"
    print(header)
    print("-" * 44)
    for row in rows:
        print(f"{row.method:<20} {row.faithfulness:>12.3f} {row.answer_correctness:>18.3f}")
    print("=" * 44 + "\n")

    Path("results").mkdir(exist_ok=True)
    out_path = Path("results/benchmark_table.csv")
    existing_rows: List[dict] = []

    if out_path.exists():
        with open(out_path, newline="") as f:
            existing_rows = list(csv.DictReader(f))

    # Upsert by method
    existing_methods = {r["method"] for r in existing_rows}
    for row in rows:
        d = {
            "method": row.method,
            "faithfulness": row.faithfulness,
            "answer_correctness": row.answer_correctness,
        }
        if row.method in existing_methods:
            for r in existing_rows:
                if r["method"] == row.method:
                    r.update(d)
        else:
            existing_rows.append(d)

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "faithfulness", "answer_correctness"])
        writer.writeheader()
        writer.writerows(existing_rows)

    print(f"Results saved → {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RAGAS evaluation.")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["baseline"],
        help="Methods to evaluate: baseline, rag (default: baseline)",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=10,
        help="Number of eval samples to use (default: 10)",
    )
    args = parser.parse_args()

    records = load_eval_dataset(max_samples=args.samples)
    rows = run_evaluation(records, methods=args.methods)
    _print_and_save_results(rows)
