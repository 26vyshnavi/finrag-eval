"""
scripts/download_data.py
------------------------
Download the FiQA dataset from HuggingFace and save train/test splits
to data/raw/fiqa/ as JSON files.

Usage:
    python scripts/download_data.py --source fiqa

What gets saved:
    data/raw/fiqa/train.json   — training split (~950 records)
    data/raw/fiqa/test.json    — test split    (~648 records)

Each record has the shape:
    {
        "question":    "...",
        "contexts":    ["passage1", "passage2", ...],
        "ground_truth": "..."
    }
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def download_fiqa(out_dir: Path) -> None:
    """Download explodinggradients/fiqa (ragas_eval config) from HuggingFace."""
    from datasets import load_dataset

    print("Downloading FiQA dataset from HuggingFace …")
    dataset = load_dataset("explodinggradients/fiqa", "ragas_eval")

    out_dir.mkdir(parents=True, exist_ok=True)

    for split_name, split_data in dataset.items():
        records = []
        for row in split_data:
            records.append(
                {
                    "question": row["question"],
                    "contexts": row["contexts"],
                    "ground_truth": row["ground_truth"],
                }
            )

        out_path = out_dir / f"{split_name}.json"
        out_path.write_text(json.dumps(records, indent=2))
        print(f"  Saved {len(records):>5} records → {out_path}")

    print("\nDownload complete ✓")
    print(f"Inspect with:\n  python -c \""
          f"import json; r=json.load(open('{out_dir}/test.json')); "
          f"print(len(r), 'records'); print(r[0]['question'])\"")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download evaluation datasets.")
    parser.add_argument(
        "--source",
        default="fiqa",
        choices=["fiqa"],
        help="Dataset to download (default: fiqa)",
    )
    args = parser.parse_args()

    if args.source == "fiqa":
        download_fiqa(Path("data/raw/fiqa"))
    else:
        raise ValueError(f"Unknown source: {args.source}")


if __name__ == "__main__":
    main()
