.PHONY: setup test download ingest baseline eval clean

# ── Environment ──────────────────────────────────────────────────────────────
setup:
	python -m venv venv
	. venv/bin/activate && pip install -r requirements.txt
	cp -n .env.example .env || true
	@echo "✓ Setup complete. Activate with: source venv/bin/activate"

# ── Tests (no API key needed — uses mocks) ───────────────────────────────────
test:
	pytest tests/ -v

# ── Week 1 pipeline ───────────────────────────────────────────────────────────
download:
	python scripts/download_data.py --source fiqa

ingest:
	python src/ingestion/ingest.py --source fiqa

baseline:
	python -c "\
import json, os; \
from src.generation.generator import LLMGenerator; \
from src.evaluation.evaluator import load_eval_dataset; \
gen = LLMGenerator(); records = load_eval_dataset(max_samples=10); \
results = [{'question': r.question, 'answer': gen.generate_baseline(r.question).answer, 'ground_truth': r.ground_truth} for r in records]; \
os.makedirs('results', exist_ok=True); \
json.dump(results, open('results/baseline_sample.json','w'), indent=2); \
print('Saved results/baseline_sample.json')"

eval-baseline:
	python src/evaluation/evaluator.py --methods baseline --samples 10

# ── Housekeeping ──────────────────────────────────────────────────────────────
clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
