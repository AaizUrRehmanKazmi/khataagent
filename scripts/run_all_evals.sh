#!/usr/bin/env bash
# Re-runs the evaluations behind every number in the report and rebuilds
# results/RESULTS.md.
#
#   bash scripts/run_all_evals.sh              # offline parts: tests, tool path, retrieval
#   bash scripts/run_all_evals.sh --with-llm   # also the chat runs on Ollama (hours on a CPU)
#
# The offline part needs the two embedding models (downloaded on first run). The LLM
# part needs Ollama with qwen2.5:3b and llama3.2:3b pulled.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=. PYTHONIOENCODING=utf-8

echo "== unit and functional tests"
python -m pytest -q

echo "== A3 balance benchmark, deterministic tool path (100% by construction)"
python -m eval.balance_benchmark --score results/balance_queries.json --mode tools

echo "== retrieval v2, dev and held-out test"
python -m eval.retrieval_benchmark_v2 --split dev --out results/retrieval_v2_dev.json
python -m eval.retrieval_benchmark_v2 --split test --out results/retrieval_v2_test.json

if [[ "${1:-}" == "--with-llm" ]]; then
  export KHATA_LLM_PROVIDER=ollama KHATA_LLM_LOG=logs/run_all_evals.jsonl
  Q=data/chat_eval/chat_queries_v2.json
  echo "== chat agent, held-out test, qwen2.5:3b"
  KHATA_LOCAL_MODEL=qwen2.5:3b python -m eval.chat_benchmark --score $Q --split test --mode agent \
    --out results/chat_v2_test_agent_qwen2.5-3b.json
  echo "== chat agent, held-out test, llama3.2:3b"
  KHATA_LOCAL_MODEL=llama3.2:3b python -m eval.chat_benchmark --score $Q --split test --mode agent \
    --out results/chat_v2_test_agent_llama3.2-3b.json
  echo "== LLM-only baseline, held-out test numeric questions"
  KHATA_LOCAL_MODEL=qwen2.5:3b python -m eval.chat_benchmark --score $Q --split test --mode llm_only \
    --out results/chat_v2_test_llm_only_qwen2.5-3b.json
  echo "== chat safety suite"
  KHATA_LOCAL_MODEL=qwen2.5:3b python -m eval.chat_safety --out results/chat_safety_qwen2.5-3b.json
fi

echo "== results tables"
python scripts/results_table.py > /dev/null
echo "wrote results/RESULTS.md"
