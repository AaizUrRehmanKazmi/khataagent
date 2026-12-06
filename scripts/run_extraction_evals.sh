#!/usr/bin/env bash
# Rebuilds every extraction result in results/ from the committed code and data.
# The model runs need Ollama (qwen2.5:3b, qwen2.5vl:3b) and take hours on CPU; the rest is quick.
# Note: OCR output depends on the Tesseract build, so a re-run can differ by a point or two from the committed files.
# Usage: bash scripts/run_extraction_evals.sh [quick|models]   (default: quick)
set -euo pipefail
cd "$(dirname "$0")/.."
IMG=data/cord/images; LAB=data/cord/labels; META=data/cord/meta
export KHATA_LLM_PROVIDER=ollama

# quick: no model calls
python -m eval.run_extraction --images $IMG --labels $LAB --meta $META --systems ocr_rules \
  --preds-dir results/preds --out results/extraction_cord_rules_v1.json
python -m eval.injected_errors --out results/injected_errors.json
python -m eval.noisy_images --images $IMG --labels $LAB --meta $META --split test --limit 25 \
  --systems ocr_rules --out results/noisy_cord_ocr_rules.json
python -m eval.injection_images --systems ocr_rules --out results/injection_images_ocr_rules.json

if [ "${1:-quick}" = "models" ]; then
  # about 36 s per receipt (ocr_llm) and 137 s per receipt (vlm) on CPU
  KHATA_EVAL_FILL_ABSENT=1 python -u -m eval.run_extraction --images $IMG --labels $LAB --meta $META \
    --systems ocr_llm --preds-dir results/preds --out results/extraction_cord_ocr_llm.json
  KHATA_EVAL_FILL_ABSENT=1 python -u -m eval.run_extraction --images $IMG --labels $LAB --meta $META \
    --systems vlm --split test --preds-dir results/preds --out results/extraction_cord_vlm.json
  python -m eval.validation_catch --preds results/preds/ocr_llm --labels $LAB --meta $META \
    --out results/validation_catch_ocr_llm.json
  python -m eval.grounding_check --preds results/preds/ocr_llm --images $IMG --labels $LAB --meta $META \
    --out results/grounding_check_ocr_llm.json
  python -u -m eval.injection_images --systems ocr_llm vlm --out results/injection_images_models.json
fi

# from the results files, no model calls
python -m eval.extraction_ci --out results/extraction_ci_test.json
python -m eval.extraction_error_report --results results/extraction_cord_ocr_llm.json --system ocr_llm \
  --meta $META --out results/error_analysis_extraction.md
python -m eval.extraction_error_report --results results/extraction_cord_vlm.json --system vlm \
  --meta $META --out results/error_analysis_extraction_vlm.md
