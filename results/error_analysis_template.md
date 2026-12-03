# Error Analysis (Rubric D4) — CORD v2 Extraction (`ocr_rules`)

> Generated from `results/extraction_cord_rules.json` (60 CORD v2 test receipts, `eval/run_extraction.py`).
> Overall `ocr_rules` metrics: `schema_valid_rate = 1.0`, `macro_field_accuracy = 0.094`, `line_item_f1 = 0.0`, `latency_p50_s = 0.308s`, `cost_per_invoice_usd = $0.00`.

## Summary by Cause

| Cause Category | Count (of 60) | Example IDs | Primary Fix |
| --- | --- | --- | --- |
| Missing/unmatched `supplier` | 60 | `cord_test_0000`, `cord_test_0001` | Use `ocr_llm` / `vlm` for noisy receipt headers |
| Missing `customer` | 60 | `cord_test_0000`, `cord_test_0001` | Default POS receipts to Walk-in Customer or use LLM |
| Missing `invoice_no` | 60 | `cord_test_0000`, `cord_test_0001` | Expand regex for receipt/order numbers |
| Fallback `issue_date` (`1970-01-01`) | 60 | `cord_test_0000`, `cord_test_0001` | Parse Indonesian/POS date formats or use LLM |
| Missing `due_date` (`None`) | 60 | `cord_test_0000`, `cord_test_0001` | POS receipts lack due dates; default to `issue_date` |
| Wrong `total` / `subtotal` / `tax` | 57 / 54 / 24 | `cord_test_0000` | Handle IDR thousands separators (`60,000` vs `60.00`) and use `ocr_llm` |

## Failure Log (12 Real Cases)

| # | Stage | Input / Case ID | Observed Output | Expected Output | Root Cause | Fix Applied |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Extraction (`ocr_rules`) | `cord_test_0000` | `supplier = "901016 -ticket cp"` | `"cord merchant"` | Regex picked first noisy OCR line | Use `ocr_llm` / `vlm` for header parsing |
| 2 | Extraction (`ocr_rules`) | `cord_test_0000` | `customer = ""` | `"walk-in customer"` | POS receipts have no customer field | Default POS receipts or use LLM |
| 3 | Extraction (`ocr_rules`) | `cord_test_0000` | `invoice_no = ""` | `"cord_test_0000"` | Receipt lacks `Invoice #` prefix | Expand regex / fallback to stem |
| 4 | Extraction (`ocr_rules`) | `cord_test_0000` | `issue_date = "1970-01-01"` | `"2026-01-01"` | Date regex missed receipt format | Add `DD/MM/YY` & `DD-MMM-YY` patterns |
| 5 | Extraction (`ocr_rules`) | `cord_test_0000` | `due_date = None` | `"2026-01-31"` | Cash receipts have no due date | Default `due_date = issue_date` for POS |
| 6 | Extraction (`ocr_rules`) | `cord_test_0000` | `subtotal = 0.00` | `60.00` | Regex missed `Subtotal` without colon | Relax whitespace/colon regex |
| 7 | Extraction (`ocr_rules`) | `cord_test_0000` | `total = 0.00` | `60.00` | `Total` keyword missed or OCR garbled | Use `ocr_llm` / `vlm` |
| 8 | Extraction (`ocr_rules`) | `cord_test_0001` | `supplier = ""` | `"cord merchant"` | Top line OCR empty/garbled | Pre-process image / use `ocr_llm` |
| 9 | Extraction (`ocr_rules`) | `cord_test_0001` | `customer = ""` | `"walk-in customer"` | POS receipts have no customer field | Default POS receipts or use LLM |
| 10 | Extraction (`ocr_rules`) | `cord_test_0001` | `invoice_no = ""` | `"cord_test_0001"` | Receipt lacks `Invoice #` prefix | Expand regex / fallback to stem |
| 11 | Extraction (`ocr_rules`) | `cord_test_0001` | `issue_date = "1970-01-01"` | `"2026-01-01"` | Date regex missed receipt format | Add `DD/MM/YY` & `DD-MMM-YY` patterns |
| 12 | Extraction (`ocr_rules`) | `cord_test_0001` | `due_date = None` | `"2026-01-31"` | Cash receipts have no due date | Default `due_date = issue_date` for POS |
