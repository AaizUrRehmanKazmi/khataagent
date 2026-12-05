# A3 feedback and our response

Status: **A3 has not been evaluated yet; it is marked together with A4.** No feedback exists to answer, so the
"Feedback received" column is empty on purpose. When the marks and comments arrive, paste each comment into its
row and fill the last two columns. Nothing in this file is a comment from an evaluator.

The second part is our own check of the A3 proposal against the rubric, using what the A4 evaluation found.

## 1. Feedback received on the A3 proposal (Stage B, 40 marks)

| Checkpoint | Marks | Feedback received | Owner | What we changed | Where |
|---|---|---|---|---|---|
| B1 Problem and motivation | 4 | pending | Aaiz (proposed) | | |
| B2 Features and workflow | 4 | pending | Aaiz (proposed) | | |
| B3 Architecture and components | 6 | pending | Abdullah Rasheed (proposed) | | |
| B4 Generative AI techniques | 6 | pending | Aaiz (proposed) | | |
| B5 Technical alternatives | 4 | pending | Aaiz (proposed) | | |
| B6 Data and evaluation plan | 4 | pending | Abdullah Rasheed (proposed) | | |
| B7 Deployment plan | 2 | pending | Muhammad Abdullah (proposed) | | |
| B8 Funding and business | 4 | pending | Muhammad Abdullah (proposed) | | |
| B9 Risks, responsible AI, work plan | 2 | pending | All (proposed) | | |
| B10 Track-specific plan (Pure Product) | 4 | pending | Aaiz (proposed) | | |

## 2. Where A4 results differ from what the proposal assumed (our own check)

| Proposal item | What A4 measured | Action |
|---|---|---|
| B4/B5: vision model vs OCR+LLM vs OCR+rules compared on extraction | On 77 held-out CORD receipts OCR+rules (27.1%) and OCR+LLM (25.2%) are tied; the vision model row is not yet measured | Table in `docs/evaluation_report.md` section 4.2 and the paper; VLM run pending |
| B3/B9: deterministic checks catch extraction errors | Catch all 50 injected inconsistencies, but flag only 36% of real OCR+LLM errors | Stated as a limitation; OCR-text grounding check (92% on the OCR path) measured offline, not yet in ingestion |
| B9: prompt injection safeguard | 10 injection images through extraction wrote no payment | `eval/injection_images.py`, `results/injection_images_ocr_rules.json` |
| B10: latency and cost targets | 3B models on CPU take 22 to 36 s per receipt | `docs/evaluation_report.md` performance rows |
| Scope: Anthropic API replaced by local Ollama models | Section 3 below | Section 3 below |

## 3. Scope change (rubric B3): Anthropic API to local Ollama models

- **A3 proposal:** hosted Claude models through the Anthropic API.
- **Now:** local models through Ollama: `qwen2.5:3b` (chat, extraction text, reminders) and `qwen2.5vl:3b` (vision extraction). Embeddings are unchanged.
- **Why:** no API key or per-token cost to protect or pay for; every result can be re-run by an examiner from the repo.
- **What it costs us (measured):** small models are weaker and slower. Extraction on CPU takes 22 to 36 s per receipt, the 3B model answered only 1 of 67 numeric balance questions without tools, and extraction accuracy on CORD is about 25%. This is why money is calculated by code.
- **Effect on hosting:** the public link needs a host that can run a 3B model (see `A4_WORK_SPLIT.md` section 5).
- **Supervisor agreement:** approved by the supervisor, who replied "Allowed" to the request to move from the Anthropic API to local Ollama models (recorded 5 Dec 2026). [Add the supervisor's name, and the message or screenshot as evidence.]
- **Paper:** to be stated in the deployment and limitations text. Owner: Aaiz for the paper text, Muhammad Abdullah for hosting.

## 4. Open items

- Fill section 1 when A3 and A4 are marked.
- Replace the pending VLM and OCR+LLM robustness numbers once the runs are done.
