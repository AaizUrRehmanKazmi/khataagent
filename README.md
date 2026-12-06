# KhataAgent

**AI invoice capture, ledger and payment reminders for small retailers.**

KhataAgent turns phone photos of shop invoices into a validated credit ledger (*khata*), answers balance questions in plain language, and drafts payment reminders that are checked against the ledger before anything is sent. Generative AI reads, chooses and phrases; deterministic code owns every number.

> AI-4009 Generative AI, FAST-NUCES · Assignment 3 · **Pure Product** track

---

## Contents

- [Why KhataAgent](#why-khataagent)
- [Features](#features)
- [Architecture](#architecture)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [Product documentation](#product-documentation)
- [Evaluation](#evaluation)
- [Project structure](#project-structure)
- [Testing](#testing)
- [Data and labelling](#data-and-labelling)
- [Status and roadmap](#status-and-roadmap)
- [Known limitations](#known-limitations)
- [Team](#team)

---

## Why KhataAgent

Small retailers and wholesalers sell on credit and keep the record in a paper register or as photos of bills. Totals are copied and added by hand, overdue customers are chased from memory, and "how much does Ali Traders owe me?" means flipping through pages. Digital khata apps still need every entry typed in, and general chat assistants can invent amounts.

KhataAgent's core design rule:

| Generative AI may | Only code may |
| --- | --- |
| Read an invoice image into a fixed schema | Check line amounts, subtotal, tax, total and dates |
| Choose which ledger tool answers a question | Compute balances, ageing buckets and overdue totals |
| Rank invoices for a vague description | Decide which reminder is due and at what level |
| Draft the wording of a reminder | Verify the draft's amount and invoice number, and send it only after approval |

## Features

| | Feature | Status |
| --- | --- | --- |
| F1 | Upload an invoice photo (PNG, JPG, WEBP, up to 10 MB) and choose the extraction system | Done |
| F2 | Extract supplier, customer, dates, line items, tax and total into a Pydantic schema, with one retry that feeds the validation error back | Done |
| F3 | Deterministic validation; failures go to a review queue showing the broken rule, and corrections are re-validated | Done |
| F4 | Ledger with customer-name resolution, duplicate blocking, payments and ageing buckets (current, 1–30, 31–60, 61–90, 90+) | Done |
| F5 | Chat assistant that answers balance and overdue questions through tool calling and quotes exact figures | Done |
| F6 | Semantic invoice search (BM25 or dense embeddings) for vague lookups | Done |
| F7 | Reminder agent: three tone levels, 7-day gap, LLM draft with a code guardrail, dry-run / approval / send modes, Gmail delivery | Done; live Gmail send under test |
| F8 | Pipeline statistics: auto-accept rate and latency | Done |
| X1–X4 | Telegram bot, Google Sheets sync, Gmail inbox ingestion, PDF upload and CSV export | Planned |

## Architecture

```mermaid
flowchart LR
    U([Shop owner]) --> D[Web dashboard<br/>HTML/JS]
    D --> API[FastAPI backend]

    subgraph Pipeline
        API --> ING[Ingestion service]
        ING --> EXT[Extractor<br/>VLM · OCR+LLM · OCR+rules]
        ING --> VAL[Validators<br/>no LLM]
    end

    subgraph Agents
        API --> CHAT[Chat agent<br/>tool calling]
        API --> REM[Reminder agent<br/>rules · draft · guardrail]
    end

    ING --> DB[(SQL ledger)]
    CHAT --> DB
    CHAT --> IDX[Retrieval index<br/>BM25 / dense]
    REM --> DB
    REM --> GM[Gmail SMTP]

    EXT -.-> LLM[LLM provider<br/>Anthropic API or local Qwen via Ollama]
    CHAT -.-> LLM
    REM -.-> LLM
    EXT -.-> OCR[Tesseract OCR]
    IDX -.-> EMB[BGE / E5 embeddings]
```

**Ingestion:** image → extraction → validation in code → auto-commit to the ledger, or the review queue for a human to correct.
**Questions:** question → the LLM picks a tool → code runs a parameterised query → the LLM phrases the exact result.
**Reminders:** daily job → rules choose who and which level → LLM drafts → guardrail checks amount, invoice number and links → owner approves → Gmail.

The LLM backend is pluggable: the Anthropic API, or a local open-source model (Qwen 2.5 through Ollama) behind the same interface (`app/llm_local.py`), so the whole product also runs offline without an API key.

## Quick start

**Requirements:** Python 3.11+, and either an Anthropic API key or [Ollama](https://ollama.com). Tesseract is only needed for the OCR baselines.

```bash
git clone https://github.com/AaizUrRehmanKazmi/khataagent.git
cd khataagent
pip install -r requirements.txt
python -m pytest -q                       # all tests run offline
```

Choose an LLM backend:

```bash
# Option A: Anthropic API
export ANTHROPIC_API_KEY=...

# Option B: local open-source model, no key needed
ollama pull qwen2.5:3b
export KHATA_LLM_PROVIDER=ollama KHATA_LOCAL_MODEL=qwen2.5:3b
```

Run the app:

```bash
uvicorn app.api:app --reload
# dashboard: http://127.0.0.1:8000/     API docs: http://127.0.0.1:8000/docs
```

### Local Docker deployment

With Docker Desktop running Linux containers, start the app and Ollama from the repository root:

```bash
docker compose up --build --wait
docker compose ps
docker compose exec ollama ollama list
```

The first run builds the app image with `BAAI/bge-small-en-v1.5` cached and downloads `qwen2.5:3b` and `qwen2.5vl:3b` into the Ollama volume. Compose waits for both models before starting KhataAgent. The SQLite database is created at `data/khata.db` and stays on the host. To reuse the database from the previous setup, stop Compose and copy the old `khata.db` into `data/` before restarting, provided `data/khata.db` does not already exist.

Open the [dashboard](http://127.0.0.1:8000/) and check [pipeline stats](http://127.0.0.1:8000/stats). `docker compose ps` should show both KhataAgent and Ollama as healthy. To stop the stack, run `docker compose down`.

**Previous app-only deployment:** Verified locally with Docker Compose on 28 November 2026. The image built successfully, Compose reported the container as `healthy`, and `/stats` returned JSON with zero extraction runs on the fresh ledger. The dashboard loaded at `http://127.0.0.1:8000/` and its Stats tab displayed the pipeline metrics. Render required sign-in, so there is no public demo URL.

Preview reminders without sending anything:

```bash
python scripts/run_reminders.py --mode dry_run
```

Before a real send, set a customer's email with `PUT /customers/{id}/email`, use `approval` mode first, and send only to addresses you own while testing.

## Product documentation

- [Product requirements](docs/PRD.md)
- [API reference](docs/API.md) and [OpenAPI schema](docs/openapi.json)
- [User guide](docs/user_guide.md)
- [Deployment runbook](docs/deployment_runbook.md)

## Configuration

All settings are environment variables.

| Variable | Default | Purpose |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | — | Key for the Anthropic API backend |
| `KHATA_MODEL` | `claude-sonnet-5-5` | Anthropic model for extraction and reminder drafts |
| `KHATA_LLM_PROVIDER` | `anthropic` | `ollama` switches the chat agent and benchmarks to a local model |
| `KHATA_LOCAL_MODEL` | `qwen2.5:3b` | Ollama model to use (must support tool calling) |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Ollama server address |
| `KHATA_RETRIEVER` | `bm25` | `dense` uses embeddings for `search_invoices` |
| `KHATA_EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | Sentence-transformers model for dense search |
| `KHATA_DB` | `khata.db` | SQLite database path |
| `KHATA_UPLOADS` | `uploads` | Folder for uploaded invoice images |
| `GMAIL_USER`, `GMAIL_APP_PASSWORD` | — | Gmail account and app password for sending reminders |

## Evaluation

Every AI component is measured against a baseline. Scripts write their full output to `results/`, and numbers below are copied from those files.

### Chat agent: tool calling vs LLM-only

60 balance and overdue questions over a seeded ledger of 56 invoices for 10 customers. The **agent** picks a tool, code runs it and the model phrases the result; the **LLM-only** baseline receives the entire ledger as text and must work the answer out itself. Same local model (Qwen 2.5 3B, temperature 0) for both.

| Metric | Agent (tool calling) | LLM-only |
| --- | --- | --- |
| Exact answer, first 30 questions (same questions for both) | **19/30 (63%)** | **0/30 (0%)** |
| Exact answer, all 60 questions | 38/60 (63%) | not run (time) |
| Correct tool selected | 41/60 (68%) | n/a |
| Exact answer when the right tool was chosen | 37/41 (90%) | n/a |
| Size of a wrong answer | mostly a wrong tool, or a misquoted figure | median 62% off the true amount |
| Latency p50 / p95 (laptop CPU) | 30 s / 141 s | 2.8 s / 3.7 s |

Full per-question output: `results/balance_agent_qwen2.5-3b.json`, `results/balance_llm_only_qwen2.5-3b.json`.

- **The LLM-only baseline never produced a correct figure.** Reading 56 invoices as text and summing them is beyond the model; its answers were typically off by more than half. This is the result behind the design rule that code owns every number.
- **The agent's errors come from tool choice, not arithmetic.** In 19 of 60 questions the 3B model called `list_overdue` or `search_invoices` for a single customer's balance instead of `get_balance`. When it chose the right tool, 90% of answers were exact; the rest were misquoted figures (e.g. `128325.00` written as `1,283,250.00`).
- **Planned fixes:** sharper tool descriptions validated on a separate dev question set (not tuned on these 60), a larger local model (Qwen 2.5 7B) or an API model, and a code check that the figure in the reply matches the tool result.
- The agent is slower because it makes two model calls and the 3B model sometimes lists every invoice; the LLM-only answer is a single short number.

### Retrieval for `search_invoices`

64 labelled queries over 150 synthetic invoices (15 lexical, 19 partial, 30 semantic, such as "concrete binder" for a cement invoice). Full output: `results/retrieval_bge_small.json`, `results/retrieval_e5_small.json`.

| System | MRR (95% CI) | Recall@5 | nDCG@10 | MRR on semantic queries |
| --- | --- | --- | --- | --- |
| Keyword (baseline) | 0.558 (0.46–0.67) | 0.480 | 0.533 | 0.291 |
| BM25 | 0.598 (0.49–0.70) | 0.491 | 0.559 | 0.223 |
| Char 3-gram TF-IDF | 0.572 (0.47–0.68) | 0.388 | 0.502 | 0.171 |
| Dense, BGE-small | 0.838 (0.77–0.91) | 0.808 | 0.798 | 0.701 |
| **Dense, E5-small** | **0.850 (0.78–0.92)** | **0.817** | **0.830** | **0.751** |
| Hybrid BM25 + BGE (RRF) | 0.756 (0.67–0.84) | 0.707 | 0.741 | 0.541 |

- Dense retrieval clearly beats every lexical method; the confidence intervals do not overlap. BGE and E5 are statistically tied (E5 was run without its "query:"/"passage:" prefixes).
- Equal-weight fusion hurts, because BM25 fails on the semantic half of the queries.
- The corpus is synthetic with a small vocabulary; these numbers validate the harness and the method ranking, and will be re-run on real invoices.

### Invoice extraction

Three systems behind one interface (`app/extractor.py`): a vision-language model, OCR + LLM, and OCR + rules. `eval/run_extraction.py` reports field-level accuracy, line-item F1, schema-valid rate before and after retry, p50/p95 latency and cost per invoice. Results will be added once the labelled test set is frozen.

### Reproduce

```bash
python -m eval.balance_benchmark --score results/balance_queries.json --mode tools
python -m eval.balance_benchmark --score results/balance_queries.json --mode agent    --out results/balance_agent.json
python -m eval.balance_benchmark --score results/balance_queries.json --mode llm_only --limit 30 --out results/balance_llm_only.json
python -m eval.retrieval_benchmark --dense BAAI/bge-small-en-v1.5
python -m eval.run_extraction --images data/images --labels data/test/labels
```

## Project structure

```
app/
  api.py             FastAPI gateway and dashboard route
  extractor.py       VLM, OCR+LLM and OCR+rules extraction with retry
  validators.py      deterministic invoice checks (no LLM)
  service.py         ingestion: commit or review queue, run logging
  ledger.py          SQLite ledger, customer resolution, ageing, payments
  tools.py           chat tools and the agent loop
  retrieval.py       keyword, BM25, TF-IDF, dense and hybrid search
  reminders.py       reminder rules, LLM drafting, guardrail, Gmail sender
  llm_local.py       Ollama backend with the Anthropic client interface
  schemas.py         Pydantic extraction schema
  static/index.html  dashboard (plain HTML/JS)
eval/
  balance_benchmark.py    tools / agent / LLM-only benchmark
  retrieval_benchmark.py  Recall@K, MRR, nDCG with bootstrap CIs
  run_extraction.py, metrics.py
  label_tool.py, split.py, agreement.py   labelling, dev/test split, agreement
scripts/run_reminders.py  scheduler entry point (cron, Celery beat or n8n)
tests/                    offline test suite with fake LLM clients
results/                  benchmark outputs
proposal/                 proposal sections
```

## Testing

```bash
python -m pytest -q
```

75 tests cover validation, the ledger, the API, the review queue, reminders and their guardrail, retrieval, labelling tools, the chat agent loop, the Ollama adapter and safety cases such as injected reminder content and unconfirmed payments. They use fake model clients and temporary databases, so they need no key and no network.

## Data and labelling

1. **Anonymize first.** Blur names, tax IDs, phone numbers and bank details before an image enters the repo. Originals stay out of git.
2. Put images in `data/images/` with unique names. Names decide the dev/test split (`eval/split.py`, about 20% dev), so never rename after labelling.
3. Label with `python -m eval.label_tool --images data/images --data data --annotator <name>` and open http://127.0.0.1:8100. Use a blank form for the test set and enter values exactly as printed.
4. A second annotator labels 15–20 of the same invoices into `data_b`; `python -m eval.agreement --a data --b data_b` reports agreement.
5. Tune prompts only on `data/dev`. Run the test set once prompts are frozen, and do not edit test labels after seeing system errors.

## Status and roadmap

**Assignment 3 (now):** all core features run end to end; chat and retrieval are evaluated against baselines; the extraction harness is ready.

**Next:**
- Collect and label 70–80 anonymized real invoices; report extraction results
- Rebuild the retrieval queries from real invoices
- Reminder test set (50+ cases) and a human rating of LLM drafts
- Telegram bot and Google Sheets sync
- Public deployment with authentication; PostgreSQL + pgvector

## Known limitations

- The API has **no authentication** yet; do not expose it publicly with real customer data.
- Chat and retrieval benchmarks use synthetic ledgers and invoices.
- The `tools` mode of the balance benchmark scores 100% by construction (gold answers come from the same ledger code); the `agent` and `llm_only` modes are the meaningful comparison.
- Token prices in `eval/metrics.py` are placeholders until set to the provider's current prices.
- The customer-name matching threshold (0.82) is untuned.

## Team

| Member | Area |
| --- | --- |
| Aaiz Ur Rehman Kazmi | Extraction, validation and evaluation |
| Abdullah Rasheed | Chat agent, retrieval and local LLM backend |
| Muhammad Abdullah | Reminders, integrations and deployment |
