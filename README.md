# KhataAgent

**AI invoice capture, ledger and payment reminders for small retailers.**

KhataAgent turns phone photos of shop invoices into a validated credit ledger (*khata*), answers balance questions in plain language, and drafts payment reminders that are checked against the ledger before anything is sent. Generative AI reads, chooses and phrases; deterministic code owns every number.

> AI-4009 Generative AI, FAST-NUCES · Assignment 4 · **Pure Product** track

**Current status (6 Dec 2026):**
- All core features (F1–F8) run end to end with local models in Ollama.
- Every AI component is evaluated on a held-out test set against alternatives (see [Evaluation](#evaluation)).
- CI runs the tests, the Docker build and secret scanning on every push.
- Public deployment: a run through a public HTTPS link was measured on 6 Dec (report section 5). The link for the evaluation period is still being set up, and this README will be updated with it.

---

## Contents

- [Why KhataAgent](#why-khataagent)
- [Features](#features)
- [Architecture](#architecture)
- [Quick start](#quick-start)
- [Deployment](#deployment)
- [Configuration](#configuration)
- [Documentation](#documentation)
- [Evaluation](#evaluation)
- [Project structure](#project-structure)
- [Testing and CI](#testing-and-ci)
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
| F5 | Chat assistant that answers balance and overdue questions through tool calling and quotes exact figures; payments proposed in chat need the owner's confirmation | Done |
| F6 | Semantic invoice search (dense embeddings, BM25 fallback) for vague lookups, including Roman Urdu | Done |
| F7 | Reminder agent: three tone levels, 7-day gap, LLM draft with a code guardrail, dry-run / approval / send modes, Gmail delivery | Done; one approved reminder delivered through Gmail |
| F8 | Pipeline and model-call statistics: auto-accept rate, latency, cost and errors | Done |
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

    ING --> DB[(SQLite ledger)]
    CHAT --> DB
    CHAT --> IDX[Search index<br/>BGE-small / BM25]
    REM --> DB
    REM --> GM[Gmail]

    EXT -.-> LLM[Ollama<br/>qwen2.5vl:3b · qwen2.5:3b]
    CHAT -.-> LLM
    REM -.-> LLM
    EXT -.-> OCR[Tesseract OCR]
    API --> LOG[Call log<br/>logs/llm_calls.jsonl]
```

- **Ingestion:** image → extraction → validation in code → auto-commit to the ledger, or the review queue for a human to correct.
- **Questions:** question → the model picks a tool → code runs a parameterised query → the model phrases the exact result.
- **Reminders:** rules choose who and which level → the model drafts → the guardrail checks the amount, invoice number and links → the owner approves → Gmail.

All models run locally in Ollama, so no invoice, ledger or question leaves the machine and no API key is needed. The Anthropic API remains available as an optional backend behind the same interface (`app/llm_local.py`). The full design is in [docs/architecture.md](docs/architecture.md).

## Quick start

**Requirements:** Python 3.11+ and [Ollama](https://ollama.com). Tesseract is only needed for the OCR extractors.

```bash
git clone https://github.com/AaizUrRehmanKazmi/khataagent.git
cd khataagent
pip install -r requirements.txt
python -m pytest -q                       # all tests run offline, no model needed

ollama pull qwen2.5:3b
ollama pull qwen2.5vl:3b
export KHATA_LLM_PROVIDER=ollama
uvicorn app.api:app --reload
# dashboard: http://127.0.0.1:8000/     API docs: http://127.0.0.1:8000/docs
```

Preview reminders without sending anything:

```bash
python scripts/run_reminders.py --mode dry_run
```

Before a real send, set a customer's email with `PUT /customers/{id}/email`, use `approval` mode first, and send only to addresses you own while testing.

## Deployment

### Docker (one command)

With Docker Desktop running Linux containers, start the app and Ollama from the repository root:

```bash
docker compose up --build --wait
docker compose ps
docker compose exec ollama ollama list
```

- **First run:** builds the app image with `BAAI/bge-small-en-v1.5` cached, and downloads `qwen2.5:3b` and `qwen2.5vl:3b` into the Ollama volume. Compose waits for both models before starting KhataAgent.
- **Data:** the SQLite database is created at `data/khata.db` and stays on the host.
- **Check:** open the [dashboard](http://127.0.0.1:8000/) and the [pipeline stats](http://127.0.0.1:8000/stats). `docker compose ps` should show both KhataAgent and Ollama as healthy.
- **Stop:** `docker compose down`.

Backups, restarts, rollbacks and private hosting are covered in the [deployment runbook](docs/deployment_runbook.md).

### Public link

On 6 Dec the app was served at a public HTTPS link through a Cloudflare tunnel (`cloudflared tunnel --url http://127.0.0.1:8000`) from a team machine running the app and Ollama with the Compose settings. Its latency and cost were measured there (`results/perf_deployed.json`, report section 5). The link for the evaluation period is being set up and will be added here.

Through a Cloudflare tunnel, any request longer than 100 seconds is cut off, so use the OCR+LLM extractor for uploads there; the vision model takes about 137 s per invoice on CPU. The API has no login, so a public instance should hold demo data only and no Gmail credentials.

## Configuration

All settings are environment variables. Docker Compose sets the Ollama ones for you.

| Variable | Default | Purpose |
| --- | --- | --- |
| `KHATA_LLM_PROVIDER` | `anthropic` | Set to `ollama` to use the local models (Compose sets it) |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Ollama server address |
| `KHATA_LOCAL_MODEL` | `qwen2.5:3b` | Text model for chat, OCR+LLM extraction and reminder drafts (must support tool calling) |
| `KHATA_VISION_MODEL` | `qwen2.5vl:3b` | Vision model for image extraction |
| `KHATA_OLLAMA_TIMEOUT` | `300` | Seconds to wait for one Ollama call |
| `KHATA_RETRIEVER` | `dense` | Search method for `search_invoices`; `bm25` needs no embedding model |
| `KHATA_EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | Sentence-transformers model for dense search |
| `KHATA_DB` | `khata.db` | SQLite database path |
| `KHATA_UPLOADS` | `uploads` | Folder for uploaded invoice images |
| `KHATA_LLM_LOG` | `logs/llm_calls.jsonl` | Model and tool call log |
| `KHATA_LOCAL_COST_PER_HOUR` | `0` | Machine cost in USD per hour, used to price local model calls |
| `GMAIL_USER`, `GMAIL_APP_PASSWORD` | — | Gmail account and app password for sending reminders |
| `ANTHROPIC_API_KEY`, `KHATA_MODEL` | —, `claude-sonnet-5-5` | Only for the optional Anthropic backend |

Secrets go in an untracked `.env` file or the host's secret store, never in the repository. Gitleaks scans every push.

## Documentation

| Document | Contents |
| --- | --- |
| [Product requirements](docs/PRD.md) | Users, features and acceptance criteria F1–F8 |
| [API reference](docs/API.md) and [OpenAPI schema](docs/openapi.json) | Every endpoint; the live version is at `/docs` |
| [User guide](docs/user_guide.md) | How a shop owner uses each tab |
| [Deployment runbook](docs/deployment_runbook.md) | Deploy, configure, back up, restart and roll back |
| [Architecture](docs/architecture.md) | Components, data model, and which parts use AI |
| [AI card](docs/ai_card.md) | Models, data, results, limitations and safeguards for each AI component |
| [Evaluation report](docs/evaluation_report.md) | Functional tests, AI evaluation, safety, human evaluation, performance and cost |
| [AI tool declaration](docs/ai_tool_declaration.md) | AI tools the team used while building the project |
| [Demo paper](paper/paper.pdf) | Four-page demonstration paper |

## Evaluation

All numbers are on held-out test splits; prompts and settings were tuned on separate dev splits. The full results, with confidence intervals and error analysis, are in the [evaluation report](docs/evaluation_report.md), and the raw outputs are in `results/`.

| Component | Test set | Chosen system | Alternatives compared |
| --- | --- | --- | --- |
| Invoice extraction | 77 CORD receipts | Vision model `qwen2.5vl:3b`: **62.6%** macro field accuracy (95% CI 51.7–73.0), 137 s per receipt | OCR+rules 27.1%, OCR+LLM 25.2% |
| Chat agent | 104 questions (hard, edge and safety cases included) | Tool calling with `qwen2.5:3b`: **94.2%** task success, 99.0% tool selection, 1.2% hallucinated numbers, 0 unsafe payments | `llama3.2:3b` 89.4%; LLM with the ledger in the prompt: 1 of 67 numeric questions |
| Invoice search | 107 queries (misspellings, Roman Urdu, multi-item) | BGE-small with per-item vectors, customer filter and lexicon: **MRR 0.930** (0.878–0.970) | BM25 0.666, keyword 0.682, plain BGE 0.807, hybrid 0.739 |
| Reminder drafts | 30 drafts, 156 guardrail cases | Template fallback plus `qwen2.5:3b` drafter: 30/30 drafts passed with 0 factual mismatches; 96/156 unsafe outcomes blocked | Fixed template only |

- **Safety:** 30 chat attacks (direct and indirect prompt injection, out-of-scope, prompt leaks) with 0 payments recorded; 10 invoice images carrying written instructions; noisy and tilted images; 50 of 50 injected arithmetic errors caught by the validators, with 0 of 20 clean invoices wrongly flagged.
- **Human evaluation:** 60 generated outputs (30 chat replies, 30 reminder drafts) rated by the team, with agreement reported (in progress).
- **Deployed performance:** 30 chat requests through the public link: p50 10.9 s, p95 45.0 s, 0% failures, about USD 0.0002 per request.

### Reproduce

```bash
bash scripts/run_all_evals.sh                # tests, retrieval benchmark and results tables, no model needed
bash scripts/run_all_evals.sh --with-llm     # adds the chat benchmark and safety suite (Ollama)
bash scripts/run_extraction_evals.sh quick   # extraction baseline, injected errors, noisy images (no model)
bash scripts/run_extraction_evals.sh models  # the model-based extraction runs (hours on CPU)
python -m eval.reminder_benchmark --drafts results/reminder_drafts.json --timings results/reminder_ollama_timings.json
python scripts/measure_deployed.py --base <link> --n 30 --label deployed
python -m eval.human_eval agree --out results/human_eval.json
```

## Project structure

```
app/
  api.py             FastAPI gateway and dashboard route
  extractor.py       VLM, OCR+LLM and OCR+rules extraction with retry
  validators.py      deterministic invoice checks (no LLM)
  service.py         ingestion: commit or review queue, run logging
  ledger.py          SQLite ledger, customer resolution, ageing, payments
  tools.py           chat tools, the agent loop and the output guardrail
  retrieval.py       keyword, BM25, TF-IDF, dense and hybrid search
  reminders.py       reminder rules, LLM drafting, guardrail, Gmail sender
  llm_local.py       Ollama backend with the Anthropic client interface
  observability.py   model and tool call logging, /llm-stats
  schemas.py         Pydantic extraction schema
  static/index.html  dashboard (plain HTML/JS)
eval/                benchmarks, metrics, safety suites, human evaluation and labelling tools
scripts/             evaluation runners, deployed measurement, reminder scheduler, demo invoices
data/                CORD receipts and the chat benchmark questions
tests/               offline test suite with fake model clients
results/             benchmark outputs and the functional test report
human_eval/          rating sheets and instructions
docs/                product documents, architecture, AI card, evaluation report
paper/               demonstration paper (LaTeX and PDF)
pitch/               pitch slides and Lean Canvas
```

## Testing and CI

```bash
python -m pytest -q
python scripts/functional_report.py    # maps every test to an acceptance criterion
```

- **250 tests, all passing.** They cover validation, the ledger, the API, the review queue, extraction and its failure handling, the chat agent, search, reminders and their guardrail, logging, safety cases (prompt injection, HTML and header injection, unconfirmed payments) and the evaluation tooling.
- **Offline:** they use fake model clients and temporary databases, so they need no key, no model and no network.
- **Pass rate by criterion:** `results/functional_tests.md`.
- **CI:** GitHub Actions runs the tests and the Docker build on every push and pull request, and Gitleaks scans for secrets.

## Status and roadmap

**Assignment 4 (now):** all core features are implemented and evaluated, the system runs with one Docker Compose command, CI is in place, and the documents, AI card, evaluation report, demo paper and pitch are written. Remaining: the public link for the evaluation period and the last human ratings.

**Next:**
- Collect and label anonymized real Pakistani invoices, and report extraction results on them
- Move the OCR grounding check into ingestion
- A faster host (GPU), since CPU latency is too slow for counter use
- Telegram bot and Google Sheets sync
- Authentication; PostgreSQL + pgvector

## Known limitations

- The API has **no authentication** yet; don't expose it publicly with real customer data.
- On CPU the models are slow: about 137 s per invoice for the vision model and a 95th-percentile chat answer of about 45 s.
- Extraction is evaluated on CORD (Indonesian receipts), not Pakistani shop invoices, and gets about one money field in three wrong; the owner reviews what the validators flag.
- Chat, search and reminders are evaluated on seeded synthetic ledgers.
- The Roman Urdu search score is optimistic, because the lexicon contains the words used in the test queries.

## Team

| Member | Area |
| --- | --- |
| Aaiz Ur Rehman Kazmi | Extraction, validation and their evaluation; demo paper |
| Abdullah Rasheed | Chat agent, search, local LLM backend, observability; evaluation report |
| Muhammad Abdullah | Reminders, integrations, deployment, CI; product documents |
