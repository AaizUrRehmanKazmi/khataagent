# KhataAgent: invoice capture and payment-reminder assistant

AI-4009 Generative AI, Assignment 3 starter. Track: **Pure Product** (confirm with your supervisor).

## What is implemented here (the shared foundation)

| Module | Purpose | Rubric |
| --- | --- | --- |
| `app/schemas.py` | Pydantic extraction schema (the contract between all three members) | B3, C2 |
| `app/extractor.py` | Three extraction systems behind one interface: `vlm`, `ocr_llm`, `ocr_rules`. Retry loop feeds validation errors back to the model. Logs latency and tokens per call | B4, B5, C3, D3, D5 |
| `app/validators.py` | Deterministic checks: line amounts, subtotal, total, dates, empty fields. **No LLM** | avoids the "AI used for deterministic work" deduction |
| `app/ledger.py` | SQLite ledger (swap to PostgreSQL later): entity resolution, duplicate blocking, payments, ageing buckets, overdue list, keyword-search baseline | C2 |
| `app/tools.py` | Tool-calling schemas and a deterministic dispatcher, plus `chat_turn` (the agent loop). Every number comes from SQL/Python | C3 (agentic tool calling) |
| `eval/metrics.py` | Field-level accuracy, schema-valid rate, line-item F1, p50/p95 latency, cost per invoice, failure list for error analysis | D1 to D5 |
| `eval/run_extraction.py` | Runs all systems on the held-out invoices, writes `results/extraction.json` | D1 to D5 |
| `eval/balance_benchmark.py` | Builds and scores a 60-query balance benchmark on a seeded synthetic ledger | D1, D2 |
| `app/service.py` | Ingestion pipeline: extract, validate in code, auto-commit or send to the human review queue; re-validates human corrections; logs every run (latency, tokens, outcome); auto-accept rate | B3, C2, D5 |
| `app/api.py` | FastAPI gateway: `POST /invoices`, `GET /customers`, `GET /customers/{id}/balance`, `GET /overdue`, `POST /payments`, `GET /review-queue`, `POST /review-queue/{id}/approve` and `/reject`, `GET /stats`, `POST /chat`. Upload type and size checks, server-generated filenames | C2, C3 |
| `app/reminders.py` | Reminder agent. Code decides who, when and which level (friendly 1-7 days, firm 8-21, final 22+); an optional LLM drafts the wording; a code guardrail checks the exact amount and invoice number and rejects links, otherwise a fixed template is used. Modes: `dry_run`, `approval` (human releases each email), `send`. Idempotent (7-day gap), cancels if paid before approval. Gmail via SMTP app password | B9, C3, C4 |
| `app/static/index.html` | Dashboard served at `/`: ledger with ageing bars, invoice upload (choose extraction system), review queue with an editable JSON correction box, reminder preview/approval/history and customer emails, chat, pipeline stats. Server text is rendered as text nodes only (no HTML injection from OCR output or customer names). Plain HTML and JS, no build step | B2, C2 |
| `app/retrieval.py` | Retrieval for the `search_invoices` tool: BM25, char-3-gram TF-IDF, dense retriever with a pluggable embedder (BGE/E5/OpenAI), and reciprocal-rank-fusion hybrid. Retrieval only finds WHICH invoice is meant; balances still come from SQL | B4, B5, C3 (RAG) |
| `eval/retrieval_benchmark.py` | 64 labelled queries over 150 synthetic invoices; Recall@3/5/10, MRR (with bootstrap 95% CI), nDCG@10, Hit@1, breakdown by query type, failure examples; labels come from structured attributes, never from a retriever | D1 to D4 |
| `eval/label_tool.py`, `eval/static/label.html` | Local labelling tool: image with zoom beside a form (line items, live total check, shortcut Ctrl+Enter). Blank form by default; optional `--prefill` is recorded and disclosed because it biases ground truth. Rejects labels whose numbers don't add up unless you tick "printed inconsistent". Binds to 127.0.0.1 only | D1 (dataset), D6 |
| `eval/split.py` | Dev/test split decided by a hash of the file name (about 20% dev), so nobody can move invoices after seeing results | D1 |
| `eval/agreement.py` | Inter-annotator agreement (per-field, line-item F1, list of disagreements) for the invoices a second person labels independently | D1, D4 |
| `scripts/run_reminders.py` | Scheduler entry point for cron, Celery beat or n8n | C4 |
| `tests/` | 61 tests (all pass); API and reminder tests use fakes so they run offline | C6, D6 (functional tests) |

## What is NOT done yet (do these next)

1. **Real invoice dataset** (80 to 100 anonymized images). The tooling is done; the data is not. See "Labelling workflow" below. Rubric D1 needs 50 or more held-out (test) examples, and the split is about 80% test, so you need roughly 70 or more images in total to be safe; the exact test count depends on the hash, so check it. No results can be reported until this exists.
2. **Run `eval.run_extraction`** with a real API key (`ANTHROPIC_API_KEY`) and Tesseract installed. Fill the results table from the generated JSON; do not invent numbers.
3. ~~FastAPI service and review queue~~ (done, see `app/api.py` and `app/service.py`). Still to add: authentication, and a Postgres URL option if you want it.
4. ~~Dashboard~~ (done as a plain HTML/JS page, see `app/static/index.html`). It has not been checked in a browser by the author of this starter, so click through every tab and fix what looks off. Porting it to React is optional polish, not a requirement of the rubric.
5. ~~Reminder agent~~ (done in code). Still to do: set `GMAIL_USER` and `GMAIL_APP_PASSWORD` (a Google account app password, needs 2-step verification), send a real test email to yourselves, wire `scripts/run_reminders.py` to a real schedule, and measure reminder quality (correct recipient, amount and level on 50+ cases, plus a human rating of LLM drafts) for D1 to D3.
6. **Google Sheets one-way sync** (your external integration for rubric C4).
7. **Telegram bot** calling `tools.chat_turn`.
8. **Retrieval, remaining work.** The code and a synthetic benchmark exist (see "Retrieval results" below). Still to do: (a) run the dense and hybrid systems with a real embedding model on a machine that can download it (`python -m eval.retrieval_benchmark --dense BAAI/bge-small-en-v1.5`); (b) rebuild the corpus and 50+ queries from your REAL invoices, labelled by hand; (c) move vectors into PostgreSQL + pgvector if you want to claim it (the current dense retriever is in-memory numpy, fine for hundreds or thousands of invoices); (d) use at least two embedding models if you want an alternatives comparison for B5.
9. Deployment (Docker Compose, public link or documented local setup) and the AI-tool declaration.

## Labelling workflow

1. **Anonymize first.** Blur or black out names, tax IDs, phone numbers and bank details in every image before it enters the repo. Keep the originals out of git. Check your instructor's data rules.
2. Put images in `data/images/` with unique names (`inv_001.png`, ...). Names decide the dev/test split, so rename before labelling, never after.
3. Split the labelling roughly in thirds, one person per batch: `python -m eval.label_tool --images data/images --data data --annotator yourname` and open http://127.0.0.1:8100. Use a blank form (no `--prefill`) for the test set. Values go in exactly as printed.
4. **Agreement:** a second person independently labels at least 15 to 20 invoices into a separate folder (`--data data_b`, same images) without seeing the first labels. Then `python -m eval.agreement --a data --b data_b`. Resolve disagreements together and correct the primary label. Report the agreement numbers.
5. **Discipline:** tune prompts only on `data/dev`. Run `eval.run_extraction --images data/images --labels data/test/labels` once the prompts are frozen, and only report test numbers. Do not edit test labels after seeing system errors, except for a genuine labelling mistake you can justify and log.
6. Note: `eval.run_extraction` takes one image folder and one label folder, so point `--images` at `data/images` (it only evaluates names that have a label in `--labels`).

## Retrieval results (SYNTHETIC corpus)

Output of `python -m eval.retrieval_benchmark --dense <model>` (150 invoices, 64 queries: 15 lexical, 19 partial, 30 semantic). Full output is in `results/retrieval_bge_small.json` and `results/retrieval_e5_small.json`:

| System | MRR | Recall@3 | Recall@5 | Recall@10 | nDCG@10 | MRR lexical / partial / semantic |
| --- | --- | --- | --- | --- | --- | --- |
| keyword (baseline, product code) | 0.558 | 0.368 | 0.480 | 0.699 | 0.533 | 0.779 / 0.806 / 0.291 |
| BM25 | 0.598 | 0.394 | 0.491 | 0.705 | 0.559 | 0.950 / 0.911 / 0.223 |
| char TF-IDF | 0.572 | 0.341 | 0.388 | 0.628 | 0.502 | 0.900 / 0.947 / 0.171 |
| dense, BAAI/bge-small-en-v1.5 | 0.838 | 0.683 | 0.808 | 0.895 | 0.798 | 0.950 / 0.965 / 0.701 |
| dense, intfloat/e5-small-v2 | 0.850 | 0.708 | 0.817 | 0.925 | 0.830 | 0.891 / 0.974 / 0.751 |
| hybrid BM25 + dense (BGE) | 0.756 | 0.596 | 0.707 | 0.890 | 0.741 | 0.967 / 0.930 / 0.541 |
| hybrid BM25 + dense (E5) | 0.759 | 0.573 | 0.698 | 0.867 | 0.732 | 0.967 / 0.965 / 0.525 |

How to read this honestly:
- Word-matching methods do well when the query shares words with the invoice text and poorly when it does not (the 30 "semantic" queries, such as "concrete binder" for a cement invoice). Dense retrieval closes most of that gap: semantic MRR rises from 0.22 (BM25) to 0.70 (BGE) and 0.75 (E5).
- The dense gain is real on this corpus: the bootstrap 95% interval on overall MRR is 0.77 to 0.91 for BGE and 0.78 to 0.92 for E5, with no overlap with BM25 (0.49 to 0.70). BGE and E5 overlap each other, so neither embedding model is meaningfully better. E5 was run without its recommended "query:"/"passage:" prefixes, so its number may be slightly low.
- Hybrid (reciprocal rank fusion) is worse than dense alone, because it gives BM25 equal weight and BM25 fails on the semantic half of the queries. A weighted fusion or dense-only is the better choice here.
- The chat tool `search_invoices` uses BM25 by default so the app runs without a model download. Set `KHATA_RETRIEVER=dense` (and optionally `KHATA_EMBED_MODEL`) to use embeddings in the live product.
- Query types are computed from the data (does the query share a word with the relevant invoices' item text?), not declared by hand.
- The bootstrap 95% intervals on overall MRR overlap heavily (keyword 0.46 to 0.67, BM25 0.49 to 0.70, char TF-IDF 0.47 to 0.68), so the three lexical systems are NOT meaningfully different overall. With only 30 semantic queries, the differences on that slice (0.17 to 0.29) are noise too. The one clear pattern is lexical/partial versus semantic. See `MRR_CI95` in `results/retrieval.json`.
- The corpus is synthetic and its vocabulary is small, so absolute numbers say little about real invoices. The value of this benchmark is the harness and metrics; rebuild it from real data for the report.

## Run

```bash
pip install -r requirements.txt
python -m pytest -q
python -m eval.balance_benchmark --build results/balance_queries.json
python -m eval.balance_benchmark --score results/balance_queries.json
# with ANTHROPIC_API_KEY set: LLM-only baseline, and the full agent (tool selection, arguments, exact answer, latency)
python -m eval.balance_benchmark --score results/balance_queries.json --mode llm_only
python -m eval.balance_benchmark --score results/balance_queries.json --mode agent --model claude-sonnet-5-5 --out results/balance_agent.json
python -m eval.retrieval_benchmark                       # lexical systems
pip install sentence-transformers && python -m eval.retrieval_benchmark --dense BAAI/bge-small-en-v1.5
export ANTHROPIC_API_KEY=...
python -m eval.run_extraction --images data/images --labels data/test/labels   # report test only
python -m eval.label_tool --images data/images --data data --annotator yourname  # label invoices
uvicorn app.api:app --reload      # dashboard at http://127.0.0.1:8000/  (API docs at /docs)
python scripts/run_reminders.py --mode dry_run   # preview reminders, sends nothing
```

Before a real send, give customers an email with `PUT /customers/{id}/email`, use `approval` mode first, and send only to addresses you own while testing.

The API has no authentication yet, so do not expose it publicly with real customer data until you add it.

## Honest notes for your viva

- The balance benchmark's gold answers are computed by the same ledger code the tools call, so the tools score 100% by construction. That checks tool selection and plumbing, not the arithmetic. To make it a real comparison, add an **LLM-only (no tools) answerer** and show its error rate against the tool-calling agent. That is the result that justifies "code owns the numbers".
- `PRICE_IN_PER_M` and `PRICE_OUT_PER_M` in `eval/metrics.py` are placeholders; set them to your provider's current prices before reporting cost.
- Entity resolution thresholds (`0.82`) are untuned. Measure merge errors on your real customer names.
- Everyone in the group needs commits in the repository (rubric C6) and must be able to explain every module (viva, E3).

## Suggested split

Member A: `extractor.py`, `validators.py`, `eval/`. Member B: `ledger.py`, FastAPI, scheduler, Gmail and Sheets. Member C: dashboard, Telegram, `tools.py` chat agent, retrieval, Docker. See the blueprint doc for details.
