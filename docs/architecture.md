# KhataAgent architecture

KhataAgent turns photos of invoices into a trusted credit ledger for a small shop, answers the owner's questions about who owes what, and prepares payment reminders. This document describes the system as it is on `main`, the responsibility of each component, the data model, and which parts use AI and which use deterministic code.

**Design rule:** the AI reads, chooses and phrases. Code computes and checks every number, and a person approves every action that changes money or leaves the system.

## 1. System diagram

```mermaid
flowchart LR
    owner([Shop owner])
    subgraph FE[Frontend]
        ui[Dashboard<br/>app/static/index.html]
    end
    subgraph BE[Backend: FastAPI, app/api.py]
        api[REST API]
        ing[Ingestion service<br/>app/service.py]
        val[Validators<br/>app/validators.py]
        agent[Chat agent loop<br/>app/tools.py]
        tools[Ledger tools<br/>get_balance, list_overdue,<br/>search_invoices, record_payment]
        ret[Retrieval<br/>app/retrieval.py]
        rem[Reminder agent<br/>app/reminders.py]
        obs[Observability<br/>app/observability.py]
    end
    subgraph AI[AI layer]
        adapter[LLM adapter<br/>app/llm_local.py]
        ollama[(Ollama<br/>qwen2.5:3b text<br/>qwen2.5vl:3b vision)]
        ocr[Tesseract OCR]
        emb[BGE-small embeddings]
    end
    subgraph DATA[Data]
        db[(SQLite ledger)]
        files[(uploads/)]
        logs[(logs/llm_calls.jsonl)]
    end
    gmail([Gmail SMTP])

    owner --> ui --> api
    api --> ing --> val
    ing -->|image| adapter
    ing --> ocr
    api --> agent --> tools --> db
    tools --> ret --> emb
    agent --> adapter
    api --> rem --> db
    rem -->|after approval| gmail
    rem -.->|optional wording| adapter
    adapter --> ollama
    adapter --> obs --> logs
    agent --> obs
    ing --> db
    api --> files
```

The whole system runs from one Docker Compose file: the FastAPI service (which also serves the dashboard) and the Ollama model server.

## 2. Components and responsibilities

| Component | File(s) | Responsibility | AI or code |
| --- | --- | --- | --- |
| Dashboard | `app/static/index.html` | Tabs for ledger and ageing, upload, review queue, reminders, chat and statistics. All server text is inserted as text nodes, so OCR output or a customer name cannot inject HTML. Shows a Confirm button for payments the chat agent proposes | Code |
| REST API | `app/api.py` | Endpoints for invoices, customers, balances, overdue list, payments, review queue, reminders, statistics, `/llm-stats` and `/chat`. Checks upload type and size, stores files under server-generated names, caps questions at 1000 characters, and returns 503 with a clear message when the model is unavailable | Code |
| Extraction | `app/extractor.py` | Turns an invoice image into the `ExtractedInvoice` schema with one of three systems: VLM (image to JSON), OCR + LLM, or OCR + rules. Retries once with the validation error | **AI** (VLM, LLM), code (OCR + rules) |
| Validators | `app/validators.py` | Line amounts, subtotal, total, negative values, future or inverted dates, empty invoice number | Code |
| Ingestion | `app/service.py` | Extract, validate, then auto-accept into the ledger or send to the review queue with the failed rule. Duplicate invoices also go to review. Every run is logged to `extraction_runs` | Code |
| Ledger | `app/ledger.py` | Customer resolution (exact, alias, fuzzy), invoices, payments, balances and ageing buckets, overdue list. Money is stored as exact decimals | Code |
| Chat agent | `app/tools.py` (`chat_turn`) | The model picks a tool and its arguments; code runs the tool; the model words the answer from the tool's summary. Up to 5 tool rounds, one retry on a temporary model failure | **AI** (tool choice, wording) |
| Ledger tools | `app/tools.py` (`dispatch`, `propose_payment`) | `get_balance` (total, overdue total, buckets, typo-tolerant names, did-you-mean), `list_overdue` (count and total), `search_invoices`, `record_payment`. Each returns a summary sentence with amounts already formatted. In chat, `record_payment` only proposes: the owner confirms in the dashboard | Code |
| Retrieval | `app/retrieval.py` | Finds invoices from a vague description: dense BGE embeddings per line item, a Roman Urdu and trade-word lexicon, and a customer filter. BM25 fallback when the model is not available | **AI** (embeddings), code (lexicon, filter, BM25) |
| Reminder agent | `app/reminders.py` | Code decides who is reminded, when and at which tone level (overdue days, 7-day gap). An LLM may draft the wording; a code guardrail checks the amount, invoice number, no links and length, and falls back to a template. Modes: dry run, approval, send | Code (rules, guardrail), **AI** (optional wording) |
| LLM adapter | `app/llm_local.py` | One interface (`messages.create`) for Ollama and the Anthropic API. Converts messages, tools and images; routes image requests to the vision model; turns failures into clear errors | Code |
| Observability | `app/observability.py` | Logs every model call and tool call with component, model, prompt version and hash, latency, tokens, cost, status and error, grouped by request. `/llm-stats` and the Stats tab summarise it | Code |

## 3. Data model

SQLite for the pilot (`KHATA_DB`). All money columns are stored as decimal strings, never floats.

| Table | Key columns | Purpose |
| --- | --- | --- |
| `customers` | `id`, `canonical_name` (unique), `aliases`, `email`, `telegram_id` | One row per customer. Name variants seen on invoices are kept as aliases so "Ali Trader" and "ALI TRADERS" resolve to one customer |
| `invoices` | `id`, `customer_id`, `invoice_no`, `issue_date`, `due_date`, `subtotal`, `tax`, `total`, `currency`, `source_file`, `search_text` | Accepted invoices only. `(customer_id, invoice_no)` is unique, which is how duplicates are caught |
| `line_items` | `invoice_id`, `description`, `qty`, `unit_price`, `amount` | Items of each invoice; also the documents for per-item retrieval |
| `payments` | `invoice_id`, `amount`, `paid_on`, `method` | Written only through `POST /payments`, which the owner triggers |
| `reminders` | `invoice_id`, `level`, `channel`, `status`, `message`, `to_addr`, `subject`, `sent_on` | Drafts waiting for approval, sent and rejected reminders |
| `review_queue` | `source_file`, `system`, `status`, `reason`, `extracted_json`, `resolved_invoice_id` | Extractions that failed a rule or were duplicates, with the reason shown to the owner |
| `extraction_runs` | `system`, `prompt_version`, `model`, `latency_s`, tokens, `retries`, `outcome`, `error` | One row per processed invoice, for the auto-accept rate and latency on the Stats tab |

Outstanding balance of an invoice = `total` minus the sum of its payments. Ageing buckets (current, 1-30, 31-60, 61-90, 90+ days past the due date) are computed when asked, never stored.

Model and tool calls are logged outside the database, in `logs/llm_calls.jsonl` (`KHATA_LLM_LOG`), so logging can never block a ledger write.

## 4. Where AI is used and where it is not

| Task | Done by | Why |
| --- | --- | --- |
| Reading an invoice photo into fields | AI (vision model, or OCR + LLM) | Layouts, stamps and handwriting vary too much for fixed rules; the OCR + rules system scores far lower |
| Checking an invoice's arithmetic and dates | Code | A wrong amount in a ledger destroys trust; these checks have exact answers |
| Deciding auto-accept or human review | Code | Follows from the validation result |
| Matching name variants to one customer | Code (fuzzy string matching) | Deterministic and testable |
| Understanding a question and picking a tool | AI (tool-calling agent) | Owners ask in many phrasings, in English and Roman Urdu |
| Balances, overdue totals, counts, buckets | Code (SQL and Python) | The LLM-only baseline got 1 of 67 such questions right; the agent with tools gets 62 of 67 |
| Wording the answer | AI, from a summary sentence code wrote | Keeps answers natural while every figure comes from code |
| Recording a payment | Code, after the owner presses Confirm | The model can only propose; on the A4 dev split it once recorded payments by itself before this change |
| Finding an invoice from a description | AI embeddings plus code (lexicon, customer filter) | Meaning-based matching handles paraphrases; code handles names and known trade words |
| Who gets a reminder, when, which tone | Code | Business rules |
| Reminder wording | AI (optional), checked by a code guardrail | Tone is easier to vary with a model; the guardrail rejects any draft with a wrong amount, missing invoice number or a link |
| Sending email | Code, after human approval | Leaves the system, so a person decides |

Human approval points: correcting an invoice in the review queue, confirming a payment, and approving a reminder before it is sent.

## 5. Request flows

**Invoice upload.** Dashboard → `POST /invoices` (type and size checked, saved under a random name) → extractor (the vision model via the adapter, by default) → validators → `ledger.add_invoice` if every rule passes, otherwise `review_queue` with the failed rule → `extraction_runs` row and an `llm_calls` log line.

**Chat question.** Dashboard → `POST /chat` → `chat_turn`: the model receives the question, the system prompt (`chat-v4`) and four tool definitions → it calls, for example, `get_balance("Ali Tradres")` → code resolves the typo to Ali Traders, computes the balance and returns a summary ("Ali Traders owes PKR 605,222.00 in total; PKR 541,266.00 of it is overdue.") → the model words the answer → the API returns the answer and any payment proposals. Every model and tool call is logged under one trace id.

**Reminder.** `POST /reminders/run` → code finds overdue invoices not reminded in the last 7 days and picks the tone level → template or LLM draft → guardrail check → stored as pending approval → the owner approves → sent through Gmail SMTP → status recorded.

## 6. Configuration

All configuration is through environment variables (no secrets in the repository): `KHATA_DB`, `KHATA_UPLOADS`, `KHATA_LLM_PROVIDER` (`ollama` or `anthropic`), `KHATA_LOCAL_MODEL`, `KHATA_VISION_MODEL`, `OLLAMA_HOST`, `KHATA_OLLAMA_TIMEOUT`, `KHATA_RETRIEVER` (`dense` or `bm25`), `KHATA_EMBED_MODEL`, `KHATA_LLM_LOG`, `KHATA_LOCAL_COST_PER_HOUR`, `KHATA_CHAT_RETRY_DELAY`, and `GMAIL_USER` / `GMAIL_APP_PASSWORD` for sending reminders.

## 7. Known gaps on main (to be closed before the demo)

- `app/reminders.py` still calls the Anthropic API directly for the optional LLM wording; it should use the adapter like the other components (owner: Muhammad Abdullah).
- `docker-compose.yml` does not yet include the Ollama service, and its database mount needs to be a folder (owner: Muhammad Abdullah).
- The embedding model is downloaded on first search; the Docker image should include it.
