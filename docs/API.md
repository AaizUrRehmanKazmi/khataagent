# API reference

The app serves the dashboard at `/`, interactive Swagger UI at `/docs`, and its live schema at `/openapi.json`. The repository also includes a [generated OpenAPI snapshot](openapi.json). All routes below are relative to `http://127.0.0.1:8000`. Use the API from a trusted local session or behind the access controls described in the [runbook](deployment_runbook.md).

## Endpoints

| Method and path | Inputs and behavior |
| --- | --- |
| `GET /health` | Returns `{"ok":true}` when the API responds. |
| `POST /invoices` | Multipart field `file`. Query `system` defaults to `vlm` and also accepts `ocr_llm` or `ocr_rules`. Returns `accepted` with `invoice_id` or `queued` with `queue_id` and `reason`. |
| `GET /customers` | Lists customer IDs, canonical names, email addresses and outstanding balances. |
| `GET /customers/{customer_id}/balance` | Returns the outstanding balance and ageing buckets. |
| `PUT /customers/{customer_id}/email` | JSON `{"email":"owner@example.test"}`. Saves the address for a known customer. |
| `GET /overdue` | Optional `min_days` query parameter, default `1`. Returns overdue invoices with balances. |
| `POST /payments` | JSON `invoice_id` and positive `amount`. Optional `method` defaults to `cash` and `paid_on` defaults to the server's current date. Writes immediately and returns the remaining `outstanding`. |
| `GET /review-queue` | Optional `status` query parameter, default `pending`. Returns the reason and extracted JSON for each queue item. |
| `POST /review-queue/{queue_id}/approve` | Send a full `ExtractedInvoice` JSON body. Returns `accepted` with an invoice ID or `still_invalid` with rule issues. |
| `POST /review-queue/{queue_id}/reject` | Rejects the pending item. |
| `POST /chat` | JSON `question`, up to 1,000 characters. Returns `answer` and `pending_payments`. An operator confirms a proposal by calling `POST /payments`. |
| `POST /reminders/run` | JSON `mode` and `use_llm`. Defaults to `dry_run` and `false`. `approval` queues drafts. `send` attempts immediate delivery and requires a configured sender. |
| `GET /reminders` | Optional `status` query parameter, such as `pending_approval` or `sent`. Returns reminder records. |
| `POST /reminders/{reminder_id}/approve` | Attempts to send a pending reminder. Read the response `status` for `sent`, `failed` or `cancelled`. |
| `POST /reminders/{reminder_id}/reject` | Rejects a pending reminder. |
| `GET /stats` | Returns run count, outcome counts, auto-accept rate and extraction median latency in seconds. |
| `GET /llm-stats` | Model and tool-call telemetry. Optional `recent` query parameter defaults to 20 and is capped at 200. |

## Example requests

Run these examples from the repo root in Bash. Generate the sample files with `python scripts/make_demo_invoices.py` if needed.

```bash
base=http://127.0.0.1:8000
curl -fsS "$base/health"
curl -fsS -F 'file=@demo_invoices/demo_clean.png' "$base/invoices?system=vlm"
curl -fsS "$base/customers"
curl -fsS "$base/overdue?min_days=30"
curl -fsS -H 'Content-Type: application/json' \
  -d '{"question":"Which invoices are overdue?"}' "$base/chat"
curl -fsS -H 'Content-Type: application/json' \
  -d '{"mode":"dry_run","use_llm":false}' "$base/reminders/run"
```

For a review correction, open the queue item, check its `extracted_json` against the source invoice, and submit the full corrected object. Required fields include `supplier` and `customer` objects with `name`, `invoice_no`, `issue_date`, `subtotal` and `total`. The schema lists optional fields and defaults. Use ISO dates (YYYY-MM-DD) and decimal strings for money in JSON requests. Route IDs come from the corresponding list or creation response.

The API uses `detail` for errors. Expect `404` for a missing customer, invoice, or approval item, `409` for a conflicting approval, `413` for oversized uploads, `415` for unsupported extensions, `422` for invalid input, and `503` for an unavailable chat model or missing mail configuration. A `200` response can still report `queued`, `still_invalid`, `failed` or `cancelled`. Inspect the application status before proceeding.

## Refresh the schema

With the app running from the revision to document:

```bash
curl -fsS http://127.0.0.1:8000/openapi.json -o docs/openapi.json
```

For a readable export without a running server, instantiate the same FastAPI app with an in-memory database and temporary upload directory:

```python
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from app.api import create_app

with TemporaryDirectory() as uploads:
    schema = create_app(db_path=":memory:", upload_dir=uploads).openapi()
    Path("docs/openapi.json").write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
```
