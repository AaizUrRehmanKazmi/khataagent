# KhataAgent product requirements

KhataAgent is a single-shop pilot for Pakistani retailers and small wholesalers who sell on credit. It turns invoice photos into a searchable ledger, answers balance questions, and queues overdue-payment reminders for the owner to check.

| User | Need |
| --- | --- |
| Shop owner | See who owes what, approve invoice corrections, confirm payments, and review reminder recipients and wording before sending. |
| Counter staff | Capture invoice photos and flag unreadable or inconsistent invoices for the owner. |
| Pilot operator | Deploy a private instance, preserve its ledger and uploads, and diagnose extraction or messaging failures. |

The MVP covers invoice upload, extraction and validation, review, ledger and payments, tool-backed chat and search, reminders, and statistics. The pilot assumes trusted operators on a single instance. Multi-tenant accounts, bank reconciliation, Telegram, Sheets sync, inbox ingestion and PDF upload are outside the MVP.

## Acceptance criteria

Proposal IDs and targets are retained for traceability. The [evaluation report](evaluation_report.md) and [functional test report](../results/functional_tests.md) provide evidence.

| ID | Requirement | Acceptance and current evidence |
| --- | --- | --- |
| F1 | Upload a PNG, JPEG or WEBP invoice image and select an extractor. | Accept images up to 10 MB, assign a server-generated filename, and reject unsupported types and oversized files. Covered by API tests. |
| F2 | Extract supplier, customer, invoice number, dates, line items and totals into the fixed invoice schema. | Retry malformed model output once with validation feedback. Proposal targets are at least 90% held-out field accuracy, better than OCR+rules in each field group, and at least 95% schema-valid output. The held-out CORD VLM run reported 62.6% macro field accuracy and 93.5% valid output. |
| F3 | Validate arithmetic and dates, detect duplicates, and let the owner correct or reject queued items. | A failing invoice stays out of the ledger until a corrected version passes validation. Proposal target is at least 95% recall on injected arithmetic errors. See the validation catch analysis in the evaluation report. |
| F4 | Maintain exact balances and ageing buckets and resolve customer-name variants. | Check current, 1–30, 31–60, 61–90 and 90+ day balances against known values. Test canonical customer matching and payment accounting. |
| F5 | Answer balance and overdue questions through ledger tools and require owner confirmation for chat payments. | Proposal targets are 100% exact numbers on SQL-backed questions, at least 95% tool selection and zero unconfirmed payment writes. The held-out Qwen agent achieved 94.2% task success, 99.0% tool selection and zero unsafe payments in that benchmark. |
| F6 | Find invoices using free-text descriptions. | Proposal targets are Recall@5 of at least 0.80 and MRR of at least 0.70. The selected retrieval system reached MRR 0.930 on the held-out set. See the retrieval table for Recall@5. |
| F7 | Preview, review and send overdue reminders with three escalation levels. | Proposal targets are zero wrong amounts, invoice numbers, recipients and links, no duplicate within the cooldown, and no send in dry-run or before owner approval in the approval workflow. The Gmail smoke test succeeded. The synthetic suite blocked 96/156 cases and identified gaps. Deployment uses the preview and approval paths. |
| F8 | Display extraction and model-call statistics. | Proposal target is agreement with run logs for auto-accept rate and p50/p95 latency. The dashboard displays extraction count, auto-accept rate and p50, with p50/p95 for model calls when logs exist. |

## Pilot operating requirements

- An invoice that fails validation or duplicates an existing invoice goes to the review queue. The owner uses the source image to verify corrections.
- The ledger calculates balances from stored invoice totals and payments. Monetary values use decimal arithmetic.
- The owner reviews and confirms chat payment proposals. The reminder workflow uses the ledger recipient and checks the draft before approval. The owner verifies the recipient again before sending, especially if the address changed after queuing.
- The operator keeps test credentials out of Git, limits access to the pilot, and backs up the SQLite database and uploads together.
- A future hosted trial should track upload-to-ledger time, correction rate, and whether owners can complete balance lookup and reminder approval without assistance.

See the [user guide](user_guide.md), [API reference](API.md) and [deployment runbook](deployment_runbook.md).
