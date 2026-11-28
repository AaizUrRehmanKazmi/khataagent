## B7 — Deployment plan

KhataAgent will run as a single Dockerized FastAPI service. The image includes the dashboard, Python dependencies, and Tesseract. The course demo uses a single SQLite ledger for invoice records, payments, and reminder history. Each deployment is built from a reviewed commit on `main`, and the team records the commit used for the demo.

### Hosted demo

Use a paid Render Docker web service with one instance and a 1 GB persistent disk mounted at `/var/data`. Configure `PORT=8000` to match the image's Uvicorn command. Set the HTTP health-check path to `/health`, and use the same path in Docker Compose when correcting its current `/api/stats` check. Set `KHATA_DB=/var/data/khata.db` and `KHATA_UPLOADS=/var/data/uploads` so ledger records and uploaded files survive a restart or redeploy. Back up SQLite using its backup command or API and copy the uploads separately. Test the restore on a separate local instance. [Render Docker hosting](https://render.com/hosting/docker) · [Web service settings](https://render.com/docs/web-services) · [Persistent disks](https://render.com/docs/disks)

Keep the hosted demo behind an access gate that covers the dashboard and the API routes. Use synthetic invoices and team-controlled test recipients. Since the current app has no built-in authentication, use the local fallback if the team cannot restrict access. Configure `ANTHROPIC_API_KEY` and `KHATA_MODEL` for model-backed features. Set `GMAIL_USER` and `GMAIL_APP_PASSWORD` only in the hosting service's secret settings or a local untracked environment file. The dedicated Gmail test account needs 2-Step Verification and an app password. The reminder sender uses `smtp.gmail.com:465`, which Render allows on paid web services. Run reminder previews in `dry_run` and use `approval` for the live demo. [Google app passwords](https://support.google.com/mail/answer/185833?hl=en) · [Render SMTP rules](https://render.com/articles/can-i-send-email-over-smtp-from-render)

### Local Docker fallback and verification

From the repository root on a commit containing the `Dockerfile`, build the image and run it on localhost with a named volume. The commands below work without service credentials for a local dashboard and OCR-rules smoke test.

```text
docker build -t khataagent .
docker run -d --name khataagent -p 127.0.0.1:8000:8000 --mount source=khataagent-data,target=/var/data -e KHATA_DB=/var/data/khata.db -e KHATA_UPLOADS=/var/data/uploads khataagent
```

Open `http://127.0.0.1:8000/` and check that `/health` returns HTTP 200 with `{"ok": true}`. If testing Gmail or AI features locally, supply an untracked environment file with `--env-file .env` when creating the container. On either target, upload a valid and an inconsistent test invoice, verify the ledger and review queue outcomes, and confirm the balance from the stored records. Recreate the local container with the same named volume or restart the hosted service, then verify that the records and upload file remain. Finally, approve one overdue test reminder, confirm delivery in the team inbox, and check that it appears in reminder history. Record the results and include the hosted URL only if the deployment is ready for the demo.

## B8 — Funding and business

**Target customer.** Independent Pakistani retailers and small wholesalers that sell on credit and track invoices, partial payments, and overdue balances in a notebook or spreadsheet. The owner or bookkeeper operates the ledger and decides which customers to contact.

**MVP.** A shop can upload a supported invoice image, review any extraction errors, save the invoice to its ledger, record a payment, see the outstanding balance, and send an approved reminder. Dashboard chat can answer balance questions using ledger tools. Multi-shop accounts, Telegram, and Google Sheets sync are planned extensions.

**Revenue model.** Offer a limited trial and then a monthly per-shop subscription in PKR. A proposed pilot price is PKR 1,500 per shop per month, with a monthly invoice allowance and a higher-volume tier if usage warrants it. Validate willingness to pay through pilot interviews and track actual service cost before fixing the allowance or price.

### Estimated monthly pilot cost

This is a planning estimate in USD for one small deployment. The model cost assumes 300 total Claude Haiku 4.5 calls per month across extraction, chat, and optional reminder drafting, averaging 2,000 input and 400 output tokens per call. Set `KHATA_MODEL=claude-haiku-4-5-20251001` for extraction and drafting, and pass the same model explicitly to the chat agent for this priced scenario, since chat currently defaults separately. Record actual usage, including retries and all calls within a chat turn, before projecting a commercial rollout.

| Item | Basis | USD/month |
|---|---|---:|
| Docker web service | One Render 0.5 CPU / 512 MB instance | 7.00 |
| Persistent storage | 1 GB at $0.25 per GB per month | 0.25 |
| Claude API | 0.60 million input tokens at $1/million and 0.12 million output tokens at $5/million | 1.20 |
| Email and demo URL | Existing Gmail test account and provider-supplied URL | 0.00 |
| Contingency | Allowance for additional usage and backup storage | 2.00 |
| **Total planned budget** | **Baseline $8.45 plus $2.00 contingency** | **10.45** |

The estimate excludes taxes, currency-conversion fees, and team labour. Verify that OCR fits in the selected memory tier during the smoke test. [Render pricing](https://render.com/pricing) · [Anthropic model pricing](https://claude.com/pricing)

### Funding sources

1. **AWS Activate Founders.** AWS lists $1,000 in starting cloud credits for eligible self-funded startups. If KhataAgent becomes a startup and qualifies, the credits could support a pilot hosted on AWS. They are promotional credits for eligible AWS usage, so the Render and direct Anthropic costs above remain payable under the proposed setup. [AWS Activate Credits](https://aws.amazon.com/startups/credits)
2. **Ignite Pakistan Startup Fund.** Ignite offers eligible Pakistani startups a non-equity grant of up to 30% of an investment round. Applicants need a Pakistani incorporated entity, active tax-filer status, and private investment secured or at an advanced stage. This fits a later phase after KhataAgent demonstrates adoption and starts raising capital for multi-shop deployment and onboarding. The course budget assumes no grant. [Ignite Pakistan Startup Fund](https://ignite.org.pk/pakistan-startup-fund/)

### Lean Canvas

| Block | KhataAgent |
|---|---|
| Problem | Manual invoice transcription, missed payment follow-ups, and slow balance checks. Existing alternatives include paper ledgers and spreadsheets. |
| Customer segments | Owners and bookkeepers at independent Pakistani shops and wholesalers that sell on credit. Early adopters are merchants already collecting invoice photos. |
| Unique value proposition | Turn an invoice photo into a checked ledger entry and follow up on overdue payments from the same dashboard. |
| Solution | Invoice extraction with a review queue, a deterministic SQLite ledger, tool-backed balance queries, and approval-based email reminders. |
| Channels | Direct outreach to Islamabad and Rawalpindi merchants, referrals from bookkeepers, and demos through local merchant networks. |
| Revenue streams | Monthly per-shop subscription after a limited trial. Test a higher-volume plan after measuring invoice-processing costs. |
| Cost structure | Compute, storage, model usage, backups, onboarding, and customer support. |
| Key metrics | Invoice acceptance and correction rates, time from upload to ledger entry, weekly active shops, reminder delivery rate, and trial-to-paid conversion. |
| Unfair advantage | A potential advantage is a permissioned dataset of local invoice layouts and recurring extraction errors from merchant pilots. It will take sustained merchant relationships and labeling to build. |

## B9 — Risks, human approvals, and work plan

| Risk | Mitigation and verification |
|---|---|
| Incorrect extraction or duplicate invoices | Validate the schema, dates, and arithmetic in code. Block duplicates in the ledger and route invalid records to the review queue. Check both a valid invoice and a deliberately inconsistent test invoice in the demo. |
| Unreliable model output or untrusted invoice text | Treat invoice text as input data, validate outputs, and let code control totals and actions. Check that rejected drafts fall back to a fixed template. If the model API is unavailable, use OCR with rules and review flagged records. |
| Wrong or duplicate reminders | Use approval mode for the demo, verify the recipient and current outstanding amount, and log the outcome. Check that duplicate reminders are suppressed and that an invoice paid before approval does not produce a send. |
| Sensitive invoices and credentials | Anonymize invoices before sharing or sending them to a model, keep secrets outside Git, and restrict access to the hosted demo. Use synthetic data and team-owned addresses during external tests. |
| Data loss or deployment failure | Store the database and uploads on persistent storage, rehearse recovery, retain the local Docker fallback, and verify the health endpoint and data after a restart. |
| Insufficient labelled invoices by submission | Evaluate on an explicitly identified public labelled receipt dataset if needed and report its domain limitations. Collect and label local invoices for the follow-up evaluation. |

### Human approval points

1. **Invoice correction.** A reviewer compares flagged fields with the source invoice and approves or rejects the correction. The service reruns validation before posting an approved invoice to the ledger.
2. **Payment confirmation.** A shop operator verifies the invoice and amount before submitting a payment. The existing chat tool checks a confirmation flag. Treat that flag as a workflow check and require an operator action in the interface before permitting chat-based payment writes in a live pilot.
3. **Reminder approval.** The operator checks the recipient, invoice number, outstanding amount, and tone, then approves or rejects the pending reminder. The service checks whether the invoice is still eligible before sending and records the result in the reminder history.

### Work plan

| Owner | Assignment 3 deliverables and demo responsibility |
|---|---|
| **Aaiz Ur Rehman Kazmi** | Own extraction and evaluation, including the labelled test data, three extraction systems, metrics, and error analysis. Write B4–B6 and the abstract, merge the proposal, and demo upload and validation. |
| **Abdullah Rasheed** | Own dashboard chat and retrieval. Write B1–B3 and B10 with workflow and architecture diagrams, run the balance and retrieval benchmarks, check the dashboard, and demo a balance query. |
| **Muhammad Abdullah (23I-0509)** | Own reminders, integrations, and deployment. Write B7–B9, verify a controlled Gmail send, verify the Docker deployment or local fallback, clean up generated repository files, and demo reminder approval and delivery. |

Each member drafts their proposal section separately and opens a PR for review. Aaiz merges the sections and builds the final PDF. For the demo, the team records measured results and rehearses the upload, ledger query, and reminder flows in that order. After A3, the team shares local invoice collection and labeling. Muhammad Abdullah takes Google Sheets sync and expands reminder evaluation to 50 or more cases.
