# Gmail reminder smoke test

Run the Gmail API check from the project blueprint first, then the Gmail SMTP check from the Assignment 3 work split. Both use the same reminder approval and history workflow.

## Reproduce the check

1. From the repository root, install `requirements.txt` in the project virtual environment. Run `python -m scripts.gmail_reminder_smoke` to preview and queue a draft in an in-memory ledger. The synthetic invoice is three days overdue and has PKR 1,250.00 outstanding after a PKR 250.00 partial payment. This invocation sends no email.
2. For the Gmail API test, enable Gmail API in the team's Google Cloud project. Configure the OAuth consent screen and add the team test Gmail account as a test user if required. Create a Desktop OAuth client and download its JSON to the ignored `.env.gmail-client.json` file. Run `python -m scripts.gmail_reminder_smoke --authorize-api` and authorize the team account in the browser. The script requests only `gmail.send` and saves the token to the ignored `.env.gmail-token.json` file by default. [Google's Python quickstart](https://developers.google.com/workspace/gmail/api/quickstart/python)
3. Put the authorized team's Gmail address in `GMAIL_USER` in the ignored `.env` file or your local environment. Run `python -m scripts.gmail_reminder_smoke --send --transport api`. Check the intended Gmail inbox, invoice `KHATA-GMAIL-SMOKE-001-API`, and PKR 1,250.00 balance before entering `SEND`.
4. For the separate SMTP test, configure `GMAIL_APP_PASSWORD` for the same team account, then run `python -m scripts.gmail_reminder_smoke --send --transport smtp`. Check invoice `KHATA-GMAIL-SMOKE-001-SMTP` and approve with `SEND`. [Google app password setup](https://support.google.com/mail/answer/185833)
5. Check for `sent` in both the approval result and the persisted reminder history. In Gmail, search `in:inbox subject:KHATA-GMAIL-SMOKE-001-API` and `in:inbox subject:KHATA-GMAIL-SMOKE-001-SMTP` to confirm the two deliveries separately. Capture the outcome without exposing credentials or the test address.

Each transport uses a separate, ignored `gmail-reminder-smoke-<transport>.sqlite3` ledger. The script stops if that file exists so a repeated command cannot send a second message while an earlier attempt is unresolved. If Gmail rejects a message, check the recorded status and inbox before starting another test.

For the dashboard or the scheduler, set `KHATA_GMAIL_TRANSPORT=api` and `GMAIL_USER` in the app process environment. `GMAIL_TOKEN_FILE` can point to a token stored outside the checkout. SMTP remains the default transport and uses `GMAIL_USER` and `GMAIL_APP_PASSWORD`. The scheduler can queue reminders with `python scripts/run_reminders.py --mode approval`, and the dashboard can approve them.

## Outcome

The offline run verified that the dry run stored no reminder and that approval mode queued `KHATA-GMAIL-SMOKE-001` for the reserved test recipient with PKR 1,250.00 outstanding. The test suite passed 68 tests, including simulated Gmail API and SMTP sends that verified `sent` in reminder history.

On 28 November 2026, an initial SMTP attempt from the workspace recorded `failed`. A connection-only diagnostic to `smtp.gmail.com:465` returned Windows socket permission error 10013 before authentication. The failed attempt is preserved in the ignored `gmail-reminder-smoke-smtp-blocked.sqlite3` file.

The retry from the local VS Code terminal passed. Approval of invoice `KHATA-GMAIL-SMOKE-001-SMTP` returned `sent`. The active ledger contains exactly one `sent` entry, dated 28 November 2026, with the configured recipient, expected invoice number, and PKR 1,250.00 outstanding. The tester confirmed receipt in Gmail and provided the matching reminder body. The active ledger and `.env` are both ignored by Git.

**Results slide:** One approved synthetic overdue reminder sent through Gmail SMTP. Inbox delivery confirmed, and reminder history shows `sent`.

The Gmail API OAuth token refreshed successfully. The live API send is pending.
