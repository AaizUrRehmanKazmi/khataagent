# User guide

Start KhataAgent with the [deployment runbook](deployment_runbook.md) and open [the local dashboard](http://127.0.0.1:8000/). Use synthetic invoices and an inbox you control when giving a demo.

## Capture an invoice and resolve a review

1. Select **Upload**, choose a readable PNG, JPEG or WEBP invoice image up to 10 MB, and keep **Vision-language model** selected for the default workflow.
2. Click **Upload and extract** and wait for the result. The first request on CPU can take several minutes. A valid invoice is added to the ledger. A failed extraction, rule violation or duplicate goes to **Review queue**.
3. In **Review queue**, read **Why** and compare the editable JSON against the original image. Correct the fields, then click **Correct and approve**. If validation still fails, review the listed issues and correct the values. Use **Reject** for a duplicate or a record you cannot verify.

For the supplied demo scenario, run `python scripts/make_demo_invoices.py` from the repo root. Upload `demo_invoices/demo_clean.png` and `demo_invoices/demo_bad_total.png`. The second invoice has an intentionally incorrect printed total. Verify the item amounts and tax before approving the corrected total of PKR 7,488.00. [Invoice demo script](demo_extraction.md)

## Check balances and record payments

1. In **Ledger**, find the customer and click **Ageing** to see their outstanding balance by due-date bucket.
2. In **Chat**, ask a question such as “Which invoices are overdue?” or ask for a customer’s invoice by product description.
3. To record a payment from chat, identify the invoice and amount in your request. Verify the invoice number and amount in the proposal before clicking **Confirm**. Review the resulting outstanding balance in **Ledger**.

## Review and send a reminder

1. Use a verified invoice with a past due date and an outstanding balance. Open **Reminders**, enter a test address under **Customer emails**, and click **Save**.
2. Click **Preview** to check eligibility, tone and wording. A preview creates no reminder record and sends no email.
3. Click **Queue for approval**. In **Waiting for approval**, compare the address, invoice, amount and due date with the ledger and source invoice. Reject and requeue if the recipient changed after queuing.
4. Click **Approve and send** only when the address and message are correct and Gmail is configured. Check **History** for `sent`, `failed` or `cancelled`. For a test send, check that the message arrived in your inbox. Use **Reject** to discard a pending draft.

A reminder can be skipped if the invoice is paid, has yet to become overdue, has no recipient, or already has a sent or pending reminder within the cooldown. Tone levels are friendly at 1–7 days, firm at 8–21 days, and final notice from 22 days. Use the [API reference](API.md) for an optional model-drafted preview.

## Troubleshooting

| What you see | What to check |
| --- | --- |
| No customers in Ledger | Upload a valid image and confirm it was accepted, or resolve its review item. |
| No reminders eligible | Verify the invoice due date, outstanding balance, address and reminder history. |
| Chat temporarily unavailable | Check Ollama and the configured text model using the runbook. |
| Reminder failed | Verify the Gmail settings and inspect History before trying again. Check the recipient inbox if delivery is uncertain. |
| Extraction is slow or rejected | Wait for the request to finish, then read the review reason. Use **Stats** to inspect extraction outcomes and latency. |
