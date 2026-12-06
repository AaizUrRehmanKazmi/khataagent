# Demo script: invoice upload and the review queue (Aaiz)

Slot: about 1.5 minutes of the 5-minute demo. It shows failure case 1: a bad invoice is stopped, corrected by the owner, checked again and stored.

## Before the demo
1. `python scripts/make_demo_invoices.py` writes `demo_invoices/demo_clean.png` and `demo_invoices/demo_bad_total.png`. The second one prints a total that is 5,000 higher than its lines plus tax.
2. Start the system (`docker compose up`) with `qwen2.5vl:3b` already pulled. Load the model by running one upload before the demo, so the first request is not also a model load.
3. **Timing:** the vision model takes about 2 minutes per invoice on CPU (median 137 s in our test). Start the upload of the clean invoice while you introduce the problem, and use the waiting time to talk. Better: upload both invoices before the demo and keep the queued one on screen as a fallback.
4. Check that the ledger does not already contain `DEMO-001` or `DEMO-002`. A second upload of the same invoice is queued as a duplicate.

## Steps
1. Upload `demo_clean.png`. Say: the model reads the photo, code checks every line and the totals, and nothing in the ledger is written by the model.
2. The clean invoice is accepted and appears in the ledger. Point to the supplier, the amounts and the due date.
3. Upload `demo_bad_total.png`. It is not accepted. Open the review queue: the reason reads that subtotal plus tax does not equal the total, next to the photo.
4. Correct the total to the printed sum of lines plus tax (7,488.00), approve, and say that code validates the corrected invoice again before storing it.
5. Open the ledger: the corrected invoice is there. Open the stats tab: the extraction call with its model, prompt version and latency.

## If something goes wrong
- The model returns an unusable answer (about 6% of invoices in our test): the invoice goes to the review queue with the reason. Say so; this is the same safety path.
- Extraction takes too long: switch to the pre-uploaded queued invoice and continue from step 3.
- Be ready to answer: why 62.6% accuracy is acceptable (the owner approves, and code checks the sums), and why the vision model over OCR (35 points higher, see `docs/evaluation_report.md` section 4.2).
