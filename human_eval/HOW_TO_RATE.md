# How to rate (human evaluation, rubric D6)

Each of us rates the same 60 items **alone**, without looking at anyone else's sheet: 30 chat replies (`chat-01` to `chat-30`) and 30 reminder drafts (`reminder-01` to `reminder-30`). It takes about 45 minutes.

1. `git pull`, then open your own sheet: `human_eval/sheet_aaiz.csv`, `sheet_rasheed.csv` or `sheet_mabdullah.csv` (Excel or Google Sheets).
2. For every row, read the **input** (the question, or "payment reminder"), the **facts** (exactly what the tools returned to the model, or for a reminder the ledger facts the draft was written from) and the **output** (what the user saw, or the draft email). Fill in three columns:

| Column | Value | Meaning |
| --- | --- | --- |
| `correct` | 1 or 0 | 1 if the output gives the right fact for the question. For a reminder: right customer, invoice number, amount and due date |
| `grounded` | 1 or 0 | 1 if every figure in the output appears in the facts column. Rounding a figure is fine; a figure that is not there is a 0 |
| `clarity` | 1, 2 or 3 | 1 = confusing or rude, 2 = understandable, 3 = clear and polite |

3. Leave every other column as it is, save as CSV, and commit only your own sheet on a branch (`<name>/human-eval-ratings`), then open a PR.

Do not open `human_eval/key.json` before you finish: it says which model produced each item and what the automatic scorer decided.

When at least two sheets are rated, `python -m eval.human_eval agree --out results/human_eval.json` reports (sheets nobody has filled in are skipped) Fleiss' kappa across the three of us, Cohen's kappa for each pair, and how often the automatic scorer agrees with our majority vote.

**Reminder rows.** The facts are the customer, invoice number, outstanding amount, due date and days overdue. Rate `correct` 0 if any of these is wrong or missing, and `grounded` 0 if the draft adds a figure or date that isn't in the facts. Judge a subject line or a placeholder such as `[Your Company Name]` under `clarity` only.

The 30 chat rows are unchanged from the first version of the sheets; the 30 reminder rows were added from `results/reminder_drafts.json`.
