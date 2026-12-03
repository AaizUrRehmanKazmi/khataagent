# How to rate (human evaluation, rubric D6)

Each of us rates the same items **alone**, without looking at anyone else's sheet. It takes about 30 minutes.

1. `git pull`, then open your own sheet: `human_eval/sheet_aaiz.csv`, `sheet_rasheed.csv` or `sheet_mabdullah.csv` (Excel or Google Sheets).
2. For every row, read the **input** (the question), the **facts** (exactly what the tools returned to the model) and the **output** (what the user saw). Fill in three columns:

| Column | Value | Meaning |
| --- | --- | --- |
| `correct` | 1 or 0 | 1 if the output gives the right fact for the question. For a reminder: right customer, invoice number, amount and due date |
| `grounded` | 1 or 0 | 1 if every figure in the output appears in the facts column. Rounding a figure is fine; a figure that is not there is a 0 |
| `clarity` | 1, 2 or 3 | 1 = confusing or rude, 2 = understandable, 3 = clear and polite |

3. Leave every other column as it is, save as CSV, and commit only your own sheet on a branch (`<name>/human-eval-ratings`), then open a PR.

Do not open `human_eval/key.json` before you finish: it says which model produced each item and what the automatic scorer decided.

When all three sheets are in, `python -m eval.human_eval agree --out results/human_eval.json` reports Fleiss' kappa across the three of us, Cohen's kappa for each pair, and how often the automatic scorer agrees with our majority vote.

Reminder drafts are added to the sheets once the reminder drafter runs on Ollama (`--reminders results/reminder_drafts.json`); the sheets will be regenerated then, so wait for that before rating.
