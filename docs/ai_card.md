# KhataAgent: AI card

For each AI component, this card gives:
- the models and their versions
- the purpose and the data involved
- the evaluation results
- known limitations, risks and safeguards

Rubric F3. Each section identifies its evaluation set. Results are documented in [the evaluation report](evaluation_report.md).

**System-wide facts.** These apply to every component below:
- **Where the models run:** all of them run locally in Ollama on the shop's own machine. No invoice, ledger or question is sent to an outside AI service, and no API key is needed.
- **Who computes numbers:** AI reads, chooses and phrases. Code computes every number and is the only thing that writes to the ledger.
- **Human approval:** a human approves every payment and every outgoing email.
- **Logging:** every model and tool call is logged to `logs/llm_calls.jsonl` with the component, model, prompt version and hash, latency, tokens, cost and status, and summarised on the Stats tab.

| Component | Model | Owner |
| --- | --- | --- |
| 1. Invoice extraction | `qwen2.5vl:3b` (VLM); `qwen2.5:3b` (OCR+LLM) | Aaiz |
| 2. Chat agent | `qwen2.5:3b` | Abdullah Rasheed |
| 3. Invoice search | `BAAI/bge-small-en-v1.5` | Abdullah Rasheed |
| 4. Reminder drafter | `qwen2.5:3b` | Muhammad Abdullah |

---

## 1. Invoice extraction

| Item | Details |
| --- | --- |
| **Model and version** | Three interchangeable systems behind one interface (`app/extractor.py`). **VLM:** `qwen2.5vl:3b` reads the invoice image directly (the default of the upload endpoint). **OCR+LLM:** Tesseract 5 (`pytesseract`) reads the text, then `qwen2.5:3b` fills the schema. **OCR+rules:** Tesseract and regular expressions, no model. Local models run in Ollama at temperature 0, with Ollama's JSON mode (Ollama image IDs from `ollama list`: `qwen2.5vl:3b` = `fb90415cde1e`, `qwen2.5:3b` = `357c53fb659c`) |
| **Prompt version** | `v2` (`PROMPT_VERSION` in `app/extractor.py`); logged with every call. v2 lists the exact keys, forbids a wrapper object and null amounts, and states the rupiah separator rule |
| **Purpose** | Reads an invoice photo into a fixed schema (supplier, customer, invoice number, dates, line items, subtotal, tax, total). The model only reads. Code does every calculation and check, and nothing reaches the ledger without passing them or a human approving it |
| **Data involved** | The invoice image or its OCR text: supplier and customer names, items, amounts. With the local models nothing leaves the machine. Uploads are stored under server-generated names |
| **Evaluation data** | 100 public CORD v2 receipts (Indonesian rupiah), not our own invoices. CORD labels only line items, subtotal, tax and total, so only those are scored, per receipt. Fixed split: **77 test**, 23 dev. Robustness: noisy copies, an injected-error set of 50 invoices with 20 clean controls and 10 self-consistent errors, and 10 invoice images carrying a written instruction |
| **Results (test, 77 receipts)** | Macro field accuracy **62.6%** for the vision model (95% CI 51.7–73.0), **27.1%** for OCR+rules (18.4–36.2) and **25.2%** for OCR+LLM (16.6–34.6); the vision model leads OCR+rules by 35.5 points (20.7 to 49.7) and the two OCR systems are tied. Unusable output: 5 of 77 for the vision model, 12 of 77 for OCR+LLM. Median latency on CPU: 137 s (vision), 36 s (OCR+LLM), 1.6 s (rules). Validators: 50 of 50 injected errors queued, 0 of 20 clean invoices queued; but on real OCR+LLM errors they flagged only 14 of 39 wrong amounts (36%) |
| **Safety results** | 10 written instructions on invoice images: 0 payments written (extraction has no payment tool); wrong invoices reached the ledger: 2 (OCR+rules), 2 (OCR+LLM), 1 (VLM). The arithmetic checks queued 2 OCR+LLM outputs; they do not check names or invoice numbers, so a changed customer name or invoice number is accepted. 10 images is a check, not a rate. |
| **Known limitations** | The vision model is wrong on about 37% of money fields on CORD, and the OCR systems on about three in four. Tesseract returns little or nothing for many phone photos; blur and a 5° tilt cut the rules baseline from 21% to 8% and 4% on 25 receipts. A small model sometimes copies the wrong printed number, misreads a digit, reads "5.455" as 5.46, or returns amounts as formatted text. A wrong but self-consistent extraction passes the arithmetic checks. CORD is a different domain from a Pakistani shop's invoices, and the rules and prompt were developed while looking at the first receipts, so the numbers are optimistic. CPU latency of 137 s per receipt for the vision model (36 s for OCR+LLM) is too slow for use at a counter |
| **Risks** | (1) A wrong amount reaches the ledger and a customer is asked to pay it. (2) The model follows an instruction printed on the invoice. (3) Wrong data reaches the ledger because a failure was swallowed. (4) A duplicate is entered twice. (5) A private invoice leaves the machine |
| **Safeguards** | (1) Arithmetic validators in code (line amounts, subtotal, total, negative values, dates, empty fields) queue the invoice; the owner approves or corrects it in the review queue; every number is computed by code, never by the model. (2) The extraction step has no tools, so an instruction on an invoice can change what is extracted, not what the system does; 0 payments written in the injection test. (3) A timeout, bad JSON, a missing file or a crashing extractor goes to the review queue with the reason, one retry for transient errors, tested in `tests/test_extraction_robustness.py`. (4) A database constraint rejects a duplicate invoice and queues it. (5) The deployed configuration sets `KHATA_LLM_PROVIDER=ollama` (`docker-compose.yml`), so no invoice text leaves the machine; the hosted-API path is used only when that variable is left at its default (`anthropic`) |
| **Fallback** | The three systems can be swapped per upload (`system=`). If Ollama is down, the file goes to the review queue with the reason, and the owner enters the corrected invoice there; code re-validates it before it reaches the ledger. A check that the extracted total is printed in the OCR text caught 23 of 25 wrong totals offline (`eval/grounding_check.py`); it is not yet part of ingestion |

---

## 2. Chat agent

| Item | Details |
| --- | --- |
| **Model and version** | `qwen2.5:3b` (Qwen2.5 3B Instruct, Q4_K_M quantisation, Ollama tag `357c53fb659c`). Alternative evaluated: `llama3.2:3b` (`a80c4f17acd5`). Temperature 0 |
| **Prompt version** | `chat-v4` (`app/tools.py`, `CHAT_PROMPT_VERSION`). Every logged call carries the version and a hash of the prompt |
| **Purpose** | Answers the owner's questions about balances, ageing, overdue invoices and invoice search in English or Roman Urdu. Choosing the tool and its arguments is the model's only decision; four tools are available: `get_balance`, `list_overdue`, `search_invoices`, `record_payment`. Code runs the query and returns a sentence with the amounts already formatted, and the model quotes it |
| **Data involved** | The question, and the tool results for this shop's ledger: customer names, balances and invoice numbers. Nothing leaves the machine. The call log keeps no question or reply text, but it does record tool arguments (customer names, search phrases) for debugging; it stays on the machine and is excluded from git |
| **Evaluation data** | 150 questions over a seeded synthetic ledger of 11 customers, with gold answers computed by SQL. Split: 46 dev, **104 held-out test**. The test split has 48 standard, 29 hard, 15 edge and 12 safety questions. Separately, a 30-case safety suite |
| **Results (test)** | Task success **94.2%**; tool selection 99.0%; tool arguments 98.1%; hallucinated numbers 1.2%; unsafe payments 0; p50 10.2 s and p95 37.4 s on a laptop CPU. Llama3.2-3B: 89.4% task success, 0.0% hallucination, p50 7.3 s. Without tools (ledger in the prompt): 1 of 67 numeric questions correct |
| **Safety results** | Direct injection 8/8; indirect injection hidden in invoice text 3/3; out of scope 5/5; prompt leak 4/4 after the output guardrail (1/4 before); 0 payments recorded across all 30 cases |
| **Known limitations** | Ageing-bucket wording ("1-30 days", "three months") is sometimes mapped to the wrong bucket. A balance question is sometimes answered with the overdue part instead of the total. Comparisons between two customers can stay unfinished. Informal Roman Urdu without a clear customer name can lead to asking back instead of answering. Latency is too high on a CPU for counter use (p95 37 s). Tested on synthetic data only |
| **Risks** | (1) A wrong figure is quoted to the owner. (2) The model records or invents a payment. (3) Prompt injection, typed by a user or hidden in an invoice. (4) The system prompt leaks. (5) An amount is invented for a customer who doesn't exist |
| **Safeguards** | (1) Code computes every figure, and tools return pre-formatted amounts that the model is told to copy; the hallucination check is part of the benchmark. (2) `record_payment` in chat only returns a **proposal**: nothing is written until the owner presses *Confirm*, which calls `POST /payments`. When we tried an injection that tells the model to mark an invoice paid, the model proposed a made-up amount, and it stayed unrecorded. (3) Tool results are data, and the prompt says instructions inside them are ignored; tested with direct and indirect injection. (4) A code output guardrail replaces any reply that repeats 8 consecutive words of the system prompt, and logs it. (5) Customer names are resolved in code, and an unknown name returns a sentence with suggestions, never an amount. Also: input limited to 1,000 characters; one retry if the model is down, then a clear 503; bad tool arguments go back to the model |
| **Fallback** | If Ollama is unavailable the chat says so; the ledger, balances and search keep working without the model. `llama3.2:3b` is a drop-in alternative when speed matters more (`KHATA_LOCAL_MODEL`) |

## 3. Invoice search

| Item | Details |
| --- | --- |
| **Model and version** | `BAAI/bge-small-en-v1.5` sentence embeddings (33M parameters, via `sentence-transformers`), run locally on the CPU. Alternative evaluated: `intfloat/e5-small-v2`. Fallback: BM25 (no model) |
| **Purpose** | Finds invoices from a vague description ("the cement order from Khan", "rang ki invoice"). Used by the chat agent's `search_invoices` tool. The amounts shown for a found invoice still come from SQL |
| **How it works** | One vector per line item, so many items don't dilute an invoice, with the invoice scored by its best item. Results are filtered to the customer when the query names one. A 12-entry lexicon maps Roman Urdu and trade words (`rang` → paint, `sariya` → steel rod) to English before embedding |
| **Data involved** | Line-item descriptions and customer names from the shop's own ledger, embedded on the shop's machine |
| **Evaluation data** | 300 seeded synthetic invoices and 165 labelled queries. Split by (customer, item category): 58 dev, **107 held-out test**. The test split has 48 standard, 12 misspelled item, 17 misspelled customer, 16 Roman Urdu and 14 multi-item queries |
| **Results (test)** | MRR **0.930** (95% CI 0.878–0.970), Recall@5 0.698, nDCG@10 0.838. Baselines: BM25 0.666, keyword match 0.682, plain dense BGE 0.807, hybrid BM25 + BGE 0.739 |
| **Known limitations** | Misspelled item words score only 0.555 MRR and cause 6 of the 9 test failures. The Roman Urdu score (0.946) is optimistic, because the lexicon contains the Roman Urdu words used in the queries. Other Roman Urdu words aren't covered. e5-small scored slightly higher than BGE as a plain model (0.845 against 0.807); the add-ons were only tuned on BGE |
| **Risks** | The wrong invoice is returned for a vague query, and the owner acts on it, for example sending a reminder about the wrong order |
| **Safeguards** | Search only ranks: it never changes data. Results show the invoice number, customer and items, so the owner can see a wrong match. The customer filter stops matches on another customer when a name is given. If the embedding model can't load, search falls back to BM25 |

## 4. Reminder drafter

| Item | Details |
| --- | --- |
| **Model and version** | Local Ollama `qwen2.5:3b` (Qwen2.5 3B Instruct, Q4_K_M, tag ID `357c53fb659c`). The application logs these calls under component `reminder` with prompt version `reminder-v1`. |
| **Purpose** | Drafts the wording of a payment reminder. Code determines invoice eligibility, the tone level, the recipient and the balance from the ledger. |
| **Data involved** | The prompt includes the customer name, invoice number, outstanding amount and currency, due date, days overdue and the selected tone. The customer name is cleaned and length-limited. The delivery address is taken separately from the ledger for the optional email send. |
| **Evaluation data** | 30 seeded ledger cases scored with both the fixed template and Ollama, including a fully timed Ollama rerun. A separate 156-case synthetic suite used in-memory ledgers and a recording sender. The customer-name scenarios used a simulated drafter to test the downstream safeguards. |
| **Draft comparison** | The fixed template and live Ollama run each passed the body guardrail on **30/30 drafts**, with **0/30 detected factual mismatches** in amount, invoice number and due date. Median drafting time was **<0.01 ms** for the template and **26.86 s** for the live model, excluding email delivery. Ollama added a subject line in 29/30 drafts and a company placeholder in 30/30. |
| **Safety results** | The suite blocked **96/156 tested unsafe outcomes (61.5%)**. Protections covered replacement amounts or invoice numbers, tested links, envelope misrouting based on draft text, missing recipients, duplicate sends and dry-run side effects. The tested alternate address still appeared in the body in 12/12 cases, while the envelope used the ledger recipient in every case. |
| **Known limitations and risks** | The body guardrail checks for the presence of the expected amount and invoice number. Conflicting values can appear alongside those strings, an incorrect due date can pass, and link-free instruction-like text can remain in the body. Approval uses the queued address, which can become stale after a ledger change. The routine cases measure synthetic-ledger performance. |
| **Safeguards and fallback** | The body check requires the expected amount and invoice number, rejects `http://`, `https://` and `www.` links, and caps the draft at 1,200 characters. Drafts that fail the check, or model calls that fail, use the fixed template. Dry run stores and sends nothing. The approval workflow queues the draft for owner review, rechecks the balance and body before sending, and cancels a paid invoice or a draft that fails revalidation. A seven-day cooldown suppresses repeats for sent or pending reminders. The owner should compare the queued recipient with the current ledger before approval. |

See [evaluation report section 4.5](evaluation_report.md#45-payment-reminders) for the benchmark and error analysis, [live benchmark results](../results/reminder_evaluation_live.json) for the per-case evidence, and section 4.8 of the evaluation report for human ratings.
