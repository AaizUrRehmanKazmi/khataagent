# KhataAgent: AI card

For each AI component, this card gives:
- the models and their versions
- the purpose and the data involved
- the evaluation results
- known limitations, risks and safeguards

Rubric F3. All numbers are from held-out test splits and match `docs/evaluation_report.md`.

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

## 1. Invoice extraction **[TODO: Aaiz]**

Models and versions, purpose, data (CORD v2 receipts), results (VLM vs OCR+LLM vs OCR+rules), limitations, risks, safeguards (schema validation, one retry, arithmetic validators, review queue).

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

## 4. Reminder drafter **[TODO: Muhammad Abdullah]**

Model (`qwen2.5:3b`, prompt `reminder-v1`), purpose (wording only), data (customer name, invoice number, amount and due date), results (guardrail pass rate, human ratings), limitations, risks (a wrong amount or a link in an email), safeguards:
- the code guardrail checks the exact amount and invoice number, rejects links and caps the length
- a draft that fails falls back to the template
- the owner approves every email
- a draft is cancelled if the invoice changed
- a reminder for the same invoice waits at least 7 days
