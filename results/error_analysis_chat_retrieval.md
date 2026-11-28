# Error analysis: chat agent and retrieval (rubric D4)

Owner: Abdullah Rasheed. Every example below is copied from a saved benchmark output, so it can be reproduced on request.

## Retrieval (`search_invoices`)

Source: `results/retrieval_bge_small.json` (dense retriever, BAAI/bge-small-en-v1.5, 64 queries over 150 synthetic invoices). A failure means the first result was not a relevant invoice. The benchmark's own label is "item not matched" for almost all of them; reading the ranked invoices shows three distinct causes.

### Summary by cause

| Cause | Count (of 12 shown) | Planned fix |
| --- | --- | --- |
| A. Right item, wrong customer: the retriever ranks an invoice with the exact item words from another customer above the asked customer's invoice that uses a synonym | 4 | Resolve the customer name first with the ledger's alias matching, then rank only that customer's invoices (metadata filter before retrieval) |
| B. Right customer, wrong item: the synonym is too far for a small embedding model ("staple cereal" for rice, "decorating coating" for paint) | 6 | Try a larger embedding model (bge-base, e5-base) and add a short item-synonym glossary for query expansion; compare on the same queries |
| C. Diluted multi-item invoice: the relevant invoice holds two unrelated items, so its single embedding is a blend and matches neither strongly | 2 (also contributes to some B cases) | Embed each line item separately and score an invoice by its best-matching line (max pooling) |

### Failure log

| # | Query | Ranked first (wrong) | Wanted | Cause |
| --- | --- | --- | --- | --- |
| 1 | electrical cable for Citymart | #49 Lahore Tiles: Electrical cable 2.5mm | #43 City Mart: Paint bucket, Copper wire roll | A (also C) |
| 2 | electrical cable for Khan Enterprises | #49 Lahore Tiles: Electrical cable 2.5mm | #96 Khan Enterprises: Copper wire roll | A |
| 3 | electrical cable for Metro Electrics | #49 Lahore Tiles: Electrical cable 2.5mm | #106 Metro Electric: Insulated wire 90m | A |
| 4 | invoice with rebar from City Mart | #79 Lahore Tiles: Rebar 12mm bundle | #15 City Mart: Deformed steel bar, Rice sack | A (also C) |
| 5 | sunflower oil for lahore | #26 Khan Enterprises: Sunflower oil 5L | #28 Lahore Tiles: Vegetable ghee tin | A |
| 6 | staple cereal for Zeeshan Foods | #12 Zeeshan Foods: Vegetable ghee tin | #41 Zeeshan Foods: Rice sack 25kg | B |
| 7 | Pak Steels bathroom surfaces | #86 Pak Steel: Deformed steel bar | #97 Pak Steel: Floor tile box | B |
| 8 | decorating coating for bismillah | #10 Bismillah Store: Ceramic tiles | #95 Bismillah Store: Emulsion paint 20 litre | B |
| 9 | Metro Electrics decorating coating | #9 Metro Electric: Ceramic tiles | #118 Metro Electric: Copper wire roll, Wall paint white 20L | B (also C) |
| 10 | invoice with emulsion from Khan Enterprises | #26 Khan Enterprises: Sunflower oil 5L | #40 Khan Enterprises: Wall paint white 20L | B |
| 11 | invoice with rebar from Noor Hardware | #1 Noor Hardware: Porcelain tile, Electrical cable | #62 Noor Hardware: Steel rod 12mm | B |
| 12 | invoice with concrete binder from Ali Traders | #66 Ali Traders: Floor tile box | #59 Ali Traders: Vegetable ghee tin, Cement bag 50kg | C |

In several cases the relevant invoice is still in the top three (for example #6, #7, #8), so Recall@3 is higher than MRR suggests; the failure is ranking, not total miss.

## Chat agent (tool calling vs LLM-only)

Source: `results/balance_agent_qwen2.5-3b.json` and `results/balance_llm_only_qwen2.5-3b.json` (60 questions, Qwen 2.5 3B through Ollama, temperature 0).

### Summary

| | Agent | LLM-only |
| --- | --- | --- |
| Questions | 60 | 30 (first 30, same as the agent's) |
| Wrong answers | 22 | 30 |

### Agent failures by cause (22 of 60)

| Cause | Count | Example | Planned fix |
| --- | --- | --- | --- |
| A. Wrong tool for a single customer's balance: called `list_overdue` (all customers) | 12 (13 calls, one right by coincidence) | "How much does Ali Traders owe me?" → `list_overdue(min_days=1)` → "PKR 2,865,040.00" (true: 605,222.00) | Tool descriptions that say `get_balance` covers one customer, including ageing; check on a dev question set |
| B. Wrong tool: called `search_invoices`, which returns invoice numbers but no amounts | 6 | "How much does Pak Steel owe me?" → lists invoice IDs, no total (true: 600,974.00) | Same as A; also return each invoice's outstanding amount from `search_invoices` |
| C. Right tool, figure misquoted | 3 | "Pak Steel 1–30 days overdue?" tool returned `128325.00`; reply said "PKR 1,283,250.00" | Code check that every amount in the reply appears in the tool result; otherwise answer from a template |
| D. Right tool, wrong bucket read | 1 | "Zeeshan Foods 61–90 days?" (true 0) reply said no 61–90 balance but put the whole balance in 90+ | Return the asked bucket directly (a `bucket` argument), so the model does not read the dict |

One wrong-tool case still produced the right figure by coincidence (Ali Traders 90+ days: only one overdue invoice of 90+ days belonged to Ali Traders).

### LLM-only failures (30 of 30)

| Cause | Count | Example (gold → answer) |
| --- | --- | --- |
| Wrong amount (balance, ageing bucket or overdue total) | 22 (19 of them off by more than 50%) | "Total outstanding 30+ days overdue?" 2,148,679.70 → 111,111.4 |
| Wrong count | 6 | "How many invoices overdue by at least 1 day?" 35 → 12 |
| Invented a non-zero amount when the true answer was 0 | 2 | "Khan Enterprises 90+ days overdue?" 0 → 125,929.6 |
| Within the wrong amounts: copied one invoice instead of summing | 3 | answered 123,428.0 (a single invoice's outstanding amount) for overdue totals of 1.5 to 2.1 million |

No fix is planned for the baseline: it exists to show why the product never lets the model compute money.
