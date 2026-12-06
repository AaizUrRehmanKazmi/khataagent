# KhataAgent Lean Canvas

Muhammad Abdullah · 23I-0509 · A4 pitch appendix

| Block | Pilot hypothesis |
| --- | --- |
| Problem | Retailers copy invoices by hand, reconcile credit balances in notebooks or spreadsheets, and follow up on overdue payments manually. |
| Customer segments | Independent Pakistani retailers and small wholesalers selling on credit. Early adopters are shop owners or bookkeepers who already collect invoice photos. |
| Unique value proposition | Turn an invoice photo into a checked ledger entry, see what is owed, and approve payment reminders from the same dashboard. |
| Solution | Extract invoices and queue doubtful entries for review. Keep balances in a SQLite ledger. Answer balance questions through ledger tools and let the owner approve overdue reminders. |
| Channels | Direct outreach to Islamabad and Rawalpindi merchants, referrals from bookkeepers, and demonstrations through local merchant networks. |
| Revenue streams | Limited trial followed by a proposed PKR 1,500 monthly subscription per shop. Set the invoice allowance after measuring usage and test a higher-volume tier only if demand supports it. |
| Cost structure | Local electricity and backups, optional CPU hosting, onboarding, and support. Local Ollama has no per-token API charge. The hosted pilot budget is an allowance pending a quote and performance check. |
| Key metrics | Median upload-to-ledger time, invoice correction rate, weekly active shops, reminder delivery rate, and trial-to-paid conversion. |
| Unfair advantage | A potential advantage is a permissioned dataset of local invoice layouts and common corrections, built with participating merchants. Collection is part of the pilot plan. |

## Pilot economics and funding

| Item | Planning assumption |
| --- | --- |
| Local monthly run | USD 2.72 incremental, assuming an existing laptop. Electricity example: 60 W × 2 hours/day × 30 days = 3.6 kWh at USD 0.20/kWh, or USD 0.72. Add a USD 2.00 backup allowance. |
| Hosted monthly run | Up to USD 45.00. Reserve up to USD 40 for CPU hosting and USD 5 for persistent backups. Confirm disk, RAM, access controls and model latency before selecting a host. |
| Funding request | **USD 120 for two months and 3–5 pilot shops.** USD 80 hosting, USD 10 backups, USD 20 onboarding and USD 10 contingency. |
| Pilot decision | Compare upload-to-ledger time with manual entry, record corrections and weekly usage, and ask trial shops whether they would pay the proposed price. |

The original [B8 proposal](../../proposal/b7_b8_b9_mabdullah.md#b8--funding-and-business) estimated USD 10.45/month under a Render and Claude API configuration. This A4 budget assumes Ollama and is an illustrative planning scenario. It excludes taxes, exchange fees, team labour and hardware purchase. Hosted costs and latency have yet to be measured. See [the evaluation report](../../docs/evaluation_report.md) for measured local results.
