# Performance and cost of the running system (rubric D7): sends real chat questions to
# a deployment over HTTP and reports latency (median and 95th percentile), the failure
# rate (HTTP errors and timeouts), the fallback rate (503 "model unavailable" answers)
# and the cost per request, read from the server's own /llm-stats log.
#
#   python scripts/measure_deployed.py --base http://127.0.0.1:8000 --n 30 --label local
#   python scripts/measure_deployed.py --base https://<public-link> --n 30 --label deployed
#
# Questions are taken from the dev split of the chat benchmark (never the test split),
# cycling through it. The deployment needs the demo ledger loaded for answers to be
# meaningful; latency and failure numbers are valid either way.
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


def pct(vals: list[float], q: float) -> float:
    vals = sorted(vals)
    return vals[min(len(vals) - 1, int(q * len(vals)))] if vals else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--timeout", type=float, default=120)
    ap.add_argument("--label", default="deployed")
    a = ap.parse_args()
    base = a.base.rstrip("/")
    qs = [q["q"] for q in json.loads((ROOT / "data/chat_eval/chat_queries_v2.json").read_text(encoding="utf-8"))
          if q["split"] == "dev"]
    client = httpx.Client(timeout=a.timeout)
    health = client.get(f"{base}/health").status_code
    before = client.get(f"{base}/llm-stats", params={"recent": 0}).json()
    rows = []
    for i in range(a.n):
        q = qs[i % len(qs)]
        t0 = time.perf_counter()
        try:
            r = client.post(f"{base}/chat", json={"question": q})
            status = r.status_code
        except httpx.HTTPError as e:
            status = f"{type(e).__name__}"
        rows.append({"q": q, "status": status, "latency_s": round(time.perf_counter() - t0, 3)})
        print(f"[{i + 1}/{a.n}] {status} {rows[-1]['latency_s']:.1f}s", flush=True)
    after = client.get(f"{base}/llm-stats", params={"recent": 0}).json()

    def totals(s):
        g = [x for x in s["groups"] if x["kind"] == "llm" and x["component"] == "chat"]
        return sum(x["calls"] for x in g), sum(x["cost_usd"] for x in g), sum(x["errors"] for x in g)

    calls0, cost0, err0 = totals(before)
    calls1, cost1, err1 = totals(after)
    ok = [r for r in rows if r["status"] == 200]
    lat = [r["latency_s"] for r in ok]
    res = {"label": a.label, "base": base, "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "health_status": health, "n_requests": len(rows), "n_ok": len(ok),
           "latency_p50_s": pct(lat, 0.5), "latency_p95_s": pct(lat, 0.95),
           "latency_mean_s": round(statistics.mean(lat), 3) if lat else None,
           "failure_rate": sum(r["status"] not in (200, 503) for r in rows) / len(rows),
           "fallback_rate": sum(r["status"] == 503 for r in rows) / len(rows),
           "model_calls": calls1 - calls0, "model_call_errors": err1 - err0,
           "model_calls_per_request": round((calls1 - calls0) / len(rows), 2),
           "cost_usd_total": round(cost1 - cost0, 6),
           "cost_usd_per_request": round((cost1 - cost0) / len(rows), 6), "rows": rows}
    out = ROOT / f"results/perf_{a.label}.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
