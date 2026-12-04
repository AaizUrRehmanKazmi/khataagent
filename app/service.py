"""Ingestion pipeline: extract -> validate (code) -> commit or review queue.

Trust rule: only invoices that pass every deterministic check reach the ledger
automatically. Anything else (schema failure, arithmetic mismatch, duplicate)
goes to the review queue for a human to correct and approve.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import date
from typing import Callable, Optional

from . import ledger
from .extractor import MODEL, SYSTEMS, RunInfo
from .schemas import ExtractedInvoice
from .validators import validate_invoice

Extractor = Callable[[str], tuple[Optional[ExtractedInvoice], RunInfo]]


def _log_run(con: sqlite3.Connection, source: str, info: RunInfo, outcome: str) -> None:
    con.execute(
        "INSERT INTO extraction_runs(source_file,system,prompt_version,model,latency_s,input_tokens,"
        "output_tokens,retries,outcome,error,created_on) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
        (source, info.system, info.prompt_version, MODEL, info.latency_s, info.input_tokens,
         info.output_tokens, info.retries, outcome, info.error, date.today().isoformat()))
    con.commit()


def _enqueue(con: sqlite3.Connection, source: str, system: str, reason: str,
             inv: Optional[ExtractedInvoice], raw: str = "") -> int:
    payload = inv.model_dump_json() if inv else json.dumps({"raw": raw})
    cur = con.execute(
        "INSERT INTO review_queue(source_file,system,reason,extracted_json,created_on) VALUES(?,?,?,?,?)",
        (source, system, reason, payload, date.today().isoformat()))
    con.commit()
    return cur.lastrowid


def process_invoice(con: sqlite3.Connection, image_path: str, system: str = "vlm",
                    extractor: Extractor | None = None, today: date | None = None) -> dict:
    fn = extractor or SYSTEMS[system]
    try:
        inv, info = fn(image_path)
    except Exception as e:   # an extractor must never crash ingestion; send the file to a human
        inv, info = None, RunInfo(system, error=f"extractor_crashed: {type(e).__name__}: {e}"[:300])

    if inv is None:
        qid = _enqueue(con, image_path, info.system, f"extraction_failed: {info.error}", None, info.raw)
        _log_run(con, image_path, info, "queued_extraction_failed")
        return {"status": "queued", "queue_id": qid, "reason": "extraction_failed"}

    result = validate_invoice(inv, today)
    if not result.ok:
        reason = "; ".join(f"{i.rule}: {i.message}" for i in result.issues)
        qid = _enqueue(con, image_path, info.system, reason, inv)
        _log_run(con, image_path, info, "queued_validation_failed")
        return {"status": "queued", "queue_id": qid, "reason": reason}

    try:
        iid = ledger.add_invoice(con, inv, source_file=image_path)
    except ledger.DuplicateInvoice as e:
        qid = _enqueue(con, image_path, info.system, f"duplicate: {e}", inv)
        _log_run(con, image_path, info, "queued_duplicate")
        return {"status": "queued", "queue_id": qid, "reason": "duplicate"}

    _log_run(con, image_path, info, "auto_accepted")
    return {"status": "accepted", "invoice_id": iid}


def approve_review_item(con: sqlite3.Connection, queue_id: int,
                        corrected: ExtractedInvoice, today: date | None = None) -> dict:
    """Human corrected the extraction; code re-validates before it touches the ledger."""
    row = con.execute("SELECT * FROM review_queue WHERE id=?", (queue_id,)).fetchone()
    if row is None:
        raise KeyError(queue_id)
    if row["status"] != "pending":
        raise ValueError("already resolved")
    result = validate_invoice(corrected, today)
    if not result.ok:
        return {"status": "still_invalid",
                "issues": [i.model_dump() for i in result.issues]}
    iid = ledger.add_invoice(con, corrected, source_file=row["source_file"])
    con.execute("UPDATE review_queue SET status='approved', resolved_invoice_id=? WHERE id=?",
                (iid, queue_id))
    con.commit()
    return {"status": "accepted", "invoice_id": iid}


def reject_review_item(con: sqlite3.Connection, queue_id: int) -> None:
    con.execute("UPDATE review_queue SET status='rejected' WHERE id=? AND status='pending'", (queue_id,))
    con.commit()


def pipeline_stats(con: sqlite3.Connection) -> dict:
    """Auto-accept rate etc. for the demo dashboard and rubric D5."""
    rows = con.execute("SELECT outcome, COUNT(*) n FROM extraction_runs GROUP BY outcome").fetchall()
    counts = {r["outcome"]: r["n"] for r in rows}
    total = sum(counts.values())
    lat = [r[0] for r in con.execute("SELECT latency_s FROM extraction_runs ORDER BY latency_s")]
    return {"runs": total, "outcomes": counts,
            "auto_accept_rate": counts.get("auto_accepted", 0) / total if total else 0.0,
            "latency_p50_s": lat[len(lat) // 2] if lat else 0.0}
