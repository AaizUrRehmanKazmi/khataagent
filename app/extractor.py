"""Extraction service with swappable systems so they can be compared (rubric D3).

Systems:
  - "vlm":      image -> JSON via a vision-language model (Anthropic API)
  - "ocr_llm":  OCR text -> JSON via an LLM  (baseline B)
  - "ocr_rules": OCR text -> regex rules      (baseline A, no LLM)

Every call returns (ExtractedInvoice | None, RunInfo) so latency/cost/failures are logged.
"""
from __future__ import annotations

import base64
import json
import os
import re
import time
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Optional

from pydantic import ValidationError

from . import llm_local
from .schemas import ExtractedInvoice, Party, LineItem

PROMPT_VERSION = "v1"
MODEL = os.getenv("KHATA_MODEL", "claude-sonnet-5-5")

SYSTEM = (
    "You extract data from invoice images or text. Return ONLY a JSON object matching the schema. "
    "Dates as YYYY-MM-DD. Numbers as plain numerics without currency symbols or thousands separators. "
    "Copy values exactly as printed; never compute or correct totals. Use null when a field is absent."
)


@dataclass
class RunInfo:
    system: str
    latency_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    retries: int = 0
    error: Optional[str] = None
    raw: str = ""
    prompt_version: str = PROMPT_VERSION


def _parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON object in output")
    return json.loads(m.group(0))


def _to_invoice(text: str) -> ExtractedInvoice:
    return ExtractedInvoice.model_validate(_parse_json(text))


def _client():
    return llm_local.get_client(component="extraction", prompt_version=PROMPT_VERSION)


def _media_type(path: Path) -> str:
    return {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".webp": "image/webp"}.get(path.suffix.lower(), "image/png")


def _call_llm(content: list, error_hint: str | None = None) -> tuple[str, int, int]:
    msgs = [{"role": "user", "content": content}]
    if error_hint:
        msgs[0]["content"] = content + [{"type": "text", "text":
            f"Your previous output failed validation: {error_hint}. Return corrected JSON only."}]
    r = _client().messages.create(model=llm_local.resolve_model(None, MODEL), max_tokens=2000, system=SYSTEM + "\nSchema: "
                                  + json.dumps(ExtractedInvoice.model_json_schema()),
                                  messages=msgs)
    return r.content[0].text, r.usage.input_tokens, r.usage.output_tokens


def extract_vlm(image_path: str, max_retries: int = 1) -> tuple[Optional[ExtractedInvoice], RunInfo]:
    p = Path(image_path)
    b64 = base64.b64encode(p.read_bytes()).decode()
    content = [{"type": "image", "source": {"type": "base64", "media_type": _media_type(p), "data": b64}},
               {"type": "text", "text": "Extract the invoice."}]
    info = RunInfo("vlm")
    t0, hint = time.time(), None
    for attempt in range(max_retries + 1):
        try:
            text, i, o = _call_llm(content, hint)
            info.input_tokens += i
            info.output_tokens += o
            info.raw = text
            info.retries = attempt
            inv = _to_invoice(text)
            info.latency_s = time.time() - t0
            return inv, info
        except (ValidationError, ValueError, json.JSONDecodeError) as e:
            hint = str(e)[:400]
            info.error = hint
        except Exception as e:  # API/network failure
            info.error = f"api: {e}"
            break
    info.latency_s = time.time() - t0
    return None, info


def ocr_text(image_path: str) -> str:
    import pytesseract
    from PIL import Image
    return pytesseract.image_to_string(Image.open(image_path))


def extract_ocr_llm(image_path: str, max_retries: int = 1) -> tuple[Optional[ExtractedInvoice], RunInfo]:
    info = RunInfo("ocr_llm")
    t0, hint = time.time(), None
    try:
        text = ocr_text(image_path)
    except Exception as e:
        info.error = f"ocr: {e}"
        info.latency_s = time.time() - t0
        return None, info
    content = [{"type": "text", "text": f"Invoice OCR text:\n{text}"}]
    for attempt in range(max_retries + 1):
        try:
            out, i, o = _call_llm(content, hint)
            info.input_tokens += i
            info.output_tokens += o
            info.raw = out
            info.retries = attempt
            inv = _to_invoice(out)
            info.latency_s = time.time() - t0
            return inv, info
        except (ValidationError, ValueError, json.JSONDecodeError) as e:
            hint = str(e)[:400]
            info.error = hint
        except Exception as e:
            info.error = f"api: {e}"
            break
    info.latency_s = time.time() - t0
    return None, info


_NUM = r"([0-9][0-9,]*\.?[0-9]*)"


def _num(s: str) -> Decimal:
    return Decimal(s.replace(",", ""))


def parse_rules(text: str) -> ExtractedInvoice:
    """Baseline A: regex/heuristics over OCR text. Deliberately simple."""
    def find(pattern):
        m = re.search(pattern, text, re.I)
        return m.group(1).strip() if m else None

    inv_no = find(r"invoice\s*(?:no|number|#)[:.\s#]*([A-Za-z0-9\-/]+)") or ""
    dt = find(r"date[:\s]*([0-9]{4}-[0-9]{2}-[0-9]{2})")
    total = find(r"grand\s*total[^0-9]*" + _NUM) or find(r"total[^0-9]*" + _NUM)
    tax = find(r"(?:tax|gst|vat)[^0-9]*" + _NUM) or "0"
    sub = find(r"sub\s*total[^0-9]*" + _NUM)
    cust = find(r"(?:bill(?:ed)?\s*to|customer)[:\s]*(.+)") or ""
    supp = find(r"(?:from|supplier)[:\s]*(.+)") or (text.strip().splitlines() or [""])[0]
    try:
        t = _num(total) if total else Decimal("0")
        return ExtractedInvoice(
            supplier=Party(name=supp), customer=Party(name=cust), invoice_no=inv_no,
            issue_date=date.fromisoformat(dt) if dt else date(1970, 1, 1),
            subtotal=_num(sub) if sub else t - _num(tax), tax=_num(tax), total=t)
    except (InvalidOperation, ValueError, ValidationError) as e:
        raise ValueError(str(e))


def extract_ocr_rules(image_path: str) -> tuple[Optional[ExtractedInvoice], RunInfo]:
    info = RunInfo("ocr_rules")
    t0 = time.time()
    try:
        inv = parse_rules(ocr_text(image_path))
    except Exception as e:
        info.error = str(e)[:300]
        inv = None
    info.latency_s = time.time() - t0
    return inv, info


SYSTEMS = {"vlm": extract_vlm, "ocr_llm": extract_ocr_llm, "ocr_rules": extract_ocr_rules}
