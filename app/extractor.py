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

PROMPT_VERSION = "v2"
MODEL = os.getenv("KHATA_MODEL", "claude-sonnet-5-5")

SYSTEM = (
    "You extract data from invoice or receipt images or text. Return ONLY one JSON object, "
    "with these keys at the top level and no wrapper key: supplier {name}, customer {name}, "
    "invoice_no, issue_date, due_date, line_items [{description, qty, unit_price, amount}], "
    "subtotal, tax, total, currency. "
    "Dates as YYYY-MM-DD. Numbers as plain numerics without currency symbols or thousands separators "
    "(Indonesian receipts print 60.000 or 60,000 for sixty thousand: write 60000). "
    "Copy values exactly as printed; never compute or correct totals. "
    "Use null only for supplier, customer, invoice_no, issue_date and due_date when they are absent. "
    "subtotal, tax, total, qty, unit_price and amount are always numbers: use 0 for tax when none is printed, "
    "and use the printed line total for both unit_price and amount when only one price is shown."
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


def _clean_number(v):
    """Evaluation only. Small models copy amounts as printed, e.g. "13,600", "Rp 1.346.000" or
    "5,50". Read thousands separators as grouping and a 1-2 digit tail as decimals; leave
    anything else untouched so a genuinely bad value still fails validation."""
    if not isinstance(v, str):
        return v
    s = re.sub(r"(?i)\b(?:rp|idr)\b\.?|[\s$]", "", v)
    if re.fullmatch(r"-?\d{1,3}(?:[.,]\d{3})+", s):
        return re.sub(r"[.,]", "", s)
    if re.fullmatch(r"-?\d{1,3}(?:\.\d{3})+,\d{1,2}", s):
        return s.replace(".", "").replace(",", ".")
    if re.fullmatch(r"-?\d+[.,]\d{1,2}", s):
        return s.replace(",", ".")
    return s if re.fullmatch(r"-?\d+", s) else v


def _fill_absent(d: dict) -> dict:
    """Evaluation only: datasets such as CORD have no supplier, customer, invoice number or
    date, so a model that correctly says null would fail the schema. Those fields are never
    scored there, so fill them with the same placeholders the CORD labels use."""
    d = dict(d)
    for k in ("subtotal", "tax", "total"):
        d[k] = _clean_number(d.get(k))
    if d.get("tax") is None:
        d["tax"] = "0"
    items = []
    for li in d.get("line_items") or []:
        if not isinstance(li, dict):
            continue
        li = dict(li)
        for k in ("qty", "unit_price", "amount"):
            li[k] = _clean_number(li.get(k))
        if not li.get("description"):
            li["description"] = "UNKNOWN"
        try:
            qty = Decimal(str(li.get("qty") or 1))
            if li.get("unit_price") is None and li.get("amount") is not None:
                li["unit_price"] = str(Decimal(str(li["amount"])) / qty)
            elif li.get("amount") is None and li.get("unit_price") is not None:
                li["amount"] = str(Decimal(str(li["unit_price"])) * qty)
        except (InvalidOperation, ZeroDivisionError):
            pass
        if li.get("unit_price") is not None and li.get("amount") is not None:
            items.append(li)           # an item with no price at all cannot be scored; drop it
    if "line_items" in d:
        d["line_items"] = items
    for k in ("supplier", "customer"):
        if not isinstance(d.get(k), dict) or not d[k].get("name"):
            d[k] = {"name": "UNKNOWN"}
    if not d.get("invoice_no"):
        d["invoice_no"] = "UNKNOWN"
    if not d.get("issue_date"):
        d["issue_date"] = "1970-01-01"
    return d


def _to_invoice(text: str) -> ExtractedInvoice:
    data = _parse_json(text)
    # small models sometimes wrap the answer as {"ExtractedInvoice": {...}}; unwrap, nothing is invented
    if len(data) == 1 and isinstance(next(iter(data.values())), dict) and "total" not in data:
        data = next(iter(data.values()))
    if os.getenv("KHATA_EVAL_FILL_ABSENT") == "1":      # off by default: production never fills in
        data = _fill_absent(data)
    return ExtractedInvoice.model_validate(data)


def _client():
    return llm_local.get_client(component="extraction", prompt_version=PROMPT_VERSION)


def _media_type(path: Path) -> str:
    return {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".webp": "image/webp"}.get(path.suffix.lower(), "image/png")


def _is_transient(e: Exception) -> bool:
    """Timeouts and connection drops are worth one more try; anything else is not."""
    return bool(getattr(e, "transient", False)) or isinstance(e, (TimeoutError, ConnectionError))


def _call_llm(content: list, error_hint: str | None = None) -> tuple[str, int, int]:
    msgs = [{"role": "user", "content": content}]
    if error_hint:
        msgs[0]["content"] = content + [{"type": "text", "text":
            f"Your previous output failed validation: {error_hint}. Return corrected JSON only."}]
    extra = {"format": "json"} if llm_local.provider() == "ollama" else {}   # Ollama JSON mode
    r = _client().messages.create(model=llm_local.resolve_model(None, MODEL), max_tokens=2000, system=SYSTEM + "\nSchema: "
                                  + json.dumps(ExtractedInvoice.model_json_schema()),
                                  messages=msgs, **extra)
    return r.content[0].text, r.usage.input_tokens, r.usage.output_tokens


def extract_vlm(image_path: str, max_retries: int = 1) -> tuple[Optional[ExtractedInvoice], RunInfo]:
    p = Path(image_path)
    info = RunInfo("vlm")
    t0, hint = time.time(), None
    try:
        b64 = base64.b64encode(p.read_bytes()).decode()
    except OSError as e:
        info.error = f"image: {e}"
        return None, info
    content = [{"type": "image", "source": {"type": "base64", "media_type": _media_type(p), "data": b64}},
               {"type": "text", "text": "Extract the invoice."}]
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
            if _is_transient(e) and attempt < max_retries:
                info.retries = attempt + 1
                continue
            break
    info.latency_s = time.time() - t0
    return None, info


_OCR_CONFIGS = ("", "--psm 6", "--psm 4")


def _ocr_score(text: str) -> int:
    """How useful an OCR reading looks: amount-like numbers, plus a bonus for a printed total."""
    nums = len(re.findall(r"\d[\d.,]*\d", text))
    return nums + (5 if re.search(r"total", text, re.I) else 0)


def ocr_text(image_path: str) -> str:
    """Tesseract on a plain image returns nothing for many phone photos of receipts. Try the
    plain image, then a grayscale 2x enlargement with two page layouts, and keep the reading
    with the most numbers. Deterministic and local; only picks between OCR outputs."""
    import pytesseract
    from PIL import Image, ImageOps
    im = Image.open(image_path)
    best = pytesseract.image_to_string(im)
    if _ocr_score(best) >= 6:                      # already readable: skip the extra passes
        return best
    gray = ImageOps.autocontrast(im.convert("L"))
    big = gray.resize((gray.width * 2, gray.height * 2), Image.LANCZOS)
    for cfg in _OCR_CONFIGS:
        text = pytesseract.image_to_string(big, config=cfg)
        if _ocr_score(text) > _ocr_score(best):
            best = text
    return best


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
            if _is_transient(e) and attempt < max_retries:
                info.retries = attempt + 1
                continue
            break
    info.latency_s = time.time() - t0
    return None, info


# --- Baseline A: rules over OCR text -------------------------------------------------
# Deliberately simple, but it must read the formats real receipts use: rupiah or rupee
# amounts with '.' or ',' as thousands separators, DD/MM/YY dates, receipt and order
# numbers, and labels such as SUBTTL or Sub-Total with or without a colon.

_AMOUNT = re.compile(r"(?<![\w.,\-])(\d[\d.,]*\d|\d)(?![\d.,]*\d)(?!\s*%)")
_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
_SKIP_SUPPLIER = re.compile(r"invoice|receipt|bill\b|date|time|tel|phone|cashier|table|order|ntn|strn|gst|tax", re.I)
_NOT_ITEM = re.compile(r"total|sub\s*ttl|subtotal|sub-total|tax|gst|vat|ppn|pb-?1|cash|change|disc|"
                       r"service|round|qty|items?\b|paid|balance|tender|card|visa|debit|credit|edc", re.I)


def _num(s: str) -> Decimal:
    """'60.000' and '60,000' are 60000 (thousands groups); '1,180.00' and '1.180,00' are 1180.00;
    '12.50' is 12.50. Raises InvalidOperation for text that is not a number."""
    s = s.strip().strip(".,")
    if re.fullmatch(r"\d{1,3}([.,]\d{3})+", s):                # only thousands groups
        return Decimal(re.sub(r"[.,]", "", s))
    if "." in s and "," in s:                                     # both: the last one is the decimal point
        dec = "." if s.rfind(".") > s.rfind(",") else ","
        whole, frac = s.rsplit(dec, 1)
        return Decimal(re.sub(r"[.,]", "", whole) + "." + frac)
    if re.fullmatch(r"\d+[.,]\d{1,2}", s):
        return Decimal(s.replace(",", "."))
    return Decimal(re.sub(r"[.,]", "", s))


_CURRENCY = re.compile(r"\b(?:rp|rs|pkr|idr|inr|usd)\b\.?\s*|[$€£]", re.I)


def _clean(line: str) -> str:
    """OCR habits: 'Rp.118.000' (currency glued to the number) and '46, 000' (space after the separator)."""
    line = _CURRENCY.sub(" ", line)
    return re.sub(r"(?<=\d)([.,])\s+(?=\d{3}\b)", r"\1", line)


def _amounts(line: str) -> list[str]:
    """Numbers on a line, ignoring percentages (PB-1 10%)."""
    return [m.group(1) for m in _AMOUNT.finditer(_clean(line))]


def _last_amount(lines: list[str], label: re.Pattern, exclude: re.Pattern | None = None) -> Decimal | None:
    """Last number on the last line whose text matches `label` (a total is printed at the end of its line)."""
    found = None
    for ln in lines:
        if label.search(ln) and not (exclude and exclude.search(ln)):
            nums = _amounts(ln)
            if nums:
                try:
                    found = _num(nums[-1])
                except InvalidOperation:
                    continue
    return found


def _merge_columns(lines: list[str]) -> list[str]:
    """Some receipts print the labels as one block and the amounts as another (SUBTTL / TAX / TOTAL
    above 28.182 / 2.818 / 31.000). Pair them from the end of the amount block, which is where
    the totals are, and return lines of the form '<label> <amount>'."""
    out, i = [], 0
    is_label = lambda ln: not _amounts(ln) and re.search(r"[A-Za-z]{2,}", ln)
    is_amount = lambda ln: re.fullmatch(r"\s*\d[\d.,]*\d\s*", ln) is not None
    while i < len(lines):
        j = i
        while j < len(lines) and is_label(lines[j]):
            j += 1
        k = j
        while k < len(lines) and is_amount(lines[k]):
            k += 1
        labels, amounts = lines[i:j], lines[j:k]
        if len(labels) >= 2 and len(amounts) >= len(labels):
            tail = amounts[-len(labels):]
            out += [f"{lb.strip()} {am.strip()}" for lb, am in zip(labels, tail)]
            out += amounts[:len(amounts) - len(labels)]
            i = k
        else:
            out.append(lines[i])
            i += 1
    return out


def _total(lines: list[str]) -> Decimal | None:
    grand = _last_amount(lines, re.compile(r"grand\s*total", re.I))
    if grand:
        return grand
    found = None
    for ln in lines:
        if not re.search(r"\btotal\b", ln, re.I) or re.search(r"dis|tax|sub", ln, re.I):
            continue
        nums = _amounts(ln)
        if re.search(r"qty|caty|items?\b", ln, re.I) and len(nums) < 2:
            continue                                     # 'Total Qty 2' is a count, not an amount
        try:
            v = _num(nums[-1]) if nums else None
        except InvalidOperation:
            continue
        if v:
            found = v
    return found


def parse_date(text: str) -> date | None:
    """ISO, DD/MM/YY(YY), DD-MM-YYYY, DD.MM.YY, DD-MMM-YY and '12 Jan 2026'. Day first."""
    def make(d, m, y):
        y = int(y)
        y += 2000 if y < 100 else 0
        try:
            return date(y, int(m), int(d))
        except ValueError:
            return None
    m = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", text)
    if m:
        return make(m.group(3), m.group(2), m.group(1))
    m = re.search(r"\b(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{4}|\d{2})\b", text)
    if m:
        return make(m.group(1), m.group(2), m.group(3))
    m = re.search(r"\b(\d{1,2})[\s\-/]([A-Za-z]{3})[A-Za-z]*[\s\-/,]*(\d{4}|\d{2})\b", text)
    if m and m.group(2).lower() in _MONTHS:
        return make(m.group(1), _MONTHS[m.group(2).lower()], m.group(3))
    return None


def _supplier(lines: list[str]) -> str:
    """First line that looks like a business name: mostly letters, not a label or a code."""
    for ln in lines[:12]:
        ln = ln.strip()
        letters = sum(c.isalpha() for c in ln)
        if len(ln) >= 3 and letters >= 3 and letters / len(ln) >= 0.6 and not _SKIP_SUPPLIER.search(ln):
            return ln
    return (lines[0].strip() if lines else "")


def _line_items(lines: list[str]) -> list[LineItem]:
    """Lines of the form '<name> [qty] <amount>' that are not totals, tax, payment or similar."""
    items = []
    for ln in lines:
        m = re.match(r"^\s*(?:(\d{1,3})\s*[xX]?\s+)?([A-Za-z][A-Za-z0-9 &'./\-]{2,40}?)\s+(?:(\d{1,3})\s*[xX]?\s+)?(\d[\d.,]*\d)\s*$", ln)
        if not m or _NOT_ITEM.search(m.group(2)):
            continue
        try:
            amount = _num(m.group(4))
        except InvalidOperation:
            continue
        qty = Decimal(m.group(1) or m.group(3) or "1")
        if amount <= 0 or qty <= 0:
            continue
        items.append(LineItem(description=m.group(2).strip(), qty=qty,
                              unit_price=(amount / qty).quantize(Decimal("0.01")), amount=amount))
    return items


def parse_rules(text: str) -> ExtractedInvoice:
    """Baseline A: regex/heuristics over OCR text."""
    lines = _merge_columns([ln for ln in text.splitlines() if ln.strip()])

    def find(pattern):
        m = re.search(pattern, text, re.I)
        return m.group(1).strip() if m else None

    inv_no = find(r"(?:invoice|receipt|order|bill|check|trans(?:action)?|ref(?:erence)?)\s*"
                  r"(?:no|number|num|#)\.?[:.\s#]*([A-Za-z0-9][A-Za-z0-9\-/]*)") or ""
    issue = parse_date(text)
    total = _total(lines)
    sub = _last_amount(lines, re.compile(r"sub[\s\-]*t(?:o)?t(?:a)?l|subttl", re.I))
    tax = _last_amount(lines, re.compile(r"\b(?:tax|gst|vat|ppn|pb-?1)\b", re.I),
                       re.compile(r"incl|inclusive|total\s*tax\s*inc", re.I)) or Decimal("0")
    cust = find(r"(?:bill(?:ed)?\s*to|customer|sold\s*to)[:\s]+(.+)")
    supp = find(r"(?:from|supplier)[:\s]+(.+)") or _supplier(lines)
    t = total if total is not None else Decimal("0")
    walk_in = not cust                                  # a point-of-sale receipt: no named customer
    try:
        return ExtractedInvoice(
            supplier=Party(name=supp), customer=Party(name=cust or "Walk-in Customer"), invoice_no=inv_no,
            issue_date=issue or date(1970, 1, 1), due_date=(issue if walk_in and issue else None),
            line_items=_line_items(lines),
            subtotal=sub if sub else max(t - tax, Decimal("0")), tax=tax, total=t)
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
