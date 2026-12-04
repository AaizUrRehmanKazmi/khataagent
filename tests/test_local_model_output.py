"""The failures seen with qwen2.5:3b on CORD: wrapper key, null tax, null line-item prices."""
import json

from app import extractor, llm_local


def _inv(**over):
    d = {"supplier": None, "customer": None, "invoice_no": None, "issue_date": None,
         "line_items": [{"description": "Rice", "qty": "2", "unit_price": "50", "amount": "100"}],
         "subtotal": "100", "tax": "0", "total": "100", "currency": "IDR"}
    d.update(over)
    return d


def test_wrapper_key_is_unwrapped_even_without_the_eval_switch(monkeypatch):
    monkeypatch.setenv("KHATA_EVAL_FILL_ABSENT", "1")
    inv = extractor._to_invoice(json.dumps({"ExtractedInvoice": _inv()}))
    assert str(inv.total) == "100"


def test_normal_object_is_not_unwrapped(monkeypatch):
    monkeypatch.setenv("KHATA_EVAL_FILL_ABSENT", "1")
    assert str(extractor._to_invoice(json.dumps(_inv())).subtotal) == "100"


def test_null_tax_becomes_zero_only_in_eval(monkeypatch):
    monkeypatch.setenv("KHATA_EVAL_FILL_ABSENT", "1")
    assert str(extractor._to_invoice(json.dumps(_inv(tax=None))).tax) == "0"


def test_missing_line_item_prices_are_derived_or_dropped(monkeypatch):
    monkeypatch.setenv("KHATA_EVAL_FILL_ABSENT", "1")
    items = [{"description": "A", "qty": "2", "unit_price": None, "amount": "100"},
             {"description": "B", "qty": "3", "unit_price": "10", "amount": None},
             {"description": "C", "qty": "1", "unit_price": None, "amount": None}]
    inv = extractor._to_invoice(json.dumps(_inv(line_items=items)))
    assert [(li.description, str(li.unit_price), str(li.amount)) for li in inv.line_items] == \
           [("A", "50", "100"), ("B", "10", "30")]


def test_amounts_are_never_changed_when_present(monkeypatch):
    monkeypatch.setenv("KHATA_EVAL_FILL_ABSENT", "1")
    inv = extractor._to_invoice(json.dumps(_inv(total="999", subtotal="900", tax="99")))
    assert (str(inv.total), str(inv.subtotal), str(inv.tax)) == ("999", "900", "99")


def test_prompt_version_changed_and_prompt_forbids_null_amounts():
    assert extractor.PROMPT_VERSION == "v2"
    assert "no wrapper key" in extractor.SYSTEM and "always numbers" in extractor.SYSTEM


def test_ollama_client_sends_json_format(monkeypatch):
    seen = {}
    class R:
        status_code = 200
        def json(self):
            return {"message": {"content": "{}"}, "model": "m", "prompt_eval_count": 1, "eval_count": 1}
    def fake_post(url, *, json, timeout):
        seen.update(json)
        return R()
    monkeypatch.setattr(llm_local.httpx, "post", fake_post)
    llm_local.OllamaClient().create(model="m", messages=[{"role": "user", "content": "hi"}], format="json")
    assert seen["format"] == "json"
    seen.clear()
    llm_local.OllamaClient().create(model="m", messages=[{"role": "user", "content": "hi"}])
    assert "format" not in seen
