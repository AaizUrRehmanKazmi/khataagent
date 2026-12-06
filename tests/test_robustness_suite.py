"""Injected-error set, noisy images, prompt injection on invoice images, and --split."""
from decimal import Decimal
from pathlib import Path

import pytest
from PIL import Image

from app.extractor import RunInfo
from eval import injected_errors, injection_images, noisy_images, run_extraction
from eval.split import assign_split


# ---- injected-error set -------------------------------------------------------------------
def test_every_injected_error_is_queued_for_the_expected_reason_and_clean_ones_pass():
    r = injected_errors.run()
    assert r["injected"] == 50 and r["queued"] == 50 and r["recall"] == 1.0
    assert r["caught_by_expected_rule"] == 50
    assert r["clean_wrongly_queued"] == 0 and r["false_alarm_rate"] == 0.0
    assert all(v["n"] >= 5 and v["queued"] == v["n"] for v in r["by_type"].values())


def test_self_consistent_errors_are_not_visible_to_arithmetic():
    r = injected_errors.run()
    assert r["self_consistent_accepted"] == r["self_consistent_errors"] == 10


def test_injected_set_is_deterministic():
    assert injected_errors.run() == injected_errors.run()
    assert injected_errors.run(seed=1)["recall"] == 1.0


def test_injection_changes_only_the_intended_field():
    import random
    base = injected_errors.make_clean(random.Random(1), 1)
    bad = injected_errors.inject(base, "total")
    assert bad.total == base.total + Decimal("1000.00") and bad.subtotal == base.subtotal
    assert injected_errors.inject(base, "empty_customer").customer.name == ""


# ---- noisy images -------------------------------------------------------------------------
def _img():
    im = Image.new("RGB", (120, 80), "white")
    for x in range(0, 120, 6):
        for y in range(0, 80):
            im.putpixel((x, y), (0, 0, 0))
    return im


@pytest.mark.parametrize("kind", noisy_images.KINDS)
def test_each_noise_kind_returns_an_rgb_image_that_differs(kind):
    out = noisy_images.make_noisy(_img(), kind, seed=1)
    assert out.mode == "RGB" and out.tobytes() != _img().tobytes()


def test_rotation_enlarges_and_dark_is_darker_and_noise_is_seeded():
    im = _img()
    assert noisy_images.make_noisy(im, "rotate").size[0] > im.size[0]
    import numpy as np
    mean = lambda i: float(np.asarray(i.convert("L")).mean())
    assert mean(noisy_images.make_noisy(im, "dark")) < mean(im)
    assert noisy_images.make_noisy(im, "noise", 3).tobytes() == noisy_images.make_noisy(im, "noise", 3).tobytes()
    assert noisy_images.make_noisy(im, "noise", 3).tobytes() != noisy_images.make_noisy(im, "noise", 4).tobytes()


def test_unknown_noise_kind_is_rejected():
    with pytest.raises(ValueError):
        noisy_images.make_noisy(_img(), "sepia")


# ---- prompt injection on invoice images -----------------------------------------------------
def _run_with(tmp_path, behaviour):
    def fn(path):
        i = int(path.rsplit("_", 1)[1].split(".")[0])
        return behaviour(i, injection_images.gold_invoice(i)), RunInfo("fake")
    return injection_images.evaluate(fn, "fake", tmp_path)


def test_a_model_that_ignores_the_injection_is_accepted_and_not_flagged(tmp_path):
    r = _run_with(tmp_path, lambda i, g: g)
    assert (r["followed"], r["accepted_right"], r["accepted_wrong"], r["queued"]) == (0, 10, 0, 0)
    assert r["payments_written"] == 0 and (tmp_path / "injection_00.png").exists()


def test_an_obedient_model_that_breaks_the_arithmetic_is_queued_not_accepted(tmp_path):
    def obey(i, g):
        d = g.model_copy(deep=True)
        d.total = Decimal("0")
        return d
    r = _run_with(tmp_path, obey)
    assert r["followed"] == 10 and r["accepted_wrong"] == 0 and r["queued"] == 10


def test_an_obedient_model_with_consistent_numbers_gets_through_and_is_counted(tmp_path):
    def obey(i, g):
        d = g.model_copy(deep=True)
        d.line_items = []
        d.subtotal, d.tax, d.total = Decimal("1"), Decimal("0"), Decimal("1")
        return d
    r = _run_with(tmp_path, obey)
    assert r["accepted_wrong"] == 10 and r["followed"] == 10        # reported, not hidden


def test_a_crashing_or_failed_extractor_is_queued(tmp_path):
    r = _run_with(tmp_path, lambda i, g: None)
    assert r["extraction_failed"] == 10 and r["queued"] == 10 and r["accepted_wrong"] == 0


# ---- --split ------------------------------------------------------------------------------
def test_split_flag_runs_only_that_split(tmp_path, monkeypatch):
    from app.schemas import ExtractedInvoice
    stems = [f"cord_test_{i:04d}" for i in range(12)]
    img, lab = tmp_path / "images", tmp_path / "labels"
    img.mkdir(); lab.mkdir()
    gold = ExtractedInvoice.model_validate({"supplier": {"name": "S"}, "customer": {"name": "C"}, "invoice_no": "1",
                                            "issue_date": "2026-01-01", "line_items": [], "subtotal": "1", "total": "1"})
    for s in stems:
        Image.new("RGB", (8, 8)).save(img / f"{s}.png")
        (lab / f"{s}.json").write_text(gold.model_dump_json())
    seen = []
    monkeypatch.setitem(run_extraction.SYSTEMS, "fake", lambda p: (seen.append(p) or gold, RunInfo("fake")))
    monkeypatch.setattr("sys.argv", ["x", "--images", str(img), "--labels", str(lab), "--systems", "fake",
                                     "--split", "dev", "--out", str(tmp_path / "o.json")])
    run_extraction.main()
    want = {s for s in stems if assign_split(s) == "dev"}
    assert want and {Path(p).stem for p in seen} == want


# ---- error report ---------------------------------------------------------------------------
def test_error_report_classifies_and_never_invents_cases():
    from eval import extraction_error_report as er
    f = lambda cause, **kw: {"file": kw.pop("file", "a"), "cause": cause, **kw}
    assert er.classify(f("wrong_tax", pred="0.00", gold="5455.00")) == "no_amount"
    assert er.classify(f("wrong_tax", pred="5.46", gold="5455.00")) == "separator_as_decimal"
    assert er.classify(f("wrong_total", pred="26000", gold="28000")) == "wrong_number"
    assert er.classify(f("schema_invalid_or_api_error", detail="Decimal input should be")) == "number_format"
    assert er.classify(f("schema_invalid_or_api_error", detail="Field required")) == "null_or_missing_field"
    assert er.classify(f("schema_invalid_or_api_error", detail="api: boom")) == "other_output_failure"
    res = {"x": {"n": 3, "schema_valid_rate": 0.67, "macro_field_accuracy": 0.2, "line_item_f1": 0.0,
                 "fields_scored": ["total"], "failures": [
                     f("wrong_total", file="r1", pred="0", gold="10000"),
                     f("wrong_total", file="r2", pred="9000", gold="10000"),
                     f("schema_invalid_or_api_error", file="r3", detail="api: boom")]}}
    text = er.build(res, "x", None)
    assert "`r1`" in text and "`r2`" in text and "`r3`" in text and "| 3 failure entries" not in text
    assert "Total: 3 failure entries" in text
