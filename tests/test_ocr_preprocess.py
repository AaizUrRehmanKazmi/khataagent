from PIL import Image

from app import extractor


def _fake(monkeypatch, plain, big_by_cfg):
    import pytesseract
    calls = []
    def fake(img, config=""):
        calls.append((img.mode, config))
        return plain if img.mode == "RGB" else big_by_cfg.get(config, "")
    monkeypatch.setattr(pytesseract, "image_to_string", fake)
    return calls


def test_readable_image_uses_only_the_plain_pass(monkeypatch, tmp_path):
    p = tmp_path / "a.png"; Image.new("RGB", (30, 30), "white").save(p)
    calls = _fake(monkeypatch, "A 1,000\nB 2,000\nC 3,000\nTOTAL 6,000\nCASH 6,000\n", {})
    assert "TOTAL 6,000" in extractor.ocr_text(str(p)) and len(calls) == 1


def test_empty_plain_reading_falls_back_to_enlarged_gray_and_keeps_the_best(monkeypatch, tmp_path):
    p = tmp_path / "b.png"; Image.new("RGB", (30, 30), "white").save(p)
    calls = _fake(monkeypatch, "", {"": "noise", "--psm 6": "TOTAL 91000\nCASH 91000", "--psm 4": "91000"})
    assert extractor.ocr_text(str(p)) == "TOTAL 91000\nCASH 91000"
    assert all(m == "L" for m, _ in calls[1:]) and len(calls) == 4


def test_score_prefers_more_numbers_and_a_total():
    assert extractor._ocr_score("TOTAL 91000") > extractor._ocr_score("junk 91000")
    assert extractor._ocr_score("") == 0
