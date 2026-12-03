# Acceptance criteria that had no direct test (found by scripts/functional_report.py):
# F1 upload size limit and server-side names, F2 the extractor's retry with the
# validation error, and F8 statistics matching the run log.
import base64
import json
from types import SimpleNamespace

from tests.test_api import inv, make_client  # noqa: F401  (pytest fixture)

PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")


def test_f1_upload_over_10_mb_is_rejected_and_files_get_server_names(make_client, tmp_path):
    c = make_client([inv()])
    big = PNG + b"\0" * (10 * 1024 * 1024)
    assert c.post("/invoices", files={"file": ("big.png", big, "image/png")}).status_code == 413
    r = c.post("/invoices", files={"file": ("../../evil name.png", PNG, "image/png")})
    assert r.status_code == 200
    stored = [p.name for p in (tmp_path / "up").iterdir()]
    assert len(stored) == 1 and "evil" not in stored[0] and stored[0].endswith(".png")


def test_f2_extractor_retries_once_with_the_validation_error(monkeypatch, tmp_path):
    from app import extractor
    good = inv().model_dump_json()
    seen = []

    class Client:
        def __init__(self):
            self.messages = self

        def create(self, **kw):
            seen.append(kw["messages"][0]["content"])
            text = "not json at all" if len(seen) == 1 else good
            return SimpleNamespace(content=[SimpleNamespace(text=text)],
                                   usage=SimpleNamespace(input_tokens=10, output_tokens=5))

    monkeypatch.setattr(extractor, "_client", lambda: Client())
    img = tmp_path / "x.png"
    img.write_bytes(PNG)
    result, info = extractor.extract_vlm(str(img))
    assert result is not None and info.retries == 1 and len(seen) == 2
    # the second request carries the error from the first attempt
    assert "failed validation" in json.dumps(seen[1])


def test_f8_stats_match_the_extraction_run_log(make_client):
    c = make_client([inv("A-1"), inv("A-2", total_override=999), None, inv("A-3")])
    for i in range(4):
        c.post("/invoices", files={"file": (f"i{i}.png", PNG, "image/png")})
    s = c.get("/stats").json()
    assert s["runs"] == 4
    assert s["outcomes"] == {"auto_accepted": 2, "queued_validation_failed": 1, "queued_extraction_failed": 1}
    assert s["auto_accept_rate"] == 0.5
