import pytest


# Each test writes its model and tool call log to its own temporary file, so tests
# never touch logs/ in the repo and can read back exactly what they logged.
@pytest.fixture(autouse=True)
def _isolated_llm_log(tmp_path, monkeypatch):
    monkeypatch.setenv("KHATA_LLM_LOG", str(tmp_path / "llm_calls.jsonl"))
    # search without the embedding model, so tests and CI never download it
    monkeypatch.setenv("KHATA_RETRIEVER", "bm25")
