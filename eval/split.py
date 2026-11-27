"""Deterministic dev/test split.

The split is a pure function of the file name, so nobody can move an invoice between
dev and test after seeing results. Tune prompts ONLY on dev; report ONLY on test.
"""
import hashlib

DEV_PERCENT = 20


def assign_split(stem: str) -> str:
    h = int(hashlib.sha256(stem.encode("utf-8")).hexdigest()[:8], 16)
    return "dev" if h % 100 < DEV_PERCENT else "test"
