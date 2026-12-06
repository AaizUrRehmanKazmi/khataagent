# The agreement statistics used for the human evaluation (rubric D6), checked on
# small cases with known answers.
import math

from eval import human_eval as he


def test_cohen_kappa_known_values():
    assert he.cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0], [0, 1]) == 1.0
    assert he.cohen_kappa([1, 0, 1, 0], [0, 1, 0, 1], [0, 1]) == -1.0
    # 3 of 4 agree; rater a says 1 half the time, rater b a quarter: po = 0.75, pe = 0.5, kappa = 0.5
    assert math.isclose(he.cohen_kappa([1, 1, 0, 0], [1, 0, 0, 0], [0, 1]), 0.5)


def test_fleiss_kappa_perfect_and_textbook_example():
    assert he.fleiss_kappa([[1, 1, 1], [0, 0, 0], [1, 1, 1]], [0, 1]) == 1.0
    # worked by hand: item agreement 1/3, 1, 1, 1/3 so P = 2/3; label share 0.5 each so Pe = 0.5
    assert math.isclose(he.fleiss_kappa([[1, 1, 0], [1, 1, 1], [0, 0, 0], [0, 1, 0]], [0, 1]), 1 / 3)


def test_agreement_reports_auto_scorer_check():
    key = [{"item": "chat-01", "component": "chat", "auto_correct": 1},
           {"item": "chat-02", "component": "chat", "auto_correct": 0}]
    sheets = {"a": {"chat-01": {"correct": 1, "grounded": 1, "clarity": 3}, "chat-02": {"correct": 0, "grounded": 1, "clarity": 2}},
              "b": {"chat-01": {"correct": 1, "grounded": 1, "clarity": 3}, "chat-02": {"correct": 0, "grounded": 0, "clarity": 2}}}
    out = he.agreement(sheets, key)
    assert out["criteria"]["correct"]["fleiss_kappa"] == 1.0
    assert out["auto_scorer_vs_humans"] == {"n": 2, "agreement": 1.0, "cohen_kappa": 1.0}


def test_two_raters_who_disagree_give_no_majority():
    assert he._majority([1, 0], [0, 1]) is None
    assert he._majority([1, 1, 0], [0, 1]) == 1
    assert he._majority([1, 2, 3], [1, 2, 3]) is None
    key = [{"item": "c1", "component": "chat", "auto_correct": 1},
           {"item": "c2", "component": "chat", "auto_correct": 0}]
    sheets = {"a": {"c1": {"correct": 1, "grounded": 1, "clarity": 3}, "c2": {"correct": 1, "grounded": 1, "clarity": 2}},
              "b": {"c1": {"correct": 1, "grounded": 1, "clarity": 3}, "c2": {"correct": 0, "grounded": 1, "clarity": 2}}}
    res = he.agreement(sheets, key)
    # c2 is a tie on correct, so only c1 counts towards the mean and the auto-scorer check
    assert res["criteria"]["correct"]["no_majority"] == 1
    assert res["criteria"]["correct"]["mean_rating"] == 1.0
    assert res["auto_scorer_vs_humans"]["n"] == 1


def test_agree_skips_a_sheet_nobody_has_filled_in(tmp_path, monkeypatch):
    import csv
    import json
    import sys
    key = [{"item": "c1", "component": "chat", "auto_correct": 1}]
    (tmp_path / "key.json").write_text(json.dumps(key), encoding="utf-8")
    for name, vals in (("a", ["1", "1", "3"]), ("b", ["1", "1", "2"]), ("c", ["", "", ""])):
        with (tmp_path / f"sheet_{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["instructions"])
            w.writerow(["item", "component", "input", "facts", "output", "correct", "grounded", "clarity"])
            w.writerow(["c1", "chat", "q", "f", "o", *vals])
    monkeypatch.setattr(he, "SHEETS", tmp_path)
    out = tmp_path / "res.json"
    monkeypatch.setattr(sys, "argv", ["human_eval", "agree", "--out", str(out)])
    he.main()
    res = json.loads(out.read_text(encoding="utf-8"))
    assert res["raters"] == ["a", "b"] and res["skipped_unrated"] == ["c"]
    assert res["criteria"]["correct"]["n_rated_by_all"] == 1
