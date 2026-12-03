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
