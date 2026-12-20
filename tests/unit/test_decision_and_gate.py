import numpy as np
import pytest

from classops.api.service import decide
from classops.registry import gate_check

TH = {"ood_threshold": 1.0, "t_auto": 0.8, "t_flag": 0.5, "dual_min": 0.3}


def d(probs, ood=0.0):
    return decide(np.array(probs), ood, TH["ood_threshold"], TH["t_auto"], TH["t_flag"], TH["dual_min"])


@pytest.mark.parametrize("probs,expected", [
    ([0.9, 0.05, 0.03, 0.02], ("auto", None)),
    ([0.6, 0.1, 0.25, 0.05], ("flag", None)),
    ([0.55, 0.05, 0.38, 0.02], ("flag", 2)),       # ambiguous -> also route to 2nd channel
    ([0.4, 0.3, 0.2, 0.1], ("review", None)),
])
def test_three_tier_decision(probs, expected):
    assert d(probs) == expected


def test_ood_overrides_confidence():
    assert d([0.99, 0.01, 0, 0], ood=2.5) == ("ood", None)


def test_gate_passes_equal_or_better_model():
    champ = {"macro_f1": 0.92, "f1_world": 0.92, "f1_sports": 0.97, "latency_p95_ms": 30}
    chal = {"macro_f1": 0.921, "f1_world": 0.915, "f1_sports": 0.97, "latency_p95_ms": 31}
    ok, reasons = gate_check(champ, chal)
    assert ok and not reasons


def test_gate_blocks_regressions():
    champ = {"macro_f1": 0.92, "f1_business": 0.89, "latency_p95_ms": 30}
    chal = {"macro_f1": 0.90, "f1_business": 0.85, "latency_p95_ms": 60}
    ok, reasons = gate_check(champ, chal, feedback={"n": 30, "champion_acc": 0.9, "challenger_acc": 0.8})
    assert not ok
    assert len(reasons) == 4
