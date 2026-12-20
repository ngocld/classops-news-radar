import numpy as np

from classops.drift import drift_report, label_psi, psi_continuous, psi_from_shares


def test_psi_zero_for_identical_distribution():
    assert psi_from_shares([25, 25, 25, 25], [250, 250, 250, 250]) < 1e-9


def test_world_cup_prior_shift_exceeds_threshold():
    # Sports share jumps from 25% to 50% -> PSI ~ 0.27 (> 0.2 retrain trigger)
    psi = psi_from_shares([0.25] * 4, [1 / 6, 0.5, 1 / 6, 1 / 6])
    assert 0.2 < psi < 0.35


def test_continuous_psi_detects_shift_not_noise():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    assert psi_continuous(ref, rng.normal(0, 1, 2000)) < 0.05
    assert psi_continuous(ref, rng.normal(1.0, 1, 2000)) > 0.2


def test_label_psi_and_report_keys():
    ref = {"label_share": [100, 100, 100, 100], "confidence_ref": list(np.linspace(0.3, 1, 500)),
           "embedding_ref": np.random.default_rng(1).normal(size=(300, 8)).tolist()}
    labels = np.array([1] * 300 + [0, 2, 3] * 33)
    assert label_psi(ref["label_share"], labels, 4) > 0.2
    rep = drift_report(ref, labels, np.full(len(labels), 0.9), np.random.default_rng(2).normal(size=(len(labels), 8)))
    assert set(rep) >= {"n", "label_psi", "confidence_psi", "embedding_psi", "max_psi"}
    assert rep["max_psi"] == max(rep["label_psi"], rep["confidence_psi"], rep["embedding_psi"])
