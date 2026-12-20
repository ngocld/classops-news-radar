import joblib
import numpy as np

from classops.explain import explain, lime_explain, linear_contributions
from classops.models.bundle import choose_auto_threshold, fit_temperature, softmax
from tests.conftest import make_corpus


def test_probabilities_are_valid(small_model):
    texts, _ = make_corpus(20, seed=7)
    p = small_model.predict_proba(texts)
    assert p.shape == (80, 4)
    assert np.allclose(p.sum(1), 1, atol=1e-6)
    assert (p >= 0).all()


def test_learns_synthetic_topics(small_model):
    texts, y = make_corpus(50, seed=11)
    acc = (small_model.predict_proba(texts).argmax(1) == y).mean()
    assert acc > 0.9


def test_ood_score_higher_for_off_topic(small_model):
    in_dom, _ = make_corpus(30, seed=3)
    off = ["Selling my old bicycle, reply with best offer, pick up only please"] * 5 + \
          ["Grace and faith guide the congregation through prayer every sunday"] * 5
    s_in = small_model.predict_full(in_dom)["ood_score"]
    s_off = small_model.predict_full(off)["ood_score"]
    assert s_off.mean() > np.quantile(s_in, 0.9)


def test_temperature_and_threshold_helpers():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 500)
    logits = rng.normal(size=(500, 4))
    logits[np.arange(500), y] += 3
    noisy = y.copy()
    flip = rng.random(500) < 0.3
    noisy[flip] = rng.integers(0, 4, flip.sum())
    assert fit_temperature(logits * 3, noisy) > 1  # over-confident logits (30% label noise) need T > 1
    assert fit_temperature(logits / 3, y) < 1      # under-confident logits need T < 1
    p = softmax(logits)
    thr = choose_auto_threshold(p.max(1), p.argmax(1) == y, target_acc=0.96, min_coverage=0.8)
    assert 0 < thr < 1
    assert (p.max(1) >= thr).mean() >= 0.79


def test_explanations(small_model):
    text = "Investors cheered as quarterly profit and revenue beat the market"
    lime = lime_explain(small_model, text, num_samples=150)
    assert lime["label"] == "Business"
    top_words = {w["word"].strip(".,").lower() for w in lime["weights"][:4]}
    assert top_words & {"profit", "revenue", "market", "investors", "quarterly"}
    lin = linear_contributions(small_model, text)
    assert lin["terms"] and lin["label"] == "Business"
    full = explain(small_model, text)
    assert len(full["neighbours"]) == 3


def test_pickle_roundtrip(small_model, tmp_path):
    path = tmp_path / "m.joblib"
    small_model.feature_names()  # populate the runtime cache; must not be pickled
    joblib.dump(small_model, path)
    loaded = joblib.load(path)
    assert "_feature_names" not in loaded.__dict__
    text = ["Coach praised the striker after the cup final goal"]
    assert np.allclose(loaded.predict_proba(text), small_model.predict_proba(text))
