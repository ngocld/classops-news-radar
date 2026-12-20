"""Model validation on the trained champion artefact (models/champion.joblib).

Covers the Part A quality bars plus behavioural tests in the style of CheckList
(Ribeiro et al., 2020): minimum functionality, invariance and directional expectations."""

from __future__ import annotations

import os
import time
from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.metrics import f1_score

from classops.config import LABELS, get_settings
from classops.data.ingest import ag_news_path, load_ag_news

pytestmark = pytest.mark.model
MODEL = Path(os.environ.get("MODEL_PATH", get_settings().local_model_path))
if not MODEL.exists() or not ag_news_path("test").exists():
    pytest.skip("trained model or AG News test set not available", allow_module_level=True)


@pytest.fixture(scope="module")
def model():
    return joblib.load(MODEL)


@pytest.fixture(scope="module")
def test_eval(model):
    test = load_ag_news("test")
    probs = model.predict_proba(test.text.tolist(), already_clean=True)
    return test, probs


def test_macro_f1_meets_target(test_eval):
    test, probs = test_eval
    assert f1_score(test.label, probs.argmax(1), average="macro") >= 0.915


def test_every_channel_f1_at_least_088(test_eval):
    test, probs = test_eval
    assert f1_score(test.label, probs.argmax(1), average=None).min() >= 0.88


def test_auto_routing_slice_is_accurate(model, test_eval):
    test, probs = test_eval
    auto = probs.max(1) >= model.t_auto
    assert auto.mean() >= 0.80
    assert (probs.argmax(1)[auto] == test.label.values[auto]).mean() >= 0.95


def test_calibration_ece(test_eval):
    from classops.evaluate import ece_score

    test, probs = test_eval
    assert ece_score(probs.max(1), probs.argmax(1) == test.label.values) <= 0.05


@pytest.mark.parametrize("text,label", [
    ("Real Madrid beat Barcelona 3-1 as the striker scored twice in the second half", "Sports"),
    ("Oil prices jump as OPEC cuts output and stocks fall on Wall Street", "Business"),
    ("NASA launches new probe to study the surface of Mars", "Sci/Tech"),
    ("Rebels and government troops agree to ceasefire after peace talks in the capital", "World"),
    ("Microsoft releases security update for Windows to fix critical flaw", "Sci/Tech"),
    ("Central bank raises interest rates to curb inflation, sending the dollar higher", "Business"),
])
def test_minimum_functionality(model, text, label):
    assert LABELS[int(model.predict_proba([text]).argmax())] == label


@pytest.mark.parametrize("a,b", [("(Reuters) Reuters -", "(AP) AP -"), ("(AFP) AFP -", "(SPACE.com) SPACE.com -")])
def test_invariance_to_news_agency(model, test_eval, a, b):
    test, _ = test_eval
    sample = test.raw_text.head(300).str.replace(r"\([^()]{2,40}\)\s+[^-()]{0,40}?\s-\s", " ", regex=True)
    pa = model.predict_proba([f"{a} {t}" for t in sample]).argmax(1)
    pb = model.predict_proba([f"{b} {t}" for t in sample]).argmax(1)
    assert (pa != pb).mean() <= 0.01  # agency tags are stripped -> predictions must not change


def test_invariance_to_country_names(model):
    base = "The government of {c} announced new tariffs on steel imports, unsettling exporters."
    preds = {LABELS[int(model.predict_proba([base.format(c=c)]).argmax())] for c in
             ["Vietnam", "Germany", "Brazil", "Japan", "Canada"]}
    assert len(preds) == 1


def test_directional_business_terms_raise_business(model):
    base = "The company announced a new partnership on Tuesday."
    biz = base + " Its shares jumped 8% and quarterly profit beat analyst forecasts."
    i = LABELS.index("Business")
    assert model.predict_proba([biz])[0, i] > model.predict_proba([base])[0, i] + 0.1


def test_ood_classifieds_are_flagged(model):
    ads = ["FOR SALE: used mountain bike, great condition, best offer, pick up only, email me",
           "Selling my 1998 Honda Civic, low miles, new tires, asking 2500 or best offer"]
    scores = model.predict_full(ads)["ood_score"]
    assert (scores > model.ood_threshold).mean() >= 0.5


def test_single_prediction_latency(model, test_eval):
    test, _ = test_eval
    times = []
    for t in test.raw_text.head(200):
        t0 = time.perf_counter()
        model.predict_full([t])
        times.append(time.perf_counter() - t0)
    assert np.percentile(times, 95) < 0.2
