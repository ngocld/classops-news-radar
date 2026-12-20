"""Explanations for a single prediction.

* LIME (Ribeiro et al., 2016), implemented directly: perturb the text by dropping words,
  query the model, fit a weighted ridge regression, report the word weights.
* Exact linear contributions: for TF-IDF + logistic regression, the logit of class k is
  sum_j x_j * w_kj, so each n-gram's contribution can be read off without sampling.
* Nearest training examples in the embedding space (example-based explanation).
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge

from classops.config import LABELS
from classops.data.clean import clean_text


def lime_explain(model, text: str, label_idx: int | None = None, num_samples: int = 300,
                 num_features: int = 8, seed: int = 0) -> dict:
    cleaned = clean_text(text)
    words = cleaned.split()
    if not words:
        return {"label": None, "weights": [], "intercept": 0.0, "r2": 0.0}
    rng = np.random.default_rng(seed)
    n = len(words)
    masks = rng.random((num_samples, n)) > rng.uniform(0.1, 0.6, size=(num_samples, 1))
    masks[0] = True
    texts = [" ".join(w for w, keep in zip(words, m, strict=False) if keep) for m in masks]
    probs = model.predict_proba(texts, already_clean=True)
    if label_idx is None:
        label_idx = int(probs[0].argmax())
    target = probs[:, label_idx]
    distance = 1 - masks.mean(axis=1)
    weights = np.exp(-(distance ** 2) / 0.25)
    reg = Ridge(alpha=1.0).fit(masks.astype(float), target, sample_weight=weights)
    order = np.argsort(-np.abs(reg.coef_))[:num_features]
    return {
        "label": LABELS[label_idx],
        "weights": [{"word": words[i], "weight": round(float(reg.coef_[i]), 4)} for i in order],
        "intercept": round(float(reg.intercept_), 4),
        "r2": round(float(reg.score(masks.astype(float), target, sample_weight=weights)), 3),
    }


def linear_contributions(model, text: str, label_idx: int | None = None, top: int = 8) -> dict:
    _, _, X = model.transform([text])
    logits = model.clf.decision_function(X)[0]
    if label_idx is None:
        label_idx = int(np.argmax(logits))
    row = X.getrow(0)
    contrib = row.data * model.clf.coef_[label_idx, row.indices]
    vocab = model.feature_names()
    order = np.argsort(-np.abs(contrib))[:top]
    return {
        "label": LABELS[label_idx],
        "terms": [{"term": str(vocab[row.indices[i]]), "contribution": round(float(contrib[i]), 4)} for i in order],
    }


def explain(model, text: str, label_idx: int | None = None) -> dict:
    full = model.predict_full([text])
    if label_idx is None:
        label_idx = int(full["probs"][0].argmax())
    return {
        "lime": lime_explain(model, text, label_idx),
        "linear": linear_contributions(model, text, label_idx),
        "neighbours": model.neighbours(full["nn_idx"][0], full["nn_sim"][0]),
    }
