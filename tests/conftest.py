"""Shared fixtures: a tiny synthetic corpus and a fast model so unit/integration tests run in seconds."""

from __future__ import annotations

import random

import joblib
import numpy as np
import pytest

from classops.models.bundle import NewsClassifier

VOCAB = {
    0: "president minister election government troops parliament ceasefire embassy talks rebels capital vote".split(),
    1: "match coach goal season league championship striker tournament scored players cup final".split(),
    2: "shares profit quarterly revenue market investors stocks earnings bank merger prices economy".split(),
    3: "software internet computer chip technology researchers space nasa microsoft wireless data security".split(),
}
FILLER = "the a of in on for with said on monday new after year".split()


def make_corpus(n_per_class: int = 300, seed: int = 0) -> tuple[list[str], np.ndarray]:
    rng = random.Random(seed)
    texts, labels = [], []
    for label, words in VOCAB.items():
        for _ in range(n_per_class):
            k = rng.randint(6, 12)
            tokens = rng.choices(words, k=k) + rng.choices(FILLER, k=rng.randint(4, 8))
            if rng.random() < 0.15:  # some noise from another class
                tokens += rng.choices(VOCAB[(label + 1) % 4], k=2)
            rng.shuffle(tokens)
            texts.append(" ".join(tokens).capitalize() + ".")
            labels.append(label)
    return texts, np.array(labels)


@pytest.fixture(scope="session")
def corpus():
    return make_corpus()


@pytest.fixture(scope="session")
def small_model(corpus) -> NewsClassifier:
    texts, y = corpus
    val_texts, val_y = make_corpus(60, seed=1)
    model = NewsClassifier(max_features=5000, char_features=5000, svd_dim=8, knn_ref_size=500, knn_k=5)
    return model.fit(texts, y, val_texts, val_y)


@pytest.fixture(scope="session")
def model_file(small_model, tmp_path_factory):
    d = tmp_path_factory.mktemp("models")
    joblib.dump(small_model, d / "champion.joblib")
    return d
