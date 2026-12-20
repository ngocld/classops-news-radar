"""The ClassOps model bundle: one object that holds everything needed at serving time.

Level 1  : TF-IDF word 1-2 grams + char_wb 3-5 grams -> multinomial Logistic Regression,
           temperature-calibrated on a validation split.
OOD      : unsupervised score = mean of z-scored energy (-logsumexp of logits) and
           z-scored vocabulary miss-rate; threshold = 95th percentile on in-domain validation.
Embedding: TruncatedSVD of the word TF-IDF space (L2-normalised) -> "similar training
           examples" explanations and embedding drift (PSI).
Level 2  : optional Sci/Tech sub-topic head trained on 20 Newsgroups.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.sparse import hstack
from scipy.special import logsumexp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from classops.config import LABELS
from classops.data.clean import clean_text


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def entropy(p: np.ndarray) -> np.ndarray:
    return -(p * np.log(np.clip(p, 1e-12, 1))).sum(axis=1) / np.log(p.shape[1])


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Temperature scaling (Guo et al., 2017) by grid search on validation NLL."""
    best_t, best_nll = 1.0, np.inf
    for t in np.arange(0.5, 3.01, 0.05):
        p = softmax(logits / t)
        nll = -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()
        if nll < best_nll:
            best_t, best_nll = float(t), nll
    return round(best_t, 2)


def choose_auto_threshold(conf: np.ndarray, correct: np.ndarray, target_acc: float = 0.96,
                          min_coverage: float = 0.80) -> float:
    """Lowest confidence threshold whose auto-routed slice keeps accuracy >= target_acc.

    If that would cover less than min_coverage, fall back to the threshold that gives
    exactly min_coverage (the business floor defined in Part A)."""
    order = np.argsort(-conf)
    acc_at_k = np.cumsum(correct[order]) / np.arange(1, len(conf) + 1)
    ok = np.where(acc_at_k >= target_acc)[0]
    k = ok.max() if len(ok) else 0
    if (k + 1) / len(conf) < min_coverage:
        k = int(np.ceil(min_coverage * len(conf))) - 1
    return float(np.round(conf[order][k], 4))


@dataclass
class Level2Head:
    vectorizer: TfidfVectorizer
    clf: LogisticRegression
    classes: list[str]

    def predict(self, texts: list[str]) -> tuple[list[str], np.ndarray]:
        p = self.clf.predict_proba(self.vectorizer.transform(texts))
        return [self.classes[i] for i in p.argmax(1)], p.max(1)


@dataclass
class NewsClassifier:
    max_features: int = 300_000
    char_features: int = 300_000
    ngram_max: int = 2
    C: float = 4.0
    svd_dim: int = 64
    knn_ref_size: int = 20_000
    knn_k: int = 10
    seed: int = 42
    # learned state
    vectorizer: TfidfVectorizer | None = None
    char_vectorizer: TfidfVectorizer | None = None
    ood_stats: dict[str, float] = field(default_factory=dict)
    clf: LogisticRegression | None = None
    svd: TruncatedSVD | None = None
    temperature: float = 1.0
    ref_z: np.ndarray | None = None
    ref_texts: list[str] = field(default_factory=list)
    ref_labels: np.ndarray | None = None
    ood_threshold: float = 1.0
    t_auto: float = 0.8
    level2: Level2Head | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ training
    def fit(self, texts: list[str], y: np.ndarray, val_texts: list[str], val_y: np.ndarray,
            level2_texts: list[str] | None = None, level2_y: list[str] | None = None) -> NewsClassifier:
        t0 = time.perf_counter()
        rng = np.random.default_rng(self.seed)
        self.vectorizer = TfidfVectorizer(ngram_range=(1, self.ngram_max), min_df=2, max_features=self.max_features,
                                          sublinear_tf=True, strip_accents="unicode", dtype=np.float32)
        Xw = self.vectorizer.fit_transform(texts)
        if self.char_features:
            self.char_vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                                                   max_features=self.char_features, sublinear_tf=True,
                                                   dtype=np.float32)
            self.char_vectorizer.fit(texts)
        self.clf = LogisticRegression(C=self.C, max_iter=1000)
        self.clf.fit(self._features(texts, Xw), y)

        Xwv = self.vectorizer.transform(val_texts)
        logits_v = self.clf.decision_function(self._features(val_texts, Xwv))
        self.temperature = fit_temperature(logits_v, np.asarray(val_y))
        pv = softmax(logits_v / self.temperature)
        self.t_auto = choose_auto_threshold(pv.max(1), pv.argmax(1) == np.asarray(val_y))

        n_svd = min(self.svd_dim, Xw.shape[1] - 1)
        fit_idx = rng.choice(Xw.shape[0], size=min(40_000, Xw.shape[0]), replace=False)
        self.svd = TruncatedSVD(n_components=n_svd, random_state=self.seed).fit(Xw[fit_idx])
        ref_idx = rng.choice(Xw.shape[0], size=min(self.knn_ref_size, Xw.shape[0]), replace=False)
        self.ref_z = self._embed_matrix(Xw[ref_idx])
        self.ref_texts = [texts[i] for i in ref_idx]
        self.ref_labels = np.asarray(y)[ref_idx].astype(np.int8)

        energy_v, miss_v = self._ood_parts(logits_v, Xwv, val_texts)
        self.ood_stats = {"energy_mean": float(energy_v.mean()), "energy_std": float(energy_v.std() + 1e-8),
                          "miss_mean": float(miss_v.mean()), "miss_std": float(miss_v.std() + 1e-8)}
        val_ood = self._ood_score(energy_v, miss_v)
        self.ood_threshold = float(np.round(np.quantile(val_ood, 0.95), 4))  # 95% TPR on in-domain
        Xv = Xwv

        if level2_texts:
            vec2 = TfidfVectorizer(ngram_range=(1, 1), min_df=2, sublinear_tf=True)
            X2 = vec2.fit_transform(level2_texts)
            clf2 = LogisticRegression(C=4.0, max_iter=1000).fit(X2, level2_y)
            self.level2 = Level2Head(vec2, clf2, list(clf2.classes_))

        self.meta.update({
            "n_train": len(texts), "n_val": len(val_texts), "temperature": self.temperature,
            "t_auto": self.t_auto, "ood_threshold": self.ood_threshold,
            "vocab_size": len(self.vectorizer.vocabulary_),
            "char_vocab_size": len(self.char_vectorizer.vocabulary_) if self.char_vectorizer else 0,
            "train_seconds": round(time.perf_counter() - t0, 1),
            "drift_reference": self._drift_reference(pv, self._embed_matrix(Xv)),
        })
        return self

    # ------------------------------------------------------------------ inference
    def _features(self, texts: list[str], Xw=None):
        Xw = self.vectorizer.transform(texts) if Xw is None else Xw
        if self.char_vectorizer is None:
            return Xw
        return hstack([Xw, self.char_vectorizer.transform(texts)]).tocsr()

    @staticmethod
    def _ood_parts(logits: np.ndarray, Xw, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        energy = -logsumexp(logits, axis=1)
        n_tokens = np.maximum(np.array([len(t.split()) for t in texts]), 1)
        miss = -(Xw.getnnz(axis=1) / n_tokens)  # fewer known n-grams per token -> more out-of-domain
        return energy, miss

    def _ood_score(self, energy: np.ndarray, miss: np.ndarray) -> np.ndarray:
        s = self.ood_stats
        return ((energy - s["energy_mean"]) / s["energy_std"] + (miss - s["miss_mean"]) / s["miss_std"]) / 2

    def _embed_matrix(self, X) -> np.ndarray:
        z = self.svd.transform(X).astype(np.float32)
        z /= np.linalg.norm(z, axis=1, keepdims=True) + 1e-8
        return z

    def _knn_score(self, z: np.ndarray, return_idx: bool = False):
        sims = z @ self.ref_z.T
        k = min(self.knn_k, sims.shape[1])
        top = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        top_sims = np.take_along_axis(sims, top, axis=1)
        score = 1.0 - top_sims.mean(axis=1)
        if return_idx:
            order = np.argsort(-top_sims, axis=1)
            return score, np.take_along_axis(top, order, axis=1), np.take_along_axis(top_sims, order, axis=1)
        return score

    def transform(self, texts: list[str], already_clean: bool = False):
        """Return (cleaned texts, word TF-IDF matrix, full feature matrix)."""
        cleaned = texts if already_clean else [clean_text(t) for t in texts]
        Xw = self.vectorizer.transform(cleaned)
        return cleaned, Xw, self._features(cleaned, Xw)

    def predict_proba(self, texts: list[str], already_clean: bool = False) -> np.ndarray:
        _, _, X = self.transform(texts, already_clean)
        return softmax(self.clf.decision_function(X) / self.temperature)

    def predict_full(self, texts: list[str], already_clean: bool = False) -> dict[str, np.ndarray]:
        cleaned, Xw, X = self.transform(texts, already_clean)
        logits = self.clf.decision_function(X)
        probs = softmax(logits / self.temperature)
        z = self._embed_matrix(Xw)
        _, nn_idx, nn_sim = self._knn_score(z, return_idx=True)
        ood = self._ood_score(*self._ood_parts(logits, Xw, cleaned))
        out = {"cleaned": cleaned, "probs": probs, "ood_score": ood, "z": z, "nn_idx": nn_idx, "nn_sim": nn_sim,
               "entropy": entropy(probs)}
        if self.level2 is not None:
            out["level2"] = self.level2.predict(cleaned)
        return out

    def feature_names(self) -> np.ndarray:
        cached = self.__dict__.get("_feature_names")
        if cached is not None:
            return cached
        names = self.vectorizer.get_feature_names_out()
        if self.char_vectorizer is not None:
            names = np.concatenate([names, np.array([f"[{c}]" for c in self.char_vectorizer.get_feature_names_out()])])
        self.__dict__["_feature_names"] = names
        return names

    def __getstate__(self):  # do not pickle the runtime cache
        state = self.__dict__.copy()
        state.pop("_feature_names", None)
        return state

    def neighbours(self, nn_idx_row: np.ndarray, nn_sim_row: np.ndarray, n: int = 3) -> list[dict]:
        return [{"text": self.ref_texts[i], "label": LABELS[int(self.ref_labels[i])], "similarity": round(float(s), 3)}
                for i, s in zip(nn_idx_row[:n], nn_sim_row[:n], strict=False)]

    # ------------------------------------------------------------------ drift reference
    def _drift_reference(self, probs: np.ndarray, z: np.ndarray) -> dict:
        from classops.drift import reference_bins

        return {
            "label_share": np.bincount(probs.argmax(1), minlength=len(LABELS)).astype(float).tolist(),
            "confidence_edges": reference_bins(probs.max(1)),
            "confidence_ref": probs.max(1)[:5000].round(4).tolist(),
            "embedding_ref": z[:3000, :8].round(4).tolist(),
        }
