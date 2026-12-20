"""Evaluation: model quality, calibration, selective routing, OOD, fairness slices, latency."""

from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

from classops.config import LABELS
from classops.data.clean import has_source_tag


def ece_score(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:], strict=False):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += abs(correct[m].mean() - conf[m].mean()) * m.mean()
    return float(ece)


def classification_metrics(y: np.ndarray, probs: np.ndarray) -> dict:
    pred = probs.argmax(1)
    per = f1_score(y, pred, average=None, labels=range(len(LABELS)))
    conf = probs.max(1)
    return {
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "macro_f1": round(float(f1_score(y, pred, average="macro")), 4),
        **{f"f1_{LABELS[i].replace('/', '_').lower()}": round(float(v), 4) for i, v in enumerate(per)},
        "min_class_f1": round(float(per.min()), 4),
        "ece": round(ece_score(conf, pred == y), 4),
        "confusion": confusion_matrix(y, pred, labels=range(len(LABELS))).tolist(),
    }


def coverage_curve(conf: np.ndarray, correct: np.ndarray, points=(0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 1.0)) -> list[dict]:
    order = np.argsort(-conf)
    acc = np.cumsum(correct[order]) / np.arange(1, len(conf) + 1)
    out = []
    for c in points:
        k = max(int(c * len(conf)) - 1, 0)
        out.append({"coverage": c, "accuracy": round(float(acc[k]), 4), "threshold": round(float(conf[order][k]), 4)})
    return out


def routing_metrics(probs: np.ndarray, y: np.ndarray, t_auto: float) -> dict:
    conf, correct = probs.max(1), probs.argmax(1) == y
    auto = conf >= t_auto
    return {
        "t_auto": round(float(t_auto), 4),
        "auto_coverage": round(float(auto.mean()), 4),
        "auto_accuracy": round(float(correct[auto].mean()), 4) if auto.any() else 0.0,
        "misroute_rate_auto": round(float(1 - correct[auto].mean()), 4) if auto.any() else 0.0,
        "curve": coverage_curve(conf, correct),
    }


def ood_metrics(in_scores: np.ndarray, out_scores: np.ndarray, threshold: float, groups=None) -> dict:
    y = np.r_[np.zeros(len(in_scores)), np.ones(len(out_scores))]
    res = {
        "ood_auroc": round(float(roc_auc_score(y, np.r_[in_scores, out_scores])), 4),
        "ood_detect_rate": round(float((out_scores > threshold).mean()), 4),
        "ood_false_flag_rate": round(float((in_scores > threshold).mean()), 4),
    }
    if groups is not None:
        g = pd.Series(np.asarray(groups))
        res["ood_detect_by_group"] = {k: round(float((out_scores[(g == k).values] > threshold).mean()), 3)
                                      for k in sorted(g.unique())}
    return res


REGIONS = {
    "Asia": r"\b(China|Chinese|Japan|Japanese|Korea|Korean|India|Indian|Vietnam|Vietnamese|Thailand|Indonesia|"
            r"Philippines|Malaysia|Singapore|Pakistan|Taiwan|Hong Kong|Beijing|Tokyo|Seoul|Asia|Asian)\b",
    "Middle East": r"\b(Iraq|Iraqi|Iran|Israel|Israeli|Palestinian|Saudi|Syria|Lebanon|Baghdad|Gaza|Middle East)\b",
    "Europe": r"\b(Europe|European|EU|Britain|British|UK|France|French|Germany|German|Italy|Spain|Russia|Russian|London|Paris)\b",
    "Africa": r"\b(Africa|African|Sudan|Darfur|Nigeria|Kenya|Egypt|Congo|Zimbabwe)\b",
    "Americas (non-US)": r"\b(Canada|Canadian|Mexico|Brazil|Argentina|Venezuela|Colombia|Cuba|Haiti|Chile)\b",
    "United States": r"\b(U\.S\.|US|United States|America|American|Washington|New York|Bush|Kerry)\b",
}
_REGION_RX = {k: re.compile(v) for k, v in REGIONS.items()}


def region_of(text: str) -> str:
    hits = [k for k, rx in _REGION_RX.items() if rx.search(text)]
    if not hits:
        return "No region"
    non_us = [h for h in hits if h != "United States"]
    return non_us[0] if non_us else "United States"


def length_bucket(text: str) -> str:
    n = len(text)
    return "short (<180)" if n < 180 else ("medium (180-280)" if n <= 280 else "long (>280)")


def slice_metrics(df: pd.DataFrame, probs: np.ndarray, min_n: int = 100) -> dict:
    """Accuracy / macro-F1 per slice. df needs columns text, raw_text, label."""
    pred = probs.argmax(1)
    frame = pd.DataFrame({
        "label": df["label"].values, "pred": pred,
        "region": df["text"].map(region_of).values,
        "length": df["raw_text"].map(length_bucket).values,
        "source_tag": np.where(df["raw_text"].map(has_source_tag).values, "has agency tag", "no agency tag"),
    })
    out = {}
    for dim in ["region", "length", "source_tag"]:
        rows = []
        for key, g in frame.groupby(dim):
            if len(g) < min_n:
                continue
            rows.append({"slice": key, "n": len(g), "accuracy": round(float((g.label == g.pred).mean()), 4),
                         "macro_f1": round(float(f1_score(g.label, g.pred, average="macro")), 4)})
        accs = [r["accuracy"] for r in rows]
        out[dim] = {"slices": rows, "max_gap": round(float(max(accs) - min(accs)), 4) if accs else 0.0}
    return out


def latency_profile(model, texts: list[str], n: int = 300) -> dict:
    times = []
    for t in texts[:n]:
        t0 = time.perf_counter()
        model.predict_full([t])
        times.append((time.perf_counter() - t0) * 1000)
    arr = np.array(times)
    return {"latency_p50_ms": round(float(np.percentile(arr, 50)), 2),
            "latency_p95_ms": round(float(np.percentile(arr, 95)), 2)}


def save_figures(metrics: dict, out_dir: Path, probs: np.ndarray | None = None,
                 y: np.ndarray | None = None) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    cm = np.array(metrics["confusion"])
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(4), LABELS, rotation=30)
    ax.set_yticks(range(4), LABELS)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "#1f2937")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix (macro-F1 {metrics['macro_f1']:.3f})")
    fig.tight_layout()
    paths.append(out_dir / "confusion_matrix.png")
    fig.savefig(paths[-1], dpi=160)
    plt.close(fig)

    curve = metrics["routing"]["curve"]
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.plot([c["coverage"] * 100 for c in curve], [c["accuracy"] * 100 for c in curve], marker="o", color="#2563eb")
    ax.axvline(metrics["routing"]["auto_coverage"] * 100, color="#9ca3af", ls="--", lw=1)
    ax.axhline(95, color="#ef4444", ls=":", lw=1)
    ax.set_xlabel("Auto-routed share of news (%)")
    ax.set_ylabel("Accuracy on auto-routed (%)")
    ax.set_title("Selective routing: coverage vs accuracy")
    fig.tight_layout()
    paths.append(out_dir / "coverage_curve.png")
    fig.savefig(paths[-1], dpi=160)
    plt.close(fig)

    if probs is not None and y is not None:
        conf, correct = probs.max(1), probs.argmax(1) == y
        bins = np.linspace(0.25, 1, 11)
        mids, accs = [], []
        for lo, hi in zip(bins[:-1], bins[1:], strict=False):
            m = (conf > lo) & (conf <= hi)
            if m.sum() > 20:
                mids.append(conf[m].mean())
                accs.append(correct[m].mean())
        fig, ax = plt.subplots(figsize=(4, 3.6))
        ax.plot([0.25, 1], [0.25, 1], color="#9ca3af", ls="--", lw=1)
        ax.plot(mids, accs, marker="o", color="#2563eb")
        ax.set_xlabel("Predicted confidence")
        ax.set_ylabel("Observed accuracy")
        ax.set_title(f"Reliability (ECE {metrics['ece']:.3f})")
        fig.tight_layout()
        paths.append(out_dir / "reliability.png")
        fig.savefig(paths[-1], dpi=160)
        plt.close(fig)

    region = metrics.get("fairness", {}).get("region", {}).get("slices", [])
    if region:
        fig, ax = plt.subplots(figsize=(5.6, 3.2))
        names = [r["slice"] for r in region]
        ax.barh(names, [r["accuracy"] * 100 for r in region], color="#2563eb")
        ax.set_xlim(80, 100)
        ax.set_xlabel("Accuracy (%)")
        ax.set_title("Accuracy by region mentioned in the news")
        for i, r in enumerate(region):
            ax.text(r["accuracy"] * 100 + 0.2, i, f"{r['accuracy'] * 100:.1f}  (n={r['n']})", va="center", fontsize=8)
        fig.tight_layout()
        paths.append(out_dir / "fairness_region.png")
        fig.savefig(paths[-1], dpi=160)
        plt.close(fig)
    return paths
