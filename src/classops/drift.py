"""Population Stability Index (PSI) for label, confidence and embedding drift.

PSI = sum((cur - ref) * ln(cur / ref)) over bins.  Rule of thumb: < 0.1 stable,
0.1-0.2 moderate shift, > 0.2 significant shift (our retrain trigger)."""

from __future__ import annotations

import numpy as np

EPS = 1e-4


def psi_from_shares(ref: np.ndarray, cur: np.ndarray) -> float:
    ref = np.asarray(ref, dtype=float)
    cur = np.asarray(cur, dtype=float)
    ref = np.clip(ref / max(ref.sum(), EPS), EPS, None)
    cur = np.clip(cur / max(cur.sum(), EPS), EPS, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def reference_bins(values: np.ndarray, n_bins: int = 10) -> list[float]:
    """Quantile edges of the reference sample (inner edges only)."""
    qs = np.quantile(np.asarray(values, dtype=float), np.linspace(0, 1, n_bins + 1)[1:-1])
    return np.unique(qs).round(6).tolist()


def psi_continuous(ref_values, cur_values, n_bins: int = 10) -> float:
    edges = reference_bins(ref_values, n_bins)
    ref_counts = np.bincount(np.searchsorted(edges, ref_values), minlength=len(edges) + 1)
    cur_counts = np.bincount(np.searchsorted(edges, cur_values), minlength=len(edges) + 1)
    return psi_from_shares(ref_counts, cur_counts)


def label_psi(ref_share, pred_labels, n_labels: int) -> float:
    cur = np.bincount(np.asarray(pred_labels, dtype=int), minlength=n_labels)
    return psi_from_shares(np.asarray(ref_share), cur)


def embedding_psi(ref_z: np.ndarray, cur_z: np.ndarray) -> float:
    """Mean PSI over the first embedding dimensions (SVD components carry most variance)."""
    ref_z, cur_z = np.asarray(ref_z), np.asarray(cur_z)
    dims = min(ref_z.shape[1], cur_z.shape[1])
    return float(np.mean([psi_continuous(ref_z[:, d], cur_z[:, d]) for d in range(dims)]))


def drift_report(reference: dict, pred_labels, confidences, z, n_labels: int = 4) -> dict:
    rep = {
        "n": len(pred_labels),
        "label_psi": round(label_psi(reference["label_share"], pred_labels, n_labels), 4),
        "confidence_psi": round(psi_continuous(reference["confidence_ref"], confidences), 4),
        "embedding_psi": round(embedding_psi(reference["embedding_ref"], z), 4) if z is not None and len(z) else 0.0,
    }
    rep["max_psi"] = max(rep["label_psi"], rep["confidence_psi"], rep["embedding_psi"])
    return rep
