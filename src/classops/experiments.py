"""Experiment sweep logged to MLflow (not registered). Compares feature sets and regularisation.

    python -m classops.experiments --sample 40000
"""

from __future__ import annotations

import argparse
import logging

from classops.config import get_settings
from classops.train import run_training

GRID = [
    {"name": "word-uni-C1", "params": {"ngram_max": 1, "char_features": 0, "C": 1.0, "max_features": 100_000}},
    {"name": "word-uni-C4", "params": {"ngram_max": 1, "char_features": 0, "C": 4.0, "max_features": 100_000}},
    {"name": "word-bi-100k-C4", "params": {"ngram_max": 2, "char_features": 0, "C": 4.0, "max_features": 100_000}},
    {"name": "word-bi-300k-C4", "params": {"ngram_max": 2, "char_features": 0, "C": 4.0, "max_features": 300_000}},
    {"name": "word-bi-300k-C8", "params": {"ngram_max": 2, "char_features": 0, "C": 8.0, "max_features": 300_000}},
    {"name": "word+char-C1", "params": {"ngram_max": 2, "char_features": 300_000, "C": 1.0}},
    {"name": "word+char-C4", "params": {"ngram_max": 2, "char_features": 300_000, "C": 4.0}},
    {"name": "word+char-C8", "params": {"ngram_max": 2, "char_features": 300_000, "C": 8.0}},
]


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=40_000)
    args = ap.parse_args()
    s = get_settings()
    rows = []
    for cfg in GRID:
        res = run_training(s, sample=args.sample, params_override=cfg["params"], run_name=f"exp-{cfg['name']}",
                           level2=False, save_local=False, register=False, write_reports=False)
        m = res["metrics"]
        rows.append((cfg["name"], m["macro_f1"], m["ece"], m["latency_p95_ms"]))
    print(f"{'config':<20}{'macro_f1':>10}{'ece':>8}{'p95 ms':>9}")
    for r in rows:
        print(f"{r[0]:<20}{r[1]:>10.4f}{r[2]:>8.4f}{r[3]:>9.1f}")


if __name__ == "__main__":
    main()
