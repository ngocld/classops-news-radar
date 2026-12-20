"""Training pipeline: ingest -> validate -> train -> evaluate -> log to MLflow -> register.

Usage:
    python -m classops.train                       # full run, register as challenger (champion if none)
    python -m classops.train --sample 20000        # quick run
    python -m classops.train --no-mlflow           # local only, writes models/champion.joblib
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from classops import registry
from classops.config import Settings, get_settings
from classops.data.clean import clean_text
from classops.data.ingest import ag_news_path, file_hash, load_ag_news, load_ood, load_scitech_level2, stream_mask
from classops.data.validate import dedupe, overlap, validate_frame
from classops.evaluate import (
    classification_metrics,
    latency_profile,
    ood_metrics,
    routing_metrics,
    save_figures,
    slice_metrics,
)
from classops.models.bundle import NewsClassifier

log = logging.getLogger("classops.train")


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,  # noqa: S607
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def evaluate_model(model: NewsClassifier, test: pd.DataFrame, settings: Settings,
                   with_extras: bool = True) -> tuple[dict, np.ndarray]:
    full = model.predict_full(test["text"].tolist(), already_clean=True)
    probs, y = full["probs"], test["label"].to_numpy()
    metrics = classification_metrics(y, probs)
    metrics["routing"] = routing_metrics(probs, y, model.t_auto)
    metrics.update(latency_profile(model, test["raw_text"].tolist()))
    if with_extras:
        try:
            ood = load_ood(settings, subset="test")
            o = model.predict_full(ood["text"].tolist(), already_clean=True)
            metrics["ood"] = ood_metrics(full["ood_score"], o["ood_score"], model.ood_threshold, ood["group"])
        except Exception as exc:  # noqa: BLE001 - offline environments
            log.warning("OOD evaluation skipped: %s", exc)
        if model.level2 is not None:
            from sklearn.metrics import f1_score

            l2t = load_scitech_level2(settings, subset="test")
            pred, _ = model.level2.predict(l2t["text"].tolist())
            metrics["level2_macro_f1"] = round(float(f1_score(l2t["sub"], pred, average="macro")), 4)
        metrics["fairness"] = slice_metrics(test, probs)
    return metrics, probs


def run_training(settings: Settings | None = None, sample: int = 0, use_mlflow: bool = True,
                 extra_labels: pd.DataFrame | None = None, alias: str | None = None,
                 run_name: str | None = None, params_override: dict | None = None,
                 level2: bool = True, save_local: bool = True, register: bool = True,
                 write_reports: bool = True) -> dict:
    s = settings or get_settings()
    t0 = time.perf_counter()
    train_df = load_ag_news("train", s, sample=sample)
    test_df = load_ag_news("test", s)

    stream = stream_mask(train_df["raw_text"])
    train_df = train_df[~stream].reset_index(drop=True)
    train_df, dedup_stats = dedupe(train_df, test_df)
    dedup_stats["held_out_stream"] = int(stream.sum())
    report = validate_frame(train_df)
    report.stats["dedupe"] = dedup_stats
    leak = overlap(train_df, test_df)
    if not report.ok or leak:
        raise ValueError(f"data validation failed: {report.issues} leakage={leak}")

    tr, va = train_test_split(train_df, test_size=0.05, stratify=train_df["label"], random_state=42)
    n_extra = 0
    if extra_labels is not None and len(extra_labels):
        extra = extra_labels[["text", "label"]].copy()
        extra["text"] = extra["text"].map(clean_text)
        extra = extra[~extra["text"].isin(set(test_df["text"]))]  # never train on the evaluation set
        n_extra = len(extra)
        # Up-weight fresh human labels by repetition so 20-100 items can move a 114k-item model.
        tr = pd.concat([tr[["text", "label"]], pd.concat([extra] * 20, ignore_index=True)], ignore_index=True)

    l2 = load_scitech_level2(s, subset="train") if level2 else None
    params = {"max_features": 300_000, "char_features": 300_000, "C": 4.0, "svd_dim": 64}
    params.update(params_override or {})
    model = NewsClassifier(**params)
    model.fit(tr["text"].tolist(), tr["label"].to_numpy(), va["text"].tolist(), va["label"].to_numpy(),
              level2_texts=l2["text"].tolist() if l2 is not None else None,
              level2_y=l2["sub"].tolist() if l2 is not None else None)

    metrics, probs = evaluate_model(model, test_df, s)
    metrics["n_feedback_labels"] = n_extra
    metrics["data"] = report.stats
    model.meta.update({"metrics": {k: v for k, v in metrics.items() if isinstance(v, (int, float))},
                       "data_hash": file_hash(ag_news_path("train", s)), "git_sha": _git_sha(),
                       "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S")})

    fig_dir = s.reports_dir / ("figures" if write_reports else f"tmp-{time.time_ns()}")
    figures = save_figures(metrics, fig_dir, probs, test_df["label"].to_numpy())
    if write_reports:
        s.reports_dir.mkdir(parents=True, exist_ok=True)
        (s.reports_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False),
                                                    encoding="utf-8")

    result = {"metrics": metrics, "version": None, "run_id": None, "model": model}
    if save_local:
        s.model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, s.local_model_path, compress=3)
    if use_mlflow and registry.enabled(s):
        run_id, version = registry.log_run(
            model, metrics, {**params, "sample": sample, "n_feedback_labels": n_extra, "train_rows": len(tr)},
            figures, s, run_name or f"train-{time.strftime('%m%d-%H%M')}",
            tags={"data_hash": model.meta["data_hash"], "git_sha": model.meta["git_sha"]}, register=register)
        result.update(run_id=run_id, version=version)
        if version and register:
            if alias:
                registry.set_alias(alias, version, s)
            elif registry.alias_version(registry.CHAMPION, s) is None:
                registry.set_alias(registry.CHAMPION, version, s)
            else:
                registry.set_alias(registry.CHALLENGER, version, s)
    if not write_reports:
        import shutil

        shutil.rmtree(fig_dir, ignore_errors=True)
    log.info("training done in %.1fs: macro_f1=%.4f version=%s", time.perf_counter() - t0,
             metrics["macro_f1"], result["version"])
    return result


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description="Train the ClassOps news classifier")
    ap.add_argument("--sample", type=int, default=get_settings().train_sample)
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--alias", choices=["champion", "challenger"], default=None)
    ap.add_argument("--run-name", default=None)
    args = ap.parse_args()
    res = run_training(sample=args.sample, use_mlflow=not args.no_mlflow, alias=args.alias, run_name=args.run_name)
    m = res["metrics"]
    print(json.dumps({k: m[k] for k in ("accuracy", "macro_f1", "min_class_f1", "ece", "latency_p95_ms")}
                     | {"routing": {k: v for k, v in m["routing"].items() if k != "curve"}, "ood": m.get("ood"),
                        "level2_macro_f1": m.get("level2_macro_f1"), "version": res["version"]}, indent=2))


if __name__ == "__main__":
    main()
