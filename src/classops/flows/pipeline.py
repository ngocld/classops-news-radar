"""Prefect flows of the learning loop.

* drift-check (every DRIFT_INTERVAL_S): PSI of recent traffic vs the champion's reference;
  triggers retraining when PSI > 0.2 or >= 20 new human labels; applies data retention.
* retrain-on-feedback: retrain on AG News + all human labels, log to MLflow, register the
  result as *challenger* (served in shadow until promoted through the quality gate).
"""

from __future__ import annotations

import logging
import time

import numpy as np
from prefect import flow, get_run_logger, task

from classops import registry, store
from classops.config import LABELS, get_settings
from classops.drift import drift_report

log = logging.getLogger("classops.flows")
_ref_cache: dict[str, dict] = {}
DRIFT_RETRAIN_COOLDOWN_S = 1800


def champion_reference() -> tuple[str | None, dict | None]:
    s = get_settings()
    mv = registry.alias_version(registry.CHAMPION, s) if registry.enabled(s) else None
    version = str(mv.version) if mv else "local"
    if version not in _ref_cache:
        if mv is not None:
            model, _ = registry.load_alias(registry.CHAMPION, s)
        else:
            import joblib

            if not s.local_model_path.exists():
                return None, None
            model = joblib.load(s.local_model_path)
        _ref_cache.clear()
        _ref_cache[version] = {"drift": model.meta["drift_reference"], "metrics": model.meta.get("metrics", {})}
    return version, _ref_cache[version]


@task
def compute_drift(window: int) -> dict | None:
    engine = store.get_engine()
    df = store.recent_predictions(engine, window)
    if len(df) < 100:
        return None
    _, ref = champion_reference()
    if ref is None:
        return None
    z = np.array([row for row in df["z"] if row]) if df["z"].notna().any() else None
    return drift_report(ref["drift"], df["label_idx"].to_numpy(), df["confidence"].to_numpy(), z, len(LABELS))


@flow(name="retrain-on-feedback", log_prints=True)
def retrain_on_feedback(reason: str = "labels") -> dict:
    from classops.train import run_training

    logger = get_run_logger()
    s = get_settings()
    engine = store.get_engine()
    labels = store.training_labels(engine)
    logger.info("retraining (%s) with %d human labels", reason, len(labels))
    store.add_event(engine, "train_started", None, {"reason": reason, "n_labels": len(labels)})
    try:
        res = run_training(s, sample=s.train_sample, extra_labels=labels, alias=registry.CHALLENGER,
                           run_name=f"retrain-{reason}-{time.strftime('%m%d-%H%M')}", save_local=False)
    except Exception as exc:
        store.add_event(engine, "train_failed", None, {"reason": reason, "error": str(exc)})
        raise
    version = res["version"] or "local"
    store.mark_labels_used(engine, version)
    m = res["metrics"]
    summary = {"reason": reason, "version": version, "n_labels": len(labels), "macro_f1": m["macro_f1"],
               "min_class_f1": m["min_class_f1"], "auto_coverage": m["routing"]["auto_coverage"]}
    store.add_event(engine, "train", version, summary)
    logger.info("challenger v%s registered: %s", version, summary)
    return summary


@flow(name="drift-check", log_prints=True)
def drift_check() -> dict:
    logger = get_run_logger()
    s = get_settings()
    engine = store.get_engine()
    stats = store.label_stats(engine)
    rep = compute_drift(s.drift_window)
    drifted = bool(rep and rep["max_psi"] > s.psi_threshold)
    enough_labels = stats["labels_new"] >= s.retrain_min_labels
    last_train = store.last_event_time(engine, ["train"])
    cooled = last_train is None or (store._now() - last_train).total_seconds() > DRIFT_RETRAIN_COOLDOWN_S
    running = store.retrain_running(engine)
    trigger = not running and (enough_labels or (drifted and cooled and stats["labels_new"] > 0))
    if rep:
        store.add_drift_report(engine, rep, trigger)
    purged = store.purge_older_than(engine, s.retention_days)
    logger.info("drift=%s labels_new=%d running=%s trigger=%s purged=%d", rep, stats["labels_new"], running,
                trigger, purged)
    result = {"drift": rep, "labels_new": stats["labels_new"], "retrain_running": running, "triggered": trigger,
              "purged": purged}
    if trigger:
        result["retrain"] = retrain_on_feedback(reason="labels" if enough_labels else "drift")
    return result
