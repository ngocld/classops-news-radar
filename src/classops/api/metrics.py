"""Prometheus metrics exposed by the API at /metrics."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

REQUEST_LATENCY = Histogram(
    "classops_http_request_duration_seconds", "HTTP request latency", ["method", "path"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 1, 2, 5))
REQUESTS = Counter("classops_http_requests_total", "HTTP requests", ["method", "path", "status"])

PREDICTIONS = Counter("classops_predictions_total", "Predictions served", ["channel", "decision", "model_version"])
CONFIDENCE = Histogram("classops_prediction_confidence", "Top-class probability",
                       buckets=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99, 1.0))
ENTROPY = Histogram("classops_prediction_entropy", "Normalised entropy of the class distribution",
                    buckets=(0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0))
OOD_SCORE = Histogram("classops_ood_score", "Out-of-domain score", buckets=(-2, -1, 0, 0.5, 1, 1.5, 2, 3, 4, 6))
CACHE_HITS = Counter("classops_cache_hits_total", "Prediction cache hits")
SHADOW = Counter("classops_shadow_predictions_total", "Challenger shadow predictions", ["agree"])
FEEDBACK = Counter("classops_feedback_total", "Feedback received", ["kind", "role"])
LABELS_ADDED = Counter("classops_labels_total", "Human labels added", ["label"])
ALERTS = Counter("classops_alerts_received_total", "Alerts received from Alertmanager", ["alertname", "status"])
MODEL_INFO = Gauge("classops_model_info", "Loaded model versions", ["role", "version"])
MODEL_RELOADS = Counter("classops_model_reloads_total", "Model reloads", ["role"])
QUEUE_SIZE = Gauge("classops_labeling_queue_size", "Items waiting for a human label")
LABELS_NEW = Gauge("classops_labels_new", "Human labels not yet used in a training run")
# Learning-loop state. Prefect runs flows in sub-processes, so these are read from Postgres / the
# loaded models at scrape time instead of being pushed by the worker.
DRIFT_PSI = Gauge("classops_drift_psi", "PSI of recent traffic vs the training reference (latest drift-check)", ["kind"])
MODEL_F1 = Gauge("classops_model_macro_f1", "Macro-F1 on the fixed AG News test set", ["role", "version"])
RETRAINS = Gauge("classops_retrain_runs", "Retraining runs recorded", ["status"])
