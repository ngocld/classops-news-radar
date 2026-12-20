"""Generate the two provisioned Grafana dashboards (keeps panel JSON consistent and reviewable).

    python scripts/build_dashboards.py
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "monitoring" / "grafana" / "dashboards"
DS = {"type": "prometheus", "uid": "prometheus"}
_id = 0


def _next() -> int:
    global _id
    _id += 1
    return _id


def target(expr: str, legend: str = "", ref: str = "A") -> dict:
    return {"datasource": DS, "expr": expr, "legendFormat": legend, "refId": ref}


def stat(title, expr, x, y, w=4, h=4, unit="none", legend="", decimals=None, thresholds=None, desc=""):
    steps = thresholds or [{"color": "blue", "value": None}]
    return {
        "id": _next(), "type": "stat", "title": title, "description": desc, "datasource": DS,
        "gridPos": {"x": x, "y": y, "w": w, "h": h}, "targets": [target(expr, legend)],
        "fieldConfig": {"defaults": {"unit": unit, "decimals": decimals,
                                     "thresholds": {"mode": "absolute", "steps": steps}, "color": {"mode": "thresholds"}},
                        "overrides": []},
        "options": {"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
                    "colorMode": "background", "graphMode": "area", "textMode": "auto", "justifyMode": "center"},
    }


def ts(title, targets, x, y, w=12, h=8, unit="none", stack=False, threshold=None, desc="", minv=None, maxv=None):
    custom = {"lineWidth": 2, "fillOpacity": 25 if stack else 8, "showPoints": "never",
              "stacking": {"mode": "normal" if stack else "none", "group": "A"}}
    defaults = {"unit": unit, "custom": custom, "min": minv, "max": maxv}
    if threshold is not None:
        custom["thresholdsStyle"] = {"mode": "line+area"}
        defaults["thresholds"] = {"mode": "absolute", "steps": [{"color": "transparent", "value": None},
                                                                {"color": "red", "value": threshold}]}
    return {"id": _next(), "type": "timeseries", "title": title, "description": desc, "datasource": DS,
            "gridPos": {"x": x, "y": y, "w": w, "h": h},
            "targets": [target(e, lg, chr(65 + i)) for i, (e, lg) in enumerate(targets)],
            "fieldConfig": {"defaults": defaults, "overrides": []},
            "options": {"legend": {"displayMode": "list", "placement": "bottom"}, "tooltip": {"mode": "multi"}}}


def dashboard(uid, title, panels, desc):
    return {"uid": uid, "title": title, "description": desc, "tags": ["classops"], "timezone": "browser",
            "schemaVersion": 39, "version": 1, "refresh": "10s", "time": {"from": "now-30m", "to": "now"},
            "panels": panels, "templating": {"list": []}, "annotations": {"list": []}, "editable": True}


GREEN_RED = [{"color": "green", "value": None}, {"color": "red", "value": 1}]

service = dashboard("classops-service", "ClassOps – Service", [
    stat("API up", 'up{job="api"}', 0, 0, thresholds=[{"color": "red", "value": None}, {"color": "green", "value": 1}]),
    stat("Worker up", 'up{job="worker"}', 4, 0, thresholds=[{"color": "red", "value": None}, {"color": "green", "value": 1}]),
    stat("Requests / s", "sum(rate(classops_http_requests_total[1m]))", 8, 0, unit="reqps", decimals=2),
    stat("p95 latency /predict", 'histogram_quantile(0.95, sum by (le) (rate(classops_http_request_duration_seconds_bucket{path="/predict"}[5m])))',
         12, 0, unit="s", thresholds=[{"color": "green", "value": None}, {"color": "orange", "value": 0.15}, {"color": "red", "value": 0.2}],
         desc="Target p95 ≤ 200 ms (NFR-01)"),
    stat("5xx error rate", 'sum(rate(classops_http_requests_total{status=~"5.."}[5m])) / clamp_min(sum(rate(classops_http_requests_total[5m])), 1e-9)',
         16, 0, unit="percentunit", decimals=2, thresholds=[{"color": "green", "value": None}, {"color": "red", "value": 0.005}]),
    stat("Firing alerts", 'count(ALERTS{alertstate="firing"}) or vector(0)', 20, 0,
         thresholds=[{"color": "green", "value": None}, {"color": "red", "value": 1}]),
    ts("Request rate by endpoint", [("sum by (path) (rate(classops_http_requests_total[1m]))", "{{path}}")], 0, 4, unit="reqps"),
    ts("Latency /predict", [
        ('histogram_quantile(0.50, sum by (le) (rate(classops_http_request_duration_seconds_bucket{path="/predict"}[5m])))', "p50"),
        ('histogram_quantile(0.95, sum by (le) (rate(classops_http_request_duration_seconds_bucket{path="/predict"}[5m])))', "p95"),
        ('histogram_quantile(0.99, sum by (le) (rate(classops_http_request_duration_seconds_bucket{path="/predict"}[5m])))', "p99"),
    ], 12, 4, unit="s", threshold=0.2),
    ts("Responses by status", [("sum by (status) (rate(classops_http_requests_total[1m]))", "{{status}}")], 0, 12, unit="reqps", stack=True),
    ts("Cache hits / s", [("rate(classops_cache_hits_total[1m])", "redis hits")], 12, 12, unit="ops"),
], "Availability, latency and errors of the ClassOps API")

model = dashboard("classops-model", "ClassOps – Model health", [
    stat("Champion macro-F1", 'classops_model_macro_f1{role="champion"}', 0, 0, legend="v{{version}}", decimals=3,
         thresholds=[{"color": "red", "value": None}, {"color": "green", "value": 0.915}], desc="Fixed AG News test set; target ≥ 0.915"),
    stat("Auto-routed share", 'sum(rate(classops_predictions_total{decision="auto"}[15m])) / clamp_min(sum(rate(classops_predictions_total{decision!="ood"}[15m])), 1e-9)',
         4, 0, unit="percentunit", decimals=1, thresholds=[{"color": "red", "value": None}, {"color": "green", "value": 0.8}],
         desc="In-scope news routed without a human; target ≥ 80%"),
    stat("Out-of-scope share", 'sum(rate(classops_predictions_total{decision="ood"}[15m])) / clamp_min(sum(rate(classops_predictions_total[15m])), 1e-9)',
         8, 0, unit="percentunit", decimals=1, thresholds=[{"color": "green", "value": None}, {"color": "red", "value": 0.15}]),
    stat("Drift (max PSI)", 'classops_drift_psi{kind="max"}', 12, 0, decimals=3,
         thresholds=[{"color": "green", "value": None}, {"color": "orange", "value": 0.1}, {"color": "red", "value": 0.2}]),
    stat("Review queue", "classops_labeling_queue_size", 16, 0, thresholds=[{"color": "blue", "value": None}, {"color": "orange", "value": 100}]),
    stat("New labels (retrain at 20)", "classops_labels_new", 20, 0, thresholds=[{"color": "blue", "value": None}, {"color": "green", "value": 20}]),
    ts("News per channel", [("sum by (channel) (rate(classops_predictions_total[5m])) * 60", "{{channel}}")], 0, 4, unit="none", stack=True,
       desc="Items per minute"),
    ts("Routing decision mix", [("sum by (decision) (rate(classops_predictions_total[5m])) * 60", "{{decision}}")], 12, 4, stack=True),
    ts("Drift PSI", [('classops_drift_psi{kind!="max"}', "{{kind}}")], 0, 12, threshold=0.2, minv=0),
    ts("Mean confidence & entropy", [
        ("sum(rate(classops_prediction_confidence_sum[5m])) / clamp_min(sum(rate(classops_prediction_confidence_count[5m])), 1e-9)", "confidence"),
        ("sum(rate(classops_prediction_entropy_sum[5m])) / clamp_min(sum(rate(classops_prediction_entropy_count[5m])), 1e-9)", "entropy"),
    ], 12, 12, unit="percentunit", minv=0, maxv=1),
    ts("Feedback & misroute ratio", [
        ("sum by (kind) (increase(classops_feedback_total[10m]))", "{{kind}}"),
    ], 0, 20),
    ts("Champion vs challenger (shadow agreement)", [
        ('sum(rate(classops_shadow_predictions_total{agree="true"}[10m])) / clamp_min(sum(rate(classops_shadow_predictions_total[10m])), 1e-9)', "agreement"),
    ], 12, 20, unit="percentunit", minv=0, maxv=1),
    ts("Model versions & retrains", [
        ('classops_model_macro_f1', "{{role}} v{{version}}"),
    ], 0, 28, minv=0.85, maxv=0.95),
    stat("Retrain runs", 'sum(classops_retrain_runs{status="success"}) or vector(0)', 12, 28, w=6, h=8),
    stat("Alerts received by API", "sum(classops_alerts_received_total) or vector(0)", 18, 28, w=6, h=8),
], "Quality, routing, drift and the learning loop")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "service.json").write_text(json.dumps(service, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "model-health.json").write_text(json.dumps(model, indent=2, ensure_ascii=False), encoding="utf-8")
    print("written", list(OUT.iterdir()))


if __name__ == "__main__":
    main()
