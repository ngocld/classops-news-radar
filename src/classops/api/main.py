"""ClassOps REST API (FastAPI). Swagger UI: /docs · OpenAPI: /openapi.json · metrics: /metrics."""

from __future__ import annotations

import logging
import time
from collections import Counter as Tally
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, RedirectResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from classops import __version__, registry, store
from classops.api import metrics as M
from classops.api.schemas import (
    BatchRequest,
    BatchResponse,
    ExplainRequest,
    FeedbackRequest,
    LabelRequest,
    NewsItem,
    Prediction,
)
from classops.api.service import ModelService
from classops.config import LABELS, get_settings
from classops.data.clean import join_title
from classops.explain import explain as explain_text
from classops.privacy import pseudonymize

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("classops.api")
STATIC = Path(__file__).parent / "static"

TAGS = [
    {"name": "prediction", "description": "Classify and route news items"},
    {"name": "feedback", "description": "Recipient feedback and reviewer labelling (active learning)"},
    {"name": "model", "description": "Model registry: info, promote, rollback, retrain"},
    {"name": "ops", "description": "Health, metrics, alerts"},
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.settings = settings
    app.state.engine = store.get_engine(settings.database_url)
    svc = ModelService(settings)
    svc.load()
    svc.start_reloader()
    app.state.svc = svc
    yield
    svc.stop()


app = FastAPI(
    title="ClassOps – Radar tin tức doanh nghiệp",
    version=__version__,
    description="Self-learning news classification and routing for Sen Vàng Group (DDM501, Topic 9). "
                "Classifies English news into 4 channels (World, Sports, Business, Sci/Tech), detects "
                "out-of-scope items, routes to departments, collects feedback and retrains.",
    openapi_tags=TAGS,
    lifespan=lifespan,
)


@app.middleware("http")
async def prometheus_middleware(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    route = request.scope.get("route")
    path = getattr(route, "path", "unmatched")
    if path != "/metrics":
        M.REQUEST_LATENCY.labels(request.method, path).observe(time.perf_counter() - start)
        M.REQUESTS.labels(request.method, path, str(response.status_code)).inc()
    return response


def svc_dep(request: Request) -> ModelService:
    svc: ModelService = request.app.state.svc
    if not svc.ready and not svc.load():
        raise HTTPException(503, "model not loaded yet – the worker is training the first model")
    return svc


def admin(x_admin_token: str | None = Header(None)):
    if x_admin_token != get_settings().admin_token:
        raise HTTPException(401, "missing or invalid X-Admin-Token")


# ------------------------------------------------------------------ prediction
@app.post("/predict", response_model=Prediction, tags=["prediction"])
def predict(item: NewsItem, background: BackgroundTasks, request: Request,
            explain: bool = Query(False, description="Include LIME + linear + nearest-example explanation"),
            svc: ModelService = Depends(svc_dep)):
    results, rows = svc.predict([item.model_dump()])
    background.add_task(store.insert_predictions, request.app.state.engine, rows)
    res = results[0]
    if explain:
        res["explanation"] = explain_text(svc.champion, join_title(item.title, item.text),
                                          LABELS.index(res["channel"]))
    return res


@app.post("/predict/batch", response_model=BatchResponse, tags=["prediction"])
def predict_batch(req: BatchRequest, background: BackgroundTasks, request: Request,
                  svc: ModelService = Depends(svc_dep)):
    results, rows = svc.predict([i.model_dump() for i in req.items])
    background.add_task(store.insert_predictions, request.app.state.engine, rows)
    return {"predictions": results, "summary": dict(Tally(r["decision"] for r in results))}


@app.post("/explain", tags=["prediction"])
def explain_endpoint(req: ExplainRequest, svc: ModelService = Depends(svc_dep)):
    return explain_text(svc.champion, join_title(req.title, req.text))


@app.get("/routing", tags=["prediction"])
def routing(svc: ModelService = Depends(svc_dep)):
    return {"routing": svc.routing, "thresholds": svc.thresholds()}


# ------------------------------------------------------------------ feedback & labelling
@app.post("/feedback", tags=["feedback"])
def feedback(req: FeedbackRequest, request: Request):
    engine = request.app.state.engine
    pred = store.get_prediction(engine, req.prediction_id)
    if pred is None:
        raise HTTPException(404, "prediction not found")
    if req.kind == "correct" and not req.label:
        raise HTTPException(422, "label is required when kind='correct'")
    store.add_feedback(engine, req.prediction_id, req.kind, req.label, "recipient",
                       pseudonymize(req.user_id, get_settings().pii_salt))
    M.FEEDBACK.labels(req.kind, "recipient").inc()
    return {"status": "recorded", "queued_for_review": req.kind in ("correct", "irrelevant")}


@app.get("/labeling/queue", tags=["feedback"])
def labeling_queue(request: Request, limit: int = Query(20, ge=1, le=200)):
    items = store.labeling_queue(request.app.state.engine, limit)
    return {"items": items, "count": len(items)}


@app.post("/labeling/{prediction_id}", tags=["feedback"])
def label_item(prediction_id: str, req: LabelRequest, request: Request):
    ok = store.add_label(request.app.state.engine, prediction_id, req.label,
                         pseudonymize(req.reviewer, get_settings().pii_salt))
    if not ok:
        raise HTTPException(404, "prediction not found")
    M.LABELS_ADDED.labels(req.label).inc()
    M.FEEDBACK.labels("label", "reviewer").inc()
    stats = store.label_stats(request.app.state.engine)
    return {"status": "labeled", **stats,
            "retrain_ready": stats["labels_new"] >= get_settings().retrain_min_labels}


@app.get("/labeling/stats", tags=["feedback"])
def labeling_stats(request: Request):
    stats = store.label_stats(request.app.state.engine)
    return {**stats, "retrain_min_labels": get_settings().retrain_min_labels}


# ------------------------------------------------------------------ model registry
@app.get("/model/info", tags=["model"])
def model_info(request: Request, svc: ModelService = Depends(svc_dep)):
    m = svc.champion
    info = {
        "champion": {"version": svc.champion_version, "trained_at": m.meta.get("trained_at"),
                     "metrics": m.meta.get("metrics", {}), "n_train": m.meta.get("n_train")},
        "challenger": None, "thresholds": svc.thresholds(), "labels": LABELS,
        "registry": "mlflow" if registry.enabled(svc.s) else "local-file",
        "events": store.recent_events(request.app.state.engine, 10),
        "drift": store.latest_drift(request.app.state.engine),
    }
    if svc.challenger is not None:
        info["challenger"] = {"version": svc.challenger_version, "metrics": svc.challenger.meta.get("metrics", {}),
                              "trained_at": svc.challenger.meta.get("trained_at")}
    return info


def _feedback_comparison(svc: ModelService, engine) -> dict | None:
    df = store.feedback_accuracy_frame(engine)
    if df.empty or svc.challenger is None:
        return None
    y = df["label"].map(LABELS.index).to_numpy()
    texts = df["text_masked"].tolist()
    return {"n": len(df),
            "champion_acc": float((svc.champion.predict_proba(texts).argmax(1) == y).mean()),
            "challenger_acc": float((svc.challenger.predict_proba(texts).argmax(1) == y).mean())}


@app.post("/admin/promote", tags=["model"], dependencies=[Depends(admin)])
def promote(request: Request, force: bool = False, svc: ModelService = Depends(svc_dep)):
    if not registry.enabled(svc.s):
        raise HTTPException(409, "model registry (MLflow) is not configured")
    fb = _feedback_comparison(svc, request.app.state.engine)
    res = registry.promote(svc.s, force=force, feedback=fb)
    store.add_event(request.app.state.engine, "promote" if res.get("promoted") else "gate_failed",
                    res.get("champion") or res.get("challenger"), {**res, "feedback": fb})
    svc.load()
    return {**res, "feedback_check": fb}


@app.post("/admin/rollback", tags=["model"], dependencies=[Depends(admin)])
def rollback(request: Request, svc: ModelService = Depends(svc_dep)):
    if not registry.enabled(svc.s):
        raise HTTPException(409, "model registry (MLflow) is not configured")
    res = registry.rollback(svc.s)
    store.add_event(request.app.state.engine, "rollback", res.get("champion"), res)
    svc.load()
    return res


@app.post("/admin/reload", tags=["model"], dependencies=[Depends(admin)])
def reload(svc: ModelService = Depends(svc_dep)):
    svc.load()
    return {"champion": svc.champion_version, "challenger": svc.challenger_version}


@app.post("/admin/retrain", tags=["model"], dependencies=[Depends(admin)])
def retrain():
    """Trigger the Prefect `retrain-on-feedback` deployment (runs in the worker)."""
    try:
        from prefect.deployments import run_deployment

        run = run_deployment(name="retrain-on-feedback/retrain-on-feedback", timeout=0,
                             parameters={"reason": "manual"})
        return {"status": "scheduled", "flow_run_id": str(run.id)}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(503, f"could not reach Prefect: {exc}") from exc


# ------------------------------------------------------------------ ops
@app.get("/health", tags=["ops"])
def health(request: Request):
    svc: ModelService = request.app.state.svc
    db_ok = store.ping(request.app.state.engine)
    try:
        cache_ok = bool(svc.cache.ping())
    except Exception:  # noqa: BLE001
        cache_ok = False
    status = "ok" if svc.ready and db_ok else ("loading" if db_ok else "degraded")
    return {"status": status, "model_loaded": svc.ready, "champion": svc.champion_version,
            "challenger": svc.challenger_version, "database": db_ok, "cache": cache_ok, "version": __version__}


@app.get("/metrics", tags=["ops"], include_in_schema=False)
def metrics(request: Request):
    try:
        stats = store.label_stats(request.app.state.engine)
        M.QUEUE_SIZE.set(stats["queue_size"])
        M.LABELS_NEW.set(stats["labels_new"])
        engine = request.app.state.engine
        drift = store.latest_drift(engine)
        if drift:
            for kind in ("label", "confidence", "embedding", "max"):
                M.DRIFT_PSI.labels(kind).set(drift[f"{kind}_psi"])
        for status, n in store.count_events(engine, ["train", "train_failed"]).items():
            M.RETRAINS.labels("success" if status == "train" else "failed").set(n)
        svc: ModelService = request.app.state.svc
        M.MODEL_F1.clear()
        for role, model, ver in (("champion", svc.champion, svc.champion_version),
                                 ("challenger", svc.challenger, svc.challenger_version)):
            f1 = model.meta.get("metrics", {}).get("macro_f1") if model is not None else None
            if f1 is not None:
                M.MODEL_F1.labels(role, ver).set(f1)
    except Exception as exc:  # noqa: BLE001 - metrics must never fail the scrape
        log.debug("label stats unavailable: %s", exc)
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/alerts/webhook", tags=["ops"])
async def alert_webhook(request: Request):
    """Receiver for Alertmanager notifications (stored + counted, shown in the UI)."""
    body = await request.json()
    for a in body.get("alerts", []):
        name = a.get("labels", {}).get("alertname", "unknown")
        status = a.get("status", body.get("status", "firing"))
        store.add_alert(request.app.state.engine, name, status, a.get("labels", {}).get("severity", ""),
                        a.get("annotations", {}).get("summary", ""))
        M.ALERTS.labels(name, status).inc()
        log.warning("ALERT %s [%s]: %s", name, status, a.get("annotations", {}).get("summary", ""))
    return {"received": len(body.get("alerts", []))}


@app.get("/alerts", tags=["ops"])
def list_alerts(request: Request, limit: int = Query(20, ge=1, le=200)):
    return {"alerts": store.recent_alerts(request.app.state.engine, limit)}


@app.get("/stats", tags=["ops"])
def stats(request: Request, limit: int = Query(500, ge=10, le=5000)):
    df = store.recent_predictions(request.app.state.engine, limit)
    if df.empty:
        return {"n": 0}
    return {"n": len(df), "ood_rate": round(float(df.is_ood.mean()), 4),
            "channel_share": {LABELS[int(k)]: round(float(v), 4)
                              for k, v in df.label_idx.value_counts(normalize=True).sort_index().items()},
            "mean_confidence": round(float(np.mean(df.confidence)), 4)}


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/ui")


@app.get("/ui", include_in_schema=False)
def ui():
    return FileResponse(STATIC / "index.html")
