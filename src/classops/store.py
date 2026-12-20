"""Persistence (PostgreSQL in Docker, SQLite for local runs and tests) via SQLAlchemy Core."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime, timedelta
from functools import lru_cache

import pandas as pd
from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    func,
    select,
    text,
    update,
)
from sqlalchemy.engine import Engine

from classops.config import LABELS, get_settings

meta = MetaData()


def _now() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


predictions = Table(
    "predictions", meta,
    Column("id", String(36), primary_key=True),
    Column("created_at", DateTime, default=_now, index=True),
    Column("text_masked", Text, nullable=False),
    Column("source", String(120)),
    Column("channel", String(20), index=True),
    Column("label_idx", Integer),
    Column("probs", JSON),
    Column("confidence", Float),
    Column("entropy", Float, index=True),
    Column("ood_score", Float),
    Column("is_ood", Boolean),
    Column("decision", String(10), index=True),
    Column("secondary_channel", String(20)),
    Column("level2", String(40)),
    Column("model_version", String(20)),
    Column("shadow_label", String(20)),
    Column("shadow_version", String(20)),
    Column("latency_ms", Float),
    Column("z", JSON),
    Column("status", String(12), default="open", index=True),  # open | disputed | labeled
)

feedback = Table(
    "feedback", meta,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("prediction_id", String(36), index=True),
    Column("created_at", DateTime, default=_now),
    Column("kind", String(12)),  # confirm | correct | irrelevant
    Column("label", String(20)),
    Column("role", String(12)),  # recipient | reviewer
    Column("user_hash", String(32)),
)

labels = Table(
    "labels", meta,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("prediction_id", String(36), unique=True),
    Column("created_at", DateTime, default=_now, index=True),
    Column("text_masked", Text),
    Column("label", String(20)),  # one of LABELS or "OOD"
    Column("labeler_hash", String(32)),
    Column("used_in_version", String(20)),
)

alerts = Table(
    "alerts", meta,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("received_at", DateTime, default=_now, index=True),
    Column("name", String(80)),
    Column("status", String(12)),
    Column("severity", String(12)),
    Column("summary", Text),
)

drift_reports = Table(
    "drift_reports", meta,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("created_at", DateTime, default=_now, index=True),
    Column("n", Integer),
    Column("label_psi", Float),
    Column("confidence_psi", Float),
    Column("embedding_psi", Float),
    Column("max_psi", Float),
    Column("triggered", Boolean),
)

model_events = Table(
    "model_events", meta,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("created_at", DateTime, default=_now, index=True),
    Column("event", String(20)),
    Column("version", String(20)),
    Column("detail", JSON),
)


@lru_cache(maxsize=4)
def get_engine(url: str | None = None) -> Engine:
    url = url or get_settings().database_url
    kwargs = {"pool_pre_ping": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    engine = create_engine(url, **kwargs)
    meta.create_all(engine)
    return engine


def ping(engine: Engine) -> bool:
    try:
        with engine.connect() as c:
            c.execute(text("SELECT 1"))
        return True
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------- predictions
def insert_predictions(engine: Engine, rows: list[dict]) -> None:
    if not rows:
        return
    with engine.begin() as c:
        c.execute(predictions.insert(), rows)


def get_prediction(engine: Engine, pid: str) -> dict | None:
    with engine.connect() as c:
        row = c.execute(select(predictions).where(predictions.c.id == pid)).mappings().first()
    return dict(row) if row else None


def new_id() -> str:
    return str(uuid.uuid4())


def recent_predictions(engine: Engine, limit: int) -> pd.DataFrame:
    q = (select(predictions.c.label_idx, predictions.c.confidence, predictions.c.z, predictions.c.is_ood)
         .order_by(predictions.c.created_at.desc()).limit(limit))
    with engine.connect() as c:
        return pd.DataFrame(c.execute(q).mappings().all())


# ---------------------------------------------------------------- feedback & labels
def add_feedback(engine: Engine, pid: str, kind: str, label: str | None, role: str, user_hash: str | None) -> None:
    with engine.begin() as c:
        c.execute(feedback.insert().values(prediction_id=pid, kind=kind, label=label, role=role, user_hash=user_hash))
        if kind in ("correct", "irrelevant"):
            c.execute(update(predictions).where(predictions.c.id == pid, predictions.c.status == "open")
                      .values(status="disputed"))


def labeling_queue(engine: Engine, limit: int = 20) -> list[dict]:
    """Items needing a human label: disputed by a recipient, or routed to review/flag.
    Highest uncertainty (entropy) first – classic uncertainty sampling."""
    cols = [predictions.c.id, predictions.c.created_at, predictions.c.text_masked, predictions.c.channel,
            predictions.c.probs, predictions.c.confidence, predictions.c.entropy, predictions.c.decision,
            predictions.c.status, predictions.c.ood_score]
    q = (select(*cols)
         .where(predictions.c.status != "labeled")
         .where((predictions.c.status == "disputed") | predictions.c.decision.in_(["review", "flag", "ood"]))
         .order_by((predictions.c.status == "disputed").desc(), predictions.c.entropy.desc())
         .limit(limit))
    with engine.connect() as c:
        return [dict(r) for r in c.execute(q).mappings().all()]


def add_label(engine: Engine, pid: str, label: str, labeler_hash: str | None) -> bool:
    pred = get_prediction(engine, pid)
    if pred is None:
        return False
    with engine.begin() as c:
        existing = c.execute(select(labels.c.id).where(labels.c.prediction_id == pid)).first()
        if existing:
            c.execute(update(labels).where(labels.c.prediction_id == pid)
                      .values(label=label, labeler_hash=labeler_hash, used_in_version=None))
        else:
            c.execute(labels.insert().values(prediction_id=pid, text_masked=pred["text_masked"], label=label,
                                             labeler_hash=labeler_hash))
        c.execute(update(predictions).where(predictions.c.id == pid).values(status="labeled"))
        c.execute(feedback.insert().values(prediction_id=pid, kind="correct" if label != pred["channel"] else "confirm",
                                           label=label, role="reviewer", user_hash=labeler_hash))
    return True


def label_stats(engine: Engine) -> dict:
    with engine.connect() as c:
        total = c.execute(select(func.count()).select_from(labels)).scalar_one()
        new = c.execute(select(func.count()).select_from(labels).where(labels.c.used_in_version.is_(None))).scalar_one()
        queue = c.execute(select(func.count()).select_from(predictions)
                          .where(predictions.c.status != "labeled")
                          .where((predictions.c.status == "disputed")
                                 | predictions.c.decision.in_(["review", "flag", "ood"]))).scalar_one()
        fb = dict(c.execute(select(feedback.c.kind, func.count()).group_by(feedback.c.kind)).all())
    return {"labels_total": total, "labels_new": new, "queue_size": queue, "feedback": fb}


def training_labels(engine: Engine, only_new: bool = False) -> pd.DataFrame:
    q = select(labels.c.prediction_id, labels.c.text_masked, labels.c.label).where(labels.c.label.in_(LABELS))
    if only_new:
        q = q.where(labels.c.used_in_version.is_(None))
    with engine.connect() as c:
        df = pd.DataFrame(c.execute(q).mappings().all(), columns=["prediction_id", "text_masked", "label"])
    if df.empty:
        return pd.DataFrame(columns=["text", "label"])
    return pd.DataFrame({"text": df.text_masked, "label": df.label.map(LABELS.index)})


def mark_labels_used(engine: Engine, version: str) -> None:
    with engine.begin() as c:
        c.execute(update(labels).where(labels.c.used_in_version.is_(None)).values(used_in_version=str(version)))


def feedback_accuracy_frame(engine: Engine, days: int = 30) -> pd.DataFrame:
    since = _now() - timedelta(days=days)
    q = select(labels.c.text_masked, labels.c.label).where(labels.c.created_at >= since).where(labels.c.label.in_(LABELS))
    with engine.connect() as c:
        return pd.DataFrame(c.execute(q).mappings().all(), columns=["text_masked", "label"])


# ---------------------------------------------------------------- alerts / drift / events
def add_alert(engine: Engine, name: str, status: str, severity: str, summary: str) -> None:
    with engine.begin() as c:
        c.execute(alerts.insert().values(name=name, status=status, severity=severity, summary=summary))


def recent_alerts(engine: Engine, limit: int = 20) -> list[dict]:
    with engine.connect() as c:
        rows = c.execute(select(alerts).order_by(alerts.c.received_at.desc()).limit(limit)).mappings().all()
    return [dict(r) for r in rows]


def add_drift_report(engine: Engine, rep: dict, triggered: bool) -> None:
    with engine.begin() as c:
        c.execute(drift_reports.insert().values(n=rep["n"], label_psi=rep["label_psi"],
                                                confidence_psi=rep["confidence_psi"],
                                                embedding_psi=rep["embedding_psi"], max_psi=rep["max_psi"],
                                                triggered=triggered))


def latest_drift(engine: Engine) -> dict | None:
    with engine.connect() as c:
        row = c.execute(select(drift_reports).order_by(drift_reports.c.created_at.desc()).limit(1)).mappings().first()
    return dict(row) if row else None


def add_event(engine: Engine, event: str, version: str | None, detail: dict) -> None:
    with engine.begin() as c:
        c.execute(model_events.insert().values(event=event, version=str(version) if version else None,
                                               detail=json.loads(json.dumps(detail, default=str))))


def recent_events(engine: Engine, limit: int = 20) -> list[dict]:
    with engine.connect() as c:
        rows = c.execute(select(model_events).order_by(model_events.c.created_at.desc()).limit(limit)).mappings().all()
    return [dict(r) for r in rows]


def count_events(engine: Engine, events: list[str]) -> dict[str, int]:
    with engine.connect() as c:
        rows = c.execute(select(model_events.c.event, func.count()).where(model_events.c.event.in_(events))
                         .group_by(model_events.c.event)).all()
    return {e: n for e, n in rows}


def last_event_time(engine: Engine, events: list[str]) -> datetime | None:
    with engine.connect() as c:
        return c.execute(select(func.max(model_events.c.created_at)).where(model_events.c.event.in_(events))).scalar()


def retrain_running(engine: Engine, max_minutes: int = 60) -> bool:
    """A retrain started (event `train_started`) and has not finished yet. Stored in Postgres because
    Prefect executes every flow run in its own process."""
    started = last_event_time(engine, ["train_started"])
    if started is None or _now() - started > timedelta(minutes=max_minutes):
        return False
    finished = last_event_time(engine, ["train", "train_failed"])
    return finished is None or finished < started


def purge_older_than(engine: Engine, days: int) -> int:
    """Data-retention policy: delete stored news text older than `days` (Part A, NFR-05)."""
    cutoff = _now() - timedelta(days=days)
    with engine.begin() as c:
        res = c.execute(predictions.delete().where(predictions.c.created_at < cutoff)
                        .where(predictions.c.status != "labeled"))
    return res.rowcount or 0
