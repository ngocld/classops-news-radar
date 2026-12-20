"""MLflow tracking + Model Registry helpers (champion / challenger / previous aliases)."""

from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path

import joblib

from classops.config import Settings, get_settings

log = logging.getLogger(__name__)

CHAMPION, CHALLENGER, PREVIOUS = "champion", "challenger", "previous"

# Promotion gate (Part A, §7.3)
GATE = {"max_f1_drop": 0.005, "max_class_drop": 0.02, "max_latency_increase": 0.20}


def enabled(settings: Settings | None = None) -> bool:
    return bool((settings or get_settings()).mlflow_uri)


def _client(settings: Settings):
    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(settings.mlflow_uri)
    return MlflowClient(tracking_uri=settings.mlflow_uri)


def _wrapper_class():
    import mlflow.pyfunc

    class ClassOpsPyfunc(mlflow.pyfunc.PythonModel):
        """Lets any MLflow tool score the bundle: input DataFrame with a `text` column."""

        def load_context(self, context):
            self.model = joblib.load(context.artifacts["bundle"])

        def predict(self, context, model_input, params=None):  # noqa: ARG002 - MLflow signature
            import pandas as pd

            probs = self.model.predict_proba(model_input["text"].astype(str).tolist())
            return pd.DataFrame(probs, columns=["World", "Sports", "Business", "Sci/Tech"])

    return ClassOpsPyfunc


def log_run(model, metrics: dict, params: dict, figures: list[Path], settings: Settings,
            run_name: str, register: bool = True, tags: dict | None = None) -> tuple[str, str | None]:
    """Log one training run; optionally register it. Returns (run_id, model_version)."""
    import mlflow

    _client(settings)
    mlflow.set_experiment(settings.experiment)
    flat = {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
    for k, v in metrics.get("routing", {}).items():
        if isinstance(v, (int, float)):
            flat[f"routing_{k}"] = v
    for k, v in metrics.get("ood", {}).items():
        if isinstance(v, (int, float)):
            flat[k] = v
    for dim, d in metrics.get("fairness", {}).items():
        flat[f"fairness_{dim}_max_gap"] = d["max_gap"]
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)
        mlflow.log_metrics(flat)
        mlflow.set_tags(tags or {})
        with tempfile.TemporaryDirectory() as tmp:
            mpath = Path(tmp) / "metrics.json"
            mpath.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
            mlflow.log_artifact(str(mpath))
            for f in figures:
                mlflow.log_artifact(str(f), artifact_path="figures")
            bundle = Path(tmp) / "bundle.joblib"
            joblib.dump(model, bundle, compress=3)
            mlflow.pyfunc.log_model(artifact_path="model", python_model=_wrapper_class()(),
                                    artifacts={"bundle": str(bundle)},
                                    registered_model_name=settings.model_name if register else None)
        version = None
        if register:
            client = _client(settings)
            versions = client.search_model_versions(f"run_id='{run.info.run_id}'")
            version = versions[0].version if versions else None
    return run.info.run_id, version


def set_alias(alias: str, version: str, settings: Settings | None = None) -> None:
    s = settings or get_settings()
    _client(s).set_registered_model_alias(s.model_name, alias, str(version))


def delete_alias(alias: str, settings: Settings | None = None) -> None:
    s = settings or get_settings()
    try:
        _client(s).delete_registered_model_alias(s.model_name, alias)
    except Exception as exc:  # noqa: BLE001 - alias may not exist
        log.debug("alias %s not deleted: %s", alias, exc)


def alias_version(alias: str, settings: Settings | None = None):
    """Return the ModelVersion for an alias, or None."""
    s = settings or get_settings()
    try:
        return _client(s).get_model_version_by_alias(s.model_name, alias)
    except Exception:  # noqa: BLE001
        return None


def run_metrics(run_id: str, settings: Settings | None = None) -> dict:
    s = settings or get_settings()
    return dict(_client(s).get_run(run_id).data.metrics)


def load_alias(alias: str, settings: Settings | None = None):
    """Download and load the bundle behind an alias. Returns (model, version) or (None, None)."""
    import mlflow

    s = settings or get_settings()
    mv = alias_version(alias, s)
    if mv is None:
        return None, None
    _client(s)
    local = mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{s.model_name}@{alias}")
    model = joblib.load(Path(local) / "artifacts" / "bundle.joblib")
    model.meta["registry_version"] = str(mv.version)
    model.meta["run_id"] = mv.run_id
    return model, str(mv.version)


def gate_check(champion: dict, challenger: dict, feedback: dict | None = None) -> tuple[bool, list[str]]:
    """Promotion gate. Inputs are metric dicts (as logged to MLflow)."""
    reasons = []
    if challenger.get("macro_f1", 0) < champion.get("macro_f1", 0) - GATE["max_f1_drop"]:
        reasons.append(f"macro_f1 {challenger.get('macro_f1'):.4f} < champion {champion.get('macro_f1'):.4f} - 0.005")
    for k, v in champion.items():
        if k.startswith("f1_") and challenger.get(k, 0) < v - GATE["max_class_drop"]:
            reasons.append(f"{k} dropped {v - challenger.get(k, 0):.3f} > 0.02")
    lat_c, lat_n = champion.get("latency_p95_ms"), challenger.get("latency_p95_ms")
    if lat_c and lat_n and lat_n > lat_c * (1 + GATE["max_latency_increase"]) and lat_n > 20:
        reasons.append(f"p95 latency {lat_n:.1f} ms > champion {lat_c:.1f} ms + 20%")
    if feedback and feedback.get("n", 0) >= 10 and feedback["challenger_acc"] < feedback["champion_acc"]:
        reasons.append(f"feedback accuracy {feedback['challenger_acc']:.3f} < champion {feedback['champion_acc']:.3f}")
    return not reasons, reasons


def promote(settings: Settings | None = None, force: bool = False, feedback: dict | None = None) -> dict:
    s = settings or get_settings()
    chal = alias_version(CHALLENGER, s)
    if chal is None:
        return {"promoted": False, "reasons": ["no challenger registered"]}
    champ = alias_version(CHAMPION, s)
    if champ is not None and not force:
        ok, reasons = gate_check(run_metrics(champ.run_id, s), run_metrics(chal.run_id, s), feedback)
        if not ok:
            return {"promoted": False, "reasons": reasons, "challenger": chal.version, "champion": champ.version}
    if champ is not None:
        set_alias(PREVIOUS, champ.version, s)
    set_alias(CHAMPION, chal.version, s)
    delete_alias(CHALLENGER, s)
    return {"promoted": True, "champion": chal.version, "previous": champ.version if champ else None}


def rollback(settings: Settings | None = None) -> dict:
    s = settings or get_settings()
    prev, champ = alias_version(PREVIOUS, s), alias_version(CHAMPION, s)
    if prev is None:
        return {"rolled_back": False, "reason": "no previous version"}
    set_alias(CHAMPION, prev.version, s)
    if champ is not None:
        set_alias(PREVIOUS, champ.version, s)
    return {"rolled_back": True, "champion": prev.version, "previous": champ.version if champ else None}
