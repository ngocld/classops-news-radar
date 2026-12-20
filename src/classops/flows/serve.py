"""Worker entrypoint: expose worker metrics, bootstrap the first model, serve Prefect deployments.

    python -m classops.flows.serve
"""

from __future__ import annotations

import logging
import time
import urllib.request

from prefect import serve
from prometheus_client import start_http_server

from classops import registry, store
from classops.config import get_settings
from classops.flows.pipeline import drift_check, retrain_on_feedback

_handler = logging.StreamHandler()
_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
_pkg_logger = logging.getLogger("classops")  # Prefect configures the root logger; keep ours visible
_pkg_logger.addHandler(_handler)
_pkg_logger.setLevel(logging.INFO)
_pkg_logger.propagate = False
log = logging.getLogger("classops.worker")


def wait_for(url: str, name: str, timeout_s: int = 300) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            urllib.request.urlopen(url, timeout=3)  # noqa: S310 - internal service URL
            return
        except Exception:  # noqa: BLE001
            log.info("waiting for %s ...", name)
            time.sleep(3)
    raise RuntimeError(f"{name} not reachable at {url}")


def bootstrap() -> None:
    """Train and register the first champion if the registry is empty."""
    from classops.train import run_training

    s = get_settings()
    store.get_engine()  # creates tables
    if registry.enabled(s):
        wait_for(s.mlflow_uri.rstrip("/") + "/health", "MLflow")
        if registry.alias_version(registry.CHAMPION, s) is None:
            log.info("no champion in the registry – training the bootstrap model (sample=%s)", s.train_sample)
            res = run_training(s, sample=s.train_sample, alias=registry.CHAMPION, run_name="bootstrap",
                               save_local=False)
            store.add_event(store.get_engine(), "bootstrap", res["version"], {"macro_f1": res["metrics"]["macro_f1"]})
    elif not s.local_model_path.exists():
        run_training(s, sample=s.train_sample, use_mlflow=False)


def main() -> None:
    s = get_settings()
    start_http_server(9101)
    bootstrap()
    log.info("serving Prefect deployments (drift-check every %ss)", s.drift_interval_s)
    serve(
        retrain_on_feedback.to_deployment(name="retrain-on-feedback"),
        drift_check.to_deployment(name="drift-check", interval=s.drift_interval_s),
    )


if __name__ == "__main__":
    main()
