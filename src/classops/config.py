"""Central configuration. Every value can be overridden with an environment variable."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

LABELS: list[str] = ["World", "Sports", "Business", "Sci/Tech"]
LABEL2ID = {name: i for i, name in enumerate(LABELS)}

# Level-2 taxonomy for the Sci/Tech channel (trained on 20 Newsgroups).
SCITECH_SUBTOPICS: dict[str, list[str]] = {
    "Hardware & Components": ["comp.sys.ibm.pc.hardware", "comp.sys.mac.hardware", "sci.electronics"],
    "Software & Platforms": ["comp.graphics", "comp.os.ms-windows.misc", "comp.windows.x"],
    "Cybersecurity": ["sci.crypt"],
}
# 20 Newsgroups categories used as out-of-domain examples (classifieds, religion, vehicles, hobbies).
OOD_GROUPS: list[str] = [
    "misc.forsale",
    "alt.atheism",
    "soc.religion.christian",
    "talk.religion.misc",
    "rec.autos",
    "rec.motorcycles",
]

ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(_env("DATA_DIR", str(ROOT / "data"))))
    model_dir: Path = field(default_factory=lambda: Path(_env("MODEL_DIR", str(ROOT / "models"))))
    reports_dir: Path = field(default_factory=lambda: Path(_env("REPORTS_DIR", str(ROOT / "reports"))))
    database_url: str = field(default_factory=lambda: _env("DATABASE_URL", f"sqlite:///{ROOT / 'classops.db'}"))
    redis_url: str = field(default_factory=lambda: _env("REDIS_URL", ""))
    mlflow_uri: str = field(default_factory=lambda: _env("MLFLOW_TRACKING_URI", ""))
    model_name: str = field(default_factory=lambda: _env("MODEL_NAME", "classops-news"))
    experiment: str = field(default_factory=lambda: _env("MLFLOW_EXPERIMENT", "classops"))
    admin_token: str = field(default_factory=lambda: _env("ADMIN_TOKEN", "change-me"))
    pii_salt: str = field(default_factory=lambda: _env("PII_SALT", "classops-dev-salt"))
    # Decision thresholds (empty = use the values calibrated at training time).
    t_auto: str = field(default_factory=lambda: _env("T_AUTO", ""))
    t_flag: float = field(default_factory=lambda: float(_env("T_FLAG", "0.5")))
    dual_route_min: float = field(default_factory=lambda: float(_env("DUAL_ROUTE_MIN", "0.30")))
    # Continuous learning.
    retrain_min_labels: int = field(default_factory=lambda: int(_env("RETRAIN_MIN_LABELS", "20")))
    psi_threshold: float = field(default_factory=lambda: float(_env("PSI_THRESHOLD", "0.2")))
    drift_window: int = field(default_factory=lambda: int(_env("DRIFT_WINDOW", "500")))
    drift_interval_s: int = field(default_factory=lambda: int(_env("DRIFT_INTERVAL_S", "120")))
    retention_days: int = field(default_factory=lambda: int(_env("RETENTION_DAYS", "90")))
    train_sample: int = field(default_factory=lambda: int(_env("TRAIN_SAMPLE", "0")))
    model_reload_s: int = field(default_factory=lambda: int(_env("MODEL_RELOAD_S", "30")))
    cache_ttl_s: int = field(default_factory=lambda: int(_env("CACHE_TTL_S", "3600")))
    routing_file: Path = field(default_factory=lambda: Path(_env("ROUTING_FILE", str(ROOT / "config" / "routing.json"))))

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def local_model_path(self) -> Path:
        return self.model_dir / "champion.joblib"

    def routing(self) -> dict[str, list[str]]:
        if self.routing_file.exists():
            return json.loads(self.routing_file.read_text(encoding="utf-8"))
        return {label: [] for label in LABELS}


def get_settings() -> Settings:
    return Settings()
