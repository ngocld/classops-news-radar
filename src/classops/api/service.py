"""Model serving service: loads champion (+ challenger for shadow), decides, caches, logs."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections import OrderedDict
from pathlib import Path

import joblib
import numpy as np

from classops import registry
from classops.api import metrics as M
from classops.config import LABELS, Settings
from classops.data.clean import join_title
from classops.privacy import mask_pii

log = logging.getLogger("classops.service")


def decide(probs: np.ndarray, ood_score: float, ood_threshold: float, t_auto: float, t_flag: float,
           dual_min: float) -> tuple[str, int | None]:
    """Three-tier routing decision (Part A, FR-04). Returns (decision, secondary label index)."""
    if ood_score > ood_threshold:
        return "ood", None
    order = np.argsort(-probs)
    top, second = float(probs[order[0]]), float(probs[order[1]])
    if top >= t_auto:
        return "auto", None
    if top >= t_flag:
        return "flag", int(order[1]) if second >= dual_min else None
    return "review", None


class _MemoryCache:
    def __init__(self, size: int = 5000):
        self.data: OrderedDict[str, str] = OrderedDict()
        self.size = size

    def get(self, key: str):
        v = self.data.get(key)
        if v is not None:
            self.data.move_to_end(key)
        return v

    def setex(self, key: str, ttl: int, value: str):  # noqa: ARG002 - ttl unused in memory
        self.data[key] = value
        if len(self.data) > self.size:
            self.data.popitem(last=False)

    def ping(self):
        return True


def make_cache(url: str):
    if url:
        try:
            import redis

            r = redis.Redis.from_url(url, socket_connect_timeout=1, socket_timeout=1)
            r.ping()
            return r
        except Exception as exc:  # noqa: BLE001
            log.warning("Redis unavailable (%s) – using in-memory cache", exc)
    return _MemoryCache()


class ModelService:
    def __init__(self, settings: Settings):
        self.s = settings
        self.champion = None
        self.champion_version: str | None = None
        self.challenger = None
        self.challenger_version: str | None = None
        self.routing = settings.routing()
        self.cache = make_cache(settings.redis_url)
        self._lock = threading.Lock()
        self._stop = threading.Event()

    # ------------------------------------------------------------- loading
    def load(self) -> bool:
        changed = False
        if registry.enabled(self.s):
            try:
                mv = registry.alias_version(registry.CHAMPION, self.s)
                if mv is not None and str(mv.version) != self.champion_version:
                    model, ver = registry.load_alias(registry.CHAMPION, self.s)
                    with self._lock:
                        self.champion, self.champion_version = model, ver
                    M.MODEL_RELOADS.labels("champion").inc()
                    changed = True
                cv = registry.alias_version(registry.CHALLENGER, self.s)
                if cv is None and self.challenger is not None:
                    with self._lock:
                        self.challenger, self.challenger_version = None, None
                    changed = True
                elif cv is not None and str(cv.version) != self.challenger_version:
                    model, ver = registry.load_alias(registry.CHALLENGER, self.s)
                    with self._lock:
                        self.challenger, self.challenger_version = model, ver
                    M.MODEL_RELOADS.labels("challenger").inc()
                    changed = True
            except Exception as exc:  # noqa: BLE001 - registry may be starting up
                log.warning("registry load failed: %s", exc)
        if self.champion is None and Path(self.s.local_model_path).exists():
            with self._lock:
                self.champion = joblib.load(self.s.local_model_path)
                self.champion_version = "local"
            changed = True
        if changed:
            self._publish_info()
            log.info("models loaded: champion=%s challenger=%s", self.champion_version, self.challenger_version)
        return self.champion is not None

    def _publish_info(self):
        M.MODEL_INFO.clear()
        if self.champion_version:
            M.MODEL_INFO.labels("champion", self.champion_version).set(1)
        if self.challenger_version:
            M.MODEL_INFO.labels("challenger", self.challenger_version).set(1)

    def start_reloader(self):
        def loop():
            while not self._stop.wait(self.s.model_reload_s):
                self.load()

        threading.Thread(target=loop, daemon=True, name="model-reloader").start()

    def stop(self):
        self._stop.set()

    @property
    def ready(self) -> bool:
        return self.champion is not None

    def thresholds(self) -> dict:
        m = self.champion
        return {"t_auto": float(self.s.t_auto) if self.s.t_auto else float(m.t_auto), "t_flag": self.s.t_flag,
                "dual_route_min": self.s.dual_route_min, "ood_threshold": float(m.ood_threshold)}

    # ------------------------------------------------------------- prediction
    def _key(self, text: str) -> str:
        return "pred:" + self.champion_version + ":" + hashlib.sha256(text.encode()).hexdigest()[:32]

    def predict(self, items: list[dict]) -> tuple[list[dict], list[dict]]:
        """items: dicts with text/title/source. Returns (api results, db rows)."""
        t0 = time.perf_counter()
        with self._lock:
            model, version = self.champion, self.champion_version
            chal, chal_version = self.challenger, self.challenger_version
        texts = [join_title(i.get("title"), i["text"]) for i in items]
        results: list[dict | None] = [None] * len(texts)
        misses = []
        for idx, t in enumerate(texts):
            hit = self.cache.get(self._key(t))
            if hit:
                results[idx] = json.loads(hit) | {"cached": True}
                M.CACHE_HITS.inc()
            else:
                misses.append(idx)
        z_rows: dict[int, list[float]] = {}
        if misses:
            full = model.predict_full([texts[i] for i in misses])
            th = self.thresholds()
            for j, idx in enumerate(misses):
                p = full["probs"][j]
                label = int(p.argmax())
                ood = float(full["ood_score"][j])
                decision, sec = decide(p, ood, th["ood_threshold"], th["t_auto"], th["t_flag"], th["dual_route_min"])
                channel = LABELS[label]
                departments = [] if decision in ("ood", "review") else list(self.routing.get(channel, []))
                if sec is not None:
                    departments += [d for d in self.routing.get(LABELS[sec], []) if d not in departments]
                level2 = None
                if "level2" in full and channel == "Sci/Tech" and decision != "ood":
                    level2 = full["level2"][0][j]
                res = {
                    "channel": channel,
                    "probabilities": {LABELS[k]: round(float(p[k]), 4) for k in range(len(LABELS))},
                    "confidence": round(float(p[label]), 4),
                    "entropy": round(float(full["entropy"][j]), 4),
                    "decision": decision, "is_ood": decision == "ood", "ood_score": round(ood, 4),
                    "secondary_channel": LABELS[sec] if sec is not None else None,
                    "departments": departments, "level2": level2, "model_version": version, "cached": False,
                }
                results[idx] = res
                z_rows[idx] = [round(float(v), 4) for v in full["z"][j][:8]]
                self.cache.setex(self._key(texts[idx]), self.s.cache_ttl_s, json.dumps(res))
        shadow = None
        if chal is not None:
            try:
                shadow = chal.predict_proba(texts).argmax(1)
            except Exception as exc:  # noqa: BLE001
                log.warning("shadow prediction failed: %s", exc)
        latency = (time.perf_counter() - t0) * 1000 / max(len(texts), 1)
        rows = []
        from classops.store import new_id

        for idx, res in enumerate(results):
            pid = new_id()
            res["id"] = pid
            res["latency_ms"] = round(latency, 2)
            M.PREDICTIONS.labels(res["channel"], res["decision"], version).inc()
            M.CONFIDENCE.observe(res["confidence"])
            M.ENTROPY.observe(res["entropy"])
            M.OOD_SCORE.observe(res["ood_score"])
            shadow_label = None
            if shadow is not None:
                shadow_label = LABELS[int(shadow[idx])]
                M.SHADOW.labels(str(shadow_label == res["channel"]).lower()).inc()
            rows.append({
                "id": pid, "text_masked": mask_pii(texts[idx])[:5000], "source": items[idx].get("source"),
                "channel": res["channel"], "label_idx": LABELS.index(res["channel"]), "probs": res["probabilities"],
                "confidence": res["confidence"], "entropy": res["entropy"], "ood_score": res["ood_score"],
                "is_ood": res["is_ood"], "decision": res["decision"], "secondary_channel": res["secondary_channel"],
                "level2": res["level2"], "model_version": version, "shadow_label": shadow_label,
                "shadow_version": chal_version if shadow is not None else None, "latency_ms": res["latency_ms"],
                "z": z_rows.get(idx), "status": "open",
            })
        return results, rows
