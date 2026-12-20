"""Traffic simulator for demos and load checks. Sends items from the held-out "production stream"
(~6k AG News train items excluded from training – see ingest.stream_mask) to the running API.

Scenarios
  normal   – balanced news stream
  worldcup – Sports share jumps to 60% (prior drift, like a World Cup week)
  spam     – 30% out-of-scope items (classifieds/religion/vehicles from 20 Newsgroups)
  label    – act as the reviewer: label N items of the queue with their true labels

Examples
  python scripts/simulate_traffic.py normal --n 600
  python scripts/simulate_traffic.py worldcup --n 800
  python scripts/simulate_traffic.py label --n 25
"""

from __future__ import annotations

import argparse
import random
import time

import httpx

from classops.config import LABELS
from classops.data.ingest import load_ood, load_stream
from classops.privacy import mask_pii


def stream(scenario: str, n: int, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    live = load_stream()  # held-out slice of AG News train – never trained on, never the test set
    by_label = {k: g.raw_text.tolist() for k, g in live.groupby("label")}
    items = []
    if scenario == "worldcup":
        weights = [0.4 / 3, 0.6, 0.4 / 3, 0.4 / 3]
    else:
        weights = [0.25] * 4
    ood = load_ood(subset="test").text.tolist() if scenario == "spam" else []
    for _ in range(n):
        if ood and rng.random() < 0.3:
            items.append({"text": rng.choice(ood), "source": "Newsletter X", "_truth": "OOD"})
            continue
        label = rng.choices(range(4), weights=weights)[0]
        items.append({"text": rng.choice(by_label[label]), "source": "RSS", "_truth": LABELS[label]})
    return items


def send(base: str, items: list[dict], batch: int, singles: float, feedback_rate: float, rng: random.Random) -> dict:
    stats = {"sent": 0, "feedback": 0, "decisions": {}}
    with httpx.Client(base_url=base, timeout=60) as c:
        for i in range(0, len(items), batch):
            chunk = items[i:i + batch]
            payload = [{k: v for k, v in it.items() if not k.startswith("_")} for it in chunk]
            preds = []
            for it, p in zip(chunk, payload, strict=False):
                if rng.random() < singles:  # some single calls so /predict latency is observed
                    preds.append((it, c.post("/predict", json=p).json()))
            rest = [(it, p) for it, p in zip(chunk, payload, strict=False)]
            r = c.post("/predict/batch", json={"items": [p for _, p in rest]}).json()
            preds += list(zip([it for it, _ in rest], r["predictions"], strict=False))
            for it, pred in preds:
                stats["sent"] += 1
                stats["decisions"][pred["decision"]] = stats["decisions"].get(pred["decision"], 0) + 1
                wrong = it["_truth"] != pred["channel"] and pred["decision"] in ("auto", "flag")
                if wrong and rng.random() < feedback_rate:
                    kind = "irrelevant" if it["_truth"] == "OOD" else "correct"
                    c.post("/feedback", json={"prediction_id": pred["id"], "kind": kind,
                                              "label": None if kind == "irrelevant" else it["_truth"],
                                              "user_id": f"dept-{rng.randint(1, 6)}"})
                    stats["feedback"] += 1
            time.sleep(0.2)
    return stats


def label_queue(base: str, n: int) -> dict:
    live = load_stream()
    truth = {mask_pii(t)[:5000]: LABELS[label] for t, label in zip(live.raw_text, live.label, strict=False)}
    for t in load_ood(subset="test").text:
        truth[mask_pii(t)[:5000]] = "OOD"
    done = 0
    with httpx.Client(base_url=base, timeout=30) as c:
        for item in c.get("/labeling/queue", params={"limit": max(n * 3, 50)}).json()["items"]:
            label = truth.get(item["text_masked"])
            if label is None:
                continue
            c.post(f"/labeling/{item['id']}", json={"label": label, "reviewer": "chi-ha"})
            done += 1
            if done >= n:
                break
        stats = c.get("/labeling/stats").json()
    return {"labeled": done, **stats}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario", choices=["normal", "worldcup", "spam", "label"])
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--base", default="http://localhost:8000")
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--singles", type=float, default=0.1)
    ap.add_argument("--feedback-rate", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.scenario == "label":
        print(label_queue(a.base, a.n))
        return
    rng = random.Random(a.seed)
    print(send(a.base, stream(a.scenario, a.n, a.seed), a.batch, a.singles, a.feedback_rate, rng))


if __name__ == "__main__":
    main()
