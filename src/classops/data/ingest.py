"""Data ingestion: AG News (main stream) and 20 Newsgroups (OOD + level-2 Sci/Tech)."""

from __future__ import annotations

import hashlib
import logging
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from classops.config import OOD_GROUPS, SCITECH_SUBTOPICS, Settings, get_settings
from classops.data.clean import clean_text

log = logging.getLogger(__name__)

AG_NEWS_URLS = {
    "train": "https://huggingface.co/datasets/fancyzhx/ag_news/resolve/main/data/train-00000-of-00001.parquet",
    "test": "https://huggingface.co/datasets/fancyzhx/ag_news/resolve/main/data/test-00000-of-00001.parquet",
}
SNIPPET_CHARS = 400  # 20NG posts are long forum messages; cut them to news-summary length.


def ag_news_path(split: str, settings: Settings | None = None) -> Path:
    s = settings or get_settings()
    return s.raw_dir / "ag_news" / f"{split}.parquet"


def download_ag_news(settings: Settings | None = None) -> None:
    for split, url in AG_NEWS_URLS.items():
        path = ag_news_path(split, settings)
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        log.info("Downloading AG News %s from %s", split, url)
        urllib.request.urlretrieve(url, path)  # noqa: S310 - fixed, trusted URL


def load_ag_news(split: str, settings: Settings | None = None, clean: bool = True,
                 sample: int = 0, seed: int = 42) -> pd.DataFrame:
    """Return a DataFrame with columns text (cleaned), raw_text, label (0..3)."""
    path = ag_news_path(split, settings)
    if not path.exists():
        download_ag_news(settings)
    df = pd.read_parquet(path)[["text", "label"]].rename(columns={"text": "raw_text"})
    if sample and sample < len(df):
        df = df.groupby("label", group_keys=False).sample(n=sample // 4, random_state=seed)
    df["text"] = df["raw_text"].map(clean_text) if clean else df["raw_text"]
    df["label"] = df["label"].astype(int)
    return df.reset_index(drop=True)


def stream_mask(raw_texts: pd.Series, every: int = 20) -> np.ndarray:
    """Deterministic ~5% hold-out of the AG News *train* split that plays the role of the live
    production stream (traffic simulation, human labels). It is never used for training, and the
    official test split is never sent as traffic – so test metrics stay uncontaminated."""
    return raw_texts.map(lambda t: int(hashlib.md5(t.encode()).hexdigest()[:8], 16) % every == 0).to_numpy()  # noqa: S324


def load_stream(settings: Settings | None = None) -> pd.DataFrame:
    df = load_ag_news("train", settings)
    return df[stream_mask(df["raw_text"])].reset_index(drop=True)


def file_hash(path: Path) -> str:
    h = hashlib.md5()  # noqa: S324 - fingerprint only
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def _fetch_20ng(categories: list[str], subset: str, settings: Settings) -> tuple[list[str], np.ndarray, list[str]]:
    from sklearn.datasets import fetch_20newsgroups

    home = settings.raw_dir / "20news"
    home.mkdir(parents=True, exist_ok=True)
    ds = fetch_20newsgroups(data_home=str(home), subset=subset, categories=categories,
                            remove=("headers", "footers", "quotes"), shuffle=True, random_state=42)
    return ds.data, ds.target, ds.target_names


def _snippet(text: str) -> str:
    t = clean_text(text)
    return t[:SNIPPET_CHARS].rsplit(" ", 1)[0] if len(t) > SNIPPET_CHARS else t


def load_ood(settings: Settings | None = None, subset: str = "test", n: int | None = None) -> pd.DataFrame:
    """Out-of-domain snippets (classifieds, religion, vehicles, hobbies) from 20 Newsgroups."""
    s = settings or get_settings()
    data, target, names = _fetch_20ng(OOD_GROUPS, subset, s)
    df = pd.DataFrame({"text": [_snippet(t) for t in data], "group": [names[i] for i in target]})
    df = df[df.text.str.len() >= 60].reset_index(drop=True)
    return df.head(n) if n else df


def load_scitech_level2(settings: Settings | None = None, subset: str = "train") -> pd.DataFrame:
    """Sci/Tech level-2 data: 3 sub-topics built from 20 Newsgroups groups."""
    s = settings or get_settings()
    group_to_sub = {g: sub for sub, groups in SCITECH_SUBTOPICS.items() for g in groups}
    data, target, names = _fetch_20ng(list(group_to_sub), subset, s)
    df = pd.DataFrame({"text": [_snippet(t) for t in data], "sub": [group_to_sub[names[i]] for i in target]})
    return df[df.text.str.len() >= 60].reset_index(drop=True)
