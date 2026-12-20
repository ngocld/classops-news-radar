"""Data-quality tests on the real AG News files. Skipped when the files are not present
(CI downloads them in the `data-model` job)."""

from __future__ import annotations

import pytest

from classops.config import get_settings
from classops.data.ingest import ag_news_path, load_ag_news
from classops.data.validate import dedupe, overlap, validate_frame

pytestmark = pytest.mark.data

if not ag_news_path("train").exists():
    pytest.skip("AG News not downloaded", allow_module_level=True)


@pytest.fixture(scope="module")
def train():
    return load_ag_news("train")


@pytest.fixture(scope="module")
def test():
    return load_ag_news("test")


def test_schema_and_sizes(train, test):
    assert {"text", "raw_text", "label"} <= set(train.columns)
    assert len(train) == 120_000 and len(test) == 7_600
    assert set(train.label.unique()) == {0, 1, 2, 3}


def test_no_nulls_or_empty(train, test):
    for df in (train, test):
        assert df.raw_text.notna().all()
        assert (df.text.str.strip().str.len() > 0).all()


def test_balanced_classes(train, test):
    assert train.label.value_counts().eq(30_000).all()
    assert test.label.value_counts().eq(1_900).all()


def test_length_profile_matches_assumptions(train):
    n = train.raw_text.str.len()
    assert n.min() >= 50 and n.max() <= 2_000
    assert 200 <= n.mean() <= 270  # ~236 chars measured in Part A
    assert n.quantile(0.95) <= 400


def test_raw_files_have_no_exact_duplicates_or_leakage():
    import pandas as pd

    raw_train = pd.read_parquet(ag_news_path("train"))
    raw_test = pd.read_parquet(ag_news_path("test"))
    assert not raw_train.text.duplicated().any()
    assert len(set(raw_train.text) & set(raw_test.text)) == 0


def test_cleaning_removes_agency_tags(train):
    assert not train.text.str.contains(r"\((?:Reuters|AP|AFP)\)", regex=True).any()
    assert not train.text.str.contains("#39;", regex=False).any()


def test_dedupe_then_validate_passes(train, test):
    clean, stats = dedupe(train, test)
    assert overlap(clean, test) == 0
    assert stats["rows_after"] > 118_000
    rep = validate_frame(clean)
    assert rep.ok, rep.issues


def test_settings_point_to_raw_dir():
    assert ag_news_path("train").parent.parent == get_settings().raw_dir


def test_production_stream_holdout_is_disjoint_and_stable(train):
    from classops.data.ingest import stream_mask

    mask = stream_mask(train.raw_text)
    assert 0.045 < mask.mean() < 0.055                      # ~5% of train
    assert (stream_mask(train.raw_text) == mask).all()      # deterministic
    assert set(train.raw_text[mask]).isdisjoint(set(train.raw_text[~mask]))
