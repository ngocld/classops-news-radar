import pandas as pd

from classops.data.validate import dedupe, overlap, validate_frame


def frame(rows):
    return pd.DataFrame(rows, columns=["text", "label"])


def test_clean_frame_passes():
    df = frame([(f"news item number {i} about something", i % 4) for i in range(400)])
    rep = validate_frame(df)
    assert rep.ok, rep.issues
    assert rep.stats["rows"] == 400


def test_detects_nulls_bad_labels_short_and_imbalance():
    df = frame([("valid text long enough here", 0)] * 90 + [(None, 1), ("short", 2), ("another valid text ok", 7)])
    rep = validate_frame(df)
    joined = " | ".join(rep.issues)
    assert "null" in joined and "unknown labels" in joined and "shorter" in joined and "imbalance" in joined


def test_detects_conflicting_duplicates():
    df = frame([("same text appears twice here", 0), ("same text appears twice here", 1)] * 3)
    assert any("conflicting" in i for i in validate_frame(df, expect_balanced=False).issues)


def test_dedupe_removes_conflicts_dups_and_test_overlap():
    train = frame([("a text that conflicts", 0), ("a text that conflicts", 1), ("dup text item", 2),
                   ("dup text item", 2), ("in the test set", 3), ("unique ok", 0)])
    test = frame([("in the test set", 3)])
    out, stats = dedupe(train, test)
    assert list(out.text) == ["dup text item", "unique ok"]
    assert stats["removed_conflicting"] == 2 and stats["removed_duplicates"] == 1
    assert stats["removed_test_overlap"] == 1
    assert overlap(out, test) == 0
