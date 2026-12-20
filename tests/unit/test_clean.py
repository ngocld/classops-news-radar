from classops.data.clean import clean_text, has_source_tag, join_title


def test_removes_agency_prefix_and_tags():
    raw = "Wall St. Bears Claw Back Into the Black (Reuters) Reuters - Short-sellers are seeing green again."
    out = clean_text(raw)
    assert "Reuters" not in out
    assert out.startswith("Wall St. Bears Claw Back Into the Black")
    assert "Short-sellers are seeing green again." in out


def test_decodes_entities_html_and_backslashes():
    raw = "Firm wins #36;10 million deal \\for its #39;smart#39; &lt;b&gt;chips&lt;/b&gt; http://x.com/a"
    out = clean_text(raw)
    assert "$10 million" in out
    assert "'smart'" in out
    assert "<b>" not in out and "http" not in out and "\\" not in out


def test_domain_source_tag_removed():
    assert "SPACE.com" not in clean_text("Rocket team sets date (SPACE.com) SPACE.com - TORONTO -- A team said...")


def test_keep_source_when_asked():
    assert "(Reuters)" in clean_text("Oil rises (Reuters) Reuters - Prices rose.", remove_source=False)


def test_idempotent_and_non_string():
    raw = "Stocks rally (AP) AP - Shares rose &amp; bonds fell."
    once = clean_text(raw)
    assert clean_text(once) == once
    assert clean_text(None) == ""  # type: ignore[arg-type]


def test_join_title_and_source_detection():
    assert join_title("Title", "body") == "Title body"
    assert join_title(None, " body ") == "body"
    assert has_source_tag("X (AFP) AFP - y")
    assert not has_source_tag("plain text")
