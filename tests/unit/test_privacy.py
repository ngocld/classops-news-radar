from classops.privacy import mask_pii, pseudonymize


def test_masks_email_phone_card_and_id():
    text = ("Contact bob.smith@example.com or call 0903 123 456 / +84 28 3822 1234. "
            "Card 4111 1111 1111 1111, CCCD 079123456789.")
    out = mask_pii(text)
    assert "example.com" not in out and "[EMAIL]" in out
    assert "0903" not in out and "[PHONE]" in out
    assert "4111" not in out
    assert "079123456789" not in out


def test_keeps_ordinary_numbers_and_years():
    text = "Revenue rose 12% to $3.4 billion in 2004, the 3rd quarter in a row."
    assert mask_pii(text) == text


def test_url_query_stripped():
    assert mask_pii("see https://news.site/a?id=42&user=bob") == "see https://news.site/a?[QUERY]"


def test_pseudonymize_is_stable_salted_and_irreversible():
    a1, a2 = pseudonymize("anh-tuan", "s1"), pseudonymize("anh-tuan", "s1")
    assert a1 == a2 and len(a1) == 16 and "tuan" not in a1
    assert pseudonymize("anh-tuan", "s2") != a1
    assert pseudonymize(None, "s1") is None
