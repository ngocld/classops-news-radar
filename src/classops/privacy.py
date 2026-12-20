"""Privacy helpers: PII masking before anything is logged, and pseudonymous user ids.

News items can carry e-mail addresses or phone numbers (press releases, classifieds);
feedback carries employee ids. Neither is needed to train or monitor the model."""

from __future__ import annotations

import hashlib
import hmac
import re

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_PHONE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[ .-]?)?(?:\(?\d{2,4}\)?[ .-]?){2,4}\d{3,4}(?!\w)")
_VN_ID = re.compile(r"\b\d{9}(?:\d{3})?\b")  # CMND (9) / CCCD (12) digits
_URL_QUERY = re.compile(r"(https?://[^\s?]+)\?\S+")


def mask_pii(text: str) -> str:
    if not text:
        return text
    t = _EMAIL.sub("[EMAIL]", text)
    t = _URL_QUERY.sub(r"\1?[QUERY]", t)
    t = _CARD.sub(lambda m: "[CARD]" if len(re.sub(r"\D", "", m.group())) >= 13 else m.group(), t)
    t = _VN_ID.sub("[ID]", t)
    t = _PHONE.sub(lambda m: "[PHONE]" if len(re.sub(r"\D", "", m.group())) >= 9 else m.group(), t)
    return t


def pseudonymize(user_id: str | None, salt: str) -> str | None:
    """Keyed hash (HMAC-SHA256): stable per user, not reversible without the salt."""
    if not user_id:
        return None
    return hmac.new(salt.encode(), user_id.encode(), hashlib.sha256).hexdigest()[:16]
