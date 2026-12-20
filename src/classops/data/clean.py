"""Text normalisation for AG News-style headlines + summaries.

Removes encoding noise and – importantly – the news-agency tags such as "(Reuters) Reuters -".
Those tags leak the label (e.g. "(SPACE.com)" is 100% Sci/Tech in AG News) and would let the
model learn a shortcut instead of the content (see docs/E-responsible-ai.md).
"""

from __future__ import annotations

import html
import re

_NUM_ENTITY = re.compile(r"#(\d{2,4});")
_TAGS = re.compile(r"<[^>]{1,200}>")
_URL = re.compile(r"(https?://\S+|www\.\S+)")
# "(Reuters) Reuters - "  /  "(AP) AP - "  /  "(SPACE.com) SPACE.com - "
_SOURCE_PREFIX = re.compile(r"\([^()]{2,40}\)\s+[^-()]{0,40}?\s-\s")
_KNOWN_SOURCES = (
    r"Reuters|AP|AFP|Canadian Press|CP|Sports Network|CBS\.MW|NewsFactor|Ticker|Update\d*|"
    r"washingtonpost\.com|Forbes\.com|PC World|Ziff Davis|SPACE\.com|TechWeb|eWeek|InfoWorld|"
    r"Newsweek|MarketWatch|Investor's Business Daily|TheStreet\.com|NetworkWorld|Techweb|"
    r"[A-Za-z0-9.-]+\.(?:com|net|org|co\.uk)"
)
_SOURCE_TAG = re.compile(rf"\((?:{_KNOWN_SOURCES})\)", flags=re.IGNORECASE)
_WS = re.compile(r"\s+")


def clean_text(text: str, remove_source: bool = True) -> str:
    """Normalise one document. Idempotent: clean_text(clean_text(x)) == clean_text(x)."""
    if not isinstance(text, str):
        return ""
    t = _NUM_ENTITY.sub(lambda m: chr(int(m.group(1))), text)
    t = html.unescape(html.unescape(t))
    t = t.replace("\\", " ")
    t = _TAGS.sub(" ", t)
    t = _URL.sub(" ", t)
    if remove_source:
        t = _SOURCE_PREFIX.sub(" ", t)
        t = _SOURCE_TAG.sub(" ", t)
    return _WS.sub(" ", t).strip()


def join_title(title: str | None, text: str) -> str:
    """Combine an optional headline with the summary, mirroring the AG News format."""
    title = (title or "").strip()
    return f"{title} {text}".strip() if title else text.strip()


def has_source_tag(text: str) -> bool:
    return bool(_SOURCE_PREFIX.search(text) or _SOURCE_TAG.search(text))
