"""Shared word handling for search, confidence and quoting."""

from __future__ import annotations

import re

WORD_RE = re.compile(r"\w+")
_WIKILINK_RE = re.compile(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]")

STOPWORDS = frozenset(
    """a about after all also am an and any are as at be because been before being but by can could did do does
    doing for from get give had has have having he her here him his how i if in into is it its just know me
    more most my need no not of often on once only or other our out over own please said same say she should
    show so some such tell than that the their them then there these they this those through to too under
    until up us use very was we were what when where whether which while who whom why will with would you your
    al algo como con cual cuando de del donde el ella en es esta este hay la las lo los me mi mis para pero
    por que qué cómo cuál cuándo dónde se si sin sobre son su sus un una uno y ya yo""".split()
)


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in WORD_RE.findall(text)]


def stem(token: str) -> str:
    """A crude suffix strip, so "tomatoes" finds "tomato" and "caused" finds "cause". Not linguistics."""
    for suffix in ("ing", "es", "ed", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            token = token[: -len(suffix)]
            break
    return token[:-1] if token.endswith("e") and len(token) > 3 else token


def content_terms(text: str) -> set[str]:
    """The words that carry meaning, stemmed."""
    return {stem(token) for token in tokenize(text) if token not in STOPWORDS and (len(token) > 1 or token.isdigit())}


def coverage(terms: set[str], text: str) -> float:
    """Share of ``terms`` found in ``text``."""
    if not terms:
        return 0.0
    return len(terms & {stem(token) for token in tokenize(text)}) / len(terms)


def plain(text: str) -> str:
    """Show ``[[Folder/Note|label]]`` as a reader would see it."""
    return _WIKILINK_RE.sub(lambda match: match.group(2) or match.group(1).split("/")[-1], text)
