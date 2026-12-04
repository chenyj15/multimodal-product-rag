"""Tokenising and small text helpers shared by retrieval, the guard and the evaluation."""

from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    """a an and are as at be but by can could do does for from had has have how i if in into is
    it its me my of on or our please so than that the their them then there these they this to
    us was we were what when where which who why will with would you your""".split()
)

# Words that say what the user wants to know, not which product they mean. A query made only
# of these ("how much is it?", "show me a picture") has no product identity of its own.
QUESTION_WORDS = frozenset(
    """about any anything available buy called category categories cheap cheaper cost costs
    describe description detail details exact feature features find get give help identify
    image images info information item items kind know link looking much name need one path
    photo picture pictures price priced prices product products recommend sell selling show
    similar some something spec specs specification specifications tell thing type url use
    used usage want work works""".split()
)


def tokens(text: object) -> list[str]:
    """Lower-case alphanumeric tokens longer than one character."""
    return [t for t in _TOKEN.findall(str(text or "").lower()) if len(t) > 1]


def content_tokens(text: object) -> set[str]:
    """Tokens that can identify a product (no stopwords, no question words)."""
    return {t for t in tokens(text) if t not in STOPWORDS and t not in QUESTION_WORDS}


_NAME_CUT = re.compile(r",| - | \| |\(|\[| with | for | by |:| – ", re.IGNORECASE)


def short_name(name: str, min_words: int = 4, max_words: int = 8) -> str:
    """What a shopper would type: the head of a long Amazon title.

    Cut at the first separator that leaves at least `min_words` words, so brand-first titles
    keep the part that tells products apart:
    "KidKraft Wooden Espresso Smoothie Set with Pretend Fruits ..." -> "KidKraft Wooden Espresso Smoothie Set"
    "Buffalo Games - New York Twilight - 300 Large Piece ..."       -> "Buffalo Games - New York Twilight"
    """
    name = str(name or "").strip()
    head = name
    for m in _NAME_CUT.finditer(name):
        candidate = name[: m.start()].strip(" -–:,|")
        if len(candidate.split()) >= min_words:
            head = candidate
            break
    words = head.split()
    return " ".join(words[:max_words]) if words else name


def clean(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()
