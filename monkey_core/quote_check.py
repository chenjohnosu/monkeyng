"""Check on the processor, without a model, that quotes in a report are really in the documents."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from difflib import SequenceMatcher

from monkey_core.models import ParsedDocument

__all__ = ["QuoteChecker"]

# A word, with its apostrophes, or one Chinese character.
_WORD = re.compile(r"[一-鿿]|[^\W_一-鿿]+(?:'[^\W_一-鿿]+)*")
_LEFT_OUT = re.compile(r"\[?(?:…|\.{3,})\]?")
_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "`": "'"})
# A quote this similar to a passage is shown next to that passage; anything less counts as not found.
_CLOSE = 0.6


def _words(text: str) -> list[tuple[str, int, int]]:
    """Return (word, start, end) for every word; case, punctuation and width do not matter."""
    plain = text.translate(_APOSTROPHES)
    return [
        (unicodedata.normalize("NFKC", m.group()).casefold(), m.start(), m.end())
        for m in _WORD.finditer(plain)
    ]


class _Text:
    """One document prepared for searching."""

    def __init__(self, doc: ParsedDocument) -> None:
        self.file_name = doc.file_name
        self.markdown = doc.markdown
        self.words = _words(doc.markdown)
        self.joined = f" {' '.join(word for word, _, _ in self.words)} "

    def has(self, pieces: Sequence[list[str]]) -> bool:
        """True if the pieces appear word for word, one after the other."""
        place = 0
        for piece in pieces:
            wanted = f" {' '.join(piece)} "
            found = self.joined.find(wanted, place)
            if found < 0:
                return False
            place = found + len(wanted) - 1
        return True

    def closest(self, quote: list[str]) -> tuple[float, str]:
        """Return how similar the best matching passage is (0 to 1), and its original text."""
        words = [word for word, _, _ in self.words]
        match = SequenceMatcher(None, words, quote, autojunk=False).find_longest_match()
        if not match.size:
            return 0.0, ""
        first = max(0, match.a - match.b - 3)
        last = min(len(words), match.a - match.b + len(quote) + 3)
        blocks = [
            block
            for block in SequenceMatcher(None, words[first:last], quote, autojunk=False).get_matching_blocks()
            if block.size
        ]
        start, end = first + blocks[0].a, first + blocks[-1].a + blocks[-1].size
        ratio = SequenceMatcher(None, words[start:end], quote, autojunk=False).ratio()
        return ratio, " ".join(self.markdown[self.words[start][1] : self.words[end - 1][2]].split())


class QuoteChecker:
    """Looks up quotes in the full text of the documents and counts the results."""

    def __init__(self, docs: Sequence[ParsedDocument]) -> None:
        self._texts = [_Text(doc) for doc in docs]
        self.checked = 0
        self.exact = 0

    def mark(self, quote: str, source: str = "") -> str:
        """Return "" for a word-for-word quote from source, or a note to print after the quote."""
        pieces = [[word for word, _, _ in _words(piece)] for piece in _LEFT_OUT.split(quote)]
        pieces = [piece for piece in pieces if piece]
        if not pieces:
            return ""
        self.checked += 1
        named = [text for text in self._texts if source and text.file_name in source]
        if any(text.has(pieces) for text in named or self._texts):
            self.exact += 1
            return ""
        for text in self._texts:
            if text.has(pieces):
                return f" **[Check: these words are in {text.file_name}, not in the file named]**"
        words = [word for piece in pieces for word in piece]
        best = max(((*text.closest(words), text.file_name) for text in self._texts), default=None)
        if best is None or best[0] < _CLOSE:
            return " **[Check: not found in the documents]**"
        return f" **[Check: not word for word. {best[2]} says: “{best[1]}”]**"

    def file_of(self, quote: str) -> str:
        """Return the name of the first document with these words, or "" if there is none."""
        pieces = [[word for word, _, _ in _words(piece)] for piece in _LEFT_OUT.split(quote)]
        pieces = [piece for piece in pieces if piece]
        return next((t.file_name for t in self._texts if pieces and t.has(pieces)), "")

    def summary(self) -> str:
        """Return one line on the result of the check, or "" when there were no quotes."""
        if not self.checked:
            return ""
        wrong = self.checked - self.exact
        rest = "" if not wrong else f" {wrong} marked with “Check” above."
        return (
            f"**Quote check:** {self.exact} of {self.checked} quotes are word for word in the file named "
            f"(ignoring punctuation and capital letters).{rest}"
        )
