"""BilingualTokenizer (EN normalization + ZH jieba segmentation + lexicon stopwords)."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Literal

import jieba

from monkey_core.parser import detect_language

jieba.setLogLevel(logging.WARNING)

DEFAULT_STOPWORDS_EN: frozenset[str] = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "he", "in", "is", "it", "its", "of", "on", "or", "that",
    "the", "their", "this", "to", "was", "were", "will", "with",
})
DEFAULT_STOPWORDS_ZH: frozenset[str] = frozenset({
    "的", "了", "和", "是", "就", "都", "而", "及", "与", "着",
    "或", "一个", "没有", "我们", "你们", "他们", "这", "那", "在", "也",
})

_EN_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_ZH_CHAR_RE = re.compile(r"[一-鿿A-Za-z]")
_SENTENCE_SPLIT_RE = re.compile(r"[.!?。！？;；\n]+")


def _load_word_file(path: Path, *, lowercase: bool) -> frozenset[str]:
    """Read a one-word-per-line lexicon file into a frozenset.

    Missing files yield an empty frozenset with no warning. Lines are stripped;
    blank lines and ``#`` comments are ignored. Words are lowercased only when
    ``lowercase`` is true.
    """
    if not path.is_file():
        return frozenset()
    words: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        word = line.strip()
        if not word or word.startswith("#"):
            continue
        words.add(word.lower() if lowercase else word)
    return frozenset(words)


class BilingualTokenizer:
    """EN/ZH statistical tokenizer with jieba segmentation and lexicon stopword/sentiment lists."""

    stopwords_en: frozenset[str]
    stopwords_zh: frozenset[str]
    positive_zh: frozenset[str]
    negative_zh: frozenset[str]

    def __init__(self, lexicon_dir: str | Path | None = None) -> None:
        if lexicon_dir is not None and Path(lexicon_dir).is_dir():
            base = Path(lexicon_dir)
            self.stopwords_en = DEFAULT_STOPWORDS_EN | _load_word_file(
                base / "stopwords_en.txt", lowercase=True
            )
            self.stopwords_zh = DEFAULT_STOPWORDS_ZH | _load_word_file(
                base / "stopwords_zh.txt", lowercase=False
            )
            self.positive_zh = _load_word_file(base / "chinese_positive.txt", lowercase=False)
            self.negative_zh = _load_word_file(base / "chinese_negative.txt", lowercase=False)
        else:
            self.stopwords_en = DEFAULT_STOPWORDS_EN
            self.stopwords_zh = DEFAULT_STOPWORDS_ZH
            self.positive_zh = frozenset()
            self.negative_zh = frozenset()

    def tokenize(self, text: str, language: Literal["en", "zh"] | None = None) -> list[str]:
        """Return filtered word tokens for ``text`` in the resolved EN/ZH language."""
        if not text.strip():
            return []
        lang = language or detect_language(text)
        if lang == "en":
            return [
                t
                for t in _EN_TOKEN_RE.findall(text.lower())
                if len(t) >= 2 and not t.isdigit() and t not in self.stopwords_en
            ]
        tokens: list[str] = []
        for raw in jieba.lcut(text, cut_all=False):
            t = raw.strip()
            if (
                len(t) >= 2
                and not t.isdigit()
                and _ZH_CHAR_RE.search(t)
                and t.lower() not in self.stopwords_en
                and t not in self.stopwords_zh
            ):
                tokens.append(t)
        return tokens

    def tokenize_sentences(
        self, text: str, language: Literal["en", "zh"] | None = None
    ) -> list[list[str]]:
        """Split ``text`` into sentences and return the non-empty token list for each."""
        resolved_lang = language or detect_language(text)
        sentences: list[list[str]] = []
        for seg in _SENTENCE_SPLIT_RE.split(text):
            tokens = self.tokenize(seg, language=resolved_lang)
            if tokens:
                sentences.append(tokens)
        return sentences
