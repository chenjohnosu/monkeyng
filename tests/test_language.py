"""Unit tests for ``monkey_core.language.BilingualTokenizer`` (Stage 2: bilingual tokenization)."""

from __future__ import annotations

import warnings
from pathlib import Path

from monkey_core.language import BilingualTokenizer


def test_english_tokenization_lowercases_and_filters_stopwords(lexicon_dir: Path) -> None:
    """Verify English tokens are lowercased, punctuation-stripped, and filtered against stopwords_en.txt."""
    tok = BilingualTokenizer(lexicon_dir)
    tokens = tok.tokenize("The Industrial Grid ANDable 2025 storage systems!", language="en")
    assert "industrial" in tokens
    assert "grid" in tokens
    assert "storage" in tokens
    assert "systems" in tokens
    assert "the" not in tokens
    assert "able" not in tokens
    assert "2025" not in tokens


def test_chinese_tokenization_jieba_drops_single_chars_and_stopwords(lexicon_dir: Path) -> None:
    """Verify jieba segmentation keeps multi-char terms and removes single-char noise and stopwords_zh.txt."""
    tok_instance = BilingualTokenizer(lexicon_dir)
    tokens = tok_instance.tokenize(
        "人工智能的算力基础设施建设取得了优秀成果，访者哈也表示满意。", language="zh"
    )
    assert "人工智能" in tokens
    assert "基础设施" in tokens
    assert all(len(tok) >= 2 for tok in tokens)
    assert "优秀" in tok_instance.positive_zh
    assert "糟糕" in tok_instance.negative_zh


def test_missing_lexicon_dir_falls_back_silently(tmp_path: Path) -> None:
    """Verify absent lexicon_dir emits zero warnings and falls back to built-in stopwords."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tok_missing = BilingualTokenizer(tmp_path / "does_not_exist")
        tok_none = BilingualTokenizer(None)
    assert len(caught) == 0
    for tok in (tok_missing, tok_none):
        assert tok.tokenize("the", language="en") == []
        assert tok.tokenize("我们", language="zh") == []


def test_tokenize_sentences_splits_bilingual_delimiters(lexicon_dir: Path) -> None:
    """Verify sentence splitting handles both English (.!?) and Chinese (。！？) punctuation."""
    tok = BilingualTokenizer(lexicon_dir)
    zh_sentences = tok.tokenize_sentences("今天天气很好。我们出去玩。", language="zh")
    assert len(zh_sentences) == 2
    assert all(len(sentence) > 0 for sentence in zh_sentences)
    en_sentences = tok.tokenize_sentences("The system works fine. Storage costs are low.", language="en")
    assert len(en_sentences) == 2
    assert all(len(sentence) > 0 for sentence in en_sentences)
