"""Tests for data preparation utilities."""

import os
import tempfile

from src.data.prepare import _normalize_text, _strip_accents


def test_normalize_text_basic():
    """Test basic text normalization."""
    result = _normalize_text("Hello, World!", "en", accented_letters=False)
    assert result == "hello world"


def test_normalize_text_accents_removed():
    """Test accent removal when accented_letters is False."""
    result = _normalize_text("café résumé", "fr", accented_letters=False)
    assert result == "cafe resume"


def test_normalize_text_accents_preserved():
    """Test accent preservation when accented_letters is True."""
    result = _normalize_text("café résumé", "fr", accented_letters=True)
    assert result == "café résumé"


def test_normalize_text_special_chars():
    """Test removal of punctuation and special characters."""
    result = _normalize_text('He said: "yes!" (maybe)', "en", accented_letters=False)
    assert result == "he said yes maybe"


def test_strip_accents():
    """Test accent stripping function."""
    assert _strip_accents("éàü") == "eau"
    assert _strip_accents("hello") == "hello"


def test_normalize_text_whitespace():
    """Test whitespace collapsing."""
    result = _normalize_text("  multiple   spaces  ", "en", accented_letters=False)
    assert result == "multiple spaces"
