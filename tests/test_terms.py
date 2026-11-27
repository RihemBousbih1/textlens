"""Tests for terms.py. KeyBERT is replaced by a fake so no model is downloaded."""

import pytest

from textlens import terms


class FakeKeyBERT:
    def __init__(self):
        self.kwargs = None

    def extract_keywords(self, text, **kwargs):
        self.kwargs = kwargs
        return [("climate change", 0.61234), ("emissions", 0.5)]


@pytest.fixture
def fake_keybert(monkeypatch):
    fake = FakeKeyBERT()
    monkeypatch.setattr(terms, "get_keybert", lambda: fake)
    return fake


def test_returns_rounded_terms(fake_keybert):
    result = terms.extract_terms("Some text about climate.", "en")
    assert result == [("climate change", 0.612), ("emissions", 0.5)]


def test_english_uses_sklearn_stop_words(fake_keybert):
    terms.extract_terms("text", "en", top_n=3)
    assert fake_keybert.kwargs["stop_words"] == "english"
    assert fake_keybert.kwargs["top_n"] == 3


def test_french_uses_french_stop_words(fake_keybert):
    terms.extract_terms("texte", "fr")
    assert fake_keybert.kwargs["stop_words"] is terms.FRENCH_STOP_WORDS
    assert "le" in terms.FRENCH_STOP_WORDS


def test_unsupported_language_raises(fake_keybert):
    with pytest.raises(ValueError):
        terms.extract_terms("text", "es")
