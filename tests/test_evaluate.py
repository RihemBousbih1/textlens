"""Tests for evaluate.py. Models (embeddings, tokenizer, KeyBERT) and Groq are mocked,
so the tests are fast and work offline."""

import pytest

from textlens import evaluate
from textlens.evaluate import term_retention

from tests.test_simplify import FakeGroqClient


# ---------- term_retention: pure function, no mocking needed ----------

def test_retention_all_terms_kept():
    assert term_retention(["climate", "CO2"], "The climate changes because of co2.") == 100.0


def test_retention_partial():
    assert term_retention(["climate", "emissions", "ocean", "ice"], "The climate and ice.") == 50.0


def test_retention_no_terms_returns_none():
    assert term_retention([], "anything") is None


# ---------- full evaluation with mocked models ----------

@pytest.fixture
def mocked_models(monkeypatch):
    """Replace every slow model call by a simple deterministic function."""
    monkeypatch.setattr(evaluate, "meaning_similarity", lambda a, b: 0.9)
    monkeypatch.setattr(evaluate, "count_tokens", lambda text: len(text.split()))
    monkeypatch.setattr(
        evaluate, "extract_terms", lambda text, lang: [("climate", 0.7), ("emissions", 0.6)]
    )


ORIGINAL = (
    "Anthropogenic greenhouse gas emissions constitute the predominant determinant "
    "of contemporary climate destabilisation."
)
SIMPLIFIED = "Human emissions are the main cause of climate change today."


def test_evaluate_simplification(mocked_models):
    scores = evaluate.evaluate_simplification(ORIGINAL, SIMPLIFIED, "en")

    assert scores["readability_gain"] == pytest.approx(
        scores["readability_after"] - scores["readability_before"], abs=0.01
    )
    assert scores["readability_gain"] > 0           # the simple text is easier
    assert scores["meaning_similarity"] == 0.9
    assert scores["term_retention_pct"] == 100.0    # both terms are in SIMPLIFIED
    assert scores["tokens_before"] == len(ORIGINAL.split())


def test_analyze_full_pipeline_with_mocked_groq(mocked_models):
    result = evaluate.analyze(ORIGINAL, "en", client=FakeGroqClient(SIMPLIFIED))

    assert result["simplified"] == SIMPLIFIED
    assert result["kept"] == [("climate", True), ("emissions", True)]
    assert result["scores"]["term_retention_pct"] == 100.0
