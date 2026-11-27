"""Tests for simplify.py. The Groq API is never called: we use a fake client."""

from types import SimpleNamespace

import pytest

from textlens import simplify as simplify_module
from textlens.simplify import load_prompt, simplify


class FakeGroqClient:
    """Mimics the part of the Groq client we use: client.chat.completions.create(...)."""

    def __init__(self, answer):
        self.answer = answer
        self.calls = []  # remembers the arguments of every call
        # Build the nested attributes chat.completions.create
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        message = SimpleNamespace(content=self.answer)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def test_prompt_file_exists_and_has_placeholder():
    assert "{language}" in load_prompt()


def test_simplify_returns_model_answer():
    client = FakeGroqClient("  Le chat dort.  ")
    assert simplify("Le félin sommeille paisiblement.", "fr", client=client) == "Le chat dort."


def test_simplify_sends_prompt_and_text():
    client = FakeGroqClient("ok")
    simplify("Some complex text.", "en", client=client)

    messages = client.calls[0]["messages"]
    assert messages[0]["role"] == "system"
    assert "English" in messages[0]["content"]        # placeholder was filled
    assert "{language}" not in messages[0]["content"]
    assert messages[1] == {"role": "user", "content": "Some complex text."}


def test_model_can_be_set_by_env(monkeypatch):
    monkeypatch.setenv("GROQ_MODEL", "my-model")
    client = FakeGroqClient("ok")
    simplify("Text.", "en", client=client)
    assert client.calls[0]["model"] == "my-model"


def test_missing_api_key_raises(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        simplify("Text.", "en")


def test_api_key_is_read_from_env(monkeypatch):
    # Replace the real Groq class by a function that records the key it receives.
    received = {}

    def fake_groq(api_key):
        received["api_key"] = api_key
        return FakeGroqClient("Simple.")

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(simplify_module, "Groq", fake_groq)

    assert simplify("Complicated.", "en") == "Simple."
    assert received["api_key"] == "test-key"


def test_empty_text_raises():
    with pytest.raises(ValueError):
        simplify("   ", "en", client=FakeGroqClient("x"))
