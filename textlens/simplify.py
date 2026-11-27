"""Text simplification with an LLM served by the Groq API."""

import os
from pathlib import Path

from groq import Groq

from textlens import check_language

# The prompt lives in a text file so it can be changed without touching the code.
# Path(__file__) is this file; .parent.parent is the project root.
PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "simplify.txt"

# The model can be changed with the GROQ_MODEL environment variable,
# because Groq regularly retires old models.
DEFAULT_MODEL = "openai/gpt-oss-120b"

# Human-readable language names, inserted into the prompt.
LANGUAGE_NAMES = {"fr": "French", "en": "English"}


def load_prompt() -> str:
    """Read the system prompt template from prompts/simplify.txt."""
    return PROMPT_PATH.read_text(encoding="utf-8")


def get_client() -> Groq:
    """Create a Groq client using the GROQ_API_KEY environment variable.

    The key is never written in the code: it is read from the environment
    (a local shell variable, or a "secret" on Hugging Face Spaces).
    """
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set. Export it before running textlens.")
    return Groq(api_key=api_key)


def simplify(text: str, lang: str, client=None) -> str:
    """Ask the LLM to rewrite `text` in simpler `lang` and return the result.

    `client` can be passed in (for example a fake client in the tests);
    if it is None, a real Groq client is created.
    """
    check_language(lang)
    if not text.strip():
        raise ValueError("The text to simplify is empty.")

    if client is None:
        client = get_client()

    # Fill the {language} placeholder of the template.
    system_prompt = load_prompt().format(language=LANGUAGE_NAMES[lang])

    response = client.chat.completions.create(
        model=os.environ.get("GROQ_MODEL", DEFAULT_MODEL),
        messages=[
            # Instructions go in the system message...
            {"role": "system", "content": system_prompt},
            # ...and the user text is sent separately, as data to rewrite.
            {"role": "user", "content": text},
        ],
        temperature=0.2,  # low temperature = more faithful, less creative output
    )
    # The API returns a list of choices; we asked for one.
    return response.choices[0].message.content.strip()
