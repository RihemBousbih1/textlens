"""textlens: readability, key terms and LLM simplification for French and English text."""

# Languages supported everywhere in the package (readability, stop words, prompt).
SUPPORTED_LANGUAGES = ("fr", "en")


def check_language(lang: str) -> str:
    """Return the language code if it is supported, otherwise raise a clear error."""
    if lang not in SUPPORTED_LANGUAGES:
        raise ValueError(f"Unsupported language '{lang}'. Use one of {SUPPORTED_LANGUAGES}.")
    return lang
