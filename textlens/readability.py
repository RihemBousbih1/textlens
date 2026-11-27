"""Readability scoring with textstat, for French ("fr") or English ("en")."""

import textstat

from textlens import check_language


def readability_scores(text: str, lang: str) -> dict:
    """Compute readability statistics for `text` written in language `lang`.

    The main score is Flesch Reading Ease: higher = easier to read.
    - In English it uses the original Flesch formula.
    - In French textstat switches to the Kandel & Moles adaptation
      (different constants, same idea: short sentences + short words = easier).
    """
    check_language(lang)

    # textstat keeps the language as a global setting, so we set it on every call.
    # It changes the syllable dictionary (pyphen) and the Flesch constants.
    textstat.set_lang(lang)

    return {
        # Main score, used to compute the readability gain.
        "flesch_reading_ease": round(textstat.flesch_reading_ease(text), 2),
        # Simple counts that help explain the main score.
        "sentences": textstat.sentence_count(text),
        "words": textstat.lexicon_count(text),
        "avg_words_per_sentence": round(textstat.words_per_sentence(text), 2),
        "avg_syllables_per_word": round(textstat.avg_syllables_per_word(text), 2),
    }


def flesch_score(text: str, lang: str) -> float:
    """Shortcut that returns only the Flesch Reading Ease score."""
    return readability_scores(text, lang)["flesch_reading_ease"]
