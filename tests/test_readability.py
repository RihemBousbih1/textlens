import pytest

from textlens.readability import flesch_score, readability_scores

SIMPLE_EN = "The cat sat on the mat. It was happy. The sun was warm."
COMPLEX_EN = (
    "Notwithstanding considerable methodological heterogeneity, contemporary epidemiological "
    "investigations consistently demonstrate statistically significant associations."
)
SIMPLE_FR = "Le chat dort. Il fait beau. Nous allons au parc."
COMPLEX_FR = (
    "Nonobstant l'hétérogénéité méthodologique considérable des investigations épidémiologiques "
    "contemporaines, celles-ci démontrent systématiquement des associations significatives."
)


@pytest.mark.parametrize("simple, complex_, lang", [
    (SIMPLE_EN, COMPLEX_EN, "en"),
    (SIMPLE_FR, COMPLEX_FR, "fr"),
])
def test_simple_text_scores_higher(simple, complex_, lang):
    # Flesch: higher = easier, so the simple text must win in both languages.
    assert flesch_score(simple, lang) > flesch_score(complex_, lang)


def test_scores_contain_expected_keys():
    scores = readability_scores(SIMPLE_EN, "en")
    assert scores["sentences"] == 3
    assert set(scores) == {
        "flesch_reading_ease", "sentences", "words",
        "avg_words_per_sentence", "avg_syllables_per_word",
    }


def test_language_changes_the_formula():
    # Same text, different language settings -> different constants -> different score.
    assert flesch_score(SIMPLE_FR, "fr") != flesch_score(SIMPLE_FR, "en")


def test_unsupported_language_raises():
    with pytest.raises(ValueError):
        readability_scores(SIMPLE_EN, "de")
