"""Key term extraction with KeyBERT and a multilingual sentence-transformers model."""

from functools import lru_cache

from textlens import check_language

# Note: keybert and sentence_transformers are imported *inside* the loader functions.
# They pull in PyTorch, which is slow to import; importing them lazily keeps the
# tests (which replace the models by fakes) fast and runnable without PyTorch.

# One multilingual model handles both French and English.
# It is also reused in evaluate.py to measure meaning preservation.
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

# scikit-learn ships an English stop-word list ("english") but no French one,
# so we provide a short list of the most frequent French function words.
FRENCH_STOP_WORDS = [
    "a", "à", "afin", "ai", "aie", "ainsi", "alors", "après", "as", "au", "aucun", "aussi",
    "autre", "aux", "avec", "avoir", "c", "ça", "car", "ce", "ceci", "cela", "celle", "celles",
    "celui", "ces", "cet", "cette", "ceux", "chaque", "chez", "comme", "comment", "d", "dans",
    "de", "des", "donc", "dont", "du", "elle", "elles", "en", "encore", "entre", "est", "et",
    "été", "être", "eu", "fait", "faire", "il", "ils", "j", "je", "jusqu", "l", "la", "le",
    "les", "leur", "leurs", "lors", "lui", "m", "mais", "me", "même", "mes", "moi", "mon", "n",
    "ne", "ni", "nos", "notre", "nous", "on", "ont", "ou", "où", "par", "parce", "pas", "peu",
    "peut", "plus", "pour", "pourquoi", "qu", "quand", "que", "quoi", "quel", "quelle", "quels", "qui",
    "s", "sa", "sans", "se", "selon", "ses", "si", "son", "sont", "sous", "sur", "t", "ta",
    "te", "tes", "toi", "ton", "tous", "tout", "toute", "toutes", "très", "tu", "un", "une",
    "vos", "votre", "vous", "y",
]


@lru_cache(maxsize=1)
def get_embedding_model():
    """Load the sentence-transformers model once and keep it in memory.

    lru_cache means the slow download/loading happens only on the first call.
    """
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def get_keybert():
    """Build KeyBERT once, on top of the shared embedding model."""
    from keybert import KeyBERT

    return KeyBERT(model=get_embedding_model())


def extract_terms(text: str, lang: str, top_n: int = 5) -> list:
    """Return the `top_n` key terms of `text` as a list of (term, score) tuples.

    How KeyBERT works: it embeds the whole document, embeds every candidate
    word/phrase, and keeps the candidates whose embedding is closest
    (cosine similarity) to the document embedding.
    """
    check_language(lang)
    stop_words = "english" if lang == "en" else FRENCH_STOP_WORDS

    keywords = get_keybert().extract_keywords(
        text,
        # Candidates are single words. With 2-word phrases, stop words are removed
        # *before* words are paired, which creates phrases that never appear in the text
        # (e.g. "faute de quoi" -> "faute quoi") and could never be "retained".
        keyphrase_ngram_range=(1, 1),
        stop_words=stop_words,         # ignore function words like "the" / "le"
        use_mmr=True,                  # Maximal Marginal Relevance: avoids near-duplicates
        diversity=0.5,                 # 0 = only relevance, 1 = only diversity
        top_n=top_n,
    )
    # Round scores so they are easy to read in the UI.
    return [(term, round(float(score), 3)) for term, score in keywords]
