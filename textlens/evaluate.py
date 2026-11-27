"""Evaluation of a simplification: readability gain, meaning preservation,
key term retention and token counts."""

from functools import lru_cache

import numpy as np

from textlens.readability import flesch_score
from textlens.simplify import simplify
from textlens.terms import EMBEDDING_MODEL, extract_terms, get_embedding_model

# We use the tokenizer of the same model as the embeddings, so token counts
# match what the model actually "sees". Hugging Face needs the full repo id here.
TOKENIZER_NAME = f"sentence-transformers/{EMBEDDING_MODEL}"


@lru_cache(maxsize=1)
def get_tokenizer():
    """Load the Hugging Face tokenizer once (imported lazily, like in terms.py)."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(TOKENIZER_NAME)


def count_tokens(text: str) -> int:
    """Number of sub-word tokens produced by the tokenizer (special tokens excluded)."""
    return len(get_tokenizer().encode(text, add_special_tokens=False))


def meaning_similarity(original: str, simplified: str) -> float:
    """Cosine similarity between the embeddings of both texts.

    1.0 = same meaning, values near 0 = unrelated texts.
    """
    # encode() turns each text into a vector (384 numbers for this model).
    vec_a, vec_b = get_embedding_model().encode([original, simplified])
    # Cosine similarity = dot product divided by the product of the lengths.
    cosine = np.dot(vec_a, vec_b) / (np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    return round(float(cosine), 3)


def term_retention(terms: list, simplified: str):
    """Percentage of key terms that still appear in the simplified text.

    `terms` is a list of strings. The check is a case-insensitive substring match.
    Returns None when there are no terms (a percentage would be meaningless).
    """
    if not terms:
        return None
    lowered = simplified.lower()
    kept = [term for term in terms if term.lower() in lowered]
    return round(100 * len(kept) / len(terms), 1)


def evaluate_simplification(original: str, simplified: str, lang: str, terms=None) -> dict:
    """Compare the original and simplified texts and return all the metrics.

    `terms` are the key terms of the original text; they are extracted if not given.
    """
    if terms is None:
        terms = [term for term, _score in extract_terms(original, lang)]

    before = flesch_score(original, lang)
    after = flesch_score(simplified, lang)

    return {
        "readability_before": before,
        "readability_after": after,
        "readability_gain": round(after - before, 2),  # positive = easier to read
        "meaning_similarity": meaning_similarity(original, simplified),
        "term_retention_pct": term_retention(terms, simplified),
        "tokens_before": count_tokens(original),
        "tokens_after": count_tokens(simplified),
    }


def analyze(text: str, lang: str, client=None) -> dict:
    """Full pipeline used by the app: extract terms, simplify, then evaluate."""
    terms_with_scores = extract_terms(text, lang)
    terms = [term for term, _score in terms_with_scores]

    simplified = simplify(text, lang, client=client)
    scores = evaluate_simplification(text, simplified, lang, terms=terms)

    # For each key term, record whether it survived the simplification.
    kept = [(term, term.lower() in simplified.lower()) for term in terms]

    return {"simplified": simplified, "scores": scores, "terms": terms_with_scores, "kept": kept}
