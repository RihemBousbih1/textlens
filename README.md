---
title: textlens
emoji: 🔍
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.50.0
python_version: "3.11"
app_file: app.py
pinned: false
---

# textlens

Simplify French and English texts with an LLM, then **measure** whether the simplification
is easier to read, keeps the meaning, and keeps the key terms.

| Step | Tool |
|---|---|
| Readability (Flesch Reading Ease, FR or EN formula) | [textstat](https://github.com/textstat/textstat) |
| Key term extraction | [KeyBERT](https://github.com/MaartenGr/KeyBERT) + `paraphrase-multilingual-MiniLM-L12-v2` |
| Token count before/after | Hugging Face `AutoTokenizer` (same model) |
| Simplification | LLM through the [Groq API](https://console.groq.com) |
| Interface | [Gradio](https://www.gradio.app), deployable on Hugging Face Spaces |

## How it works

```
text + language
   │
   ├─► terms.extract_terms()      key terms of the original (KeyBERT)
   ├─► simplify.simplify()        LLM rewrite, prompt in prompts/simplify.txt
   └─► evaluate.evaluate_simplification()
          ├─ readability gain      Flesch(after) − Flesch(before)      higher = easier
          ├─ meaning similarity    cosine(embedding(original), embedding(simplified))
          ├─ key term retention    % of key terms found in the simplified text
          └─ tokens                count before / after
```

```
textlens/
├── textlens/
│   ├── readability.py   textstat scores, language set per call
│   ├── terms.py         KeyBERT + shared embedding model
│   ├── simplify.py      Groq call (key from GROQ_API_KEY)
│   └── evaluate.py      metrics + full pipeline analyze()
├── prompts/simplify.txt system prompt for the LLM
├── app.py               Gradio interface
├── examples/            example texts used below
├── scripts/run_examples.py  regenerates the results table
└── tests/               pytest, Groq and models mocked
```

## Installation

Python 3.10+ is recommended (3.9 works with Gradio 4.44).

```bash
git clone https://github.com/<your-username>/textlens.git
cd textlens
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
```

Get a free API key at https://console.groq.com and expose it as an environment variable
(it is never written in the code):

```bash
# macOS/Linux
export GROQ_API_KEY="your-key"
# Windows PowerShell (current session)
$env:GROQ_API_KEY = "your-key"
```

Optional: `GROQ_MODEL` selects another Groq model (default `openai/gpt-oss-120b`).
List the models available to your key with
`python -c "from textlens.simplify import get_client; print([m.id for m in get_client().models.list().data])"`.

The first run downloads the embedding model (~470 MB) from Hugging Face.

## Usage

**Web interface**

```bash
python app.py        # then open http://127.0.0.1:7860
```

**Python**

```python
from textlens.evaluate import analyze

result = analyze("Conformément aux dispositions réglementaires en vigueur, ...", "fr")
print(result["simplified"])
print(result["scores"])   # readability_before/after/gain, meaning_similarity, term_retention_pct, tokens_before/after
print(result["terms"])    # [(term, KeyBERT score), ...]
```

**Tests** (no network, no API key needed: Groq and the models are mocked)

```bash
pytest
```

**Deploy on Hugging Face Spaces**: create a Gradio Space, push this repository to it,
and add `GROQ_API_KEY` under *Settings → Variables and secrets* as a **secret**.
The YAML header at the top of this README configures the Space.

## Examples

The texts are in [examples/examples.json](examples/examples.json).
Regenerate the results with `python scripts/run_examples.py`.

**1. FR – administratif**
> Conformément aux dispositions réglementaires en vigueur, les demandeurs sont tenus de transmettre l'intégralité des pièces justificatives requises dans un délai de trente jours à compter de la notification de la décision, faute de quoi leur dossier sera considéré comme irrecevable et ne pourra faire l'objet d'aucun réexamen ultérieur par les services compétents.

Key terms: délai, réglementaires, réexamen, irrecevable, notification

Simplified:
> Les demandeurs doivent envoyer tous les documents demandés. Ils ont trente jours après la notification. Sinon, le dossier sera rejeté. Il ne pourra plus être réexaminé par les services compétents.

**2. FR – santé**
> L'hypertension artérielle, fréquemment asymptomatique, constitue un facteur de risque majeur de maladies cardiovasculaires; c'est pourquoi un dépistage régulier, associé à une alimentation pauvre en sel et à une activité physique adaptée, est vivement recommandé par les autorités sanitaires, en particulier chez les personnes âgées de plus de cinquante ans.

Key terms: hypertension, cardiovasculaires, asymptomatique, âgées, risque

Simplified:
> L'hypertension artérielle est souvent sans symptômes. Elle augmente fortement le risque de maladies cardiovasculaires. Les autorités sanitaires recommandent un dépistage régulier. Elles conseillent aussi de manger peu de sel. Elles suggèrent de faire une activité physique adaptée. Ces mesures sont surtout importantes pour les personnes de plus de cinquante ans.

**3. EN – science**
> Anthropogenic greenhouse gas emissions, predominantly resulting from the combustion of fossil fuels, have substantially intensified the natural greenhouse effect, thereby precipitating a measurable increase in global mean surface temperatures and contributing to the accelerated melting of polar ice sheets, which in turn exacerbates sea level rise.

Key terms: emissions, melting, exacerbates, increase, anthropogenic

Simplified:
> Human greenhouse gas emissions, mainly from burning fossil fuels, have strengthened the natural greenhouse effect. This has caused global average surface temperatures to rise. It also speeds up melting of polar ice sheets. That melting raises sea levels.

### Measured scores

<!-- RESULTS:START -->
| Example | Flesch before | Flesch after | Gain | Similarity | Term retention | Tokens |
|---|---|---|---|---|---|---|
| FR – administratif | 14.1 | 69.36 | +55.26 | 0.849 | 20.0 % | 81 → 45 |
| FR – santé | 10.07 | 64.59 | +54.52 | 0.933 | 60.0 % | 86 → 80 |
| EN – science | -21.93 | 56.93 | +78.86 | 0.887 | 40.0 % | 81 → 61 |
<!-- RESULTS:END -->

Measured on 2026-11-27 with `openai/gpt-oss-120b` (temperature 0.2). The LLM is not deterministic,
so a new run gives slightly different numbers.

Flesch scale: 0–30 very difficult, 60–70 standard, 90–100 very easy. All three originals are one
very long sentence, which is why they score so low (the English one is even negative).

**Reading the results**

- Readability improves a lot in all three cases (+55 to +79 points): the originals move from
  "very difficult" to "standard".
- Meaning is well preserved (0.85–0.93). The administrative text scores lowest because the
  simplification drops "dispositions réglementaires en vigueur" entirely.
- Term retention is low, and the reasons show the limits of a strict string match:
  "réexamen" became "réexaminé" (same idea, different word form), "irrecevable" became "rejeté" and
  "délai" became "trente jours" (good simplifications that replace jargon), and "anthropogenic"
  became "Human". Only "réglementaires" is really lost.

## Limits

- **Readability formulas measure the surface, not understanding.** Flesch only uses sentence
  length and syllables per word. A text of short, vague sentences can score well and still be hard
  to understand. The French formula (Kandel & Moles) is an adaptation of the English one and is less
  validated. Scores are unstable on very short texts and can go below 0.
- **Meaning similarity is approximate.** Embedding cosine similarity stays high when one negation,
  number or date changes ("before 30 days" vs "after 30 days"). It also stays high for a
  *translation*, because the model is multilingual: an LLM that answers in the wrong language would
  still get a good score.
- **Truncation.** `paraphrase-multilingual-MiniLM-L12-v2` reads at most 128 tokens. On longer texts,
  key terms and similarity only reflect the beginning of the text.
- **Term retention is a strict string match.** Synonyms and other word forms are missed ("emissions"
  vs "emit"; "délai" is found in "délais" but not the reverse). Key terms are single words, so
  multi-word expressions such as "hypertension artérielle" are split.
- **Retention and readability pull in opposite directions.** A good simplification often *replaces*
  jargon ("anthropogenic" → "caused by humans"), which lowers retention. Read the three scores
  together rather than optimizing one.
- **Token counts use the embedding model's tokenizer**, not the Groq model's, so they show the
  relative change in length, not what Groq bills.
- **The LLM is not deterministic** and can drop or invent information, even at low temperature.
  Groq also retires models; change `GROQ_MODEL` if the default disappears.
- **Privacy.** The text is sent to a third-party API (Groq). Do not use it with sensitive documents.
- **No language detection.** The user picks `fr` or `en`; a wrong choice gives wrong readability
  scores and stop words.
- **Shared settings.** textstat stores the language in a global setting. Gradio processes one request
  at a time per event by default, so this is fine here, but it is not thread-safe if concurrency is
  increased.
- **Performance.** The first request loads the model (several seconds); a free CPU Space is slow.
