"""Gradio interface for textlens. Run locally with `python app.py`;
on Hugging Face Spaces this file is started automatically."""

import gradio as gr

from textlens.evaluate import analyze

# Explanation shown next to each score in the results table.
SCORE_LABELS = {
    "readability_before": "Readability before (Flesch, higher = easier)",
    "readability_after": "Readability after",
    "readability_gain": "Readability gain (after - before)",
    "meaning_similarity": "Meaning preservation (cosine similarity, 0-1)",
    "term_retention_pct": "Key term retention (%)",
    "tokens_before": "Tokens before",
    "tokens_after": "Tokens after",
}


def run(text: str, lang: str):
    """Called by Gradio when the user clicks the button.

    Returns one value per output component: simplified text, scores, key terms.
    """
    if not text or not text.strip():
        # gr.Error shows a red message in the interface instead of crashing.
        raise gr.Error("Please enter a text.")
    try:
        result = analyze(text, lang)
    except RuntimeError as error:  # e.g. GROQ_API_KEY missing
        raise gr.Error(str(error))

    # Scores as rows of a table: [metric, value].
    scores = [[SCORE_LABELS[name], value] for name, value in result["scores"].items()]

    # Key terms as rows: [term, KeyBERT score, kept in simplified text?].
    kept = dict(result["kept"])
    terms = [[term, score, "yes" if kept[term] else "no"] for term, score in result["terms"]]

    return result["simplified"], scores, terms


# gr.Blocks lets us place components freely on the page.
with gr.Blocks(title="textlens") as demo:
    gr.Markdown("# textlens\nSimplify a French or English text and measure the result.")

    with gr.Row():
        with gr.Column():
            text_input = gr.Textbox(label="Text", lines=10, placeholder="Paste a text here...")
            lang_input = gr.Radio(["fr", "en"], value="fr", label="Language")
            button = gr.Button("Simplify and evaluate", variant="primary")
        with gr.Column():
            simplified_output = gr.Textbox(label="Simplified text", lines=10)

    scores_output = gr.Dataframe(headers=["Metric", "Value"], label="Scores")
    terms_output = gr.Dataframe(headers=["Key term", "KeyBERT score", "Kept"], label="Key terms")

    # Connect the button to the function: inputs -> run() -> outputs.
    button.click(
        run,
        inputs=[text_input, lang_input],
        outputs=[simplified_output, scores_output, terms_output],
    )

# Only launch the server when the file is run directly (not when imported by tests).
if __name__ == "__main__":
    demo.launch()
