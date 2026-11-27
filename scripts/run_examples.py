"""Run the full pipeline on examples/examples.json and print a Markdown table
that can be pasted into the README.

Usage (from the project root, with GROQ_API_KEY set):
    python scripts/run_examples.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # make the textlens package importable

from textlens.evaluate import analyze  # noqa: E402  (import after the sys.path change)


def main():
    examples = json.loads((ROOT / "examples" / "examples.json").read_text(encoding="utf-8"))

    rows = []
    for example in examples:
        result = analyze(example["text"], example["lang"])
        s = result["scores"]
        print(f"\n### {example['name']}\n\n**Simplified:** {result['simplified']}\n")
        print("**Key terms:** " + ", ".join(t for t, _ in result["terms"]))
        rows.append(
            f"| {example['name']} | {s['readability_before']} | {s['readability_after']} "
            f"| {s['readability_gain']:+} | {s['meaning_similarity']} "
            f"| {s['term_retention_pct']} % | {s['tokens_before']} → {s['tokens_after']} |"
        )

    print("\n| Example | Flesch before | Flesch after | Gain | Similarity | Term retention | Tokens |")
    print("|---|---|---|---|---|---|---|")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
