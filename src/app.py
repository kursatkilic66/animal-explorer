"""Optional extension - Gradio user interface for the compiled LangGraph agent.

    python src/app.py            # opens http://127.0.0.1:7860 in the browser

Runs locally and calls the same compiled graph as main.py; no paid API is used.
Requires models/best_model and the ChromaDB collection (python src/build_vector_db.py).
"""
import html
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)  # the project uses paths relative to its root

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
if "your-" in os.getenv("LANGSMITH_API_KEY", "your-"):
    os.environ["LANGSMITH_TRACING"] = "false"  # no real key: run without tracing

print("Starting Animal Explorer. Loading the libraries can take a minute, please wait...", flush=True)

import gradio as gr  # noqa: E402

import agent  # noqa: E402
from main import run_one, tracing_status  # noqa: E402
from retrieve import COLLECTION_NAME, get_client  # noqa: E402

# Held-out images covering the main paths (shown only if they were exported).
EXAMPLES = [
    "data/test_images/Elephant_12436.jpg",             # grounded report
    "data/test_images/Sheep_17098.jpg",                # uncertain prediction
    "data/failure_images/Horse_as_Cow_13772.png",      # confident but wrong
]

CSS = """
.gradio-container {max-width: 1180px !important; margin: 0 auto !important;}
.ae-status {border-left: 5px solid var(--ae-c); background: var(--block-background-fill);
            padding: 12px 16px; border-radius: 6px;}
.ae-status b {font-size: 1.1em;}
.ae-status p {margin: 4px 0 0;}
.ae-ok {--ae-c: #2e7d4f;} .ae-warn {--ae-c: #c77700;} .ae-err {--ae-c: #b3261e;}
.ae-path {display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin: 0; padding: 0;}
.ae-path code {padding: 3px 8px; border-radius: 6px; border: 1px solid var(--border-color-primary);
               background: var(--background-fill-secondary); color: var(--body-text-color); font-size: .85em;}
"""


def status_html(state: dict) -> str:
    label = html.escape(str(state.get("predicted_label")))
    conf = state.get("confidence") or 0.0
    limit = agent.CONFIDENCE_THRESHOLD
    kind, title, text = {
        "grounded": ("ok", f"{label} ({conf:.1%})",
                     "Confident prediction, and the knowledge base has enough evidence for a report."),
        "uncertain": ("warn", f"Not sure: possibly {label} ({conf:.1%})",
                      f"Confidence is below the {limit:.0%} threshold, so no animal facts are shown."),
        "no_evidence": ("warn", f"{label} ({conf:.1%}), but not enough evidence",
                        "The knowledge base has no sufficient information about this animal, "
                        "so no animal facts are shown."),
        "error": ("err", "The image could not be classified",
                  "Check that the file is a valid image and that models/best_model exists."),
    }[state["report_type"]]
    others = ", ".join(f"{html.escape(p['label'])} {p['confidence']:.1%}"
                       for p in (state.get("top_predictions") or [])[1:])
    others = f"<p>Next candidates: {others}</p>" if others else ""
    return f'<div class="ae-status ae-{kind}"><b>{title}</b><p>{text}</p>{others}</div>'


def path_html(state: dict) -> str:
    steps = " → ".join(f"<code>{html.escape(n)}</code>" for n in state["visited_nodes"])
    return (f'<p><b>Agent path</b> (finished in {state["total_seconds"]:.2f} s)</p>'
            f'<div class="ae-path">{steps}</div>')


def render(state: dict):
    """Final agent state -> values of the output components."""
    return status_html(state), path_html(state), state["report"]


def analyze(image_path: str | None, collection: str):
    if not image_path:
        raise gr.Error("Please choose an image first.")
    # save=False: images tried in the interface do not end up in results/sample_reports
    return render(run_one(COMPILED_AGENT, image_path, collection, scenario="ui", save=False))


def collection_choices() -> list[tuple[str, str]]:
    names = {c.name for c in get_client().list_collections()}
    if COLLECTION_NAME not in names:
        sys.exit("ChromaDB collection not found. Run first: python src/build_vector_db.py")
    prefix = COLLECTION_NAME + "_no_"
    gaps = sorted(n for n in names if n.startswith(prefix))
    return [("Full (10 animals)", COLLECTION_NAME)] + [
        (f"Without {n.removeprefix(prefix).capitalize()} (missing-evidence test)", n) for n in gaps]


def build_ui() -> gr.Blocks:
    choices = collection_choices()
    with gr.Blocks(title="Animal Explorer") as demo:
        gr.Markdown("# Animal Explorer\nUpload a photo of a butterfly, cat, chicken, cow, dog, elephant, "
                    "horse, sheep, spider or squirrel. The agent identifies the animal and writes a report "
                    "from the knowledge base.")
        with gr.Row():
            with gr.Column(scale=2):
                # image_mode=None passes the original file on, so results match main.py exactly
                image = gr.Image(type="filepath", image_mode=None, label="Animal photo",
                                 sources=["upload", "clipboard"], height=300)
                collection = gr.Radio(choices, value=COLLECTION_NAME, label="Knowledge base",
                                      visible=len(choices) > 1)
                button = gr.Button("Identify animal", variant="primary")
                examples = [p for p in EXAMPLES if os.path.exists(p)]
                if examples:
                    gr.Examples(examples, inputs=image, label="Test images")
            with gr.Column(scale=3):
                status = gr.HTML(padding=False)
                path = gr.HTML(padding=False)
                gr.Markdown("A confident prediction can still be wrong: on the test set, 1.2% of the images "
                            "were misclassified above the threshold. The report then describes the wrong animal.")
        report = gr.Markdown()
        button.click(analyze, [image, collection], [status, path, report], api_name="analyze")
    return demo


COMPILED_AGENT = agent.compile_app()
THEME = gr.themes.Soft(font=["system-ui", "sans-serif"], font_mono=["Consolas", "monospace"])

if __name__ == "__main__":
    print(tracing_status())
    build_ui().launch(inbrowser=True, css=CSS, theme=THEME)
