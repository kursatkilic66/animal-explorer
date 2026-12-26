"""Entry point - run the compiled LangGraph agent on one or more images.

    python src/main.py --image data/test_images/Cat_123.jpg
    python src/main.py --image a.jpg b.jpg c.jpg
    python src/main.py --image data/test_images/Elephant_42.jpg --collection animal_explorer_kb_no_elephant
    python src/main.py --export-graph

Reports are written to results/sample_reports/<image>.md (+ .json with the final state).
LangSmith tracing is enabled through .env (LANGSMITH_TRACING, LANGSMITH_API_KEY, LANGSMITH_PROJECT).
"""
import argparse
import json
import os
import time

from dotenv import load_dotenv

load_dotenv()  # must run before LangGraph/LangSmith are imported

from agent import compile_app  # noqa: E402
from retrieve import COLLECTION_NAME  # noqa: E402

REPORT_DIR = "results/sample_reports"


def export_graph(app, out_dir="results"):
    os.makedirs(out_dir, exist_ok=True)
    graph = app.get_graph()
    mmd_path = os.path.join(out_dir, "langgraph_workflow.mmd")
    with open(mmd_path, "w", encoding="utf-8") as f:
        f.write(graph.draw_mermaid())
    print("Saved", mmd_path)
    try:
        png_path = os.path.join(out_dir, "langgraph_workflow.png")
        with open(png_path, "wb") as f:
            f.write(graph.draw_mermaid_png())  # rendered via the mermaid.ink web service
        print("Saved", png_path)
    except Exception as e:
        print(f"PNG export failed ({e!r}). Paste the .mmd file into https://mermaid.live to get a PNG.")


def tracing_status() -> str:
    on = os.getenv("LANGSMITH_TRACING", "").lower() == "true"
    has_key = bool(os.getenv("LANGSMITH_API_KEY")) and "your-" not in os.getenv("LANGSMITH_API_KEY", "")
    if on and has_key:
        return f"LangSmith tracing ON (project: {os.getenv('LANGSMITH_PROJECT', 'default')})"
    return "LangSmith tracing OFF (set LANGSMITH_TRACING=true and LANGSMITH_API_KEY in .env)"


def run_one(app, image_path, collection, true_label=None, scenario=None, save=True):
    initial_state = {"image_path": image_path, "true_label": true_label, "collection_name": collection,
                     "warnings": [], "errors": [], "visited_nodes": [], "timings": []}
    config = {
        "run_name": f"animal-explorer | {os.path.basename(image_path)}",
        "tags": ["animal-explorer"] + ([scenario] if scenario else []),
        "metadata": {"image": os.path.basename(image_path), "true_label": true_label,
                     "collection": collection, "scenario": scenario},
    }
    t0 = time.time()
    final = app.invoke(initial_state, config=config)
    final["total_seconds"] = round(time.time() - t0, 3)

    if save:
        os.makedirs(REPORT_DIR, exist_ok=True)
        stem = os.path.splitext(os.path.basename(image_path))[0]
        if collection != COLLECTION_NAME:
            stem += f"__{collection}"
        with open(os.path.join(REPORT_DIR, stem + ".md"), "w", encoding="utf-8") as f:
            f.write(final["report"])
        with open(os.path.join(REPORT_DIR, stem + ".json"), "w", encoding="utf-8") as f:
            json.dump(final, f, indent=2, default=str)
    return final


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", nargs="+", help="one or more image paths")
    p.add_argument("--collection", default=COLLECTION_NAME, help="ChromaDB collection to use")
    p.add_argument("--true-label", default=None, help="optional ground-truth label (evaluation only)")
    p.add_argument("--scenario", default=None, help="tag shown in LangSmith, e.g. success / uncertain / missing-evidence")
    p.add_argument("--export-graph", action="store_true", help="save langgraph_workflow.mmd/.png")
    p.add_argument("--print-report", action="store_true")
    args = p.parse_args()

    app = compile_app()
    if args.export_graph:
        export_graph(app)
    if not args.image:
        return
    print(tracing_status())

    for path in args.image:
        final = run_one(app, path, args.collection, args.true_label, args.scenario)
        print(f"\n{os.path.basename(path)}: {final.get('predicted_label')} "
              f"({final.get('confidence')}) -> {final['status']} | "
              f"path: {' -> '.join(final['visited_nodes'])} | {final['total_seconds']}s")
        if args.print_report:
            print("\n" + final["report"])


if __name__ == "__main__":
    main()
