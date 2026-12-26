"""Task 8 - End-to-end evaluation of the compiled LangGraph agent on held-out test images.

Run from the project root (after export_test_images.py):
    python src/evaluate_agent.py
    python src/evaluate_agent.py --no-trace          # do not send these runs to LangSmith

Two runs:
  1. Normal knowledge base: all images in data/test_images/manifest.csv (30 = 3 per class).
  2. Knowledge-gap check: the images of one animal against a collection without that animal
     (built automatically if missing) -> the agent must return no-evidence reports.

Outputs:
  results/agent_evaluation.csv            one row per image (normal run)
  results/agent_evaluation_gap.csv        knowledge-gap run
  results/agent_evaluation_summary.json   all metrics
  results/agent_evaluation.md             tables + success / failure examples for the report
"""
import argparse
import json
import os
import subprocess
import sys

from dotenv import load_dotenv

load_dotenv()

import pandas as pd  # noqa: E402

import agent  # noqa: E402
from main import run_one  # noqa: E402
from retrieve import COLLECTION_NAME, get_client  # noqa: E402

MANIFEST = "data/test_images/manifest.csv"


def expected_path(final: dict) -> list[str]:
    """The node sequence the routing rules should produce, given the values in the final state."""
    if final.get("classification_status") == "error":
        return ["classify_image", "check_prediction", "finish"]
    if final["confidence"] < agent.CONFIDENCE_THRESHOLD:
        return ["classify_image", "check_prediction", "uncertain_report", "finish"]
    path = ["classify_image", "check_prediction", "retrieve_information", "check_evidence"]
    attempts = final.get("retrieval_attempts", 1)
    if attempts == 2:
        path += ["fallback_retrieval", "check_evidence"]
    path += ["generate_report" if final.get("evidence_ok") else "no_evidence_report", "finish"]
    return path


def evaluate_row(final: dict, true_label: str) -> dict:
    pred = final.get("predicted_label")
    docs = final.get("retrieved_docs", []) or []
    ev = final.get("evidence_details", {}) or {}
    grounded = final.get("report_type") == "grounded"
    node_times = {t["node"]: t["seconds"] for t in final.get("timings", [])}
    return {
        "image": os.path.basename(final["image_path"]),
        "true_label": true_label,
        "predicted_label": pred,
        "confidence": final.get("confidence"),
        "correct": pred == true_label,
        "classification_status": final.get("classification_status"),
        "retrieval_status": final.get("retrieval_status"),
        "report_type": final.get("report_type"),
        "retrieval_attempts": final.get("retrieval_attempts", 0),
        "n_retrieved": len(docs),
        "n_relevant": ev.get("n_relevant"),
        "best_distance": ev.get("best_distance"),
        # relevance: share of retrieved passages about the PREDICTED animal / about the TRUE animal
        "precision_vs_predicted": (sum(d["animal_label"] == pred for d in docs) / len(docs)) if docs else None,
        "precision_vs_true": (sum(d["animal_label"] == true_label for d in docs) / len(docs)) if docs else None,
        # completeness: share of the 6 report sections backed by a passage
        "report_completeness": (len(ev.get("covered_sections", [])) / len(agent.SECTION_TOPICS)) if grounded else 0.0,
        "path": " > ".join(final["visited_nodes"]),
        "transition_correct": final["visited_nodes"] == expected_path(final),
        "n_warnings": len(final.get("warnings", [])),
        "n_errors": len(final.get("errors", [])),
        "classify_seconds": node_times.get("classify_image"),
        "retrieve_seconds": node_times.get("retrieve_information"),
        "total_seconds": final["total_seconds"],
    }


def ensure_gap_collection(animal: str) -> str:
    name = f"animal_explorer_kb_no_{animal.lower()}"
    if name not in [c.name for c in get_client().list_collections()]:
        print(f"Building knowledge-gap collection {name} ...")
        subprocess.run([sys.executable, "src/build_vector_db.py", "--exclude-animal", animal,
                        "--collection", name], check=True)
    return name


def summarize(df: pd.DataFrame) -> dict:
    confident = df[df.classification_status == "confident"]
    uncertain = df[df.classification_status == "uncertain"]
    grounded = df[df.report_type == "grounded"]
    timed = df.total_seconds.iloc[1:] if len(df) > 1 else df.total_seconds  # first run includes model loading
    return {
        "n_images": int(len(df)),
        "n_classes": int(df.true_label.nunique()),
        "classification_accuracy_all": round(float(df.correct.mean()), 4),
        "n_confident": int(len(confident)),
        "n_uncertain": int(len(uncertain)),
        "accuracy_of_confident": round(float(confident.correct.mean()), 4) if len(confident) else None,
        "uncertain_that_were_wrong": int((~uncertain.correct).sum()),
        "uncertain_that_were_correct": int(uncertain.correct.sum()),
        "wrong_but_confident (wrong-animal reports)": int((~confident.correct).sum()),
        "report_types": df.report_type.value_counts().to_dict(),
        "retrieval_precision_vs_predicted (grounded)": round(float(grounded.precision_vs_predicted.mean()), 4) if len(grounded) else None,
        "retrieval_precision_vs_true (grounded)": round(float(grounded.precision_vs_true.mean()), 4) if len(grounded) else None,
        "report_completeness (grounded)": round(float(grounded.report_completeness.mean()), 4) if len(grounded) else None,
        "transition_correctness": round(float(df.transition_correct.mean()), 4),
        "time_first_run_s (includes model loading)": round(float(df.total_seconds.iloc[0]), 3),
        "time_mean_s (excluding first)": round(float(timed.mean()), 4),
        "time_median_s (excluding first)": round(float(timed.median()), 4),
        "time_max_s (excluding first)": round(float(timed.max()), 4),
    }


def md_table(df: pd.DataFrame, index: bool = False) -> str:
    """DataFrame -> Markdown table (no extra dependency)."""
    if index:
        df = df.reset_index()
    if df.empty:
        return "_None._"
    fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def to_markdown(summary, df, gap_summary, gap_df, gap_animal) -> str:
    lines = ["# End-to-end agent evaluation", "",
             f"Confidence threshold {agent.CONFIDENCE_THRESHOLD}, top-k {agent.RETRIEVAL_K}, "
             f"evidence: best distance <= {agent.BEST_DISTANCE_MAX}, >= {agent.MIN_RELEVANT_PASSAGES} passages "
             f"with distance <= {agent.PASSAGE_DISTANCE_MAX}.", "",
             "## Summary (normal knowledge base)", "", "| Metric | Value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in summary.items()]
    lines += ["", "## Per-class", "",
              md_table(df.groupby("true_label").agg(images=("image", "count"), correct=("correct", "sum"),
                                            mean_confidence=("confidence", "mean"),
                                            grounded=("report_type", lambda s: (s == "grounded").sum()),
                                            uncertain=("report_type", lambda s: (s == "uncertain").sum()))
                .round(3), index=True), ""]

    cols = ["image", "true_label", "predicted_label", "confidence", "report_type", "path"]
    ok = df[(df.correct) & (df.report_type == "grounded")].sort_values("confidence", ascending=False)
    lines += ["## Successful behavior (examples)", "", md_table(ok[cols].head(5)), ""]
    wrong_conf = df[(~df.correct) & (df.classification_status == "confident")]
    lines += ["## Limitations / failures", "",
              "### Wrong prediction passed as confident (report about the wrong animal)", "",
              md_table(wrong_conf[cols]), ""]
    unc = df[df.classification_status == "uncertain"]
    lines += ["### Uncertain predictions (no facts presented)", "",
              md_table(unc[cols + ["correct"]]), ""]
    lines += [f"## Knowledge-gap check ({gap_animal} removed from the knowledge base)", "",
              "| Metric | Value |", "|---|---|"] + [f"| {k} | {v} |" for k, v in gap_summary.items()]
    lines += ["", md_table(gap_df[cols + ["retrieval_attempts"]]), ""]
    return "\n".join(lines)


def run_failure_cases():
    """Agent on selected classifier failures: shows how errors propagate into retrieval and the report."""
    manifest = pd.read_csv("data/failure_images/manifest.csv")
    app = agent.compile_app()
    rows = []
    for r in manifest.itertuples():
        final = run_one(app, r.path, COLLECTION_NAME, r.true_label, scenario=f"failure-{r.case}")
        row = evaluate_row(final, r.true_label)
        row["case"] = r.case
        row["report_file"] = f"results/sample_reports/{os.path.splitext(row['image'])[0]}.md"
        rows.append(row)
        print(f"{row['image']:34s} true={row['true_label']:9s} pred={str(row['predicted_label']):9s} "
              f"conf={row['confidence']} -> {row['report_type']:11s} "
              f"retrieved about true animal: {row['precision_vs_true']}")
    df = pd.DataFrame(rows)
    df.to_csv("results/agent_failure_cases.csv", index=False)
    cols = ["image", "case", "true_label", "predicted_label", "confidence", "report_type",
            "precision_vs_predicted", "precision_vs_true", "report_file"]
    with open("results/agent_failure_cases.md", "w", encoding="utf-8") as f:
        f.write("# Agent on classifier failure cases (test split)\n\n"
                "precision_vs_true = share of retrieved passages about the animal actually in the image.\n\n"
                + md_table(df[cols]) + "\n")
    print("\nSaved results/agent_failure_cases.csv and results/agent_failure_cases.md")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--no-trace", action="store_true", help="disable LangSmith tracing for this evaluation")
    p.add_argument("--gap-animal", default="Elephant", help="animal removed for the knowledge-gap check")
    p.add_argument("--failure-cases", action="store_true",
                   help="run on data/failure_images (from export_failure_cases.py) instead")
    args = p.parse_args()
    if args.no_trace:
        os.environ["LANGSMITH_TRACING"] = "false"
    if args.failure_cases:
        return run_failure_cases()

    manifest = pd.read_csv(MANIFEST)
    app = agent.compile_app()

    # 1) normal run
    rows = []
    for i, r in enumerate(manifest.itertuples(), 1):
        final = run_one(app, r.path, COLLECTION_NAME, r.true_label, scenario="evaluation")
        row = evaluate_row(final, r.true_label)
        rows.append(row)
        print(f"[{i:2d}/{len(manifest)}] {row['image']:24s} true={row['true_label']:9s} "
              f"pred={str(row['predicted_label']):9s} conf={row['confidence']} -> {row['report_type']:11s} "
              f"transition_ok={row['transition_correct']} {row['total_seconds']}s")
    df = pd.DataFrame(rows)
    df.to_csv("results/agent_evaluation.csv", index=False)
    summary = summarize(df)

    # 2) knowledge-gap run
    gap_collection = ensure_gap_collection(args.gap_animal)
    gap_rows = []
    for r in manifest[manifest.true_label == args.gap_animal].itertuples():
        final = run_one(app, r.path, gap_collection, r.true_label, scenario="evaluation-knowledge-gap")
        gap_rows.append(evaluate_row(final, r.true_label))
    gap_df = pd.DataFrame(gap_rows)
    gap_df.to_csv("results/agent_evaluation_gap.csv", index=False)
    # Only images confidently predicted AS the removed animal actually hit the knowledge gap.
    hit_gap = gap_df[(gap_df.classification_status == "confident") & (gap_df.predicted_label == args.gap_animal)]
    gap_summary = {
        "collection": gap_collection,
        "n_images": int(len(gap_df)),
        "n_confidently_predicted_as_removed_animal": int(len(hit_gap)),
        "no_evidence_reports": int((gap_df.report_type == "no_evidence").sum()),
        "fallback_used": int((gap_df.retrieval_attempts == 2).sum()),
        "missing_evidence_handled": bool((hit_gap.report_type == "no_evidence").all()) if len(hit_gap) else None,
        "note": "images misclassified as another animal still get (wrong-animal) evidence, so they never reach the gap",
        "transition_correctness": round(float(gap_df.transition_correct.mean()), 4) if len(gap_df) else None,
    }

    all_summary = {"normal_run": summary, "knowledge_gap_run": gap_summary}
    with open("results/agent_evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(all_summary, f, indent=2)
    with open("results/agent_evaluation.md", "w", encoding="utf-8") as f:
        f.write(to_markdown(summary, df, gap_summary, gap_df, args.gap_animal))

    print("\n" + json.dumps(all_summary, indent=2))
    print("\nSaved results/agent_evaluation.csv, agent_evaluation_gap.csv, "
          "agent_evaluation_summary.json, agent_evaluation.md")


if __name__ == "__main__":
    main()
