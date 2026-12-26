"""Task 4-5 - LangGraph agent: classify -> check confidence -> retrieve -> check evidence -> report.

Graph (bounded, no infinite loops):

  START -> classify_image -> check_prediction
      confident -> retrieve_information -> check_evidence
                       sufficient                 -> generate_report    -> finish
                       insufficient, attempt 1    -> fallback_retrieval -> check_evidence
                       insufficient, attempt 2    -> no_evidence_report -> finish
      uncertain -> uncertain_report -> finish
      error     -> finish
  finish -> END

The graph is compiled with graph.compile(); LangSmith traces every node when
LANGSMITH_TRACING=true and LANGSMITH_API_KEY are set (see .env.example).
"""
import operator
import os
import time
from functools import lru_cache
from typing import Annotated, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from classify import load_confidence_threshold, predict
from retrieve import COLLECTION_NAME, SECTION_QUERIES, Retriever, build_label_query

# ---- Decision parameters (chosen from the experiments) -----------------------
CONFIDENCE_THRESHOLD = load_confidence_threshold()  # validation set, accepted accuracy >= 99%
RETRIEVAL_K = 6                # k=6 covers all 6 topics per animal (k=3 covers only half)
BEST_DISTANCE_MAX = 0.48       # best match must be closer than this (in-scope max 0.445, out-of-scope min 0.507)
PASSAGE_DISTANCE_MAX = 0.60    # a single passage counts as evidence below this (label-query max 0.558)
MIN_RELEVANT_PASSAGES = 3      # need at least this many relevant passages
MAX_RETRIEVAL_ATTEMPTS = 2     # first retrieval + one fallback -> bounded

# Report section -> knowledge base topic prefix
SECTION_TOPICS = {
    "General description": "Identification",
    "Habitat": "Habitat",
    "Diet": "Diet",
    "Behavior": "Behavior",
    "Life cycle": "Life cycle",
    "Interesting facts": "Ecological role",
}


class AgentState(TypedDict, total=False):
    # input
    image_path: str
    true_label: str | None              # optional, only for evaluation
    collection_name: str
    # classification
    predicted_label: str | None
    confidence: float | None
    top_predictions: list[dict]
    classification_status: Literal["confident", "uncertain", "error"]
    # retrieval
    retrieval_query: str | None
    retrieval_attempts: int
    retrieved_docs: list[dict]
    # evidence check
    evidence_ok: bool
    evidence_details: dict
    retrieval_status: Literal["sufficient", "insufficient", "skipped"]
    # output
    report: str
    report_type: Literal["grounded", "uncertain", "no_evidence", "error"]
    status: str
    warnings: Annotated[list[str], operator.add]
    errors: Annotated[list[str], operator.add]
    visited_nodes: Annotated[list[str], operator.add]
    timings: Annotated[list[dict], operator.add]


@lru_cache(maxsize=4)
def get_retriever(collection_name: str) -> Retriever:
    return Retriever(collection_name=collection_name)


def _timed(name, start):
    return [{"node": name, "seconds": round(time.time() - start, 4)}]


# ---- Nodes -------------------------------------------------------------------
def classify_image(state: AgentState) -> dict:
    t0 = time.time()
    try:
        result = predict(state["image_path"])
        return {"predicted_label": result["label"], "confidence": result["confidence"],
                "top_predictions": result["top_k"], "visited_nodes": ["classify_image"],
                "timings": _timed("classify_image", t0)}
    except Exception as e:  # unreadable file, missing model, ...
        return {"predicted_label": None, "confidence": None, "top_predictions": [],
                "classification_status": "error", "errors": [f"classification failed: {e!r}"],
                "visited_nodes": ["classify_image"], "timings": _timed("classify_image", t0)}


def check_prediction(state: AgentState) -> dict:
    if state.get("classification_status") == "error":
        status = "error"
        warnings = []
    elif state["confidence"] >= CONFIDENCE_THRESHOLD:
        status = "confident"
        warnings = []
    else:
        status = "uncertain"
        warnings = [f"Low classification confidence: {state['confidence']:.3f} < threshold {CONFIDENCE_THRESHOLD}"]
    return {"classification_status": status, "warnings": warnings, "visited_nodes": ["check_prediction"]}


def route_after_prediction(state: AgentState) -> str:
    return {"confident": "retrieve_information",
            "uncertain": "uncertain_report",
            "error": "finish"}[state["classification_status"]]


def retrieve_information(state: AgentState) -> dict:
    """Attempt 1: one label query, top-k, restricted to the predicted animal."""
    t0 = time.time()
    label = state["predicted_label"]
    collection = state.get("collection_name") or COLLECTION_NAME
    query = build_label_query(label)
    try:
        docs = get_retriever(collection).retrieve_for_label(label, k=RETRIEVAL_K, filter_by_label=True)
        errors = []
    except Exception as e:
        docs, errors = [], [f"retrieval failed: {e!r}"]
    return {"retrieval_query": query, "retrieved_docs": docs, "retrieval_attempts": 1, "errors": errors,
            "visited_nodes": ["retrieve_information"], "timings": _timed("retrieve_information", t0)}


def fallback_retrieval(state: AgentState) -> dict:
    """Attempt 2 (controlled fallback): one targeted query per report section."""
    t0 = time.time()
    label = state["predicted_label"]
    collection = state.get("collection_name") or COLLECTION_NAME
    try:
        sections = get_retriever(collection).retrieve_report_sections(label)
        docs = [h for h in sections.values() if h is not None]
        docs = list({h["record_id"]: h for h in docs}.values())  # de-duplicate
        errors = []
    except Exception as e:
        docs, errors = [], [f"fallback retrieval failed: {e!r}"]
    return {"retrieval_query": f"{label}: per-section queries {list(SECTION_QUERIES)}",
            "retrieved_docs": docs, "retrieval_attempts": state.get("retrieval_attempts", 1) + 1,
            "warnings": ["First retrieval was insufficient; fallback per-section retrieval was used."],
            "errors": errors, "visited_nodes": ["fallback_retrieval"],
            "timings": _timed("fallback_retrieval", t0)}


def check_evidence(state: AgentState) -> dict:
    label = state["predicted_label"]
    docs = state.get("retrieved_docs", [])
    relevant = [d for d in docs if d["animal_label"] == label and d["distance"] <= PASSAGE_DISTANCE_MAX]
    best = min((d["distance"] for d in docs), default=None)
    covered = sorted({s for s, prefix in SECTION_TOPICS.items()
                      for d in relevant if d["topic"].startswith(prefix)})
    missing = [s for s in SECTION_TOPICS if s not in covered]

    ok = (best is not None and best <= BEST_DISTANCE_MAX and len(relevant) >= MIN_RELEVANT_PASSAGES)
    details = {
        "n_retrieved": len(docs),
        "n_relevant": len(relevant),
        "best_distance": best,
        "rules": {"best_distance_max": BEST_DISTANCE_MAX, "passage_distance_max": PASSAGE_DISTANCE_MAX,
                  "min_relevant_passages": MIN_RELEVANT_PASSAGES},
        "covered_sections": covered,
        "missing_sections": missing,
        "attempt": state.get("retrieval_attempts", 1),
    }
    warnings = []
    if ok and missing:
        warnings.append(f"No knowledge base evidence for report section(s): {', '.join(missing)}")
    return {"evidence_ok": ok, "evidence_details": details,
            "retrieval_status": "sufficient" if ok else "insufficient",
            "warnings": warnings, "visited_nodes": ["check_evidence"]}


def route_after_evidence(state: AgentState) -> str:
    if state["evidence_ok"]:
        return "generate_report"
    if state.get("retrieval_attempts", 1) < MAX_RETRIEVAL_ATTEMPTS:
        return "fallback_retrieval"
    return "no_evidence_report"


# ---- Report nodes (Python templates, grounded only in retrieved passages) ------
def _header(state, title):
    top = ", ".join(f"{p['label']} ({p['confidence']:.3f})" for p in state.get("top_predictions", []))
    return [f"# Animal Explorer Report: {title}", "",
            "## Animal Identification",
            f"- **Predicted animal:** {state.get('predicted_label')}",
            f"- **Classification confidence:** {state.get('confidence', 0):.4f} "
            f"(threshold {CONFIDENCE_THRESHOLD})",
            f"- **Top predictions:** {top}",
            f"- **Image:** `{os.path.basename(state.get('image_path', ''))}`", ""]


def _system_info(state, report_type):
    lines = ["## System Information",
             f"- **Classification status:** {state.get('classification_status')}",
             f"- **Retrieval status:** {state.get('retrieval_status', 'skipped')}",
             f"- **Report type:** {report_type}"]
    ev = state.get("evidence_details")
    if ev:
        lines.append(f"- **Evidence check:** {ev['n_relevant']}/{ev['n_retrieved']} relevant passages, "
                     f"best distance {ev['best_distance']}, attempt {ev['attempt']}")
    warnings = state.get("warnings", [])
    lines.append("- **Warnings:** " + ("; ".join(warnings) if warnings else "none"))
    if state.get("errors"):
        lines.append("- **Errors:** " + "; ".join(state["errors"]))
    return lines


def _strip_label(text, label):
    prefix = f"{label}. "
    return text[len(prefix):] if text.startswith(prefix) else text


def generate_report(state: AgentState) -> dict:
    label = state["predicted_label"]
    relevant = [d for d in state["retrieved_docs"]
                if d["animal_label"] == label and d["distance"] <= PASSAGE_DISTANCE_MAX]
    lines = _header(state, label)
    lines.append("## Retrieved Animal Information")
    for section, prefix in SECTION_TOPICS.items():
        docs = sorted((d for d in relevant if d["topic"].startswith(prefix)), key=lambda d: d["distance"])
        lines.append(f"### {section}")
        if docs:
            for d in docs:
                lines.append(f"{_strip_label(d['text'], label)} [{d['record_id']}]")
        else:
            lines.append("_No supporting passage was retrieved for this section._")
        lines.append("")
    lines.append("## Evidence")
    lines.append("| Record ID | Topic | Distance | Similarity | Sources |")
    lines.append("|---|---|---|---|---|")
    for d in sorted(relevant, key=lambda d: d["distance"]):
        lines.append(f"| {d['record_id']} | {d['topic']} | {d['distance']:.4f} | {d['similarity']:.4f} | {d['sources']} |")
    lines.append("")
    lines += _system_info(state, "grounded")
    return {"report": "\n".join(lines), "report_type": "grounded", "visited_nodes": ["generate_report"]}


def uncertain_report(state: AgentState) -> dict:
    lines = _header(state, "Uncertain classification")
    lines += ["## Retrieved Animal Information",
              f"The classifier's confidence ({state['confidence']:.3f}) is below the reliability threshold "
              f"({CONFIDENCE_THRESHOLD}). The prediction is **not** treated as reliable, so no animal facts are "
              "presented. Please check the image or confirm the animal manually.", "",
              "## Evidence", "No knowledge base passages were retrieved (retrieval skipped).", ""]
    state = {**state, "retrieval_status": "skipped"}
    lines += _system_info(state, "uncertain")
    return {"report": "\n".join(lines), "report_type": "uncertain", "retrieval_status": "skipped",
            "visited_nodes": ["uncertain_report"]}


def no_evidence_report(state: AgentState) -> dict:
    lines = _header(state, f"{state['predicted_label']} (insufficient evidence)")
    ev = state.get("evidence_details", {})
    lines += ["## Retrieved Animal Information",
              f"Sufficient evidence about **{state['predicted_label']}** could not be retrieved from the "
              f"knowledge base after {ev.get('attempt')} attempt(s). No animal facts are presented, to avoid "
              "unsupported claims.", "",
              "## Evidence"]
    docs = state.get("retrieved_docs", [])
    if docs:
        lines.append("Retrieved passages were rejected by the evidence check:")
        for d in docs:
            lines.append(f"- {d['record_id']} ({d['animal_label']}, {d['topic']}) distance {d['distance']:.4f}")
    else:
        lines.append("No passages were returned.")
    lines.append("")
    lines += _system_info(state, "no_evidence")
    return {"report": "\n".join(lines), "report_type": "no_evidence", "visited_nodes": ["no_evidence_report"]}


def finish(state: AgentState) -> dict:
    if not state.get("report"):  # classification error path
        lines = ["# Animal Explorer Report: Error", "",
                 "The image could not be classified, so no report was generated.", ""]
        lines += _system_info({**state, "retrieval_status": "skipped"}, "error")
        return {"report": "\n".join(lines), "report_type": "error", "status": "error",
                "retrieval_status": "skipped", "visited_nodes": ["finish"]}
    return {"status": f"completed ({state['report_type']})", "visited_nodes": ["finish"]}


# ---- Graph -------------------------------------------------------------------
def build_graph() -> StateGraph:
    g = StateGraph(AgentState)
    g.add_node("classify_image", classify_image)
    g.add_node("check_prediction", check_prediction)
    g.add_node("retrieve_information", retrieve_information)
    g.add_node("fallback_retrieval", fallback_retrieval)
    g.add_node("check_evidence", check_evidence)
    g.add_node("generate_report", generate_report)
    g.add_node("uncertain_report", uncertain_report)
    g.add_node("no_evidence_report", no_evidence_report)
    g.add_node("finish", finish)

    g.add_edge(START, "classify_image")
    g.add_edge("classify_image", "check_prediction")
    g.add_conditional_edges("check_prediction", route_after_prediction,
                            ["retrieve_information", "uncertain_report", "finish"])
    g.add_edge("retrieve_information", "check_evidence")
    g.add_conditional_edges("check_evidence", route_after_evidence,
                            ["generate_report", "fallback_retrieval", "no_evidence_report"])
    g.add_edge("fallback_retrieval", "check_evidence")
    g.add_edge("generate_report", "finish")
    g.add_edge("uncertain_report", "finish")
    g.add_edge("no_evidence_report", "finish")
    g.add_edge("finish", END)
    return g


def compile_app():
    return build_graph().compile()


app = compile_app()
