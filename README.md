# Animal Explorer

Animal image classification (EfficientNet-B0) + RAG over a ChromaDB knowledge base + LangGraph agent with LangSmith tracing.
CSE 3123 – Mathematical Methods in Artificial Intelligence.

**Student:** Kürşat KILIÇARSLAN (230316055) · **Report:** [report.pdf](report.pdf)

## Setup (Windows, Python 3.11)

```powershell
cd animal-explorer
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
copy .env.example .env      # then put your LangSmith API key into .env
```

`requirements.txt` pins the versions used on the local PC (Python 3.11.9, CPU).

## Where to find each deliverable

| # | Deliverable | Location |
|---|---|---|
| 1 | Source code | `src/`, `notebooks/` |
| 2 | Installation and execution instructions | this file |
| 3 | Training configuration and dataset split | `results/train_config.json`, `data/splits.csv`, `results/split_summary.csv` |
| 4 | Trained model checkpoint | `models/best_model/` |
| 5 | ChromaDB indexing and retrieval | `src/build_vector_db.py`, `src/retrieve.py`, `src/retrieval_experiment.py` |
| 6 | Compiled LangGraph application | `src/agent.py`, `src/main.py` |
| 7 | Workflow diagram | `results/langgraph_workflow.png`, `results/langgraph_workflow.mmd` |
| 8 | LangSmith trace evidence | `results/langsmith/` |
| 9 | Evaluation results | `results/test_metrics.json`, `results/confusion_matrix.png`, `results/training_curves.png`, `results/agent_evaluation.md`, `results/agent_failure_cases.md` |
| 10 | Generated animal reports | `results/sample_reports/` |
| 11 | Technical report | `report.pdf` |
| Bonus | Gradio user interface | `src/app.py` |

## Project layout

| Path | Content |
|---|---|
| `notebooks/animal_classifier_colab.ipynb` | Task 1–2: seed, stratified 70/15/15 split, EfficientNet-B0 fine-tuning, test evaluation, inference (run on Colab T4) |
| `notebooks/confidence_threshold_colab.ipynb` | Confidence threshold selection on the validation set |
| `src/build_vector_db.py` | Task 3: builds the persistent ChromaDB collection from the JSONL knowledge base |
| `src/retrieve.py` | Task 3: semantic search, label-based retrieval |
| `src/retrieval_experiment.py` | Task 3: top-k comparison (k = 3 vs 6, with/without label filter) |
| `src/classify.py` | Inference: image -> predicted class, confidence, top-3 |
| `src/agent.py` | Task 4–5: LangGraph StateGraph (state, nodes, conditional routing), compiled with `graph.compile()` |
| `src/main.py` | Entry point: runs the compiled agent, saves reports, exports the graph |
| `src/app.py` | Optional Gradio interface for the same compiled agent |
| `src/utils.py` | Seed and environment helpers (the notebooks define the same settings inline) |
| `src/export_test_images.py` | Saves held-out test images (3 per class, seed 42) as files |
| `src/evaluate_agent.py` | Task 8: end-to-end evaluation (30 images + knowledge-gap run, `--failure-cases`) |
| `src/export_failure_cases.py` | Selects classifier failure cases from the test split for the limitations analysis |
| `results/langsmith/` | LangSmith trace screenshots (success, retrieval output, uncertain, missing evidence) |
| `report.pdf` | Technical report |
| `knowledge_base/` | Provided knowledge base (only the JSONL file is indexed) |
| `models/best_model/` | Trained EfficientNet-B0 checkpoint |
| `results/` | Metrics, plots, split information |

## Training (optional, the checkpoint is included)

Training and test evaluation are notebooks instead of `train.py` / `evaluate.py`, because they were run on a Google Colab T4 GPU:

1. Open `notebooks/animal_classifier_colab.ipynb` in Colab, select a T4 GPU and run all cells. It writes the split, checkpoint, metrics and plots to `MyDrive/animal-explorer`.
2. Run `notebooks/confidence_threshold_colab.ipynb` the same way. It selects the confidence threshold on the validation set.
3. Copy `data/`, `models/` and `results/` from Drive into this folder.

All seeds are 42.

## Run

```powershell
python src/build_vector_db.py                 # once; creates ./chroma_db
python src/retrieve.py --label Elephant --k 6
python src/retrieve.py --query "What do spiders eat?" --k 3
python src/retrieval_experiment.py

python src/export_test_images.py              # data/test_images/*.jpg (test split only)
python src/main.py --export-graph             # results/langgraph_workflow.mmd (+ .png)
python src/main.py --image data/test_images/Elephant_12436.jpg --print-report

python src/evaluate_agent.py --no-trace       # Task 8: 30 images + knowledge-gap run
python src/export_failure_cases.py            # classifier failure cases from the test split
python src/evaluate_agent.py --no-trace --failure-cases
```

### User interface (optional)

```powershell
python src/app.py                             # opens http://127.0.0.1:7860
```

Upload a photo and press **Identify animal**. The page shows the prediction, the agent path and the report. It needs the ChromaDB collection (`build_vector_db.py`); LangSmith tracing is switched off if `.env` has no real key. Press `Ctrl+C` in the terminal to stop it.

### Agent decisions

| Decision | Rule | Chosen from |
|---|---|---|
| Classification confidence | max softmax >= 0.91, else uncertain report | validation set: smallest threshold with accepted accuracy >= 99% |
| Retrieval | label query, top-k = 6, metadata filter `animal_label = prediction` | k = 6 covers all 6 topics, k = 3 only half |
| Evidence check | best distance <= 0.48 and >= 3 passages of the predicted animal with distance <= 0.60 | in-scope best distance <= 0.445, out-of-scope >= 0.507; label-query passages up to 0.558 |
| Fallback | one extra retrieval with one query per report section, then no-evidence report | bounded: at most 2 retrieval attempts |

Missing-evidence scenario (knowledge gap): build a collection without one animal and point the agent to it:

```powershell
python src/build_vector_db.py --exclude-animal Elephant --collection animal_explorer_kb_no_elephant
python src/main.py --image data/test_images/Elephant_12436.jpg --collection animal_explorer_kb_no_elephant --scenario missing-evidence
```

Not in the repository, because the scripts above recreate them: `chroma_db/`, the exported images in `data/`, and the image dataset (downloaded from Hugging Face).

## Acknowledgements

- Image dataset: Rapidata/Animals-10 (Hugging Face)
- Pretrained vision model: google/efficientnet-b0 (Hugging Face, ImageNet-1k)
- Embedding model: sentence-transformers/all-MiniLM-L6-v2
- Knowledge base: Animal Explorer Knowledge Base v1.0 (course material)
