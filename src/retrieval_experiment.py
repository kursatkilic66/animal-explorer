"""Task 3 - Compare retrieval quality for different top-k settings.

Run from the project root (after build_vector_db.py):
    python src/retrieval_experiment.py

Three experiments:
  A) Label queries (what the agent sends): for every animal label, k in {3, 6},
     with and without the animal_label metadata filter.
       label_precision  share of retrieved passages that belong to the queried animal
       topic_coverage   share of the 6 topics present in the results
  B) Question benchmark: natural-language questions with a known correct passage,
     no metadata filter. hit@k (correct passage in top-k) and MRR.
  C) Out-of-scope queries (animals / topics not in the knowledge base): their best
     distances are compared with in-scope ones, to choose the evidence-check threshold.

Outputs: results/retrieval_topk_comparison.csv, results/retrieval_question_benchmark.csv,
         results/retrieval_distance_check.csv, results/retrieval_experiment_summary.json
"""
import json
import os

import pandas as pd

from retrieve import ANIMAL_LABELS, Retriever, build_label_query

K_VALUES = [3, 6]

ANIMAL_NUM = {a: f"{i:02d}" for i, a in enumerate(ANIMAL_LABELS, 1)}
TOPIC_NUM = {"identification": "01", "habitat": "02", "diet": "03",
             "behavior": "04", "life_cycle": "05", "ecology": "06"}


def rid(animal, topic):
    return f"KB-{ANIMAL_NUM[animal]}-{TOPIC_NUM[topic]}"


# (question, expected record)
QUESTIONS = [
    ("What do butterflies and caterpillars eat?", rid("Butterfly", "diet")),
    ("How does a butterfly develop from egg to adult?", rid("Butterfly", "life_cycle")),
    ("How do cats communicate with each other and with people?", rid("Cat", "behavior")),
    ("What does a domestic cat look like?", rid("Cat", "identification")),
    ("Where are chickens kept and where did they come from?", rid("Chicken", "habitat")),
    ("What do chickens eat?", rid("Chicken", "diet")),
    ("How do cows digest grass?", rid("Cow", "diet")),
    ("What role do cattle play for people and the environment?", rid("Cow", "ecology")),
    ("How do dogs communicate?", rid("Dog", "behavior")),
    ("How long is a dog's pregnancy and how do puppies develop?", rid("Dog", "life_cycle")),
    ("Where do elephants live?", rid("Elephant", "habitat")),
    ("What do elephants eat each day?", rid("Elephant", "diet")),
    ("How do elephants communicate and live in family groups?", rid("Elephant", "behavior")),
    ("What are the physical features of a horse?", rid("Horse", "identification")),
    ("How do foals grow up?", rid("Horse", "life_cycle")),
    ("What do sheep eat and how do they graze?", rid("Sheep", "diet")),
    ("Why do sheep stay together in flocks?", rid("Sheep", "behavior")),
    ("How do spiders catch their prey?", rid("Spider", "diet")),
    ("Why are spiders important in ecosystems?", rid("Spider", "ecology")),
    ("Where do squirrels live?", rid("Squirrel", "habitat")),
    ("How do squirrels store food for winter?", rid("Squirrel", "behavior")),
    ("What are some interesting facts about squirrels?", rid("Squirrel", "ecology")),
]

OUT_OF_SCOPE = [
    "Where do penguins live and what do they eat?",
    "How do sharks hunt in the ocean?",
    "What is the diet of a giraffe?",
    "How do bees make honey?",
    "How does a car engine work?",
    "What is the capital of France?",
]


def experiment_a(r: Retriever) -> pd.DataFrame:
    rows = []
    for k in K_VALUES:
        for use_filter in (False, True):
            for label in ANIMAL_LABELS:
                hits = r.retrieve_for_label(label, k=k, filter_by_label=use_filter)
                rows.append({
                    "k": k,
                    "label_filter": use_filter,
                    "label": label,
                    "label_precision": sum(h["animal_label"] == label for h in hits) / len(hits),
                    "topic_coverage": len({h["topic"].split()[0] for h in hits if h["animal_label"] == label}) / 6,
                    "mean_distance": sum(h["distance"] for h in hits) / len(hits),
                    "max_distance": max(h["distance"] for h in hits),
                    "retrieved_ids": " ".join(h["record_id"] for h in hits),
                })
    return pd.DataFrame(rows)


def experiment_b(r: Retriever) -> pd.DataFrame:
    rows = []
    max_k = max(K_VALUES)
    for q, expected in QUESTIONS:
        hits = r.search(q, k=max_k)
        ids = [h["record_id"] for h in hits]
        rank = ids.index(expected) + 1 if expected in ids else None
        row = {"question": q, "expected": expected, "top1": ids[0],
               "top1_distance": hits[0]["distance"], "rank": rank,
               "reciprocal_rank": 1 / rank if rank else 0.0}
        for k in K_VALUES:
            row[f"hit@{k}"] = int(rank is not None and rank <= k)
        rows.append(row)
    return pd.DataFrame(rows)


def experiment_c(r: Retriever) -> pd.DataFrame:
    rows = [{"query": q, "in_scope": True, "best_distance": r.search(q, k=1)[0]["distance"]}
            for q, _ in QUESTIONS]
    rows += [{"query": q, "in_scope": False, "best_distance": r.search(q, k=1)[0]["distance"]}
             for q in OUT_OF_SCOPE]
    return pd.DataFrame(rows)


def main():
    os.makedirs("results", exist_ok=True)
    r = Retriever()

    a = experiment_a(r)
    a.to_csv("results/retrieval_topk_comparison.csv", index=False)
    a_summary = (a.groupby(["k", "label_filter"])[["label_precision", "topic_coverage", "mean_distance", "max_distance"]]
                 .mean().round(4).reset_index())
    print("\n=== A) Label queries (mean over 10 animals) ===")
    print(a_summary.to_string(index=False))

    b = experiment_b(r)
    b.to_csv("results/retrieval_question_benchmark.csv", index=False)
    b_summary = {f"hit@{k}": round(float(b[f"hit@{k}"].mean()), 4) for k in K_VALUES}
    b_summary["MRR"] = round(float(b["reciprocal_rank"].mean()), 4)
    print("\n=== B) Question benchmark (no filter) ===")
    print(b_summary)
    misses = b[b["rank"] != 1][["question", "expected", "top1", "rank"]]
    if len(misses):
        print("Questions where the expected passage was not ranked first:")
        print(misses.to_string(index=False))

    c = experiment_c(r)
    c.to_csv("results/retrieval_distance_check.csv", index=False)
    c_summary = {
        "in_scope_best_distance_max": round(float(c[c.in_scope].best_distance.max()), 4),
        "in_scope_best_distance_mean": round(float(c[c.in_scope].best_distance.mean()), 4),
        "out_of_scope_best_distance_min": round(float(c[~c.in_scope].best_distance.min()), 4),
        "out_of_scope_best_distance_mean": round(float(c[~c.in_scope].best_distance.mean()), 4),
    }
    print("\n=== C) Best-match distance: in-scope vs out-of-scope ===")
    print(c.sort_values("best_distance").to_string(index=False))
    print(c_summary)

    example_query = build_label_query("Elephant")
    summary = {
        "label_query_example": example_query,
        "A_label_queries": a_summary.to_dict(orient="records"),
        "B_question_benchmark": b_summary,
        "C_distance_check": c_summary,
    }
    with open("results/retrieval_experiment_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved results/retrieval_*.csv and results/retrieval_experiment_summary.json")


if __name__ == "__main__":
    main()
