"""Task 3 - Semantic retrieval over the Animal Explorer knowledge base (ChromaDB).

Examples (run from the project root, after build_vector_db.py):
    python src/retrieve.py --label Elephant --k 3
    python src/retrieve.py --label Elephant --k 6 --no-filter
    python src/retrieve.py --query "What do spiders eat?" --k 5
"""
import argparse
import os

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import chromadb
from chromadb.config import Settings

# ---- Shared configuration (also used by build_vector_db.py and the agent) ----
KB_PATH = "knowledge_base/animal_explorer_knowledge_base.jsonl"
DB_DIR = "chroma_db"
COLLECTION_NAME = "animal_explorer_kb"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

ANIMAL_LABELS = ["Butterfly", "Cat", "Chicken", "Cow", "Dog",
                 "Elephant", "Horse", "Sheep", "Spider", "Squirrel"]

# Report sections -> what to ask the knowledge base for each one
SECTION_QUERIES = {
    "description": "identification, physical characteristics and appearance",
    "habitat": "habitat and geographic distribution, where it lives",
    "diet": "diet and feeding, what it eats",
    "behavior": "behavior, communication and adaptations",
    "life_cycle": "life cycle, reproduction and development",
    "interesting_facts": "ecological role and interesting facts",
}


def load_embedder(model_name: str = EMBED_MODEL):
    """Open-source sentence embedding model (runs locally, no paid API)."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name)


def embed(embedder, texts):
    # Normalized vectors + cosine distance: distance = 1 - cosine similarity
    return embedder.encode(list(texts), normalize_embeddings=True).tolist()


def get_client(db_dir: str = DB_DIR):
    return chromadb.PersistentClient(path=db_dir, settings=Settings(anonymized_telemetry=False))


def build_label_query(label: str) -> str:
    """Query built from a predicted label, asking for all report topics."""
    return (f"{label}: identification and physical characteristics, habitat, "
            f"diet and feeding, behavior, life cycle and interesting facts about the {label.lower()}")


class Retriever:
    """Loads the persisted ChromaDB collection and the embedder once, then answers queries."""

    def __init__(self, db_dir: str = DB_DIR, collection_name: str = COLLECTION_NAME, embedder=None):
        self.client = get_client(db_dir)
        self.collection = self.client.get_collection(collection_name)  # no rebuild
        self.embedder = embedder or load_embedder()

    def search(self, query: str, k: int = 5, animal: str | None = None) -> list[dict]:
        """Top-k semantic search. Optionally restrict to one animal label via metadata filter."""
        where = {"animal_label": animal} if animal else None
        res = self.collection.query(
            query_embeddings=embed(self.embedder, [query]),
            n_results=k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            hits.append({
                "record_id": meta["record_id"],
                "animal_label": meta["animal_label"],
                "topic": meta["topic"],
                "distance": round(float(dist), 4),
                "similarity": round(1.0 - float(dist), 4),
                "text": doc,
                "sources": meta.get("sources", ""),
            })
        return hits

    def retrieve_for_label(self, label: str, k: int = 6, filter_by_label: bool = True) -> list[dict]:
        """Retrieval entry point for the agent: predicted label -> top-k passages."""
        return self.search(build_label_query(label), k=k, animal=label if filter_by_label else None)

    def retrieve_report_sections(self, label: str) -> dict[str, dict | None]:
        """Improved query construction: one targeted query per report section (top-1 each)."""
        out = {}
        for section, topic_query in SECTION_QUERIES.items():
            hits = self.search(f"{label}: {topic_query}", k=1, animal=label)
            out[section] = hits[0] if hits else None
        return out


def print_hits(hits):
    for i, h in enumerate(hits, 1):
        print(f"{i}. [{h['record_id']}] {h['animal_label']} | {h['topic']} | "
              f"distance={h['distance']:.4f} similarity={h['similarity']:.4f}")
        print(f"   {h['text'][:160]}...")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--label", choices=ANIMAL_LABELS, help="predicted animal label")
    p.add_argument("--query", help="free-text question")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--no-filter", action="store_true", help="do not restrict results to the label")
    p.add_argument("--sections", action="store_true", help="one query per report section")
    args = p.parse_args()

    r = Retriever()
    if args.label and args.sections:
        for section, h in r.retrieve_report_sections(args.label).items():
            print(f"{section:18s} -> [{h['record_id']}] {h['topic']} (distance={h['distance']:.4f})")
    elif args.label:
        print("Query:", build_label_query(args.label))
        print_hits(r.retrieve_for_label(args.label, k=args.k, filter_by_label=not args.no_filter))
    elif args.query:
        print_hits(r.search(args.query, k=args.k))
    else:
        p.error("give --label or --query")


if __name__ == "__main__":
    main()
