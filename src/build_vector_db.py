"""Task 3 - Build a persistent ChromaDB collection from the knowledge base.

Run from the project root:
    python src/build_vector_db.py

Knowledge-gap collection for the "missing evidence" test (Task 6, trace 3):
    python src/build_vector_db.py --exclude-animal Elephant --collection animal_explorer_kb_no_elephant

Only the JSONL format is indexed (the TXT and PDF contain the same 60 passages
and must not be indexed together as duplicates).
"""
import argparse
import json
import os
import time

from retrieve import (COLLECTION_NAME, DB_DIR, EMBED_MODEL, KB_PATH,
                      embed, get_client, load_embedder)


def load_records(path: str = KB_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    ids = [r["record_id"] for r in records]
    assert len(ids) == len(set(ids)), "duplicate record IDs"
    assert all(r.get("text") for r in records), "empty passage text"
    return records


def to_metadata(r: dict) -> dict:
    # ChromaDB metadata values must be str/int/float/bool, so the source list is joined.
    return {
        "record_id": r["record_id"],
        "animal_label": r["animal_label"],
        "topic": r["topic"],
        "classification": r.get("classification", ""),
        "scope_note": r.get("scope_note", ""),
        "sources": "; ".join(r.get("sources", [])),
        "source_document": r.get("source_document", ""),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--collection", default=COLLECTION_NAME)
    p.add_argument("--exclude-animal", default=None,
                   help="leave one animal out (simulated knowledge gap for the missing-evidence test)")
    args = p.parse_args()
    collection_name = args.collection

    t0 = time.time()
    records = load_records()
    print(f"Loaded {len(records)} passages from {KB_PATH}")
    if args.exclude_animal:
        records = [r for r in records if r["animal_label"] != args.exclude_animal]
        print(f"Excluded {args.exclude_animal}: {len(records)} passages left")

    embedder = load_embedder()
    embeddings = embed(embedder, [r["text"] for r in records])
    print(f"Embedded with {EMBED_MODEL} -> dimension {len(embeddings[0])}")

    client = get_client(DB_DIR)
    if collection_name in [c.name for c in client.list_collections()]:
        client.delete_collection(collection_name)  # rebuild from scratch, no duplicates
    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine", "embedding_model": EMBED_MODEL},
    )
    collection.add(
        ids=[r["record_id"] for r in records],
        documents=[r["text"] for r in records],
        metadatas=[to_metadata(r) for r in records],
        embeddings=embeddings,
    )
    print(f"Stored {collection.count()} documents in '{collection_name}' at ./{DB_DIR}")

    os.makedirs("results", exist_ok=True)
    info = {
        "source_file": KB_PATH,
        "n_documents": collection.count(),
        "collection": collection_name,
        "excluded_animal": args.exclude_animal,
        "persist_directory": DB_DIR,
        "embedding_model": EMBED_MODEL,
        "embedding_dimension": len(embeddings[0]),
        "distance": "cosine (distance = 1 - cosine similarity, normalized embeddings)",
        "metadata_fields": list(to_metadata(records[0]).keys()),
        "build_seconds": round(time.time() - t0, 2),
    }
    info_path = "results/vector_db_info.json" if collection_name == COLLECTION_NAME else f"results/vector_db_info_{collection_name}.json"
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
