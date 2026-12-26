"""Save held-out TEST images as files so the agent can be run on them (Task 6 and Task 8).

    python src/export_test_images.py            # 3 images per class -> 30 images
    python src/export_test_images.py --per-class 5

Images are taken only from the test split in data/splits.csv, sampled with seed 42.
Output: data/test_images/<Label>_<index>.jpg and data/test_images/manifest.csv
"""
import argparse
import os

import pandas as pd
from datasets import load_dataset

SEED = 42
OUT_DIR = "data/test_images"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--per-class", type=int, default=3)
    args = p.parse_args()

    splits = pd.read_csv("data/splits.csv")
    test = splits[splits["split"] == "test"]
    chosen = (test.groupby("label")
                  .sample(n=args.per_class, random_state=SEED)
                  .sort_values(["label", "index"]))

    ds = load_dataset("Rapidata/Animals-10", split="train")
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    for _, r in chosen.iterrows():
        ex = ds[int(r["index"])]
        path = os.path.join(OUT_DIR, f"{r['label']}_{int(r['index'])}.jpg")
        ex["image"].convert("RGB").save(path, quality=95)
        rows.append({"path": path.replace("\\", "/"), "index": int(r["index"]), "true_label": r["label"]})
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "manifest.csv"), index=False)
    print(f"Saved {len(rows)} test images to {OUT_DIR}/ (+ manifest.csv)")


if __name__ == "__main__":
    main()
