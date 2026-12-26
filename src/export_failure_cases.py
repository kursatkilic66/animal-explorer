"""Find classifier failure cases in the TEST split and save them as files for the agent.

    python src/export_failure_cases.py               # top 5 confident errors + 3 uncertain cases
    python src/export_failure_cases.py --n-confident-errors 8

Runs the fine-tuned classifier over the whole test split (the model is NOT changed;
this only selects examples for the limitations analysis in Task 8).

Output: data/failure_images/<TrueLabel>_as_<Predicted>_<index>.png (lossless) + manifest.csv
"""
import argparse
import os

import pandas as pd
import torch
from datasets import load_dataset

from classify import load_classifier, load_confidence_threshold

OUT_DIR = "data/failure_images"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-confident-errors", type=int, default=5)
    p.add_argument("--n-uncertain", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()

    threshold = load_confidence_threshold()
    splits = pd.read_csv("data/splits.csv")
    test_idx = splits.loc[splits["split"] == "test", "index"].astype(int).tolist()
    ds = load_dataset("Rapidata/Animals-10", split="train")
    names = ds.features["label"].names
    model, tf, device = load_classifier()

    rows = []
    for start in range(0, len(test_idx), args.batch_size):
        idx = test_idx[start:start + args.batch_size]
        batch = ds.select(idx)
        x = torch.stack([tf(img.convert("RGB")) for img in batch["image"]]).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(pixel_values=x).logits.float(), dim=1).cpu()
        conf, pred = probs.max(1)
        for i, y, c, pr in zip(idx, batch["label"], conf.tolist(), pred.tolist()):
            rows.append({"index": i, "true_label": names[y], "predicted_label": model.config.id2label[pr],
                         "confidence": round(c, 4)})
        print(f"\r{min(start + args.batch_size, len(test_idx))}/{len(test_idx)} test images classified", end="")
    print()

    df = pd.DataFrame(rows)
    df["correct"] = df.true_label == df.predicted_label
    print(f"Test accuracy: {df.correct.mean():.4f} | threshold {threshold}")

    confident_errors = df[(~df.correct) & (df.confidence >= threshold)].sort_values("confidence", ascending=False)
    uncertain = df[df.confidence < threshold].sort_values("confidence")
    print(f"Confident errors: {len(confident_errors)} | uncertain: {len(uncertain)}")

    chosen = pd.concat([confident_errors.head(args.n_confident_errors).assign(case="confident_error"),
                        uncertain.head(args.n_uncertain).assign(case="uncertain")])
    os.makedirs(OUT_DIR, exist_ok=True)
    out = []
    for r in chosen.itertuples():
        path = os.path.join(OUT_DIR, f"{r.true_label}_as_{r.predicted_label}_{r.index}.png")
        ds[int(r.index)]["image"].convert("RGB").save(path)  # PNG: lossless, same pixels as scanned
        out.append({"path": path.replace("\\", "/"), "index": r.index, "true_label": r.true_label,
                    "predicted_label": r.predicted_label, "confidence": r.confidence, "case": r.case})
    pd.DataFrame(out).to_csv(os.path.join(OUT_DIR, "manifest.csv"), index=False)
    df.to_csv("results/test_predictions.csv", index=False)
    print(pd.DataFrame(out).to_string(index=False))
    print(f"\nSaved {len(out)} images to {OUT_DIR}/ and all test predictions to results/test_predictions.csv")


if __name__ == "__main__":
    main()
