"""Task 2 inference - load the fine-tuned EfficientNet-B0 and classify one image.

    python src/classify.py path/to/image.jpg
"""
import json
import os
import sys
from functools import lru_cache

import torch
from PIL import Image
from torchvision import transforms
from transformers import EfficientNetForImageClassification, EfficientNetImageProcessor

MODEL_DIR = "models/best_model"
THRESHOLD_FILE = "results/confidence_threshold.json"
DEFAULT_THRESHOLD = 0.91
IMG_SIZE = 224


def load_confidence_threshold(path: str = THRESHOLD_FILE) -> float:
    """Threshold chosen on the validation set (confidence_threshold_colab.ipynb)."""
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return float(json.load(f)["confidence_threshold"])
    return DEFAULT_THRESHOLD


@lru_cache(maxsize=1)
def load_classifier(model_dir: str = MODEL_DIR):
    """Load model + the same deterministic preprocessing used for validation/test."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EfficientNetForImageClassification.from_pretrained(model_dir).to(device).eval()
    proc = EfficientNetImageProcessor.from_pretrained(model_dir)
    tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(proc.image_mean, proc.image_std),
    ])
    return model, tf, device


def predict(image, top_k: int = 3, model_dir: str = MODEL_DIR) -> dict:
    """Image path or PIL image -> predicted class, confidence and top-k alternatives."""
    model, tf, device = load_classifier(model_dir)
    if isinstance(image, (str, os.PathLike)):
        image = Image.open(image)
    x = tf(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(pixel_values=x).logits.float(), dim=1)[0].cpu()
    values, indices = probs.topk(top_k)
    top = [{"label": model.config.id2label[int(i)], "confidence": round(float(v), 4)}
           for v, i in zip(values, indices)]
    return {"label": top[0]["label"], "confidence": top[0]["confidence"], "top_k": top}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python src/classify.py path/to/image.jpg")
    print(json.dumps(predict(sys.argv[1]), indent=2))
