"""Shared helpers: seeding and environment logging (Task 1.1)."""
import json
import os
import platform
import random

import numpy as np
import torch

SEED = 42


def set_seed(seed: int = SEED, deterministic: bool = True) -> None:
    """Seed every RNG used in the project: Python, NumPy, PyTorch (CPU + CUDA)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # no-op when CUDA is unavailable

    if deterministic:
        # Extra settings the guideline refers to ("additional deterministic settings").
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(worker_id: int) -> None:
    """Pass to DataLoader(worker_init_fn=...) so each worker's RNGs are seeded too."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed: int = SEED) -> torch.Generator:
    """Pass to DataLoader(generator=...) so shuffling order is reproducible."""
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def environment_info() -> dict:
    """Hardware / software info the report must document."""
    info = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "seed": SEED,
    }
    try:
        import torchvision
        info["torchvision_version"] = torchvision.__version__
    except ImportError:
        pass
    return info


def save_environment_info(path: str = "results/environment.json") -> dict:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    info = environment_info()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    return info
