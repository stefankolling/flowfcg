"""Seeding, saving and summary statistics."""

import json
import random
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binomtest
from torch import nn


def set_seed(seed: int) -> None:
    """Make a run repeatable: seed Python, NumPy and PyTorch, and ask PyTorch for
    deterministic kernels. Runs are bit-identical on the same machine and versions;
    other hardware (or a GPU) can differ in the last digits."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def get_device(name: str = "cpu") -> torch.device:
    """"cpu" (default, reproducible), "cuda", "mps", or "auto" for the fastest available."""
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def save_model(model: nn.Module, path: Path) -> None:
    """Save a model's state_dict (the weights only) to a .pth or .pt file.

    Adapted from the Zero to Mastery PyTorch course (Daniel Bourke, MIT licence).
    """
    path = Path(path)
    if path.suffix not in {".pth", ".pt"}:
        raise ValueError(f"Model file must end in .pth or .pt, not {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"[INFO] Saved model to {path}")


def clopper_pearson(successes: int, trials: int, confidence: float = 0.95) -> tuple[float, float]:
    """Exact (Clopper-Pearson) confidence interval for a proportion such as accuracy.

    Example: 18 of 18 correct gives (0.815, 1.0) at 95 %.
    """
    ci = binomtest(successes, trials).proportion_ci(confidence_level=confidence, method="exact")
    return float(ci.low), float(ci.high)


def confusion_matrix(true: list[int], pred: list[int], num_classes: int) -> list[list[int]]:
    """Rows are true classes, columns predicted classes."""
    matrix = [[0] * num_classes for _ in range(num_classes)]
    for t, p in zip(true, pred):
        matrix[t][p] += 1
    return matrix


def write_json(obj: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")


def classification_summary(true: list[int], pred: list[int], class_names: list[str]) -> dict:
    """Accuracy with its exact 95 % CI, per-class recall and the confusion matrix."""
    n = len(true)
    correct = sum(t == p for t, p in zip(true, pred))
    low, high = clopper_pearson(correct, n)
    matrix = confusion_matrix(true, pred, len(class_names))
    recall = {name: (matrix[i][i] / sum(matrix[i]) if sum(matrix[i]) else None)
              for i, name in enumerate(class_names)}
    return {
        "n": n,
        "correct": correct,
        "accuracy": correct / n,
        "accuracy_95ci": [round(low, 4), round(high, 4)],
        "balanced_accuracy": sum(r for r in recall.values() if r is not None) / len(class_names),
        "recall": recall,
        "confusion_matrix": {"rows_true_cols_pred": class_names, "counts": matrix},
    }
