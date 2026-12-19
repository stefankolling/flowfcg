"""Train a model on the training split and evaluate it once on the test split.

Run from the repository root:

    python -m modules.train                      # FcgCnn, the settings of the deployed model
    python -m modules.train --model tinyvgg

Writes the weights (models/model-<name>.pth), the test-set predictions
(results/test-predictions-<name>.csv) and a metrics summary (results/test-metrics-<name>.json).

The hyperparameters below are the ones used for the deployed model in 2025. They were
fixed before the test split was evaluated and are not tuned here.
"""

import argparse
import csv
from pathlib import Path

import torch

from . import data_setup, engine, model_builder, utils

DEFAULTS = {"epochs": 30, "batch_size": 3, "learning_rate": 1e-3, "seed": 42}


def fit(model_name: str, train_samples: list, epochs: int, batch_size: int,
        learning_rate: float, seed: int, device: torch.device,
        hidden_units: int | None = None, verbose: bool = True) -> torch.nn.Module:
    """Build a fresh model and train it on train_samples. Shared with cross_validate.py."""
    utils.set_seed(seed)
    model = model_builder.create_model(model_name, len(data_setup.CLASS_NAMES), hidden_units).to(device)
    loader = data_setup.make_dataloader(train_samples, model_builder.default_transform(),
                                        batch_size=batch_size, shuffle=True, seed=seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    engine.train(model, loader, optimizer, torch.nn.CrossEntropyLoss(), epochs, device, verbose)
    return model


def evaluate(model: torch.nn.Module, samples: list, device: torch.device) -> list[dict]:
    """Predict every sample; one dict per sample with the probabilities."""
    loader = data_setup.make_dataloader(samples, model_builder.default_transform(),
                                        batch_size=32, shuffle=False)
    probs, labels = engine.predict_proba(model, loader, device)
    rows = []
    for s, p in zip(samples, probs.tolist()):
        pred = max(range(len(p)), key=p.__getitem__)
        rows.append({"subject": s.subject, "group": s.group, "timepoint": s.timepoint,
                     "true": s.genotype, "pred": data_setup.CLASS_NAMES[pred],
                     **{f"p_{c}": round(v, 6) for c, v in zip(data_setup.CLASS_NAMES, p)}})
    return rows


def write_rows(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=sorted(model_builder.MODELS), default="fcgcnn")
    parser.add_argument("--hidden-units", type=int, default=None, help="default: 10 for fcgcnn, 32 for tinyvgg")
    parser.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    parser.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    parser.add_argument("--learning-rate", type=float, default=DEFAULTS["learning_rate"])
    parser.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    parser.add_argument("--device", default="cpu", help="cpu (reproducible), cuda, mps or auto")
    parser.add_argument("--out", type=Path, default=None, help="default: models/model-<model>.pth")
    args = parser.parse_args()

    device = utils.get_device(args.device)
    train_samples = data_setup.load_samples("train")
    test_samples = data_setup.load_samples("test")
    print(f"[INFO] {len(train_samples)} training and {len(test_samples)} test images, device {device}")

    model = fit(args.model, train_samples, args.epochs, args.batch_size,
                args.learning_rate, args.seed, device, args.hidden_units)
    utils.save_model(model, args.out or data_setup.REPO_ROOT / "models" / f"model-{args.model}.pth")

    # The one and only look at the test split.
    rows = evaluate(model, test_samples, device)
    classes = data_setup.CLASS_NAMES
    summary = utils.classification_summary([classes.index(r["true"]) for r in rows],
                                           [classes.index(r["pred"]) for r in rows], classes)
    summary["settings"] = {k: v for k, v in vars(args).items() if k != "out"}
    results = data_setup.REPO_ROOT / "results"
    write_rows(rows, results / f"test-predictions-{args.model}.csv")
    utils.write_json(summary, results / f"test-metrics-{args.model}.json")
    low, high = summary["accuracy_95ci"]
    print(f"[RESULT] test accuracy {summary['correct']}/{summary['n']} = {summary['accuracy']:.3f} "
          f"(95% CI {low:.3f}-{high:.3f})")


if __name__ == "__main__":
    main()
