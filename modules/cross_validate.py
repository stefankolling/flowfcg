"""Repeated, patient-level, stratified k-fold cross-validation.

Run from the repository root:

    python -m modules.cross_validate                    # FcgCnn, 5 folds x 10 repeats
    python -m modules.cross_validate --model tinyvgg
    python -m modules.cross_validate --repeats 2        # quick check

Why: the fixed test split has only 18 subjects, so its accuracy has a wide confidence
interval (18/18 -> 95 % CI 81.5-100 %). Cross-validation uses all 87 subjects: every
subject is predicted by a model that never saw it, and repeating with different fold
assignments shows how much the estimate depends on the split.

Folds are built with StratifiedGroupKFold: grouped by subject (all images of a subject
stay in one fold), stratified by genotype. Each model is trained exactly as in train.py,
with the same fixed hyperparameters and number of epochs; nothing is tuned on the
held-out fold.

Writes results/cv-predictions-<model>-<folds>x<repeats>.csv (one row per subject and
repeat) and results/cv-metrics-<model>-<folds>x<repeats>.json.
"""

import argparse
import statistics
from collections import defaultdict
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold

from . import data_setup, model_builder, utils
from .train import DEFAULTS, evaluate, fit, write_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=sorted(model_builder.MODELS), default="fcgcnn")
    parser.add_argument("--hidden-units", type=int, default=None)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    parser.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    parser.add_argument("--learning-rate", type=float, default=DEFAULTS["learning_rate"])
    parser.add_argument("--seed", type=int, default=0, help="seed of the first repeat")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    device = utils.get_device(args.device)
    samples = data_setup.load_samples()  # all 87 subjects: train and test split together
    labels = [s.label for s in samples]
    subjects = [s.subject for s in samples]
    classes = data_setup.CLASS_NAMES
    print(f"[INFO] {len(samples)} images of {len(set(subjects))} subjects; "
          f"{args.folds} folds x {args.repeats} repeats; model {args.model}")

    rows, per_repeat = [], []
    for repeat in range(args.repeats):
        seed = args.seed + repeat
        folds = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=seed)
        repeat_rows = []
        for fold, (train_idx, test_idx) in enumerate(folds.split(samples, labels, groups=subjects)):
            assert not {subjects[i] for i in train_idx} & {subjects[i] for i in test_idx}
            model = fit(args.model, [samples[i] for i in train_idx], args.epochs, args.batch_size,
                        args.learning_rate, seed * 100 + fold, device, args.hidden_units, verbose=False)
            for row in evaluate(model, [samples[i] for i in test_idx], device):
                repeat_rows.append({"repeat": repeat, "fold": fold, **row})
        correct = sum(r["true"] == r["pred"] for r in repeat_rows)
        per_repeat.append(correct / len(repeat_rows))
        print(f"[INFO] repeat {repeat + 1}/{args.repeats}: {correct}/{len(repeat_rows)} correct")
        rows += repeat_rows

    # Repeat 1 alone: every subject predicted once, so its accuracy has an exact CI.
    first = [r for r in rows if r["repeat"] == 0]
    summary = {
        "first_repeat": utils.classification_summary([classes.index(r["true"]) for r in first],
                                                     [classes.index(r["pred"]) for r in first], classes),
        "accuracy_per_repeat": [round(a, 4) for a in per_repeat],
        "accuracy_mean": statistics.mean(per_repeat),
        "accuracy_min": min(per_repeat),
        "accuracy_max": max(per_repeat),
        "all_repeats_pooled": utils.classification_summary([classes.index(r["true"]) for r in rows],
                                                           [classes.index(r["pred"]) for r in rows], classes),
    }
    by_group = defaultdict(list)
    for r in rows:
        by_group[r["group"]].append(r["true"] == r["pred"])
    summary["accuracy_by_group"] = {g: sum(v) / len(v) for g, v in sorted(by_group.items())}
    errors = defaultdict(int)
    for r in rows:
        errors[r["subject"]] += r["true"] != r["pred"]
    summary["subjects_ever_misclassified"] = {s: n for s, n in sorted(errors.items()) if n}
    summary["settings"] = vars(args)
    del summary["all_repeats_pooled"]["accuracy_95ci"]  # pooled repeats are not independent

    results = data_setup.REPO_ROOT / "results"
    tag = f"{args.model}-{args.folds}x{args.repeats}"
    write_rows(rows, results / f"cv-predictions-{tag}.csv")
    utils.write_json(summary, results / f"cv-metrics-{tag}.json")
    low, high = summary["first_repeat"]["accuracy_95ci"]
    print(f"[RESULT] mean accuracy over {args.repeats} repeats {summary['accuracy_mean']:.3f} "
          f"(range {summary['accuracy_min']:.3f}-{summary['accuracy_max']:.3f}); "
          f"repeat 1: {summary['first_repeat']['correct']}/{len(first)} (95% CI {low:.3f}-{high:.3f})")


if __name__ == "__main__":
    main()
