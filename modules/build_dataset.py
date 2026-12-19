"""Step 2: build the pseudonymised dataset from the images preprocess.py wrote.

Input is a selection table (CSV) with one row per subject, naming the image to use:

    original_file,subject,split
    FIRE6-FcgR-P-99001-C5-ML-20200101-VF.jpg,,
    ...

- original_file  (required) an image written by preprocess.py. For each subject this is
                 the measurement with the best raw-data quality, as judged during
                 acquisition, before any classification was run.
- subject        (optional) the pseudonym to use; empty -> a random one is drawn.
- split          (optional) train or test; empty -> a new split is drawn, stratified by
                 genotype, with --test-fraction of each genotype (rounded up) in test.

Run from the repository root:

    python -m modules.build_dataset --selection selection.csv --raw raw/H-ML raw/P-ML \\
        --key ~/private/dataset-key.csv

Writes data/fcg-ff-vf-vv.zip and data/metadata.csv, and the key (pseudonym <-> sample
code) to --key, which must stay private. The key has the selection table's columns
filled in, so passing it back as --selection rebuilds the same archive byte for byte.

Pseudonyms are the group letter plus a random number from 100 to 999 (e.g. H482, P137),
so they cannot be derived from the sample codes, and cannot be mistaken for them either
(donor codes run from 1 to 39, patient codes have five digits). The dates, the study and panel tags and the
original subject numbers are dropped; group, therapy cycle and genotype are kept.
"""

import argparse
import csv
import math
import random
import secrets
import zipfile
from pathlib import Path

from .data_setup import ARCHIVE, CLASS_NAMES, METADATA
from .preprocess import parse_sample_name

ZIP_DATE = (2025, 1, 1, 0, 0, 0)  # fixed timestamps make the archive reproducible
ROOT_IN_ZIP = "fcg-ff-vf-vv"


def parse_file(name: str) -> dict:
    """'FIRE6-FcgR-P-99001-C5-ML-20200101-VF.jpg' -> group, donor, timepoint, genotype."""
    stem = Path(name).stem
    sample, genotype = stem.rsplit("-", 1)
    _, group, donor, timepoint = parse_sample_name(sample)
    if genotype not in CLASS_NAMES:
        raise ValueError(f"{name}: genotype {genotype!r} is not one of {CLASS_NAMES}")
    return {"group": group, "donor": donor, "timepoint": timepoint, "genotype": genotype}


def draw_pseudonyms(rows: list[dict]) -> None:
    """Fill empty 'subject' fields with random codes: group letter + a number from 100 to 999."""
    rng = secrets.SystemRandom()
    given = [r["subject"] for r in rows if r["subject"]]
    if len(given) != len(set(given)):
        raise ValueError("The selection gives the same pseudonym to two subjects")
    for group in sorted({r["group"] for r in rows}):
        todo = [r for r in rows if r["group"] == group and not r["subject"]]
        free = [c for c in (f"{group}{n}" for n in range(100, 1000)) if c not in given]
        for row, code in zip(todo, rng.sample(free, len(todo))):
            row["subject"] = code


def draw_split(rows: list[dict], test_fraction: float, seed: int) -> None:
    """Fill empty 'split' fields: per genotype, ceil(test_fraction * n) subjects go to test."""
    rng = random.Random(seed)
    for genotype in CLASS_NAMES:
        todo = sorted((r for r in rows if r["genotype"] == genotype and not r["split"]),
                      key=lambda r: r["subject"])
        rng.shuffle(todo)
        n_test = math.ceil(test_fraction * len(todo))
        for i, row in enumerate(todo):
            row["split"] = "test" if i < n_test else "train"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--raw", type=Path, nargs="+", required=True, help="folders written by preprocess.py")
    parser.add_argument("--key", type=Path, required=True, help="where to write the private key")
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0, help="seed for a newly drawn split")
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--metadata", type=Path, default=METADATA)
    args = parser.parse_args()

    files = {p.name: p for folder in args.raw for p in folder.iterdir() if p.is_file()}
    with open(args.selection, newline="") as fh:
        rows = [{"original_file": r["original_file"], "subject": r.get("subject") or "",
                 "split": r.get("split") or ""} for r in csv.DictReader(fh)]
    for row in rows:
        if row["original_file"] not in files:
            raise FileNotFoundError(f"{row['original_file']} is in none of the --raw folders")
        row.update(parse_file(row["original_file"]))
    seen = {}
    for row in rows:
        subject = (row["group"], row["donor"])
        if subject in seen:
            raise ValueError(f"Two images for one subject: {seen[subject]} and {row['original_file']}")
        seen[subject] = row["original_file"]

    draw_pseudonyms(rows)
    draw_split(rows, args.test_fraction, args.seed)
    for row in rows:
        if not row["subject"].startswith(row["group"]):
            raise ValueError(f"Pseudonym {row['subject']} does not start with group {row['group']}")
        row["image"] = f"images/{row['genotype']}/{row['subject']}-{row['timepoint']}-{row['genotype']}.jpg"

    rows.sort(key=lambda r: r["image"])
    args.archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.archive, "w", zipfile.ZIP_STORED) as zf:
        for row in rows:
            info = zipfile.ZipInfo(f"{ROOT_IN_ZIP}/{row['image']}", date_time=ZIP_DATE)
            zf.writestr(info, files[row["original_file"]].read_bytes())
    columns = ["image", "subject", "group", "timepoint", "genotype", "split"]
    with open(args.metadata, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    args.key.parent.mkdir(parents=True, exist_ok=True)
    with open(args.key, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["original_file", "subject", "split", "image"],
                               extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: r["original_file"]))

    n_test = sum(r["split"] == "test" for r in rows)
    print(f"[INFO] {len(rows)} subjects ({n_test} test) -> {args.archive}, {args.metadata}")
    print(f"[INFO] key written to {args.key}: keep it private, never commit it")


if __name__ == "__main__":
    main()
