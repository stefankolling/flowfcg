"""Step 1: turn a FlowJo layout exported as PDF into one labelled image per sample.

In FlowJo, each sample's MEM154 vs LNK16 density plot of NK cells is placed on its own
layout page, without axes, with the sample's .fcs file name as the only text on the
page. The layout is exported as one PDF per group (e.g. H-ML.pdf for healthy donors,
P-ML.pdf for patients). This script writes each page's plot to

    <out>/<fcs name without .fcs>-<genotype>.<jpg|png>

e.g. FIRE6-FcgR-P-99001-C2-ML-20200101-VF.jpg, taking the genotype from a table of
reference genotypes (PCR) with the columns group, donor and genotype.

Run from the repository root:

    python -m modules.preprocess --pdf P-ML.pdf --genotypes fcg.csv --out raw/P-ML

These files carry trial sample codes: keep them private (raw/ is in .gitignore).
build_dataset.py turns them into the pseudonymised dataset.

Ported from the 2025 Colab notebook FcgImagePreprocessing.ipynb, with these fixes:
the genotype column is found by name, not position; samples without a genotype are
reported and skipped instead of being saved with the label "NA"; a page with more than
one image is an error instead of silently keeping the last one; and files get the .jpg
extension they need (the notebook wrote JPEG data into .png files).

Image encoding: FlowJo embeds each plot as a JPEG. The 2025 dataset was made with a
pypdf version that decoded it and saved it again with Pillow's default JPEG settings
(quality 75). This script does the same, which reproduces the published images byte
for byte, and keeps new images consistent with the ones the model was trained on.
--keep-embedded writes the embedded JPEG unchanged instead.
"""

import argparse
import csv
from pathlib import Path

from pypdf import PdfReader


def parse_sample_name(text: str) -> tuple[str, str, int, str]:
    """'FIRE6-FcgR-P-99001-C2-ML-20200101.fcs' -> (name, group, donor, timepoint).

    The name's fields are <study>-<panel>-<group>-<donor>-<timepoint>-<plot>-<date>.
    """
    name = text.strip().removesuffix(".fcs").strip()
    fields = name.split("-")
    if len(fields) < 5:
        raise ValueError(f"Unexpected sample name {name!r}")
    return name, fields[2], int(fields[3]), fields[4]


def read_genotypes(path: Path) -> dict[tuple[str, int], str]:
    """(group, donor number) -> genotype, from a CSV with group, donor, genotype columns."""
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    missing = {"group", "donor", "genotype"} - set(rows[0] if rows else {})
    if missing:
        raise ValueError(f"{path} lacks the column(s) {sorted(missing)}")
    table = {}
    for row in rows:
        key = (row["group"], int(row["donor"]))
        if table.setdefault(key, row["genotype"]) != row["genotype"]:
            raise ValueError(f"{path}: conflicting genotypes for {key}")
    return table


def extract(pdf: Path, genotypes: dict[tuple[str, int], str], out: Path,
            keep_embedded: bool = False) -> dict[str, list[str]]:
    """Write one image per page. Returns the pages that were skipped, by reason."""
    out.mkdir(parents=True, exist_ok=True)
    skipped: dict[str, list[str]] = {"no text": [], "no genotype": [], "no image": []}
    for number, page in enumerate(PdfReader(pdf).pages, start=1):
        text = page.extract_text()
        if not text.strip():
            skipped["no text"].append(f"page {number}")
            continue
        name, group, donor, _ = parse_sample_name(text)
        genotype = genotypes.get((group, donor))
        if genotype not in {"FF", "VF", "VV"}:
            skipped["no genotype"].append(name)
            continue
        images = page.images
        if not images:
            skipped["no image"].append(name)
            continue
        if len(images) > 1:
            raise ValueError(f"{pdf.name}, page {number} ({name}) has {len(images)} images; expected 1")
        if keep_embedded:
            suffix = Path(images[0].name).suffix.lower() or ".png"
            (out / f"{name}-{genotype}{suffix}").write_bytes(images[0].data)
        else:
            images[0].image.save(out / f"{name}-{genotype}.jpg", "JPEG")  # Pillow default, quality 75
    return skipped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdf", type=Path, required=True, help="FlowJo layout exported as PDF")
    parser.add_argument("--genotypes", type=Path, required=True, help="CSV with group, donor, genotype")
    parser.add_argument("--out", type=Path, required=True, help="output folder (keep it private)")
    parser.add_argument("--keep-embedded", action="store_true",
                        help="write the embedded image unchanged instead of re-encoding it as in 2025")
    args = parser.parse_args()

    skipped = extract(args.pdf, read_genotypes(args.genotypes), args.out, args.keep_embedded)
    written = len(list(args.out.iterdir()))
    print(f"[INFO] {args.out} now holds {written} images")
    for reason, pages in skipped.items():
        if pages:
            print(f"[WARN] skipped ({reason}): {len(pages)}: {', '.join(pages[:5])}{' ...' if len(pages) > 5 else ''}")


if __name__ == "__main__":
    main()
