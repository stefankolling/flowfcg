"""Checks of the data, the code and the deployed Space files.

Run from the repository root:  python -m pytest
"""

import csv
import hashlib
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path

import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from modules import build_dataset, data_setup, engine, model_builder, predict, preprocess, train, utils

ROOT = data_setup.REPO_ROOT
SPACE = ROOT / "space"


@pytest.fixture(scope="session")
def samples():
    return data_setup.load_samples()


# --- data ---------------------------------------------------------------------------

def test_metadata_counts(samples):
    assert len(samples) == 87
    assert len({s.subject for s in samples}) == 87  # one image per subject
    assert Counter(s.group for s in samples) == {"H": 39, "P": 48}
    assert Counter(s.genotype for s in samples) == {"FF": 35, "VF": 35, "VV": 17}
    test = [s for s in samples if s.split == "test"]
    assert Counter(s.genotype for s in test) == {"FF": 7, "VF": 7, "VV": 4}


def test_archive_holds_exactly_the_metadata_images(samples):
    with zipfile.ZipFile(data_setup.ARCHIVE) as zf:
        names = {n.removeprefix("fcg-ff-vf-vv/") for n in zf.namelist() if not n.endswith("/")}
    assert names == {str(s.image.relative_to(data_setup.DATA_DIR)) for s in samples}


def test_no_trial_codes_or_dates_in_published_names(samples):
    with zipfile.ZipFile(data_setup.ARCHIVE) as zf:
        names = zf.namelist() + [p.name for p in (SPACE / "examples").iterdir()]
    for name in names:
        assert "FIRE" not in name and "FcgR" not in name and "-ML" not in name, name
        assert not any(part.isdigit() and len(part) >= 5 for part in name.replace("/", "-").split("-")), name


def test_label_in_file_name_matches_metadata(samples):
    for s in samples:
        assert s.image.parent.name == s.genotype
        assert s.image.stem == f"{s.subject}-{s.timepoint}-{s.genotype}"


def test_read_metadata_rejects_a_subject_on_both_sides(tmp_path, samples):
    rows = list(csv.DictReader(open(data_setup.METADATA)))
    rows.append({**rows[0], "split": "test" if rows[0]["split"] == "train" else "train"})
    bad = tmp_path / "metadata.csv"
    with open(bad, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="both train and test"):
        data_setup.read_metadata(bad)


# --- Space -----------------------------------------------------------------------------

def test_space_model_builder_is_a_copy():
    assert (SPACE / "model_builder.py").read_bytes() == (ROOT / "modules" / "model_builder.py").read_bytes()


def test_space_examples_are_the_test_split(samples):
    test = {s.image.name: s for s in samples if s.split == "test"}
    examples = sorted((SPACE / "examples").glob("*.jpg"))
    assert sorted(p.name for p in examples) == sorted(test)
    for p in examples:
        assert p.read_bytes() == test[p.name].image.read_bytes()


def test_deployed_model_classifies_the_test_split(samples):
    model = predict.load_model(predict.DEPLOYED_WEIGHTS)
    for s in (s for s in samples if s.split == "test"):
        probs = predict.predict_image(model, s.image)
        assert max(probs, key=probs.get) == s.genotype, s.subject


def test_prediction_accepts_rgba_png(tmp_path, samples):
    path = tmp_path / "plot.png"
    Image.open(samples[0].image).convert("RGBA").save(path)
    probs = predict.predict_image(predict.load_model(predict.DEPLOYED_WEIGHTS), path)
    assert abs(sum(probs.values()) - 1) < 1e-6


# --- code ------------------------------------------------------------------------------

def test_models_output_one_logit_per_class():
    x = torch.zeros(2, 3, model_builder.IMAGE_SIZE, model_builder.IMAGE_SIZE)
    for name in model_builder.MODELS:
        assert model_builder.create_model(name)(x).shape == (2, 3)
    with pytest.raises(ValueError):
        model_builder.create_model("resnet")


def test_metrics_are_averaged_per_sample():
    """4 samples in batches of 3 + 1; 2 correct in the first batch, 0 in the second.
    Per sample: 2/4 = 0.5. The old per-batch mean gave (2/3 + 0) / 2 = 0.33."""

    class Fixed(torch.nn.Module):
        def forward(self, x):
            return x  # inputs are the logits

    logits = torch.tensor([[5., 0, 0], [0, 5, 0], [5, 0, 0], [5, 0, 0]])
    labels = torch.tensor([0, 1, 1, 1])
    loader = DataLoader(TensorDataset(logits, labels), batch_size=3)
    _, acc = engine.eval_step(Fixed(), loader, torch.nn.CrossEntropyLoss(), torch.device("cpu"))
    assert acc == 0.5


def test_clopper_pearson_for_18_of_18():
    low, high = utils.clopper_pearson(18, 18)
    assert round(low, 3) == 0.815 and high == 1.0


def test_training_is_repeatable(samples):
    subset = samples[:12]
    a = train.fit("fcgcnn", subset, epochs=2, batch_size=3, learning_rate=1e-3, seed=7,
                  device=torch.device("cpu"), verbose=False).state_dict()
    b = train.fit("fcgcnn", subset, epochs=2, batch_size=3, learning_rate=1e-3, seed=7,
                  device=torch.device("cpu"), verbose=False).state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_parse_sample_name():
    assert preprocess.parse_sample_name("STUDY-PANEL-P-99001-C2-ML-20200101.fcs\n") == \
        ("STUDY-PANEL-P-99001-C2-ML-20200101", "P", 99001, "C2")
    assert build_dataset.parse_file("STUDY-PANEL-H-999-C1-ML-20200101-VF.jpg") == \
        {"group": "H", "donor": 999, "timepoint": "C1", "genotype": "VF"}
    with pytest.raises(ValueError):
        build_dataset.parse_file("STUDY-PANEL-H-999-C1-ML-20200101-NA.jpg")


def test_read_genotypes_finds_the_column_by_name(tmp_path):
    table = tmp_path / "genotypes.csv"
    table.write_text('"",group,donor,timepoint,genotype\n1,H,998,C1,FF\n2,P,99002,C1,VV\n3,P,99002,C2,VV\n')
    assert preprocess.read_genotypes(table) == {("H", 998): "FF", ("P", 99002): "VV"}


def test_build_dataset_pseudonymises_and_rebuilds_from_its_key(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    rows = []
    for i, genotype in enumerate(["FF"] * 5 + ["VF"] * 5 + ["VV"] * 5):
        group = "H" if i % 2 else "P"
        name = f"STUDY-PANEL-{group}-{1000 + i:05d}-C1-ML-20210101-{genotype}.jpg"
        Image.new("RGB", (8, 8), (i * 10, 0, 0)).save(raw / name)
        rows.append(name)
    selection = tmp_path / "selection.csv"
    selection.write_text("original_file\n" + "\n".join(rows) + "\n")

    def run(sel, out):
        out.mkdir()
        subprocess.run([sys.executable, "-m", "modules.build_dataset", "--selection", str(sel),
                        "--raw", str(raw), "--key", str(out / "key.csv"),
                        "--archive", str(out / "data.zip"), "--metadata", str(out / "metadata.csv")],
                       check=True, cwd=ROOT, capture_output=True)
        return out

    first = run(selection, tmp_path / "first")
    meta = list(csv.DictReader(open(first / "metadata.csv")))
    assert len({r["subject"] for r in meta}) == 15
    assert all("STUDY" not in r["image"] and "1000" not in r["image"] for r in meta)
    assert Counter((r["genotype"], r["split"]) for r in meta)[("FF", "test")] == 1  # ceil(0.2 * 5)
    second = run(first / "key.csv", tmp_path / "second")
    for name in ("data.zip", "metadata.csv"):
        assert hashlib.sha256((first / name).read_bytes()).digest() == \
            hashlib.sha256((second / name).read_bytes()).digest()
