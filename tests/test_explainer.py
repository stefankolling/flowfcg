"""The explainer page (docs/) runs FcgCnn in JavaScript: check it against PyTorch and Pillow.

Needs Node.js; skipped without it. docs/build.py writes the data and the PyTorch reference.
"""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from modules import data_setup

ROOT = Path(__file__).resolve().parent.parent
ANGLE = 20


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed")
    tmp = tmp_path_factory.mktemp("pillow")
    examples = json.loads((ROOT / "docs" / "data" / "examples.json").read_text())
    full = []
    for i, e in enumerate(examples):
        with Image.open(ROOT / "docs" / "data" / e["file"]) as img:
            rgba = img.convert("RGBA")
            small = img.convert("RGB").resize((64, 64), Image.BILINEAR)
        (tmp / f"full-{i}.rgba").write_bytes(rgba.tobytes())
        full.append({"width": rgba.width, "height": rgba.height})
        rotated = small.rotate(ANGLE, resample=Image.BILINEAR, fillcolor="white")
        (tmp / f"rot-{i}.chw").write_bytes(np.asarray(rotated).transpose(2, 0, 1).tobytes())
    (tmp / "pillow.json").write_text(json.dumps({"full": full, "angle": ANGLE}))
    out = subprocess.run([node, str(ROOT / "tests" / "explainer_check.mjs"), str(tmp)],
                         capture_output=True, text=True, check=True, timeout=300)
    return json.loads(out.stdout)


def test_explainer_data_is_current():
    examples = json.loads((ROOT / "docs" / "data" / "examples.json").read_text())
    test = sorted(data_setup.load_samples("test"), key=lambda s: (s.genotype, s.subject))
    assert [e["subject"] for e in examples] == [s.subject for s in test]
    for e, s in zip(examples, test):
        assert (ROOT / "docs" / "data" / e["file"]).read_bytes() == s.image.read_bytes()


def test_javascript_matches_pytorch(report):
    assert report["images"] == 18
    assert report["argmax_agrees"] == 18
    assert report["prob"] < 1e-4
    assert report["occlusion"] < 1e-3


def test_occlusion_finding_on_the_page():
    """docs/index.html says: for every test plot, the patch that changes the model most lies
    on the right (high LNK16), and it sits lowest for FF, higher for VF, highest for VV."""
    ref = json.loads((ROOT / "tests" / "fixtures" / "explainer-reference.json").read_text())
    rows = {"FF": [], "VF": [], "VV": []}
    for r in ref:
        strongest = max(range(len(r["drop"])), key=lambda j: sum(abs(v) for v in r["drop"][j]))
        row, col = r["positions"][strongest]
        assert col >= 40, r["image"]
        rows[r["genotype"]].append(row)
    assert min(rows["FF"]) > max(rows["VF"]) and min(rows["VF"]) > max(rows["VV"])


def test_tilt_finding_on_the_page(report):
    # README and the page: as a plot is rotated steeper, the call only ever moves towards
    # more V alleles, for all 18 test plots.
    assert report["tilt_monotone"] == 18
    assert report["tilt_right_at_zero"] == 18


def test_javascript_resize_matches_pillow(report):
    assert report["resize_bytes_differing"] == 0


def test_javascript_rotation_is_close_to_pillow(report):
    # Same direction and sampling; edge pixels may differ by rounding.
    assert report["rotate_mean_abs"] < 2
