"""Build the static files in docs/: the README figure and the explainer's data.

Run from the repository root after changing the model or the data:

    python docs/build.py

Writes
- docs/images/genotype-examples.png   training images of each genotype (README)
- docs/data/model.json                the deployed FcgCnn weights (float32, base64) and their layout
- docs/data/inputs.json               the 18 test images as the model sees them (uint8, 3x64x64, base64)
- docs/data/examples.json             the test images' metadata
- docs/data/examples/*.jpg            the full-size test images
- tests/fixtures/explainer-reference.json   PyTorch's probabilities and occlusion results,
                                      which tests/test_explainer.py compares with docs/nn.js
"""

import base64
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from modules import data_setup, model_builder, predict  # noqa: E402

DOCS = ROOT / "docs"
DATA = DOCS / "data"
NAMES = {"FF": "Phe/Phe", "VF": "Val/Phe", "VV": "Val/Val"}

# state_dict key -> name used by docs/nn.js
LAYERS = {
    "conv_block_1.0.weight": "conv1.weight", "conv_block_1.0.bias": "conv1.bias",
    "conv_block_1.3.weight": "conv2.weight", "conv_block_1.3.bias": "conv2.bias",
    "classifier.1.weight": "fc1.weight", "classifier.1.bias": "fc1.bias",
    "classifier.3.weight": "fc2.weight", "classifier.3.bias": "fc2.bias",
}


def genotype_figure(path: Path, per_row: int = 4, seed: int = 41) -> None:
    """Training images of each genotype, drawn at random from the subjects that
    cross-validation never misclassified, so the figure shows typical plots."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cv = json.loads((ROOT / "results" / "cv-metrics-fcgcnn-5x10.json").read_text())
    hard = set(cv["subjects_ever_misclassified"])
    samples = [s for s in data_setup.load_samples("train") if s.subject not in hard]
    rng = random.Random(seed)
    fig, axes = plt.subplots(3, per_row, figsize=(2.1 * per_row + 1.2, 6.9), dpi=110)
    for row, genotype in zip(axes, data_setup.CLASS_NAMES):
        pool = sorted((s for s in samples if s.genotype == genotype), key=lambda s: s.subject)
        for ax, s in zip(row, rng.sample(pool, per_row)):
            ax.imshow(Image.open(s.image))
            ax.set_xticks([]), ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#cccccc")
            ax.set_title(s.subject, fontsize=9, color="#666666", pad=3)
        row[0].set_ylabel(f"{genotype}\n{NAMES[genotype]}", fontsize=12, color="#191919",
                          rotation=0, ha="right", va="center", labelpad=14)
    fig.suptitle("MEM154 (y) vs LNK16 (x) density plots of NK cells, four typical subjects per genotype",
                 fontsize=11, color="#191919", x=0.55)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def log_odds(z: torch.Tensor) -> torch.Tensor:
    """Log-odds of each class: z_k - logsumexp of the other logits (rows of z)."""
    return torch.stack([z[:, k] - torch.logsumexp(torch.cat([z[:, :k], z[:, k + 1:]], 1), 1)
                        for k in range(z.shape[1])], 1)


def occlusion(model: torch.nn.Module, x: torch.Tensor, patch: int = 8, step: int = 4):
    """Set each patch x patch square to white (no cells), every step pixels, and return
    the positions and how far each class's log-odds drop (as docs/nn.js does)."""
    size = x.shape[-1]
    positions = [(r, c) for r in range(0, size - patch + 1, step) for c in range(0, size - patch + 1, step)]
    ys = x.repeat(len(positions), 1, 1, 1)
    for i, (r, c) in enumerate(positions):
        ys[i, :, r:r + patch, c:c + patch] = 1.0
    with torch.no_grad():
        drop = log_odds(model(x)) - log_odds(model(ys))
    return positions, drop.numpy()


def explainer_data() -> None:
    model = predict.load_model(predict.DEPLOYED_WEIGHTS)
    state = model.state_dict()
    layout, chunks, offset = [], [], 0
    for key, name in LAYERS.items():
        t = state[key].contiguous().numpy().astype("<f4")
        layout.append({"name": name, "shape": list(t.shape), "offset": offset})
        chunks.append(t.ravel())
        offset += t.size
    assert set(state) == set(LAYERS), "the model has layers the explainer does not know"
    DATA.mkdir(parents=True, exist_ok=True)
    weights = base64.b64encode(np.concatenate(chunks).astype("<f4").tobytes()).decode()

    (DATA / "model.json").write_text(json.dumps({
        "tensors": layout, "image_size": model_builder.IMAGE_SIZE,
        "classes": data_setup.CLASS_NAMES, "class_names": NAMES, "weights": weights,
    }) + "\n")

    transform = model_builder.default_transform()
    examples_dir = DATA / "examples"
    shutil.rmtree(examples_dir, ignore_errors=True)
    examples_dir.mkdir()
    samples = sorted(data_setup.load_samples("test"), key=lambda s: (s.genotype, s.subject))
    inputs, meta, reference = [], [], []
    for s in samples:
        with Image.open(s.image) as img:
            small = img.convert("RGB").resize((model_builder.IMAGE_SIZE,) * 2, Image.BILINEAR)
            x = transform(img.convert("RGB")).unsqueeze(0)
        pixels = np.asarray(small, dtype=np.uint8).transpose(2, 0, 1)  # 3 x 64 x 64
        # The explainer feeds pixels / 255 to the model; that must equal torchvision's input.
        assert torch.equal(torch.from_numpy(pixels.astype(np.float32) / 255).unsqueeze(0), x)
        inputs.append(pixels.ravel())
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1)[0]
        positions, drop = occlusion(model, x)
        shutil.copy2(s.image, examples_dir / s.image.name)
        meta.append({"file": f"examples/{s.image.name}", "subject": s.subject, "group": s.group,
                     "timepoint": s.timepoint, "genotype": s.genotype})
        reference.append({"image": s.image.name, "genotype": s.genotype,
                          "probs": [float(p) for p in probs], "positions": positions,
                          "drop": [[round(float(v), 6) for v in d] for d in drop]})
    pixels = base64.b64encode(np.concatenate(inputs).tobytes()).decode()
    (DATA / "inputs.json").write_text(json.dumps({"size": model_builder.IMAGE_SIZE, "pixels": pixels}) + "\n")
    for old in ("model.bin", "inputs.bin"):
        (DATA / old).unlink(missing_ok=True)
    (DATA / "examples.json").write_text(json.dumps(meta, indent=1) + "\n")
    fixture = ROOT / "tests" / "fixtures" / "explainer-reference.json"
    fixture.parent.mkdir(exist_ok=True)
    fixture.write_text(json.dumps(reference) + "\n")


if __name__ == "__main__":
    genotype_figure(DOCS / "images" / "genotype-examples.png")
    explainer_data()
    print("[INFO] wrote docs/images/genotype-examples.png, docs/data/ and the test fixture")
