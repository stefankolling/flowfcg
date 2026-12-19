"""Write notebooks/flowfcg-colab.ipynb from the cells below (run: python notebooks/make_notebook.py).

Keeping the notebook as code makes its diffs readable; the notebook itself is committed
without outputs.
"""

from pathlib import Path

import nbformat as nbf

CELLS = [
    ("md", """# FlowFcg: genotype from a flow cytometry density plot

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/stefankolling/flowfcg/blob/main/notebooks/flowfcg-colab.ipynb)

This notebook runs the FlowFcg pipeline from the pseudonymised dataset onwards: it looks
at the data, trains the CNN on the training split, evaluates it once on the test split,
cross-validates it on all 87 subjects, and predicts single images. Every step calls a
script in `modules/`, so the same commands work in a terminal. The README explains each
step, including the two before this one (FlowJo export and dataset building), which
need the raw, non-public data.

A CPU runtime is enough: training takes about 10 seconds."""),
    ("code", """# Get the code and data (on Colab); locally, run the notebook from the repository
import os, sys
from pathlib import Path

if Path("../modules").is_dir():          # opened from notebooks/ in a local checkout
    os.chdir("..")
elif not Path("modules").is_dir():       # Colab: clone the repository
    !git clone --depth 1 https://github.com/stefankolling/flowfcg
    os.chdir("flowfcg")
print("working in", Path.cwd())"""),
    ("md", """## 1. The data

One density plot per subject (MEM154 vs LNK16 binding on NK cells), labelled with the
PCR genotype. `data/metadata.csv` holds the labels and the fixed train/test split."""),
    ("code", """from collections import Counter
from modules import data_setup

samples = data_setup.load_samples()
print(len(samples), "subjects")
print("genotypes:", Counter(s.genotype for s in samples))
print("split:    ", Counter(s.split for s in samples))
print("groups:   ", Counter(s.group for s in samples), "(H = healthy donor, P = patient)")"""),
    ("code", """# Three random training images per genotype
import random
import matplotlib.pyplot as plt
from PIL import Image

rng = random.Random(41)
fig, axes = plt.subplots(3, 3, figsize=(8, 8))
for row, genotype in zip(axes, data_setup.CLASS_NAMES):
    pool = [s for s in samples if s.genotype == genotype and s.split == "train"]
    for ax, s in zip(row, rng.sample(pool, 3)):
        ax.imshow(Image.open(s.image))
        ax.set_title(f"{genotype}  ({s.subject})")
        ax.axis("off")
plt.tight_layout()"""),
    ("md", """## 2. Train, then evaluate once on the test split

FcgCnn with the settings of the deployed model: 64 × 64 px input, 30 epochs, batch size 3,
Adam with learning rate 0.001, seed 42. The test split is used once, after training."""),
    ("code", """!{sys.executable} -m modules.train"""),
    ("code", """import json
print(json.dumps(json.load(open("results/test-metrics-fcgcnn.json"))["confusion_matrix"], indent=1))"""),
    ("md", """## 3. Cross-validation

With 18 test subjects, even 18/18 leaves a wide confidence interval (81.5–100 %).
Cross-validation predicts every one of the 87 subjects with a model that never saw it.
The full run (5 folds × 10 repeats) takes about 5 minutes on a CPU; here 2 repeats."""),
    ("code", """!{sys.executable} -m modules.cross_validate --repeats 2"""),
    ("md", """## 4. Predict new images

With the deployed weights (`space/model-fcgcnn.pth`) or your own (`--weights`)."""),
    ("code", """!{sys.executable} -m modules.predict space/examples/*.jpg"""),
    ("md", """## 5. Deploy

The Hugging Face Space runs `space/app.py`. See README, step 7, for the upload command."""),
]


def main() -> None:
    nb = nbf.v4.new_notebook()
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "language_info": {"name": "python"}, "colab": {"provenance": []}}
    nb.cells = [nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src)
                for kind, src in CELLS]
    out = Path(__file__).with_name("flowfcg-colab.ipynb")
    nbf.write(nb, out)
    print("wrote", out)


if __name__ == "__main__":
    main()
