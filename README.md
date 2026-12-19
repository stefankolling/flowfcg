# FlowFcg

A small convolutional neural network (CNN) that predicts the **FcγRIIIa-V158F genotype**
of NK cells (FF, VF or VV) from a single flow cytometry density plot.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/stefankolling/flowfcg/blob/main/notebooks/flowfcg-colab.ipynb)
[![Hugging Face Space](https://img.shields.io/badge/%F0%9F%A4%97%20Space-flowfcg-blue)](https://huggingface.co/spaces/stefankolling/flowfcg)
[![CNN explainer](https://img.shields.io/badge/CNN%20explainer-in%20your%20browser-c9362a)](https://stefankolling.github.io/flowfcg/)

The FcγRIIIa (CD16a) receptor on NK cells binds the Fc part of IgG antibodies and drives
antibody-dependent cellular cytotoxicity (ADCC), one of the ways therapeutic antibodies
such as cetuximab work. A single-nucleotide polymorphism makes position 158 either valine
(V) or phenylalanine (F), and 158V binds IgG more strongly. The genotype is usually
determined by PCR. Our publication showed that it can be read from a flow cytometry
staining with two anti-CD16 antibody clones: **MEM154**, which binds 158V strongly and
barely binds 158F, and **LNK16**, which binds both
([Schiele, Kolling et al., *Cells* 2025](https://doi.org/10.3390/cells14010032); a linear
discriminant analysis on two gated features reached 94 % accuracy).

FlowFcg is follow-up work to that publication. It skips the hand-chosen features and
classifies the MEM154 vs LNK16 density plot of NK cells as an image.

![Density plots of NK cells, MEM154 against LNK16: four typical subjects for each of the genotypes FF, VF and VV](docs/images/genotype-examples.png)

*Four training subjects per genotype, drawn at random from those that cross-validation
never misclassified. x axis LNK16, y axis MEM154, colour cell density (blue few, red
many). The NK population lies flat in FF plots and rises with each V allele.*

## Results

| Evaluation | FcgCnn (deployed) | TinyVGG (comparison) |
|---|---|---|
| Fixed test split: 18 subjects, held out, evaluated once | **18/18** (95 % CI 81.5–100 %) | 18/18 (95 % CI 81.5–100 %) |
| 5-fold cross-validation × 10 repeats, all 87 subjects | **96.9 %** mean accuracy (range 94.3–98.9 %) | 97.2 % (range 94.3–98.9 %) |
| Cross-validation, first repeat (each subject predicted once) | 85/87 (95 % CI 91.9–99.7 %) | 84/87 (95 % CI 90.2–99.3 %) |

- **Hold-out vs cross-validation.** The 18/18 on the test split and the cross-validated
  accuracy agree within their uncertainty. Cross-validation is the more precise estimate,
  because every subject is predicted by a model that did not see it in training. By that
  estimate, about 3 of 100 subjects are misclassified.
- **Errors fall between neighbouring genotypes.** Over all repeats, 27 of 870
  cross-validated predictions are wrong: 24 confuse VF with VV, and 3 confuse FF with VF.
  None confuses FF with VV, the two genotypes furthest apart in MEM154 binding. Eight
  subjects account for all errors, three of them for most (`results/cv-metrics-fcgcnn-5x10.json`).
- **The architecture hardly matters.** TinyVGG does as well as FcgCnn, and both fail on
  the same few subjects (next section).
- **The paper's model** (linear discriminant analysis followed by logistic regression,
  10-fold cross-validation on 91 baseline samples) reached 94 %. The numbers are close, but
  not directly comparable: different samples (here, the best time point per subject rather
  than baseline) and a different validation scheme.

All numbers come from the scripts in this repository and are saved in `results/`.

## FcgCnn vs TinyVGG

Two small CNNs, trained the same way (step 4) and cross-validated on identical folds:

| | FcgCnn | TinyVGG |
|---|---|---|
| Layout | 2 × (conv 3 × 3 → max-pool), dense 128 → 3 | 2 × (conv → conv → max-pool) → 3 |
| Filters per layer | 10 | 32 |
| Parameters | 252,585 (99 % in the dense layer) | 44,867 |
| Training time, 69 images × 30 epochs, laptop CPU | ~8 s | ~12 s |
| Test split (18 subjects) | 18/18 | 18/18 |
| Lowest probability given to the true genotype on the test split | 0.85 | 0.70 |
| Cross-validation, mean (range) over 10 repeats | 96.9 % (94.3–98.9 %) | 97.2 % (94.3–98.9 %) |
| Cross-validation, recall FF / VF / VV | 99.4 / 95.7 / 94.1 % | 99.1 / 95.1 / 97.6 % |
| Wrong predictions, all repeats | 27 of 870 | 24 of 870 |

- **No measurable difference.** On the same folds, 12 predictions are right only for
  FcgCnn and 15 only for TinyVGG; an exact test on these discordant pairs gives p = 0.7
  (indicative only, as the repeats reuse the same subjects).
- **The same subjects are hard for both.** For each model, three subjects cause two
  thirds or more of its errors, and two of those three are the same for both. Five of the
  eight subjects FcgCnn ever gets wrong are also among TinyVGG's. The difficulty lies in a
  few borderline plots, not in the architecture.
- **Both confuse only neighbouring genotypes.** Neither model ever mistakes FF for VV.
- **FcgCnn stays deployed.** It was chosen before this comparison, and the comparison
  gives no reason to switch. TinyVGG would do the same job with a sixth of the parameters.

## Repository layout

```
data/
  fcg-ff-vf-vv.zip        87 pseudonymised density plots, one per subject
  metadata.csv            subject, group, time point, genotype, train/test split
  README.md               the dataset: origin, columns, pseudonymisation, terms of use
modules/                  the pipeline, one script per step (python -m modules.<name>)
  preprocess.py           1. FlowJo PDF export -> one labelled image per sample
  build_dataset.py        2. chosen images -> pseudonymised archive + metadata + split
  data_setup.py           loading: archive + metadata -> PyTorch datasets
  model_builder.py        the CNNs (FcgCnn, TinyVGG) and the image transform
  engine.py               training and evaluation loops
  train.py                4. train on the training split, evaluate once on the test split
  cross_validate.py       5. repeated, patient-level, stratified cross-validation
  predict.py              6. classify new images
  utils.py                seeding, saving, confidence intervals
notebooks/
  flowfcg-colab.ipynb     steps 3-6 in Colab (generated by make_notebook.py)
docs/                     8. the CNN explainer (GitHub Pages): index.html, app.js, nn.js
  build.py                its data (docs/data/) and the README figure (docs/images/)
space/                    7. the Hugging Face Space: Gradio app, weights, 18 examples
results/                  metrics and per-subject predictions behind the numbers above
tests/                    checks of the data, the code, the Space and the explainer
```

## Walkthrough

Steps 1 and 2 need the raw FlowJo exports and the reference genotypes, which are not
public; they document how `data/` was made. Steps 3 to 7 run on the published data, on a
laptop CPU or in [Colab](https://colab.research.google.com/github/stefankolling/flowfcg/blob/main/notebooks/flowfcg-colab.ipynb).

### 0. Set up

```bash
git clone https://github.com/stefankolling/flowfcg
cd flowfcg
python3 -m venv .venv && source .venv/bin/activate      # Python 3.10-3.13
pip install -r requirements.txt
python -m pytest                                        # 16 checks, a few seconds
```

### 1. From the cytometer to labelled images

**Staining and acquisition.** Peripheral blood mononuclear cells are stained for NK cells
(CD3⁻CD14⁻CD56⁺) and with the two anti-CD16 clones MEM154 and LNK16, acquired on a
CytoFLEX LX and analysed in FlowJo 10.8.1. The panel and gating are described in the
[paper](https://doi.org/10.3390/cells14010032).

**Export.** In a FlowJo layout, place each sample's MEM154 vs LNK16 density plot of NK
cells on its own page, without axes, with the sample's .fcs file name as the only text on
the page. Export the layout as PDF, one file per group (e.g. `H-ML.pdf`, `P-ML.pdf`).

**Extract.** `preprocess.py` writes one image per page, named after the sample and its
reference genotype (from a CSV with the columns `group`, `donor`, `genotype`):

```bash
python -m modules.preprocess --pdf H-ML.pdf --genotypes fcg.csv --out raw/H-ML
python -m modules.preprocess --pdf P-ML.pdf --genotypes fcg.csv --out raw/P-ML
```

Pages without a reference genotype, or without a plot, are listed and skipped. These
files carry the trial's sample codes, so `raw/` is never committed. For the published
data, this step reproduces all 87 images byte for byte from the original exports.

### 2. Choose one measurement per subject and build the dataset

Patients gave blood at several therapy cycles (C1 = before therapy, then C2, C5, C6).
**For each subject, the measurement with the best raw-data quality was chosen, judged
during acquisition, before any classification was run.** The choice depends only on the
raw data, never on how well a sample is classified, so it cannot inflate the results.

The choice goes into a selection table, one row per subject (`original_file` = an image
from step 1). `build_dataset.py` draws a random pseudonym for each subject (e.g. `P137`),
drops the sample codes and dates, draws a test split stratified by genotype (20 %,
rounded up) and writes `data/fcg-ff-vf-vv.zip` and `data/metadata.csv`:

```bash
python -m modules.build_dataset --selection selection.csv --raw raw/H-ML raw/P-ML \
    --key ~/private/dataset-key.csv
```

The key (pseudonym ↔ sample code) goes to a private location. It has the selection
table's columns, so passing it back as `--selection` rebuilds the same archive byte for
byte. The published split was made once, by subject, before any training: 69 subjects
for training and 18 (7 FF, 7 VF, 4 VV) for testing.

### 3. Look at the data

```python
from modules import data_setup
samples = data_setup.load_samples()          # extracts the archive on first use
print(len(samples), samples[0])
```

The figure at the top and the [notebook](notebooks/flowfcg-colab.ipynb) show examples of
each genotype. The main NK population lies flat in FF plots, tilts upwards in VF plots and rises most steeply in VV
plots. VF and VV look most alike, and that is where the model's few errors fall.

### 4. Train

```bash
python -m modules.train                      # FcgCnn, about 10 s on a laptop CPU
python -m modules.train --model tinyvgg      # the comparison model
```

FcgCnn has two blocks of 3 × 3 convolution (10 filters), ReLU and 2 × 2 max pooling, then a
128-unit dense layer and three outputs: 252,585 parameters. The images are resized to
64 × 64 px. Training uses cross-entropy loss and Adam (learning rate 0.001) for 30 epochs
with batches of 3 images. These settings are those of the deployed model. They are fixed,
with no early stopping and no tuning on held-out data. With `--seed 42` (the default) on a
CPU, a run is repeatable to the last bit.

The script then evaluates the model **once** on the 18 test subjects and writes
`results/test-metrics-fcgcnn.json` and the per-subject probabilities.

### 5. Evaluate with cross-validation

```bash
python -m modules.cross_validate                     # FcgCnn, 5 folds x 10 repeats, ~5 min
python -m modules.cross_validate --model tinyvgg     # the comparison model, ~6 min
```

The 87 subjects are split into 5 folds, stratified by genotype and grouped by subject,
so no subject is ever in training and testing at once. Each fold is predicted by a model
trained on the other four, with exactly the settings of step 4. Ten repeats with
different fold assignments show how much the estimate depends on the split. The first
repeat predicts each subject exactly once, so its accuracy gets an exact (Clopper–Pearson)
confidence interval.

### 6. Predict new images

```bash
python -m modules.predict space/examples/*.jpg
python -m modules.predict --weights models/model-fcgcnn.pth my-plot.png
```

New plots must be exported exactly as in step 1 (same plot, gating, axis ranges and colour
scale). The model has only seen plots from one laboratory and one cytometer.

### 7. Deploy to Hugging Face

`space/` is the complete Space: `app.py` (Gradio), `model_builder.py` (a copy of
`modules/model_builder.py`, kept identical by a test), the weights, the 18 test images as
examples and `requirements.txt` (CPU-only PyTorch).

```bash
pip install gradio==5.47.2 && python space/app.py      # try it at http://127.0.0.1:7860
hf auth login                                          # once; pip install huggingface_hub
hf upload stefankolling/flowfcg space . --repo-type space \
    --exclude "__pycache__/*" --delete "*" --commit-message "Update the app"
```

`--delete "*"` removes files from the Space that are no longer in `space/`.

### 8. Look inside the model

[The CNN explainer](https://stefankolling.github.io/flowfcg/) (in `docs/`, served by
GitHub Pages) runs the deployed model in the browser, in plain JavaScript (`docs/nn.js`),
and shows every feature map and the arithmetic behind it. After retraining, rebuild its
data and the README figure, then try it locally:

```bash
python docs/build.py
python -m http.server -d docs 8000             # http://127.0.0.1:8000
```

`tests/test_explainer.py` (needs Node.js) checks the JavaScript against PyTorch and Pillow.

## How the model decides

The explainer has two probes of the deployed model:

- **Occlusion.** Blanking one 8 × 8 patch of the plot at a time (white, as if no cells were
  there) shows what the model relies on. For every test plot, the patch that changes its
  output most lies on the right, where LNK16 binds most, and it sits lowest in FF plots,
  higher in VF and highest in VV. The model reads how high MEM154 binding reaches on the
  cells with the most CD16, which is what the assay was designed to show.
- **Rotation.** Tilting a plot 20° steeper turns most FF calls into VF and most VF calls
  into VV; tilting it flatter does the reverse. For all 18 test plots, the call only ever
  moves towards more V alleles as the plot gets steeper.

Grad-CAM, the usual heat map, does not work for this model: it shows only evidence that is
present, and the model calls VF where the evidence for FF and VV is missing, so for every
VF test plot Grad-CAM comes out empty. Both probes describe the model, not the biology,
and a rotated plot is not a measurement.

## Where the deployed model comes from

The Space serves exactly the weights that `python -m modules.train` produces with the
defaults of step 4 (seed 42, CPU). On the same platform and package versions (here macOS
on Apple silicon, with `requirements.txt`), retraining reproduces them bit for bit:

```bash
python -m modules.train
python -c "import torch; a = torch.load('models/model-fcgcnn.pth'); b = torch.load('space/model-fcgcnn.pth'); print(all(torch.equal(a[k], b[k]) for k in a))"
```

On other hardware the last digits can differ, while the predictions should not.

Until December 2026 the Space served the first version, trained in Colab in September
2025 with the code that became `modules/`, the same settings and the same 69 training
subjects. That run left no complete record, so before replacing it we checked that its
test split had really been held out. Its loss on the 18 test images was about 180 times
its loss on the 69 training images, and its four least confident predictions were all
test images (1 in 700 by chance if the test images had been trained on). This fits a
model that never saw them. It also classified all 18 test subjects correctly.

One caveat applies to both versions: the image size of 64 px was chosen in earlier Keras experiments that
reported accuracy on the test split while training. All four sizes tried (48, 64, 96 and
128 px) reached 100 % there. 64 px was taken as the smallest size that converged about as
fast as any (7.6 epochs on average, against 7.5 for 96 px), so the test split had little
influence on the choice. The cross-validation in step 5, with all settings fixed
in advance, is free of this caveat.

## Limitations

- **Small and from one laboratory.** 87 subjects (39 healthy donors, 48 patients),
  measured with one panel on one cytometer (see `data/README.md` for who is included). The model has not been tested on data from
  other sites, instruments or staining protocols.
- **Export-dependent.** The model sees an image, not the cytometry data. Other axis
  ranges, colour scales, gates or resolutions change the image, and predictions on such
  plots mean nothing.
- **Best time point only.** Each subject contributes the measurement with the best
  raw-data quality. Accuracy on poorer measurements is unknown.
- **A small test split.** 18/18 still allows a true accuracy as low as 81.5 %. The
  cross-validated estimate is more precise but uses the same 87 subjects.
- **Research use only.** FlowFcg is not a diagnostic test; PCR remains the reference.

## Credits

- The structure of `modules/` and parts of its code are adapted from Daniel Bourke's
  [Zero to Mastery: Learn PyTorch for Deep Learning](https://github.com/mrdbourke/pytorch-deep-learning)
  (MIT licence).
- The FcgCnn architecture follows the CNN taught in *Deep Learning A–Z* by Kirill
  Eremenko and Hadelin de Ponteves (SuperDataScience).
- TinyVGG is the architecture of [CNN Explainer](https://poloclub.github.io/cnn-explainer/)
  (Wang et al., 2020), whose idea of showing every activation and the arithmetic behind it
  the explainer in `docs/` borrows; none of its code or design is used.
- Occlusion: Zeiler and Fergus, ECCV 2014. Grad-CAM: Selvaraju et al., ICCV 2017.

Details and licence texts: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Licence and citation

The code is under the [MIT licence](LICENSE). The data are not; see
[data/README.md](data/README.md). If you use FlowFcg or its data, please cite:

> Schiele P, Kolling S, et al. Flow Cytometric Assessment of FcγRIIIa-V158F Polymorphisms
> and NK Cell Mediated ADCC Revealed Reduced NK Cell Functionality in Colorectal Cancer
> Patients. *Cells* 2025; 14(1): 32. https://doi.org/10.3390/cells14010032
