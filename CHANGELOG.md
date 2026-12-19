# Changelog

## 2026-12: CNN explainer

- `docs/` holds a page in the spirit of CNN Explainer that runs the deployed model in the
  browser, in plain JavaScript (`docs/nn.js`): every feature map, the arithmetic of each
  convolution, ReLU, max-pool, dense and softmax step, occlusion maps, a rotation probe and
  uploads. It matches PyTorch to within 10⁻⁶ on the test plots and resizes images exactly
  as Pillow does; `tests/test_explainer.py` checks both.
- The README shows four typical plots per genotype and a section on how the model decides.
- The explainer is served by GitHub Pages, and the Space links to it.

## 2026-12: quality pass

**Data**

- The archive is pseudonymised. Trial sample codes, measurement dates and the study and
  panel tags are gone from all file names, and each subject has a random pseudonym. The
  history of the repository was rewritten, so the original archive is no longer in it.
- The archive holds each of the 87 images once, plus `data/metadata.csv`. The old archive
  had 309 files in four overlapping folders. `all_data_various_timepoints/` was a
  byte-identical copy of `all_data_best_timepoint/`, not other time points, and
  `best_timepoint/` repeated the patient images.
- The images are JPEG files and now carry the `.jpg` extension; before, they were named `.png`.

**Pipeline**

- New `preprocess.py` and `build_dataset.py`. The steps from the FlowJo export to the
  published archive are now scripts. They reproduce the archive byte for byte. They
  replace the Colab notebook FcgImagePreprocessing, which:
  - read the genotype from a fixed column position instead of by name;
  - saved samples without a genotype with the label "NA";
  - wrote JPEG data into `.png` files;
  - in its four-plot branch, pasted plots 0, 1, 1, 0 instead of 0, 1, 2, 3. That branch
    did not feed the dataset.
- `train.py` works again. It called a function that no longer existed
  (`data_setup.create_dataloaders`) and trained TinyVGG instead of the deployed FcgCnn.
- The training loop no longer evaluates on the test split every epoch, and the test split
  is used exactly once, after training.
- Loss and accuracy are averaged per sample. Before, they were averaged per batch, and
  with batches of 3 the last, smaller batch counted too much.
- New `cross_validate.py`: repeated, patient-level, stratified 5-fold cross-validation
  with exact confidence intervals.
- New `predict.py` for the command line.
- Runs are seeded and repeatable: same weights, to the last bit, on the same machine.
- `model_builder.py`:
  - computes the size of the dense layer instead of using `LazyLinear`;
  - drops the unused `PretrainedCNN` class, which was not an `nn.Module` and crashed on
    an unknown model name;
  - replaces copy-pasted docstrings and tab indentation;
  - keeps the deployed weights loadable unchanged.
- `data_setup.py`:
  - reads the archive from the repository, where before it downloaded it again on every
    run;
  - checks the metadata, and refuses a subject that appears in both splits.

**Space**

- `app.py`:
  - converts uploads to RGB, so RGBA PNGs no longer crash it;
  - reports an unreadable file as an error message instead of a `NameError`;
  - says "genotypes", where it said "phenotypes";
  - links to this repository.
- The examples carry the dataset's pseudonyms.
- The Space serves the weights of `python -m modules.train` (seed 42), which the
  repository reproduces bit for bit; before, it served weights from a Colab run. Both
  classify all 18 test subjects correctly.

**Evaluation**

- Both models, FcgCnn and the comparison model TinyVGG, are evaluated once on the test
  split and by repeated cross-validation on identical folds (README, "FcgCnn vs TinyVGG").

**Repository**

- Added `LICENSE` (MIT, for the code), `THIRD_PARTY_NOTICES.md` (the licence and
  credits for the Zero to Mastery course, Deep Learning A-Z and CNN Explainer),
  `requirements.txt`, tests, a Colab notebook, `data/README.md` and this walkthrough.
- The pipeline is PyTorch only. The earlier Keras notebooks are not part of the repository.

## 2025-09: first version

The CNN was trained in Google Colab and deployed as a Hugging Face Space.
