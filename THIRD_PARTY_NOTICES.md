# Third-party notices and credits

FlowFcg's own code is under the MIT licence in `LICENSE`. That licence does not cover the
data in `data/` and `space/examples/` (see `data/README.md`), nor the parts below, which
remain under their authors' licences.

## Zero to Mastery: Learn PyTorch for Deep Learning (Daniel Bourke)

The structure of the `modules/` package and parts of its code are adapted from the
`going_modular` scripts and the deployment chapter of Daniel Bourke's course
"Zero to Mastery: Learn PyTorch for Deep Learning"
(https://github.com/mrdbourke/pytorch-deep-learning, https://www.learnpytorch.io).

Adapted parts:

- `modules/engine.py`: the `train_step` / `eval_step` / `train` loop (changed: metrics are
  averaged per sample, and the training loop no longer evaluates on test data)
- `modules/model_builder.py`: the `TinyVGG` model
- `modules/utils.py`: `save_model`
- `modules/data_setup.py`: the dataloader helpers (rewritten around a metadata table)
- `space/app.py`: the Gradio demo layout

That code is used under the following licence:

```
MIT License

Copyright (c) 2021 Daniel Bourke

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Deep Learning A-Z (Kirill Eremenko and Hadelin de Ponteves, SuperDataScience)

The architecture of `FcgCnn` in `modules/model_builder.py` (two convolution and
max-pooling blocks followed by a 128-unit dense layer) follows the convolutional neural
network taught in the Udemy course "Deep Learning A-Z" by Kirill Eremenko and Hadelin de
Ponteves (SuperDataScience). The course builds it in Keras; FlowFcg reimplements it in
PyTorch, with 10 filters per layer and three output classes. No course code is included.

## CNN Explainer

The `TinyVGG` architecture comes from CNN Explainer: Z. J. Wang, R. Turko, O. Shaikh,
H. Park, N. Das, F. Hohman, M. Kahng and D. H. Chau, "CNN Explainer: Learning
Convolutional Neural Networks with Interactive Visualization", IEEE Transactions on
Visualization and Computer Graphics, 2020 (https://poloclub.github.io/cnn-explainer/).
The explainer page in `docs/` takes CNN Explainer's idea of showing every activation and
the arithmetic behind it. Its code and design are new; none of CNN Explainer's code,
graphics or text is used.

## IBM Plex

The explainer page loads the IBM Plex Sans and IBM Plex Mono typefaces from Google Fonts
(SIL Open Font License 1.1). They are not part of this repository.
