# ANN, SVM and CNN experiments

Controlled machine-learning experiments on four datasets: 29 experiments with fully connected networks, support vector machines and convolutional networks. The goal is sound experiments and honest interpretation, not the highest possible accuracy. Settings that worked worse are reported as openly as the ones that worked well.

Individual course project for COE305 Machine Learning (Fall 2026–2027).

**[Report (PDF, 16 pages)](COE305_Project2_Report.pdf)** · **[Notebook with all outputs](COE305_Project2.ipynb)**

![How the kernel, C and γ change an SVM's decision boundary](figures/task2_boundaries_2d.png)

## Final results (test split, used once)

| Task | Dataset | Final model (chosen on validation) | Test result |
|---|---|---|---|
| ANN classification | Dry Bean (7 classes, 13,611 beans) | 64-64 ReLU network with dropout 0.3 | accuracy 0.923, macro-F1 0.935 |
| ANN regression | Concrete Compressive Strength (1,030 mixtures) | 64-64 ReLU network | RMSE 5.40 MPa, MAE 3.70 MPa, R² 0.887 |
| SVM | Ionosphere (2 classes, 351 radar returns) | RBF kernel, C = 1, γ = scale, all 33 features | accuracy 0.958, macro-F1 0.953 |
| CNN | MNIST sample (10,000 images, 1,000 per digit) | features of a 3-block CNN + RBF SVM | accuracy 0.977, macro-F1 0.977 |

## What the experiments show

- **On Dry Bean the network design hardly matters.** All six networks tie on validation (macro-F1 0.946 to 0.949). The remaining errors are beans that look alike, so the limit lies in the data.
- **Sigmoid suffers from vanishing gradients.** At the first training step its first-layer gradient is about 7.5 times smaller than with ReLU, and it underfits the regression task.
- **Dropout helps only against overfitting.** It is neutral on Dry Bean and makes the small Concrete dataset underfit.
- **The RBF kernel is clearly the best on Ionosphere** (3 validation errors out of 70, against 9 to 20 for the other kernels). A very large γ memorises the training data and then calls every validation sample the same class.
- **Feature selection and PCA do not beat all 33 features** on Ionosphere; removing features mostly removes signal.
- **Depth beats width in the CNNs.** A third convolution block halves the validation errors (131 → 67), while doubling the filters helps much less. The likely reason is the receptive field: only the deeper network sees digit-sized patterns.
- **Learned features can be reused.** An RBF SVM trained on the frozen 64-number CNN features beats the CNN's own dense head (49 against 67 validation errors).

## Method

- **One fixed 60/20/20 split per dataset** (seed 42, stratified for classification). Models learn on the training split, are chosen on the validation split, and the test split is used once. No cross-validation.
- **No data leakage:** scaling, feature selection and PCA are fitted on the training split only.
- **Neural networks:** Adam (learning rate 0.001), ReduceLROnPlateau (factor 0.5, patience 5) and early stopping (patience 15, best weights restored), with the same improvement threshold in both callbacks.
- **Ties are decided honestly:** a bootstrap of the validation predictions (1,000 resamples, no retraining) shows whether a difference is larger than chance; among tied models the simpler one wins.
- **Reproducible:** fixed seeds and deterministic TensorFlow operations on the CPU. A rerun reproduces every table exactly; only measured training times change slightly.
- **Every number in the report is read from the CSV files** in `tables/`, which the notebook writes.

## Repository layout

```
COE305_Project2.ipynb        notebook with all outputs (generated from nb_src/)
COE305_Project2_Report.pdf   report (generated from tables/ and figures/)
nb_src/                      notebook source, one file per section (percent format)
tools/build_notebook.py      builds the notebook from nb_src/ and runs it top to bottom
tools/build_report.py        builds the PDF report with ReportLab
tables/                      every result table as CSV (written by the notebook)
figures/                     every figure as PNG (written by the notebook)
submission/                  the two submitted files (student number removed in this public copy)
requirements.txt             pinned library versions
```

## How to run

Python 3.11 is required. Install the pinned libraries:

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

**Run the notebook.** Open `COE305_Project2.ipynb` and choose *Kernel → Restart & Run All*. The three UCI datasets are embedded in the notebook, and MNIST (about 11 MB) is downloaded automatically on the first run, so an internet connection is needed once. The whole notebook runs in about 400 seconds on an Apple M5 CPU. It writes `data/`, `tables/` and `figures/` next to itself.

**Rebuild from source** (optional). This rebuilds the notebook from `nb_src/`, runs it, and then rebuilds the report from the new tables and figures. Missing UCI files are downloaded and checked with SHA-256.

```bash
.venv/bin/python tools/build_notebook.py
.venv/bin/python tools/build_report.py
```

## Data

- [Dry Bean](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset), [Concrete Compressive Strength](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength) and [Ionosphere](https://archive.ics.uci.edu/dataset/52/ionosphere) from the UCI Machine Learning Repository.
- MNIST from the Keras download link (`mnist.npz`); a 10,000-image sample of the original training set is used.
