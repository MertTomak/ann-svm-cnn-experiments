# Front matter: title, how to run, table of contents.

# %% [markdown]
# # COE305 Machine Learning — Practical Project II
# **Fall 2026–2027** · Mert Tomak · Artificial Neural Networks, Support Vector Machines and Convolutional Neural Networks
#
# **Datasets.** Dry Bean (7 classes) and Concrete Compressive Strength (regression) for Task 1 (ANN), Ionosphere (2 classes) for Task 2 (SVM), and a 10,000-image sample of MNIST (10 classes) for Task 3 (CNN).
#
# Our goal is sound experiments and clear interpretation, not the highest accuracy. Every model is fitted on the training split, compared on the validation split and evaluated once on the test split. Settings that worked worse are reported as openly as the ones that worked well.

# %% [markdown]
# > **How to run this notebook**
# >
# > - **Libraries.** Python 3.11 with TensorFlow 2.21.0 (Keras 3.15.1), scikit-learn 1.9.1, NumPy 2.4.6, pandas 3.1.1 and Matplotlib 3.11.2, plus Jupyter. They can be installed with `pip install tensorflow==2.21.0 keras==3.15.1 scikit-learn==1.9.1 numpy==2.4.6 pandas==3.1.1 matplotlib==3.11.2 jupyter`. Other recent versions will probably work, but the numbers in the report were produced with these (the versions actually used are printed at the end of Section 0). TensorFlow runs on the CPU only.
# > - **Run** with *Kernel → Restart & Run All*. The notebook needs no other file.
# > - **Data.** The three UCI datasets are stored inside the notebook (compressed text in the second Setup cell, checked with SHA-256), so they need no files and no internet. MNIST (about 11 MB) is downloaded automatically from the link in the project document into `data/mnist.npz` and checked with SHA-256; later runs reuse that file. The first run therefore needs an internet connection.
# > - **Folders.** The notebook creates three folders next to itself: `data/` (the MNIST download), `tables/` (every result table as CSV) and `figures/` (every figure as PNG). The report is built from these files.
# > - **Reproducibility.** All random seeds are 42 and TensorFlow uses deterministic operations, so a rerun gives the same numbers. Only the measured training times change slightly from run to run.
# > - **Run time** on our machine (MacBook Air, Apple M5, CPU only): Setup and Data overview take a few seconds; Task 1 (12 networks) takes about 1.5 minutes, Task 2 (SVMs) about 15 seconds and Task 3 (CNNs and the classifiers on their features) about 5 minutes. The whole notebook runs in about 400 seconds (6–7 minutes).

# %% [markdown]
# ## Table of contents
# 0. [Setup](#setup)
# 1. [Data overview](#data-overview)
# 2. [Task 1: Artificial Neural Networks (ANN)](#task1)
# 3. [Task 2: Support Vector Machines (SVM)](#task2)
# 4. [Task 3: Convolutional Neural Networks (CNN)](#task3)
# 5. [Conclusions](#conclusions)
