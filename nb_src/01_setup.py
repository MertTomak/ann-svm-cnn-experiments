# Section 0: setup (imports, seeds, embedded data, helper functions, environment).

# %% [markdown]
# <a id="setup"></a>
# ## 0. Setup
#
# This section loads the libraries, fixes the random seeds and defines the helper functions that every task uses. The following rules hold for the whole notebook:
#
# - **One fixed split per dataset:** 60% training, 20% validation, 20% test (seed 42, stratified by class for classification). The same rows are used for every comparison on a dataset. No cross-validation is used anywhere.
# - **Train, select, evaluate:** models and every learned preprocessing step (scaling, feature selection, PCA) are fitted on the training split only. Models and settings are chosen on the validation split. The test split is used once, for the final evaluation.
# - **Neural networks:** Adam with an initial learning rate of 0.001; `ReduceLROnPlateau` watches the validation loss and halves the learning rate after 5 epochs without improvement (minimum 1e-6); early stopping watches the validation loss, stops after 15 epochs without improvement and restores the weights of the best epoch. Both callbacks use the same definition of "improvement": the validation loss must fall by more than 0.0001 (`min_delta`, the default of `ReduceLROnPlateau`). Because early stopping waits three times as long as the scheduler, the learning rate is halved twice before training stops. Batch size and maximum number of epochs are fixed within each task: 32 and 300 in Task 1, 64 and 300 in Task 3.
# - **Seeds:** 42 for Python, NumPy, TensorFlow and scikit-learn. The seed is set again right before each network is built, so every network starts from the same random state, whatever ran before it.

# %%
# ---- Imports, seeds, output folders and plot style ----
import os

os.environ["PYTHONHASHSEED"] = "42"
# Hide TensorFlow's C++ log lines. With deterministic ops TensorFlow 2.21 prints a harmless
# "NodeDef mentions attribute use_unbounded_threadpool" line; real errors still raise Python exceptions.
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import base64
import hashlib
import io
import platform
import random
import subprocess
import time
import urllib.request
import zlib
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import tensorflow as tf
import keras
from IPython.display import display
from sklearn.metrics import (accuracy_score, confusion_matrix, mean_absolute_error, mean_squared_error,
                             precision_recall_fscore_support, r2_score)
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
keras.utils.set_random_seed(RANDOM_STATE)       # Python, NumPy and TensorFlow seeds
tf.config.experimental.enable_op_determinism()  # identical results on every run
tf.config.set_visible_devices([], "GPU")        # CPU only
tf.get_logger().setLevel("ERROR")                # hide TensorFlow's Python warnings (e.g. retracing notes)

# Fixed neural-network settings (identical within each task)
ANN_BATCH_SIZE, ANN_MAX_EPOCHS = 32, 300
CNN_BATCH_SIZE, CNN_MAX_EPOCHS = 64, 300

PROJECT_ROOT = Path(".")
DATA_DIR = PROJECT_ROOT / "data"
TABLES_DIR = PROJECT_ROOT / "tables"
FIGURES_DIR = PROJECT_ROOT / "figures"
for folder in (DATA_DIR, TABLES_DIR, FIGURES_DIR):
    folder.mkdir(exist_ok=True)

%config InlineBackend.figure_format = "png"
plt.rcParams.update({
    "figure.dpi": 80,          # small inline images keep the notebook small
    "savefig.dpi": 150,        # sharper PNG files for the report
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})
pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 160)
print("Setup done. TensorFlow devices:", [d.device_type for d in tf.config.get_visible_devices()])

# %%
# @@EMBEDDED_DATA@@

# %% [markdown]
# The next cell holds the helper functions:
#
# - **Data:** `load_dry_bean`, `load_concrete`, `load_ionosphere`, `load_mnist_sample` and `split_60_20_20`, which creates the one fixed split of a dataset as three arrays of row numbers.
# - **Evaluation and output:** `classification_metrics` (accuracy, macro precision/recall/F1), `regression_metrics` (MAE, RMSE, R²), `save_table` (CSV in `tables/`), `save_figure` (PNG in `figures/`), `plot_confusion_matrix` and `plot_history` (loss, accuracy and learning-rate curves).
# - **Neural networks:** `train_network` builds, compiles and trains one network with the fixed rules above, records the learning rate of every epoch and measures the training time.

# %%
# ---- Data loading and the one fixed 60/20/20 split ----
MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
MNIST_SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
MNIST_PATH = DATA_DIR / "mnist.npz"


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_dry_bean():
    """Dry Bean: X (16 shape features), y (0-6) and the class names in label order."""
    df = pd.read_csv(io.BytesIO(embedded_csv_bytes("dry_bean")))
    class_names = sorted(df["Class"].unique())
    X = df.drop(columns="Class")
    y = df["Class"].map({name: i for i, name in enumerate(class_names)}).astype(int).rename("class")
    assert X.shape == (13611, 16), X.shape
    return X, y, class_names


def load_concrete():
    """Concrete: X (7 ingredient amounts and the age in days), y (compressive strength in MPa)."""
    df = pd.read_csv(io.BytesIO(embedded_csv_bytes("concrete")))
    target = "Concrete compressive strength"
    X = df.drop(columns=target)
    y = df[target].astype(float).rename("strength_MPa")
    assert X.shape == (1030, 8), X.shape
    return X, y


def load_ionosphere():
    """Ionosphere: X (all 34 attributes, the constant one included), y (0 = bad, 1 = good)."""
    df = pd.read_csv(io.BytesIO(embedded_csv_bytes("ionosphere")))
    X = df.drop(columns="Class")
    y = df["Class"].map({"b": 0, "g": 1}).astype(int).rename("class")
    assert X.shape == (351, 34), X.shape
    return X, y, ["bad (b)", "good (g)"]


def load_mnist_sample(n_per_class=1000):
    """1,000 images per digit from the ORIGINAL MNIST TRAINING SET (seed 42). The original test set is not used."""
    if not MNIST_PATH.exists():
        print(f"Downloading MNIST from {MNIST_URL} ...")
        part = MNIST_PATH.with_suffix(".part")
        urllib.request.urlretrieve(MNIST_URL, part)
        part.rename(MNIST_PATH)
    digest = file_sha256(MNIST_PATH)
    if digest != MNIST_SHA256:
        raise ValueError(f"{MNIST_PATH} has SHA-256 {digest}, expected {MNIST_SHA256}. Delete the file and run again.")
    with np.load(MNIST_PATH, allow_pickle=False) as f:
        images, labels = f["x_train"], f["y_train"].astype(int)
    rng = np.random.default_rng(RANDOM_STATE)
    index = np.concatenate([rng.choice(np.flatnonzero(labels == digit), size=n_per_class, replace=False)
                            for digit in range(10)])
    return images[index], labels[index], index


def split_60_20_20(y, stratify):
    """The ONE fixed split of a dataset, as row numbers: 60% train, 20% validation, 20% test.

    Step 1 sets 20% of all rows aside as the test set. Step 2 takes 25% of the remaining 80%
    (= 20% of all rows) as the validation set. Both steps use seed 42 and, for classification,
    keep the class proportions (stratify).
    """
    y = np.asarray(y)
    rows = np.arange(len(y))
    rest, test = train_test_split(rows, test_size=0.20, random_state=RANDOM_STATE,
                                  stratify=y if stratify else None)
    train, val = train_test_split(rest, test_size=0.25, random_state=RANDOM_STATE,
                                  stratify=y[rest] if stratify else None)
    return {"train": train, "val": val, "test": test}


def take(data, rows):
    """Select rows by position from a DataFrame, a Series or a NumPy array."""
    return data.iloc[rows] if hasattr(data, "iloc") else data[rows]


# ---- Metrics, tables and figures ----
def classification_metrics(y_true, y_pred):
    """Accuracy and macro-averaged precision, recall and F1 (every class counts equally)."""
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred), "precision_macro": p, "recall_macro": r, "f1_macro": f1}


def regression_metrics(y_true, y_pred):
    """MAE and RMSE (in the unit of the target) and R²."""
    return {"MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "R2": r2_score(y_true, y_pred)}


def save_table(df, name, index=False, show=True, decimals=4):
    """Save a table to tables/<name>.csv (full precision) and show it rounded."""
    df.to_csv(TABLES_DIR / f"{name}.csv", index=index)
    if show:
        display(df.round(decimals))
    return df


def save_figure(fig, name):
    """Save a figure to figures/<name>.png and show it."""
    fig.savefig(FIGURES_DIR / f"{name}.png", bbox_inches="tight")
    plt.show()


def plot_confusion_matrix(y_true, y_pred, class_names, ax, title=""):
    """Draw a confusion matrix with counts (rows = true class, columns = predicted class)."""
    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    ax.imshow(cm, cmap="Blues")
    threshold = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > threshold else "black")
    ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title)
    ax.grid(False)
    return cm


def plot_history(hist, title, axes=None):
    """Training/validation loss, accuracy (if recorded) and learning rate per epoch for one network."""
    has_accuracy = "accuracy" in hist
    n_panels = 3 if has_accuracy else 2
    if axes is None:
        fig, axes = plt.subplots(1, n_panels, figsize=(4.3 * n_panels, 3.2))
    fig = axes[0].figure
    best = best_epoch_of(hist["val_loss"])
    panels = [("loss", "Loss")] + ([("accuracy", "Accuracy")] if has_accuracy else [])
    for ax, (key, label) in zip(axes, panels):
        ax.plot(hist.index, hist[key], label="training")
        ax.plot(hist.index, hist[f"val_{key}"], label="validation")
        ax.axvline(best, color="grey", linestyle="--", linewidth=1, label=f"best epoch ({best})")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.legend()
    axes[-1].step(hist.index, hist["lr"], where="post", color="tab:green")
    axes[-1].set_yscale("log")
    axes[-1].set_xlabel("Epoch")
    axes[-1].set_ylabel("Learning rate")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


# ---- Neural-network training with the fixed rules ----
# One threshold for "improvement" in both callbacks: the validation loss must fall by more than
# 0.0001. This is the default of ReduceLROnPlateau; early stopping uses the same value.
MIN_DELTA = 1e-4


def best_epoch_of(val_loss, min_delta=MIN_DELTA):
    """The epoch whose weights early stopping restores: the last epoch that improved by more than min_delta."""
    best, best_epoch = np.inf, None
    for epoch, value in zip(val_loss.index, val_loss.to_numpy()):
        if value < best - min_delta:
            best, best_epoch = value, int(epoch)
    return best_epoch


class LearningRateLogger(keras.callbacks.Callback):
    """Stores the learning rate that is used in each epoch."""

    def on_train_begin(self, logs=None):
        self.rates = []

    def on_epoch_begin(self, epoch, logs=None):
        self.rates.append(float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate)))


def count_trainable_params(model):
    return int(sum(np.prod(w.shape) for w in model.trainable_weights))


def train_network(build_model, X_train, y_train, X_val, y_val, *, loss, batch_size, max_epochs, metrics=()):
    """Build, compile and train one network: Adam (0.001), ReduceLROnPlateau and early stopping on val_loss.

    Returns the trained model (with the weights of the best epoch), the per-epoch history
    (losses, metrics, learning rate) and a dict with the run summary.
    """
    keras.utils.set_random_seed(RANDOM_STATE)  # same starting point for every network
    model = build_model()
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss=loss, metrics=list(metrics))
    lr_logger = LearningRateLogger()
    callbacks = [
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6,
                                          min_delta=MIN_DELTA),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, min_delta=MIN_DELTA,
                                      restore_best_weights=True),
        lr_logger,
    ]
    start = time.perf_counter()
    history = model.fit(X_train, y_train, validation_data=(X_val, y_val), batch_size=batch_size,
                        epochs=max_epochs, shuffle=True, callbacks=callbacks, verbose=0)
    train_time = time.perf_counter() - start
    hist = pd.DataFrame(history.history).drop(columns=["learning_rate"], errors="ignore")
    hist["lr"] = lr_logger.rates[: len(hist)]
    hist.index = pd.RangeIndex(1, len(hist) + 1, name="epoch")
    rates = hist["lr"].to_numpy()
    best_epoch = best_epoch_of(hist["val_loss"])
    # Check that the restored weights really are those of best_epoch (same validation loss).
    restored = model.evaluate(X_val, y_val, batch_size=batch_size, verbose=0)
    restored = float(restored[0] if isinstance(restored, list) else restored)
    info = {
        "epochs_run": len(hist),
        "stopped_early": len(hist) < max_epochs,
        "best_epoch": best_epoch,
        "best_val_loss": float(hist["val_loss"][best_epoch]),
        "restored_val_loss": restored,
        "lr_drops": int((np.diff(rates) < 0).sum()),
        "final_lr": float(rates[-1]),
        "train_time_s": train_time,
        "time_per_epoch_s": train_time / len(hist),
        "trainable_params": count_trainable_params(model),
    }
    return model, hist, info

# %%
# ---- The computing environment (reported in the report) ----
def cpu_name():
    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return platform.processor() or platform.machine()


ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3
environment = pd.DataFrame({
    "Item": ["Python", "TensorFlow", "Keras", "scikit-learn", "NumPy", "pandas", "Matplotlib",
             "Operating system", "CPU", "CPU cores", "RAM", "TensorFlow devices"],
    "Value": [platform.python_version(), tf.__version__, keras.__version__, sklearn.__version__,
              np.__version__, pd.__version__, matplotlib.__version__,
              f"macOS {platform.mac_ver()[0]} ({platform.machine()})" if platform.mac_ver()[0] else platform.platform(),
              cpu_name(), os.cpu_count(), f"{ram_gb:.0f} GB",
              ", ".join(d.device_type for d in tf.config.get_visible_devices())],
})
save_table(environment, "environment");
