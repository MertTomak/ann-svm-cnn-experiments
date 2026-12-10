# Section 1: data overview (sizes, classes, data quality, feature scales, the fixed splits).

# %% [markdown]
# <a id="data-overview"></a>
# ## 1. Data overview
#
# We load the four datasets, check their size, classes and data quality, and create the one fixed 60/20/20 split of each. Every later experiment on a dataset uses exactly these rows (the `SPLITS` dictionary below).

# %%
# ---- Load the four datasets and create the ONE fixed split of each ----
X_bean, y_bean, BEAN_CLASSES = load_dry_bean()
X_conc, y_conc = load_concrete()
X_iono, y_iono, IONO_CLASSES = load_ionosphere()
X_mnist, y_mnist, MNIST_SOURCE_INDEX = load_mnist_sample()
MNIST_CLASSES = [str(d) for d in range(10)]

SPLITS = {
    "Dry Bean": split_60_20_20(y_bean, stratify=True),
    "Concrete": split_60_20_20(y_conc, stratify=False),
    "Ionosphere": split_60_20_20(y_iono, stratify=True),
    "MNIST": split_60_20_20(y_mnist, stratify=True),
}
print("Dry Bean classes (label order):", BEAN_CLASSES)
print("Ionosphere classes (label order):", IONO_CLASSES)
print(f"MNIST: {len(X_mnist)} images of shape {X_mnist.shape[1:]}, pixel values {X_mnist.min()}-{X_mnist.max()}, "
      f"taken from {len(np.unique(MNIST_SOURCE_INDEX))} different rows of the original training set")

# %% [markdown]
# ### 1.1 Size and data quality

# %%
def dataset_row(name, task, X, y, target, classification):
    X = pd.DataFrame(X)
    n_unique = X.nunique()
    constant = list(n_unique[n_unique <= 1].index)
    y = pd.Series(np.asarray(y))
    row = {
        "Dataset": name,
        "Task": task,
        "Rows": len(X),
        "Features": X.shape[1],
        "Target": target,
        "Missing values": int(X.isna().sum().sum() + y.isna().sum()),
        "Constant features": len(constant),
        "Duplicate rows": int(X.assign(_target=y.to_numpy()).duplicated().sum()),
        "Majority-class accuracy": round(y.value_counts(normalize=True).max(), 4) if classification else "–",
    }
    return row, constant


rows, constant_features = [], {}
for args in [
    ("Dry Bean", "ANN classification", X_bean, y_bean, "7 bean varieties", True),
    ("Concrete", "ANN regression", X_conc, y_conc, "compressive strength (MPa)", False),
    ("Ionosphere", "SVM classification", X_iono, y_iono, "good / bad radar return", True),
    ("MNIST (sample)", "CNN classification", X_mnist.reshape(len(X_mnist), -1), y_mnist, "digit 0-9", True),
]:
    row, constant_features[args[0]] = dataset_row(*args)
    rows.append(row)
overview = save_table(pd.DataFrame(rows), "data_overview")
print("Constant features in Ionosphere:", constant_features["Ionosphere"])
print("MNIST pixels that are 0 in every sampled image:", len(constant_features["MNIST (sample)"]))

# %%
# Where are the always-zero MNIST pixels? (row, column) positions on the 28 x 28 grid
zero_pixels = np.array([divmod(int(p), 28) for p in constant_features["MNIST (sample)"]])
distance_to_border = np.minimum.reduce([zero_pixels[:, 0], zero_pixels[:, 1], 27 - zero_pixels[:, 0], 27 - zero_pixels[:, 1]])
values, counts = np.unique(distance_to_border, return_counts=True)
print("Distance of the always-zero pixels to the nearest image border (0 = on the border):",
      {int(v): int(c) for v, c in zip(values, counts)})

# %%
# Concrete: identical mixtures that were measured with different strengths
concrete = pd.concat([X_conc, y_conc], axis=1)
groups = concrete.groupby(list(X_conc.columns))["strength_MPa"].agg(["count", "nunique", "min", "max"])
conflicts = groups[groups["nunique"] > 1].reset_index()
conflicts["spread_MPa"] = conflicts["max"] - conflicts["min"]
print(f"{len(conflicts)} mixtures appear more than once with different strengths; "
      f"spread between their measurements: {conflicts['spread_MPa'].min():.2f}-{conflicts['spread_MPa'].max():.2f} MPa "
      f"(median {conflicts['spread_MPa'].median():.2f})")
save_table(conflicts[["Cement", "Water", "Age", "count", "min", "max", "spread_MPa"]], "data_concrete_conflicting_duplicates");

# %% [markdown]
# **What we see.**
# - **Four very different sizes.** Dry Bean has 13,611 beans, each described by 16 shape measurements taken from photos. Concrete has 1,030 mixtures (seven ingredient amounts plus the age in days). Ionosphere is the smallest, with 351 radar returns and 34 features. The MNIST sample has 10,000 images of 28 × 28 = 784 pixels.
# - **No missing values** in any dataset, so no rows had to be filled in or removed.
# - **One useless Ionosphere feature.** Attribute2 is 0 in every row. A feature that never changes cannot help to tell the classes apart, so Task 2 removes it (the decision is made on the training split only, see 1.3).
# - **Empty MNIST pixels.** 109 pixels are 0 in every sampled image. All of them lie within two pixels of the image border (75 on the border itself), because the digits are centred. This does not matter for a CNN, which looks at small neighbourhoods of pixels.
# - **Duplicates.** Dry Bean has 68 duplicate rows (0.5%), Concrete 25 (2.4%), Ionosphere 1 and the MNIST sample none. We keep the data as published. When a copy of a row lands in both the training and the test split, the test score can be slightly too optimistic. With at most 2.4% duplicates we expect this effect to be small (likely explanation, not tested).
# - **Concrete has noisy labels.** 9 mixtures were measured more than once with different strengths. The spread is 1.48–33.00 MPa (median 5.82 MPa); one mixture at 7 days was measured four times, between 22.90 and 55.90 MPa. A model cannot predict two different values for the same input, so the regression error cannot reach zero.

# %% [markdown]
# ### 1.2 Classes and target

# %%
rows = []
for name, y, names in [("Dry Bean", y_bean, BEAN_CLASSES), ("Ionosphere", y_iono, IONO_CLASSES),
                       ("MNIST (sample)", y_mnist, MNIST_CLASSES)]:
    counts = pd.Series(np.asarray(y)).value_counts().sort_index()
    for label, count in counts.items():
        rows.append({"Dataset": name, "Class": names[label], "Count": int(count), "Share (%)": 100 * count / len(y)})
class_counts = save_table(pd.DataFrame(rows), "data_class_counts", show=False)
display(class_counts[class_counts["Dataset"] != "MNIST (sample)"].round(2))
print("Concrete strength (MPa):", y_conc.describe().round(2).to_dict(), "| skewness", round(y_conc.skew(), 3))

# %%
fig, axes = plt.subplots(2, 2, figsize=(11, 7))
bean = class_counts[class_counts["Dataset"] == "Dry Bean"].sort_values("Count")
axes[0, 0].barh(bean["Class"], bean["Count"], color="tab:blue")
for i, (count, share) in enumerate(zip(bean["Count"], bean["Share (%)"])):
    axes[0, 0].text(count, i, f" {share:.1f}%", va="center", fontsize=8)
axes[0, 0].set_title("Dry Bean: rows per class")
axes[0, 0].set_xlabel("Rows")
axes[0, 0].set_xlim(0, bean["Count"].max() * 1.15)

iono = class_counts[class_counts["Dataset"] == "Ionosphere"]
axes[0, 1].bar(iono["Class"], iono["Count"], color="tab:orange")
for i, (count, share) in enumerate(zip(iono["Count"], iono["Share (%)"])):
    axes[0, 1].text(i, count, f"{count} ({share:.1f}%)", ha="center", va="bottom", fontsize=8)
axes[0, 1].set_title("Ionosphere: rows per class")
axes[0, 1].set_ylabel("Rows")
axes[0, 1].set_ylim(0, iono["Count"].max() * 1.12)

digits = class_counts[class_counts["Dataset"] == "MNIST (sample)"]
axes[1, 0].bar(digits["Class"], digits["Count"], color="tab:purple")
axes[1, 0].set_title("MNIST sample: images per digit")
axes[1, 0].set_xlabel("Digit")
axes[1, 0].set_ylabel("Images")

axes[1, 1].hist(y_conc, bins=30, color="tab:green", edgecolor="white")
axes[1, 1].axvline(y_conc.mean(), color="black", linestyle="--", linewidth=1, label=f"mean {y_conc.mean():.1f} MPa")
axes[1, 1].set_title("Concrete: compressive strength")
axes[1, 1].set_xlabel("Strength (MPa)")
axes[1, 1].set_ylabel("Mixtures")
axes[1, 1].legend()
fig.tight_layout()
save_figure(fig, "data_classes_and_target")

# %% [markdown]
# **What we see.**
# - **Dry Bean is imbalanced.** DERMASON has 26.1% of the beans, BOMBAY only 3.8% (522 beans, almost seven times fewer). Always guessing DERMASON gives an accuracy of 0.2605, which every model must beat. Accuracy mostly reflects the large classes, so we also report macro precision, recall and F1 (the plain average over the classes, so every class counts equally), and we choose the Task 1 classification model by validation macro-F1.
# - **Ionosphere is moderately imbalanced:** 64.1% good and 35.9% bad returns, so always answering "good" already gives 0.641.
# - **The MNIST sample is balanced by design** (1,000 images per digit). Here accuracy and the macro scores tell almost the same story, and guessing one digit gives only 0.1.
# - **Concrete strength** ranges from 2.33 to 82.60 MPa (mean 35.82, standard deviation 16.71). The histogram has one main hump and a slightly longer right tail (skewness 0.417): a few very strong mixtures, but no extreme outliers.

# %% [markdown]
# ### 1.3 Feature scales

# %%
def feature_ranges(X):
    return X.describe().T[["min", "max", "mean", "std"]].reset_index(names="Feature")


print("Dry Bean")
save_table(feature_ranges(X_bean), "data_dry_bean_feature_ranges")
print("Concrete (ingredients in kg per m³ of mixture, Age in days)")
save_table(feature_ranges(X_conc), "data_concrete_feature_ranges");

# %%
others = X_iono.drop(columns=["Attribute1", "Attribute2"])
iono_info = pd.DataFrame({
    "Feature": ["Attribute1", "Attribute2", "Attribute3 ... Attribute34"],
    "Distinct values": [X_iono["Attribute1"].nunique(), X_iono["Attribute2"].nunique(), "continuous"],
    "Min": [X_iono["Attribute1"].min(), X_iono["Attribute2"].min(), others.min().min()],
    "Max": [X_iono["Attribute1"].max(), X_iono["Attribute2"].max(), others.max().max()],
})
save_table(iono_info, "data_ionosphere_feature_ranges")
train_unique = take(X_iono, SPLITS["Ionosphere"]["train"]).nunique()
print("Ionosphere features that are constant in the TRAINING split:", list(train_unique[train_unique <= 1].index))

# %% [markdown]
# **What we see.**
# - **Dry Bean features live on very different scales.** Area goes up to 254,616 (pixels), while ShapeFactor2 has a mean of 0.0017. A neural network adds up weighted inputs, so without scaling the large features would dominate the first steps of training. We therefore standardize every feature (subtract the mean, divide by the standard deviation), with the mean and standard deviation taken from the training split only.
# - **Concrete** has the same problem on a smaller scale: Coarse Aggregate lies between 801 and 1,145 kg/m³, Superplasticizer between 0 and 32.2 kg/m³, and Age between 1 and 365 days. Task 1 standardizes the features and also the target (training statistics only); predictions are converted back to MPa before MAE, RMSE and R² are computed.
# - **Ionosphere** is already between −1 and 1, and Attribute1 takes only the values 0 and 1. The project asks us to standardize anyway: an SVM works with distances, so all features should count equally. Attribute2 is constant in the training split as well, so Task 2 drops it and works with 33 features. This decision uses training data only.

# %% [markdown]
# ### 1.4 The fixed train / validation / test splits

# %%
rows = []
for name, split in SPLITS.items():
    all_rows = np.concatenate(list(split.values()))
    total = {"Dry Bean": len(y_bean), "Concrete": len(y_conc), "Ionosphere": len(y_iono), "MNIST": len(y_mnist)}[name]
    assert len(all_rows) == len(np.unique(all_rows)) == total, name  # disjoint, and every row used once
    rows.append({"Dataset": name, "Train": len(split["train"]), "Validation": len(split["val"]),
                 "Test": len(split["test"]), "Total": total,
                 "Train %": 100 * len(split["train"]) / total, "Validation %": 100 * len(split["val"]) / total,
                 "Test %": 100 * len(split["test"]) / total})
print("Check passed: in every dataset the three parts are disjoint and together contain every row exactly once.")
save_table(pd.DataFrame(rows), "data_splits", decimals=1);

# %%
rows = []
for name, y, names in [("Dry Bean", y_bean, BEAN_CLASSES), ("Ionosphere", y_iono, IONO_CLASSES),
                       ("MNIST", y_mnist, MNIST_CLASSES)]:
    y = np.asarray(y)
    for label, class_name in enumerate(names):
        row = {"Dataset": name, "Class": class_name}
        for part in ("train", "val", "test"):
            part_y = y[SPLITS[name][part]]
            row[part] = int((part_y == label).sum())
            row[f"{part} %"] = 100 * (part_y == label).mean()
        rows.append(row)
split_classes = save_table(pd.DataFrame(rows), "data_split_class_counts", show=False)
display(split_classes[split_classes["Dataset"] != "MNIST"].round(1))
mnist_parts = split_classes[split_classes["Dataset"] == "MNIST"]
print("MNIST images per digit: train", sorted(int(v) for v in mnist_parts["train"].unique()),
      "| validation", sorted(int(v) for v in mnist_parts["val"].unique()),
      "| test", sorted(int(v) for v in mnist_parts["test"].unique()))

# %%
conc_parts = pd.DataFrame([
    {"Part": part, "Rows": len(rows_), **y_conc.iloc[rows_].describe()[["mean", "std", "min", "max"]].to_dict()}
    for part, rows_ in SPLITS["Concrete"].items()
])
print("Concrete strength (MPa) in each part")
save_table(conc_parts, "data_concrete_split_target", decimals=2);

# %% [markdown]
# **What we see.**
# - **The proportions are kept.** Every dataset is split 60/20/20 (Ionosphere 210/70/71, because 351 rows cannot be divided exactly). Thanks to stratification, every class has nearly the same share in the three parts: for example BOMBAY 3.8–3.9% and Ionosphere "good" 63.8–64.8%. Concrete is not stratified (it is a regression problem), but its mean strength is almost the same in the three parts (35.91, 35.69 and 35.66 MPa).
# - **Ionosphere has small validation and test sets.** With 70 validation rows, a single error changes the validation accuracy by 1.4 percentage points. A difference of one or two errors between two SVM settings is therefore not meaningful, and we will say so instead of naming a winner.
# - **The test parts stay untouched** until the final evaluation of each task.

# %% [markdown]
# ### 1.5 What the MNIST images look like

# %%
fig, axes = plt.subplots(10, 10, figsize=(7, 7))
train_rows = SPLITS["MNIST"]["train"]
for digit in range(10):
    examples = train_rows[y_mnist[train_rows] == digit][:10]
    for j, row in enumerate(examples):
        axes[digit, j].imshow(X_mnist[row], cmap="gray_r")
        axes[digit, j].axis("off")
fig.suptitle("First ten training images of each digit (one row per digit, 0 at the top)")
fig.tight_layout()
save_figure(fig, "data_mnist_examples")

# %% [markdown]
# **What we see.** The same digit is written in many ways: thick and thin strokes, different slants, and different shapes (for example open and closed 4s). Some examples are already hard to read; the second 4 in the grid looks much like a 9. We expect most CNN errors on shapes like these (to be checked in Task 3).

# %% [markdown]
# ### 1.6 Data overview summary
# - **Complete data, one split.** None of the four datasets has missing values. Each is split once, 60/20/20 with seed 42, and the same rows are reused in every experiment.
# - **Imbalanced classes.** Dry Bean and Ionosphere are imbalanced, so we report macro-averaged scores next to accuracy. The majority-class accuracies (0.2605 and 0.641) are the floor every classifier must beat.
# - **Scaling is needed.** Dry Bean and Concrete features differ by several orders of magnitude; scalers are fitted on the training split only. Ionosphere's constant Attribute2 is dropped in Task 2.
# - **Some error is unavoidable for Concrete.** Repeated mixtures with different measured strengths set a lower limit on the regression error.
