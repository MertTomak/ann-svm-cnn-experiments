# Section 3: Task 2, support vector machines on Ionosphere.

# %% [markdown]
# <a id="task2"></a>
# ## 3. Task 2: Support Vector Machines (SVM)
#
# An SVM separates two classes with a boundary that keeps the widest possible empty corridor (the **margin**) between them. Only the training points that lie on the edge of the corridor or inside it decide where the boundary goes; these are the **support vectors**. The parameter **C** sets how much the SVM is punished for points inside the margin or on the wrong side: a small C allows many such points and gives a wide, smooth margin, while a large C tries to classify every training point correctly. A **kernel** lets the SVM draw curved boundaries by measuring similarity in a richer space, without building that space explicitly. For the RBF kernel, **γ (gamma)** sets how far the influence of one training point reaches: a small γ gives far-reaching influence and a smooth boundary, a large γ gives very local influence and a wiggly boundary.
#
# We run **11 experiments** on Ionosphere: five kernels (SVM 1–5), four more RBF settings (SVM 6–9, with SVM 4 reused as the RBF baseline), and the best SVM with feature selection and with PCA.

# %% [markdown]
# ### 3.1 Preparation and the selection rule
#
# Every model is a scikit-learn `Pipeline`. It removes the features that are constant in the training split, standardizes the rest with training statistics, optionally selects features or applies PCA, and then fits the SVM. Because the whole pipeline is fitted on the training split only, no information from the validation or test split leaks into any step. Training time is the median of 5 identical fits of the whole pipeline (only for timing; the five fits give the same model).

# %%
# ---- Task 2 data and helpers ----
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

iono_rows = SPLITS["Ionosphere"]
XI = {part: take(X_iono, r) for part, r in iono_rows.items()}
YI = {part: y_iono.to_numpy()[r] for part, r in iono_rows.items()}

drop_check = VarianceThreshold(0.0).fit(XI["train"])
kept = drop_check.get_feature_names_out()
print(f"Removed as constant in the training split: {sorted(set(X_iono.columns) - set(kept))}; "
      f"{len(kept)} of {X_iono.shape[1]} features remain")


def svm_pipeline(svc_params, reducer=None):
    steps = [("drop_constant", VarianceThreshold(0.0)), ("scale", StandardScaler())]
    if reducer is not None:
        steps.append((reducer[0], clone(reducer[1])))
    steps.append(("svm", SVC(**svc_params)))
    return Pipeline(steps)


def describe_svm(params):
    kernel = {"linear": "Linear", "poly": f"Polynomial (degree {params.get('degree', 3)})", "rbf": "RBF",
              "sigmoid": "Sigmoid"}[params["kernel"]]
    gamma = "–" if params["kernel"] == "linear" else params.get("gamma", "scale")
    return kernel, params["C"], gamma


def run_svm(name, svc_params, reducer=None, n_timing=5):
    """Fit the pipeline on the training split (5 times for a stable time) and score it on training and validation."""
    times = []
    for _ in range(n_timing):
        pipe = svm_pipeline(svc_params, reducer)
        start = time.perf_counter()
        pipe.fit(XI["train"], YI["train"])
        times.append(time.perf_counter() - start)
    svc = pipe.named_steps["svm"]
    X_in = pipe[:-1].transform(XI["train"])
    gamma = svc_params.get("gamma", "scale")
    gamma_used = np.nan if svc_params["kernel"] == "linear" else (
        1.0 / (X_in.shape[1] * X_in.var()) if gamma == "scale" else gamma)
    val_pred, train_pred = pipe.predict(XI["val"]), pipe.predict(XI["train"])
    kernel, C, gamma_text = describe_svm(svc_params)
    row = {"Model": name, "Kernel": kernel, "C": C, "Gamma": gamma_text, "Gamma value used": gamma_used,
           "Features": X_in.shape[1], "Support vectors": int(svc.n_support_.sum()),
           "SV bad": int(svc.n_support_[0]), "SV good": int(svc.n_support_[1]),
           "SV share of training rows (%)": 100 * svc.n_support_.sum() / len(YI["train"]),
           "Train time (ms)": 1000 * float(np.median(times))}
    row.update({f"val {k}": v for k, v in classification_metrics(YI["val"], val_pred).items()})
    row.update({f"train {k}": v for k, v in classification_metrics(YI["train"], train_pred).items()})
    return {"pipe": pipe, "row": row, "val_pred": val_pred}


def choose_on_validation(y_true, preds, complexity, n_boot=1000):
    """Selection on the validation split: the highest macro-F1 wins; an exact tie goes to the simpler model.

    The bootstrap (validation rows resampled with replacement 1,000 times, no retraining) only reports
    how uncertain each difference to the winner is; it does not change the choice.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    f1 = lambda y, p: f1_score(y, p, average="macro", zero_division=0)
    full = {name: f1(y_true, p) for name, p in preds.items()}
    best = sorted(full, key=lambda n: (-round(full[n], 10), complexity[n]))[0]
    draws = rng.integers(0, len(y_true), size=(n_boot, len(y_true)))
    best_scores = np.array([f1(y_true[d], preds[best][d]) for d in draws])
    rows = []
    for name, p in preds.items():
        diffs = np.array([f1(y_true[d], p[d]) for d in draws]) - best_scores
        low, high = np.percentile(diffs, [2.5, 97.5])
        errors = int((p != y_true).sum())
        rows.append({"Model": name, "Complexity": complexity[name], "val macro-F1": full[name],
                     "val errors": errors, "Difference to best": full[name] - full[best],
                     "95% interval low": low, "95% interval high": high})
    return pd.DataFrame(rows), best

# %% [markdown]
# **Selection rule for Task 2.** We choose the setting with the **highest validation macro-F1**. If two settings have exactly the same score, we take the simpler one (fewer support vectors when comparing SVM settings, fewer features when comparing feature subsets or PCA components). As in Task 1, we also bootstrap the validation split (1,000 resamples, no retraining) and report a 95% interval for each setting's difference to the winner. Unlike in Task 1, these intervals do **not** decide. With only 70 validation rows they are so wide that almost every reasonable setting would count as "tied". The tie rule of Task 1 would then always pick the smallest model, whatever the evidence. Here the intervals only show how uncertain each choice is, and we say so whenever a difference is only one or two validation errors.

# %% [markdown]
# ### 3.2 Five kernels (SVM 1–5)
#
# All five use C = 1 and the same pipeline; the polynomial, RBF and sigmoid kernels use `gamma="scale"`, and all other SVC settings stay at their defaults (for example `coef0 = 0`).

# %%
SVM_CONFIGS = {
    "SVM 1": {"kernel": "linear", "C": 1},
    "SVM 2": {"kernel": "poly", "degree": 2, "C": 1, "gamma": "scale"},
    "SVM 3": {"kernel": "poly", "degree": 3, "C": 1, "gamma": "scale"},
    "SVM 4": {"kernel": "rbf", "C": 1, "gamma": "scale"},
    "SVM 5": {"kernel": "sigmoid", "C": 1, "gamma": "scale"},
}
SVM_RUNS = {name: run_svm(name, params) for name, params in SVM_CONFIGS.items()}
svm_cols = ["Model", "Kernel", "C", "Gamma", "Gamma value used", "Features", "Support vectors", "SV bad", "SV good",
            "Train time (ms)", "train accuracy", "val accuracy", "val precision_macro", "val recall_macro", "val f1_macro"]
kernel_table = pd.DataFrame([SVM_RUNS[name]["row"] for name in SVM_CONFIGS])
print(f"Validation split: {len(YI['val'])} rows; always answering 'good' gives accuracy "
      f"{(YI['val'] == 1).mean():.4f}")
save_table(kernel_table[svm_cols], "task2_kernels");

# %% [markdown]
# **What we see.**
# - **RBF is clearly the best kernel.** SVM 4 makes only 3 errors on the 70 validation rows (accuracy 0.9571, macro-F1 0.9520). The other kernels make 9–20 errors. Even with so few validation rows, the bootstrap intervals in 3.4 for SVM 1, 2, 3 and 5 lie entirely below 0, so these kernels are genuinely worse here, not just unlucky.
# - **Almost all errors have the same direction.** The kernels rarely call a good return bad (0–2 of 45), but they miss many bad returns (3–20 of 25; see 3.4). According to the UCI description, good returns show structure in the ionosphere, while bad ones pass through it, so the bad class is probably more varied and harder to describe (likely explanation, not tested).
# - **Linear (SVM 1): good on training, weak on validation.** Training accuracy 0.9619, validation 0.8286. In 33 dimensions with only 210 training rows, a flat boundary can fit the training rows well without capturing the real shape of the classes, so it overfits.
# - **Polynomial (SVM 2, 3) and sigmoid (SVM 5) underfit.** Their training accuracy is only 0.8667–0.8952. With `coef0 = 0` (the default), the polynomial kernel contains only terms of exactly degree 2 or 3 and no lower-order terms, which makes it a poor fit here (likely explanation, not tested). Degree 3 is the worst: it calls 20 of the 25 bad validation returns good, so its macro recall is only 0.6000. The sigmoid kernel is known to behave like a poorly tuned two-layer network unless its parameters are chosen carefully.
# - **RBF suits this data.** It decides by similarity to nearby training points, and the good returns form compact groups (see the 2-D illustration in 3.3).
# - **Training time does not matter here.** Every fit, including scaling, takes less than 2 ms on 210 rows, so the differences between kernels are smaller than the noise of the measurement.

# %% [markdown]
# ### 3.3 RBF kernel: the effect of C and γ (SVM 4 and SVM 6–9)
#
# SVM 4 (C = 1, γ = scale) is **reused** from 3.2 as the baseline. With 33 standardized features, `gamma="scale"` means γ = 1 / (33 × 1) ≈ 0.0303, so γ = 0.01 is about three times smaller and γ = 1 about 33 times larger.

# %%
RBF_CONFIGS = {
    "SVM 6": {"kernel": "rbf", "C": 0.1, "gamma": "scale"},
    "SVM 7": {"kernel": "rbf", "C": 10, "gamma": "scale"},
    "SVM 8": {"kernel": "rbf", "C": 1, "gamma": 0.01},
    "SVM 9": {"kernel": "rbf", "C": 1, "gamma": 1},
}
SVM_RUNS.update({name: run_svm(name, params) for name, params in RBF_CONFIGS.items()})
ALL_SVM_CONFIGS = {**SVM_CONFIGS, **RBF_CONFIGS}
rbf_table = pd.DataFrame([SVM_RUNS[name]["row"] for name in ["SVM 4", *RBF_CONFIGS]])
rbf_table.insert(1, "Note", ["baseline (reused from 3.2)"] + [""] * len(RBF_CONFIGS))
save_table(rbf_table[["Model", "Note"] + svm_cols[1:]], "task2_rbf_c_gamma");

# %%
# Illustration only: the same settings fitted on the first two principal components of the training split,
# so that the decision boundary can be drawn. These 2-D models are NOT the experiments above.
scaled_train = svm_pipeline(SVM_CONFIGS["SVM 1"])[:-1].fit_transform(XI["train"])
pca2 = PCA(n_components=2, random_state=RANDOM_STATE).fit(scaled_train)
Z = pca2.transform(scaled_train)
grid_x, grid_y = np.meshgrid(np.linspace(Z[:, 0].min() - 1, Z[:, 0].max() + 1, 200),
                             np.linspace(Z[:, 1].min() - 1, Z[:, 1].max() + 1, 200))
fig, axes = plt.subplots(2, 5, figsize=(16, 7), sharex=True, sharey=True)
for ax, name in zip(axes.flat, ["SVM 1", "SVM 2", "SVM 3", "SVM 4", "SVM 5", "SVM 6", "SVM 7", "SVM 4", "SVM 8", "SVM 9"]):
    model = SVC(**ALL_SVM_CONFIGS[name]).fit(Z, YI["train"])
    surface = model.decision_function(np.c_[grid_x.ravel(), grid_y.ravel()]).reshape(grid_x.shape)
    ax.contourf(grid_x, grid_y, surface, levels=[-1e9, 0, 1e9], colors=["#f4c7c3", "#c6dbef"], alpha=0.6)
    ax.contour(grid_x, grid_y, surface, levels=[-1, 0, 1], colors="black", linestyles=["--", "-", "--"], linewidths=0.8)
    ax.scatter(Z[:, 0], Z[:, 1], c=np.where(YI["train"] == 1, "tab:blue", "tab:red"), s=10)
    ax.scatter(Z[model.support_, 0], Z[model.support_, 1], s=40, facecolors="none", edgecolors="black", linewidths=0.6)
    kernel, C, gamma = describe_svm(ALL_SVM_CONFIGS[name])
    ax.set_title(f"{name}: {kernel}\nC = {C}, γ = {gamma}, {len(model.support_)} SV", fontsize=9)
    ax.grid(False)
for ax in axes[:, 0]:
    ax.set_ylabel("PC 2")
for ax in axes[1]:
    ax.set_xlabel("PC 1")
fig.suptitle("Illustration in 2-D (first two principal components of the training split): blue = good, red = bad, "
             "solid line = boundary, dashed = margin, circles = support vectors\n"
             "Top: the five kernels. Bottom: the RBF kernel with C = 0.1, 10, 1 (baseline) and γ = 0.01, 1", fontsize=10)
fig.tight_layout()
save_figure(fig, "task2_boundaries_2d")

# %% [markdown]
# **What we see.**
# - **Small C (SVM 6, C = 0.1): wide margin, underfitting.** Violations of the margin are cheap, so the SVM accepts a wide corridor with many points inside it: 154 of the 210 training rows become support vectors. The boundary is very smooth (the 2-D picture shows almost a circle around the dense bad group), and both the training (0.8857) and the validation accuracy (0.8714) drop.
# - **Large C (SVM 7, C = 10): narrow margin, more complex boundary.** Errors on training points are expensive, so the margin shrinks and fewer points lie inside it: only 57 support vectors. Training accuracy rises to 0.9905, while validation accuracy (0.9429) is one error behind the baseline. This is the beginning of overfitting, although with one error of difference we cannot call SVM 7 worse.
# - **Small γ (SVM 8, γ = 0.01): smoother boundary.** Each training point influences a wide area, so the boundary bends only gently. Training accuracy is 0.9333 and validation accuracy 0.9286 (5 errors). The model is slightly too simple.
# - **Large γ (SVM 9, γ = 1): extreme overfitting.** Each training point only influences its immediate surroundings. The boundary breaks up into small islands around single points (2-D picture), 186 of 210 training rows become support vectors, and the training accuracy is a perfect 1.0. A new point is usually far from every training point, so the decision function falls back to the same value everywhere and the model predicts **good for every validation row**. Its validation accuracy (0.6429) is exactly the "always good" baseline. This is the clearest example of memorising instead of learning.
# - **The baseline (SVM 4, C = 1, γ = scale ≈ 0.0303) is the balance point.** It has the best validation score (3 errors) and a small gap between training (0.9667) and validation (0.9571).
# - **Complexity in one sentence:** larger C and larger γ both make the boundary follow the training points more closely; smaller values make it smoother. Overfitting comes from going too far in the first direction (SVM 9), underfitting from going too far in the second (SVM 6). The number of support vectors is not a direct measure of complexity: it is high both for a very soft margin (SVM 6) and for very local similarity (SVM 9).
# - The 2-D pictures are fitted on only two principal components (which keep 39.9% of the variance), so their support-vector counts and boundaries differ from the 33-D models. They only show the direction of each effect.

# %% [markdown]
# ### 3.4 Choosing the best SVM configuration (validation only)

# %%
svm_table = pd.DataFrame([SVM_RUNS[name]["row"] for name in ALL_SVM_CONFIGS])
svm_sel, svm_chosen = choose_on_validation(
    YI["val"], {n: SVM_RUNS[n]["val_pred"] for n in ALL_SVM_CONFIGS},
    complexity={n: SVM_RUNS[n]["row"]["Support vectors"] for n in ALL_SVM_CONFIGS})
svm_sel = svm_sel.rename(columns={"Complexity": "Support vectors"})
svm_sel.insert(1, "Setting", ["{}, C = {}, γ = {}".format(*describe_svm(ALL_SVM_CONFIGS[n])) for n in svm_sel["Model"]])
print("Chosen (highest validation macro-F1): {} = {}, C = {}, γ = {}".format(svm_chosen, *describe_svm(ALL_SVM_CONFIGS[svm_chosen])))
save_table(svm_sel, "task2_svm_selection")
BEST_SVM = ALL_SVM_CONFIGS[svm_chosen]

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
x = np.arange(len(svm_table))
axes[0].bar(x - 0.2, svm_table["train accuracy"], width=0.4, label="training", color="tab:blue")
axes[0].bar(x + 0.2, svm_table["val accuracy"], width=0.4, label="validation", color="tab:orange")
axes[0].axhline((YI["val"] == 1).mean(), color="grey", linestyle="--", linewidth=1, label="always 'good'")
axes[0].set_xticks(x, svm_table["Model"])
axes[0].set_ylim(0.5, 1.12)
axes[0].set_ylabel("Accuracy")
axes[0].set_title("Training vs validation accuracy")
axes[0].legend(loc="upper center", ncol=3, fontsize=8)
axes[1].bar(x, svm_table["Support vectors"], color="tab:gray")
axes[1].set_xticks(x, svm_table["Model"])
axes[1].set_ylabel(f"Support vectors (of {len(YI['train'])} training rows)")
axes[1].set_title("Number of support vectors")
fig.tight_layout()
save_figure(fig, "task2_svm_overview")

fig, axes = plt.subplots(2, 5, figsize=(13, 5.6))
for ax, name in zip(axes.flat, ALL_SVM_CONFIGS):
    kernel, C, gamma = describe_svm(ALL_SVM_CONFIGS[name])
    plot_confusion_matrix(YI["val"], SVM_RUNS[name]["val_pred"], ["bad", "good"], ax,
                          title=f"{name}: {kernel.replace('Polynomial', 'Poly')}\nC = {C}, γ = {gamma}")
    ax.title.set_fontsize(9)
axes.flat[-1].axis("off")
fig.suptitle("Validation confusion matrices of the nine SVM configurations (rows = true class)")
fig.tight_layout()
save_figure(fig, "task2_svm_confusion_val")

# %% [markdown]
# **What we see.**
# - **SVM 4 (RBF, C = 1, γ = scale) has the highest validation macro-F1 (0.9520, 3 errors) and is our choice.** SVM 7 (C = 10, 4 errors) and SVM 8 (γ = 0.01, 5 errors) come close. Their bootstrap intervals reach up to 0, so with 70 validation rows we cannot be sure they are worse. The other six configurations are clearly worse: their intervals lie entirely below 0.
# - **Overfitting and underfitting at a glance** (left bar chart). The largest gaps between training and validation accuracy belong to SVM 9 (1.0 against 0.6429) and SVM 1 (0.9619 against 0.8286), which both overfit. SVM 3, 5 and 6 are low on both bars, which means they underfit. SVM 4 and SVM 8 have almost equal bars at a high level, which is the pattern we want.
# - **Every confusion matrix shows the same direction of error.** Bad returns are predicted as good far more often than the reverse. SVM 9 is the extreme case: all 25 bad validation returns are called good.

# %% [markdown]
# ### 3.5 All features vs feature selection vs PCA
#
# We keep the chosen SVM setting fixed (no re-tuning of C or γ) and change only its input:
#
# - **Feature selection: ANOVA F-test (`SelectKBest(f_classif)`).** For every feature it compares the difference between the two class means with the spread inside the classes. A large F means the feature separates *good* from *bad* well on its own. It is fast, has no randomness, and is fitted on the training split only. We try k = 5, 10, 15, 20, 25.
# - **PCA** builds new features (principal components), each a weighted mix of all 33 standardized features, ordered by how much of the variation in the training data they keep. PCA never looks at the labels. We try n = 2, 5, 10, 15, 20, 25 components.
#
# k and n are chosen on the validation split with the same rule (ties → fewer features). If the chosen SVM uses `gamma="scale"`, γ is recomputed from the new input, which changes the effective γ (shown in the tables).

# %%
f_scores = SelectKBest(f_classif, k="all").fit(scaled_train, YI["train"])
feature_scores = pd.DataFrame({"Feature": kept, "F score": f_scores.scores_, "p-value": f_scores.pvalues_}
                              ).sort_values("F score", ascending=False).reset_index(drop=True)
feature_scores.insert(0, "Rank", range(1, len(feature_scores) + 1))
save_table(feature_scores, "task2_f_scores", show=False)

K_VALUES = [5, 10, 15, 20, 25]
FS_RUNS = {f"k = {k}": run_svm(f"k = {k}", BEST_SVM, ("select", SelectKBest(f_classif, k=k))) for k in K_VALUES}
fs_sel, fs_chosen = choose_on_validation(YI["val"], {n: r["val_pred"] for n, r in FS_RUNS.items()},
                                         complexity={n: r["row"]["Features"] for n, r in FS_RUNS.items()})
fs_table = pd.DataFrame([r["row"] for r in FS_RUNS.values()]).merge(
    fs_sel[["Model", "val errors", "Difference to best", "95% interval low", "95% interval high"]], on="Model")
print(f"Feature selection: chosen {fs_chosen} (highest validation macro-F1)")
save_table(fs_table[["Model", "Features", "Gamma value used", "Support vectors", "Train time (ms)", "train accuracy",
                     "val accuracy", "val precision_macro", "val recall_macro", "val errors", "val f1_macro", "Difference to best", "95% interval low",
                     "95% interval high"]], "task2_feature_selection")
chosen_k = int(fs_chosen.split("= ")[1])
selected = FS_RUNS[fs_chosen]["pipe"].named_steps["select"].get_feature_names_out(kept)
print(f"The {chosen_k} selected features (F-test on the training split):", list(selected))

# ---- Which features were kept and which were dropped (justification by F score) ----
feature_scores["Selected"] = feature_scores["Feature"].isin(selected)
assert feature_scores["Selected"].sum() == chosen_k and feature_scores.head(chosen_k)["Selected"].all()  # = top k by F
save_table(feature_scores, "task2_f_scores", show=False)
groups = []
for flag, label in [(True, f"Selected (k = {chosen_k})"), (False, f"Dropped ({len(kept) - chosen_k})")]:
    part = feature_scores[feature_scores["Selected"] == flag]
    groups.append({"Group": label, "Count": len(part),
                   "F score range": f"{part['F score'].min():.2f} – {part['F score'].max():.2f}",
                   "p-value range": f"{part['p-value'].min():.2g} – {part['p-value'].max():.2g}",
                   "Features (F score), highest first": ", ".join(
                       f"{f.replace('Attribute', 'A')} ({v:.1f})" for f, v in zip(part["Feature"], part["F score"]))})
save_table(pd.DataFrame(groups), "task2_selected_features")

# %%
pca_full = PCA(random_state=RANDOM_STATE).fit(scaled_train)
cumulative = np.cumsum(pca_full.explained_variance_ratio_)
n90, n95 = int(np.argmax(cumulative >= 0.90) + 1), int(np.argmax(cumulative >= 0.95) + 1)
print(f"Components needed for 90% of the variance: {n90}; for 95%: {n95}. "
      f"PC1 keeps {100 * pca_full.explained_variance_ratio_[0]:.1f}%, PC2 {100 * pca_full.explained_variance_ratio_[1]:.1f}%.")

N_VALUES = [2, 5, 10, 15, 20, 25]
PCA_RUNS = {f"n = {n}": run_svm(f"n = {n}", BEST_SVM, ("pca", PCA(n_components=n, random_state=RANDOM_STATE)))
            for n in N_VALUES}
pca_sel, pca_chosen = choose_on_validation(YI["val"], {n: r["val_pred"] for n, r in PCA_RUNS.items()},
                                           complexity={n: r["row"]["Features"] for n, r in PCA_RUNS.items()})
pca_table = pd.DataFrame([r["row"] for r in PCA_RUNS.values()]).merge(
    pca_sel[["Model", "val errors", "Difference to best", "95% interval low", "95% interval high"]], on="Model")
pca_table.insert(2, "Variance kept (%)", [100 * cumulative[n - 1] for n in N_VALUES])
print(f"PCA: chosen {pca_chosen} (highest validation macro-F1; an exact tie goes to fewer components)")
save_table(pca_table[["Model", "Features", "Variance kept (%)", "Gamma value used", "Support vectors", "Train time (ms)",
                      "train accuracy", "val accuracy", "val precision_macro", "val recall_macro", "val errors",
                      "val f1_macro", "Difference to best",
                      "95% interval low", "95% interval high"]], "task2_pca")
chosen_n = int(pca_chosen.split("= ")[1])

# %%
all_row = SVM_RUNS[svm_chosen]["row"]
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
top = feature_scores.head(25)
axes[0].barh(top["Feature"][::-1], top["F score"][::-1],
             color=["tab:green" if f in selected else "tab:gray" for f in top["Feature"][::-1]])
axes[0].tick_params(axis="y", labelsize=7)
axes[0].set_title(f"F scores on the training split (top 25; green = the {chosen_k} selected)", fontsize=10)
axes[0].set_xlabel("F score")
axes[1].plot(K_VALUES, fs_table["val f1_macro"], marker="o", label="validation")
axes[1].plot(K_VALUES, fs_table["train f1_macro"], marker="o", linestyle="--", label="training")
axes[1].axhline(all_row["val f1_macro"], color="grey", linestyle=":", label=f"all {all_row['Features']} features (validation)")
axes[1].set_xlabel("Number of selected features k")
axes[1].set_ylabel("Macro-F1")
axes[1].set_title("Feature selection (F-test)")
axes[1].legend()
axes[2].plot(range(1, len(cumulative) + 1), 100 * cumulative, color="tab:purple", label="cumulative variance (%)")
axes[2].axhline(90, color="grey", linewidth=0.8, linestyle=":")
axes[2].axhline(95, color="grey", linewidth=0.8, linestyle=":")
axes[2].set_xlabel("Number of components n")
axes[2].set_ylabel("Cumulative explained variance (%)")
ax2 = axes[2].twinx()
ax2.plot(N_VALUES, pca_table["val f1_macro"], marker="o", color="tab:orange", label="validation macro-F1")
ax2.axhline(all_row["val f1_macro"], color="tab:orange", linestyle=":", linewidth=1)
ax2.set_ylabel("Validation macro-F1")
ax2.grid(False)
axes[2].set_title(f"PCA (90% variance: {n90} components, 95%: {n95})")
lines = axes[2].get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
axes[2].legend(lines, [l.get_label() for l in lines], loc="lower right")
fig.tight_layout()
save_figure(fig, "task2_selection_and_pca")

# %% [markdown]
# **What we see.**
# - **Which features the F-test prefers.** Four features stand far above the rest: Attribute1 (F = 73.1, the 0/1 feature), Attribute5, Attribute3 and Attribute7 (F = 54.8–64.5). After them the F score drops below 16. At the bottom, Attribute4, Attribute20 and Attribute32 have F ≈ 0.02–0.03, so on their own they say nothing about the class. According to the UCI description, the attributes come in pairs, two values per radar pulse. 15 of the 20 selected features are the odd-numbered member of their pair.
# - **Why these 20 features.** The F-test keeps the features with the highest F scores, so the selected set is exactly the top 20 of the ranking (table `task2_selected_features` above): every selected feature has F ≥ 3.34 (p ≤ 0.07), every dropped one F ≤ 2.88 (p ≥ 0.09). The cut between rank 20 (Attribute27, F = 3.34) and rank 21 (Attribute10, F = 2.88) comes from k = 20, which we chose on validation, not from a significance level. The selected set contains the four very strong features (Attribute1, 5, 3 and 7) plus 16 features with modest scores; the 13 dropped features include the three that are useless on their own (Attribute4, 20 and 32).
# - **Feature selection: k = 20 is chosen.** It has the best validation macro-F1 among the k values (0.9366, 4 errors). With 15 or fewer features the SVM makes 9–11 errors, so useful information is lost. The F-test judges each feature on its own, so features that only help in combination with others can be ranked low (likely explanation, not tested). k = 25 (5 errors) is not better than k = 20: the extra five features are weak ones (F < 2.9).
# - **PCA compresses Ionosphere only moderately.** PC1 keeps 27.6% of the variance and PC2 12.3%; 16 components are needed for 90% and 21 for 95% of the variance. With 2–10 components the SVM makes 9–12 errors. With 15 it makes 5, and with 20 or 25 components (94.4% and 97.7% of the variance) it makes 3, as many as with all 33 features. n = 20 and n = 25 give exactly the same score, so the rule chooses the smaller **n = 20**, which is close to the 95% point.
# - **γ changes with the input.** Because the SVM uses `gamma="scale"`, γ is recomputed for each input: 1/20 = 0.05 for 20 selected standardized features, and 0.0321 for 20 PCA components (against 0.0303 for all 33 features). Part of the change in performance may come from this changed γ, not only from the different features (likely explanation, not tested). We did not re-tune C or γ.

# %%
# ---- The three configurations side by side, and the final choice ----
CANDIDATES = {
    f"All features ({svm_chosen}, reused)": SVM_RUNS[svm_chosen],
    f"F-test, {fs_chosen}": FS_RUNS[fs_chosen],
    f"PCA, {pca_chosen}": PCA_RUNS[pca_chosen],
}
# Simplicity here = how many ORIGINAL measurements the model needs. PCA components are mixtures of all
# 33 features, so PCA needs all 33 measurements (plus an extra step); feature selection needs only k.
MEASURED = {name: (len(kept) if not name.startswith("F-test") else chosen_k) for name in CANDIDATES}
final_sel, final_chosen = choose_on_validation(
    YI["val"], {n: r["val_pred"] for n, r in CANDIDATES.items()}, complexity=MEASURED)
compare_rows = []
for name, run in CANDIDATES.items():
    row = run["row"]
    compare_rows.append({"Configuration": name, "Model inputs": row["Features"],
                         "Original features needed": MEASURED[name], "Support vectors": row["Support vectors"],
                         "Train time (ms)": row["Train time (ms)"], "train accuracy": row["train accuracy"],
                         "val accuracy": row["val accuracy"], "val precision_macro": row["val precision_macro"],
                         "val recall_macro": row["val recall_macro"], "val f1_macro": row["val f1_macro"]})
comparison = pd.DataFrame(compare_rows).merge(
    final_sel.rename(columns={"Model": "Configuration"})[["Configuration", "val errors", "Difference to best",
                                                          "95% interval low", "95% interval high"]], on="Configuration")
print(f"Final choice (highest validation macro-F1; an exact tie goes to the configuration that needs fewer "
      f"original features, then to the one without an extra step): {final_chosen}")
save_table(comparison, "task2_final_comparison")

fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, (name, run) in zip(axes, CANDIDATES.items()):
    cm3 = plot_confusion_matrix(YI["val"], run["val_pred"], IONO_CLASSES, ax, title=f"{name}\n(validation)")
    print(f"{name}: bad returns called good = {int(cm3[0, 1])}, good returns called bad = {int(cm3[1, 0])}")
fig.tight_layout()
save_figure(fig, "task2_final_confusion_val")

# %% [markdown]
# **What we see.**
# - **No reduction beats all 33 features.** All features and PCA with 20 components give exactly the same validation scores (accuracy 0.9571, macro-F1 0.9520, 3 errors). Feature selection with 20 features makes one more error (0.9366).
# - **The confusion matrices (figure above) show where the errors are.** All three configurations call 3 of the 25 bad validation returns good. With all features and with PCA these are the only errors, so their two matrices are identical. The F-test version also calls 1 of the 45 good returns bad: its one extra error is a false alarm, not another missed bad return. The direction of error is the same as for every kernel in 3.4.
# - **Final choice: SVM 4 with all 33 features.** It ties with PCA (n = 20), and the rule then prefers the configuration that needs fewer original measurements. PCA does not reduce them: every component is a mix of all 33 features, so all 33 must still be measured, plus an extra PCA step. Feature selection would save 13 of the 33 measurements at the cost of one more validation error, so it is a reasonable alternative if measuring were expensive.
# - **Why reduction does not help here.** Ionosphere has only 33 features and 210 training rows, the RBF SVM handles all of them without overfitting (training 0.9667, validation 0.9571), and most features carry at least some information. There is little noise to remove, and removing features or variance mostly removes signal.

# %% [markdown]
# ### 3.6 Test evaluation of the final SVM (used once)

# %%
final_pipe = CANDIDATES[final_chosen]["pipe"]
rows = []
for part in ("train", "val", "test"):
    rows.append({"Model": final_chosen, "Split": part, **classification_metrics(YI[part], final_pipe.predict(XI[part]))})
save_table(pd.DataFrame(rows), "task2_final_test")
print(f"Test split: {len(YI['test'])} rows; always answering 'good' gives accuracy {(YI['test'] == 1).mean():.4f}")
fig, ax = plt.subplots(figsize=(4, 3.6))
cm = plot_confusion_matrix(YI["test"], final_pipe.predict(XI["test"]), IONO_CLASSES, ax, title=f"{final_chosen}: test")
pd.DataFrame(cm, index=pd.Index(IONO_CLASSES, name="True class"), columns=IONO_CLASSES
             ).to_csv(TABLES_DIR / "task2_final_confusion_test.csv")
print("Test confusion matrix (rows = true class):", cm.tolist())
save_figure(fig, "task2_final_confusion_test")

# %% [markdown]
# **What we see.** On the 71 test rows the final SVM reaches accuracy 0.9577 and macro-F1 0.9533, close to its validation scores (0.9571 and 0.9520) and far above the "always good" baseline (0.6479). It makes 3 errors: 2 bad returns called good and 1 good return called bad. This is the same direction of error as on validation. Training (0.9667), validation and test accuracy are all close, so the model neither overfits nor underfits noticeably. With 71 test rows, one error is worth 1.4 points, so the test score has an uncertainty of a few points.

# %% [markdown]
# ### 3.7 Task 2 summary
# - **11 experiments:** five kernels, four more RBF settings (SVM 4 reused as the baseline), and the best SVM with feature selection and with PCA. Every step was fitted on the training split only, inside one pipeline.
# - **RBF is the right kernel for Ionosphere.** With C = 1 and γ = scale it makes 3 validation errors, against 9–20 for the linear, polynomial and sigmoid kernels.
# - **C and γ control complexity.** Small C or small γ give smooth boundaries and underfit (SVM 6, SVM 8). Large γ gives islands around single points and memorises the training data (SVM 9: training accuracy 1.0, but it predicts "good" for every validation row). Large C narrows the margin (SVM 7: training 0.9905).
# - **Feature selection and PCA did not improve the SVM.** The best settings (20 selected features, 20 components) match or slightly trail all 33 features. PCA needs all measurements anyway.
# - **Final model: RBF SVM, C = 1, γ = scale, all 33 features (SVM 4)**, with test accuracy 0.9577 and macro-F1 0.9533.
# - **Caution:** the validation and test splits have only 70 and 71 rows. Differences of one or two errors (1.4–2.9 points) are not meaningful, so the ranking among SVM 4, SVM 7 and SVM 8, and among all features, F-test and PCA, is uncertain.
