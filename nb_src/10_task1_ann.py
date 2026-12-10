# Section 2: Task 1, artificial neural networks on Dry Bean (classification) and Concrete (regression).

# %% [markdown]
# <a id="task1"></a>
# ## 2. Task 1: Artificial Neural Networks (ANN)
#
# We train six fully connected networks (ANN 1–6) on both Task 1 datasets: Dry Bean (7 classes) and Concrete (strength in MPa). That gives **12 experiments**. ANN 1 is the baseline, and each other model changes one thing: depth (ANN 2), width (ANN 3), the hidden activation (ANN 4 and 5) or dropout (ANN 6). All 12 runs use the same rules: Adam with a learning rate of 0.001, `ReduceLROnPlateau` (factor 0.5, patience 5, minimum 1e-6), early stopping (patience 15, best weights restored), the same improvement threshold of 0.0001 in both callbacks, batch size 32 and at most 300 epochs.

# %% [markdown]
# ### 2.1 Network design for each problem
#
# The inputs are the standardized features (mean and standard deviation from the training split only). For Concrete we also standardize the target with training statistics. This keeps the output numbers small, like the inputs. Every prediction is converted back to MPa before MAE, RMSE and R² are computed.

# %%
# ---- Task 1 data: scale with training statistics only ----
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

bean_rows = SPLITS["Dry Bean"]
bean_scaler = StandardScaler().fit(take(X_bean, bean_rows["train"]))
XB = {part: bean_scaler.transform(take(X_bean, r)).astype("float32") for part, r in bean_rows.items()}
YB = {part: y_bean.to_numpy()[r] for part, r in bean_rows.items()}

conc_rows = SPLITS["Concrete"]
conc_x_scaler = StandardScaler().fit(take(X_conc, conc_rows["train"]))
XC = {part: conc_x_scaler.transform(take(X_conc, r)).astype("float32") for part, r in conc_rows.items()}
YC = {part: y_conc.to_numpy()[r] for part, r in conc_rows.items()}  # MPa
conc_y_scaler = StandardScaler().fit(YC["train"].reshape(-1, 1))
YC_SCALED = {part: conc_y_scaler.transform(y.reshape(-1, 1)).ravel().astype("float32") for part, y in YC.items()}


def concrete_to_mpa(prediction_scaled):
    """Convert standardized Concrete predictions back to MPa."""
    return conc_y_scaler.inverse_transform(np.asarray(prediction_scaled).reshape(-1, 1)).ravel()


print("Feature means after scaling (should be 0 on train, close to 0 elsewhere):")
for name, X in [("Dry Bean", XB), ("Concrete", XC)]:
    print(f"  {name:9s}", {part: round(float(X[part].mean()), 3) for part in X})
print(f"Concrete target scaler (training split): mean {conc_y_scaler.mean_[0]:.2f} MPa, "
      f"standard deviation {conc_y_scaler.scale_[0]:.2f} MPa")

# %%
# ---- Input and output layer of each problem ----
PROBLEMS = {
    "Dry Bean": {"n_inputs": XB["train"].shape[1], "n_outputs": len(BEAN_CLASSES), "output_activation": "softmax",
                 "loss": "sparse_categorical_crossentropy", "metrics": ["accuracy"]},
    "Concrete": {"n_inputs": XC["train"].shape[1], "n_outputs": 1, "output_activation": "linear",
                 "loss": "mse", "metrics": []},
}
design = pd.DataFrame([
    {"Problem": "Dry Bean (7 classes)", "Input neurons": PROBLEMS["Dry Bean"]["n_inputs"],
     "Output neurons": PROBLEMS["Dry Bean"]["n_outputs"], "Output activation": "softmax",
     "Loss": "sparse categorical cross-entropy", "Prediction": "class with the highest probability",
     "Model choice on validation": "macro-F1 (higher is better)"},
    {"Problem": "Concrete (regression)", "Input neurons": PROBLEMS["Concrete"]["n_inputs"],
     "Output neurons": PROBLEMS["Concrete"]["n_outputs"], "Output activation": "linear (none)",
     "Loss": "mean squared error (MSE)", "Prediction": "output value, converted back to MPa",
     "Model choice on validation": "RMSE in MPa (lower is better)"},
])
save_table(design, "task1_design");

# %% [markdown]
# **Why these choices.**
# - **Input neurons = number of features.** Each input neuron receives one feature: 16 shape measurements for Dry Bean, 7 ingredient amounts plus the age for Concrete.
# - **Dry Bean: 7 output neurons with softmax.** There is one neuron per bean variety. Softmax turns the seven outputs into probabilities that are positive and add up to 1, and the predicted class is the one with the highest probability. The loss is **cross-entropy**: it is small when the network gives the true class a high probability and grows very fast when the network is confidently wrong. We use the *sparse* version because the labels are stored as whole numbers 0–6 instead of one-hot vectors; the loss itself is the same.
# - **Concrete: 1 output neuron with no activation (linear).** The strength is one number that can take any value, so the output must not be squeezed into a range, as sigmoid (0 to 1) or tanh (−1 to 1) would do. The loss is the **mean squared error**, the average of the squared differences between prediction and truth. It punishes large errors much more than small ones, and its square root is the RMSE we report. Because the target is standardized, an MSE of 1.0 means "no better than always predicting the training mean".

# %% [markdown]
# ### 2.2 The six configurations and their trainable parameters
#
# A dense layer with *n* inputs and *m* neurons has *n × m* weights plus *m* biases. Dropout has no parameters.

# %%
ANN_CONFIGS = {
    "ANN 1": {"hidden": (64, 64), "activation": "relu", "dropout": 0.0},
    "ANN 2": {"hidden": (64, 64, 64, 64), "activation": "relu", "dropout": 0.0},
    "ANN 3": {"hidden": (128, 128), "activation": "relu", "dropout": 0.0},
    "ANN 4": {"hidden": (64, 64), "activation": "sigmoid", "dropout": 0.0},
    "ANN 5": {"hidden": (64, 64), "activation": "tanh", "dropout": 0.0},
    "ANN 6": {"hidden": (64, 64), "activation": "relu", "dropout": 0.3},
}
ANN_ROLE = {"ANN 1": "baseline", "ANN 2": "deeper", "ANN 3": "wider", "ANN 4": "sigmoid",
            "ANN 5": "tanh", "ANN 6": "dropout 0.3"}
ACTIVATION_NAME = {"relu": "ReLU", "sigmoid": "Sigmoid", "tanh": "Tanh"}


def describe_config(name):
    cfg = ANN_CONFIGS[name]
    text = "-".join(str(u) for u in cfg["hidden"]) + " " + ACTIVATION_NAME[cfg["activation"]]
    return text + (f", dropout {cfg['dropout']}" if cfg["dropout"] else "")


def build_ann(problem, hidden, activation, dropout):
    """Dense network: hidden layers (each followed by dropout if dropout > 0) and the problem's output layer."""
    spec = PROBLEMS[problem]
    layers = [keras.Input(shape=(spec["n_inputs"],))]
    for units in hidden:
        layers.append(keras.layers.Dense(units, activation=activation))
        if dropout > 0:
            layers.append(keras.layers.Dropout(dropout))
    layers.append(keras.layers.Dense(spec["n_outputs"], activation=spec["output_activation"]))
    return keras.Sequential(layers)


def parameter_formula(model):
    parts = []
    for layer in model.layers:
        if isinstance(layer, keras.layers.Dense):
            n_in, n_out = layer.kernel.shape
            parts.append(f"{n_in}·{n_out}+{n_out}")
    return " + ".join(parts)


rows = []
for name, cfg in ANN_CONFIGS.items():
    row = {"Model": name, "Role": ANN_ROLE[name], "Hidden layers": "-".join(str(u) for u in cfg["hidden"]),
           "Activation": ACTIVATION_NAME[cfg["activation"]], "Dropout": cfg["dropout"] or "none"}
    for problem in PROBLEMS:
        model = build_ann(problem, **cfg)
        row[f"Params {problem}"] = count_trainable_params(model)
        row[f"Formula {problem}"] = parameter_formula(model)
    rows.append(row)
ann_architectures = save_table(pd.DataFrame(rows), "task1_architectures", show=False)
display(ann_architectures.drop(columns=["Formula Dry Bean", "Formula Concrete"]))
print("Example (ANN 1, Dry Bean):", ann_architectures.loc[0, "Formula Dry Bean"], "=", ann_architectures.loc[0, "Params Dry Bean"])

# %% [markdown]
# ### 2.3 Training the 12 networks
#
# Each run reports how many epochs it trained, the epoch with the lowest validation loss (whose weights are kept), how often the learning rate was halved and the training time. All runs use the same machine and settings, so the times are comparable within this task.

# %%
ANN_RUNS = {}
DATA = {"Dry Bean": (XB, YB), "Concrete": (XC, YC_SCALED)}
for problem, (X, Y) in DATA.items():
    spec = PROBLEMS[problem]
    for name, cfg in ANN_CONFIGS.items():
        model, hist, info = train_network(lambda: build_ann(problem, **cfg), X["train"], Y["train"], X["val"], Y["val"],
                                          loss=spec["loss"], metrics=spec["metrics"],
                                          batch_size=ANN_BATCH_SIZE, max_epochs=ANN_MAX_EPOCHS)
        drops = hist.index[1:][np.diff(hist["lr"].to_numpy()) < 0]
        info["first_lr_drop_epoch"] = int(drops[0]) if len(drops) else None
        ANN_RUNS[(problem, name)] = {"model": model, "hist": hist, "info": info}
        print(f"{problem:9s} {name} ({describe_config(name):26s}): {info['epochs_run']:3d} epochs, best epoch "
              f"{info['best_epoch']:3d}, {info['lr_drops']} LR drops, {info['train_time_s']:5.1f} s")

gap = max(abs(run["info"]["restored_val_loss"] - run["info"]["best_val_loss"]) for run in ANN_RUNS.values())
print(f"Check: the restored weights reproduce the validation loss of the best epoch in all 12 runs "
      f"(largest difference {gap:.1e}).")
history_long = pd.concat([run["hist"].reset_index().assign(problem=p, model=m) for (p, m), run in ANN_RUNS.items()])
history_long.to_csv(TABLES_DIR / "task1_history.csv", index=False)

# %%
# ---- Validation and training scores of every run ----
def ann_predict(problem, model, part):
    X = DATA[problem][0][part]
    output = model(X, training=False).numpy()  # inference mode: dropout is off
    return output.argmax(axis=1) if problem == "Dry Bean" else concrete_to_mpa(output)


def ann_scores(problem, model, part):
    prediction = ann_predict(problem, model, part)
    if problem == "Dry Bean":
        return classification_metrics(YB[part], prediction), prediction
    return regression_metrics(YC[part], prediction), prediction


ANN_RESULTS = {}
for problem in PROBLEMS:
    rows = []
    for name in ANN_CONFIGS:
        run = ANN_RUNS[(problem, name)]
        val_scores, run["val_pred"] = ann_scores(problem, run["model"], "val")
        train_scores, _ = ann_scores(problem, run["model"], "train")  # inference mode: dropout is off
        info = run["info"]
        row = {"Model": name, "Configuration": describe_config(name), "Params": info["trainable_params"],
               "Epochs run": info["epochs_run"], "Best epoch": info["best_epoch"], "LR drops": info["lr_drops"],
               "First LR drop": info["first_lr_drop_epoch"], "Final LR": info["final_lr"],
               "Time (s)": info["train_time_s"], "Time per epoch (s)": info["time_per_epoch_s"],
               "Best val loss": info["best_val_loss"]}
        row.update({f"val {k}": v for k, v in val_scores.items()})
        row.update({f"train {k}": v for k, v in train_scores.items()})
        rows.append(row)
    ANN_RESULTS[problem] = pd.DataFrame(rows)

# Simple baselines for comparison (no learning)
majority = np.bincount(YB["train"]).argmax()
baseline_bean = classification_metrics(YB["val"], np.full_like(YB["val"], majority))
baseline_conc = regression_metrics(YC["val"], np.full(len(YC["val"]), YC["train"].mean()))

bean_cols = ["Model", "Configuration", "Params", "Epochs run", "Best epoch", "LR drops", "Time (s)",
             "val accuracy", "val precision_macro", "val recall_macro", "val f1_macro", "train accuracy", "train f1_macro"]
conc_cols = ["Model", "Configuration", "Params", "Epochs run", "Best epoch", "LR drops", "Time (s)",
             "val MAE", "val RMSE", "val R2", "train MAE", "train RMSE", "train R2"]
save_table(ANN_RESULTS["Dry Bean"], "task1_results_dry_bean", show=False)
save_table(ANN_RESULTS["Concrete"], "task1_results_concrete", show=False)
print("Dry Bean, validation split (always predicting the majority class:",
      {k: round(v, 4) for k, v in baseline_bean.items()}, ")")
display(ANN_RESULTS["Dry Bean"][bean_cols].round(4))
print("Concrete, validation split, errors in MPa (always predicting the training mean:",
      {k: round(v, 4) for k, v in baseline_conc.items()}, ")")
display(ANN_RESULTS["Concrete"][conc_cols].round(4))

# %% [markdown]
# **What we see.**
# - **Every network learns far more than a trivial guess.** On Dry Bean all six reach a validation accuracy of 0.9379–0.9398 and a macro-F1 of 0.9462–0.9491, against 0.2605 accuracy and 0.0590 macro-F1 for always predicting DERMASON. On Concrete the four ReLU and Tanh networks (ANN 1, 2, 3, 5) reach a validation RMSE of 4.67–4.83 MPa (R² about 0.92–0.93), against 17.46 MPa (R² ≈ 0) for always predicting the training mean.
# - **On Dry Bean the six networks are almost equal.** Their validation accuracies differ by at most 0.0019, which is 5 of the 2,722 validation beans.
# - **On Concrete two settings are clearly worse:** Sigmoid (ANN 4, RMSE 5.69 MPa) and dropout (ANN 6, RMSE 6.27 MPa). Sections 2.6 and 2.7 explain why.
# - **Training length differs a lot.** On Dry Bean the deeper and the wider network stop first (38 and 45 epochs), then ANN 6 (46), Tanh (59) and the baseline (74), and Sigmoid needs the longest (116). On Concrete the runs last 106–236 epochs, except Sigmoid, which reaches the limit of 300 epochs while still improving (2.4 and 2.6).
# - **Training time follows the number of epochs** (Time column). One epoch takes a little over 0.1 s on Dry Bean (8,166 training rows) and about 0.02 s on Concrete (618 rows). On both datasets the longest run is Sigmoid (ANN 4), which also trains for the most epochs. Measured times change slightly from run to run (by up to a few percent), so only large time differences are meaningful.

# %% [markdown]
# ### 2.4 Loss, accuracy and learning-rate curves
#
# Solid lines are training, dashed lines validation. The grey line marks the best epoch (the weights we keep), and the dotted green lines mark the epochs where the learning rate was halved. The training loss is computed while the network is still learning in that epoch (and, for ANN 6, with dropout switched on), so it is not exactly comparable with the validation loss.

# %%
def plot_ann_grid(problem, key, ylabel, logy=False, name=None):
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.6), sharey=True)
    for ax, model_name in zip(axes.flat, ANN_CONFIGS):
        hist = ANN_RUNS[(problem, model_name)]["hist"]
        ax.plot(hist.index, hist[key], color="tab:blue", label="training")
        ax.plot(hist.index, hist[f"val_{key}"], color="tab:orange", linestyle="--", label="validation")
        ax.axvline(ANN_RUNS[(problem, model_name)]["info"]["best_epoch"], color="grey", linewidth=1)
        for epoch in hist.index[1:][np.diff(hist["lr"].to_numpy()) < 0]:
            ax.axvline(epoch, color="tab:green", linestyle=":", linewidth=1)
        ax.set_title(f"{model_name}: {describe_config(model_name)}", fontsize=10)
        ax.set_xlabel("Epoch")
        if logy:
            ax.set_yscale("log")
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    axes[0, 0].legend()
    fig.suptitle(f"{problem}: {ylabel.lower()} per epoch")
    fig.tight_layout()
    save_figure(fig, name)


plot_ann_grid("Dry Bean", "loss", "Cross-entropy loss", logy=True, name="task1_dry_bean_loss_curves")
plot_ann_grid("Dry Bean", "accuracy", "Accuracy", name="task1_dry_bean_accuracy_curves")
plot_ann_grid("Concrete", "loss", "MSE (standardized target)", logy=True, name="task1_concrete_loss_curves")

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), sharey=True)
for ax, problem in zip(axes, PROBLEMS):
    for i, name in enumerate(ANN_CONFIGS):
        hist = ANN_RUNS[(problem, name)]["hist"]
        ax.step(hist.index, hist["lr"] * (1 + 0.04 * i), where="post", label=name)  # tiny offset so lines do not hide each other
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_title(f"{problem}: learning rate per epoch")
axes[0].set_ylabel("Learning rate (log scale)")
axes[1].legend(ncol=2)
fig.tight_layout()
save_figure(fig, "task1_learning_rate_curves")

lr_effect = []
for (problem, name), run in ANN_RUNS.items():
    hist, info = run["hist"], run["info"]
    first = info["first_lr_drop_epoch"]
    before = hist.loc[: first - 1, "val_loss"].min() if first else hist["val_loss"].min()
    lr_effect.append({"Problem": problem, "Model": name, "Epochs run": info["epochs_run"], "LR drops": info["lr_drops"],
                      "First LR drop": first, "Best epoch": info["best_epoch"],
                      "Best val loss before first drop": before, "Best val loss overall": info["best_val_loss"],
                      "Improvement after drops (%)": 100 * (before - info["best_val_loss"]) / before})
print("The vertical axis has a tiny offset per model, so lines with the same learning rate stay visible.")
save_table(pd.DataFrame(lr_effect), "task1_learning_rate_effect");

# %% [markdown]
# **What we see.**
# - **Most learning happens early.** In every run the validation loss falls fastest in the first 10–20 epochs and then changes slowly. For example, the validation loss of ANN 1 on Dry Bean is 0.2384 after epoch 1, 0.1837 after epoch 10 and at best 0.1737.
# - **What the learning-rate drops do.** When the validation loss has not improved for 5 epochs, the step size is halved. Smaller steps let the network settle into a narrow valley of the loss instead of jumping back and forth across it, like slowing down to park a car. In the table, the best validation loss after the first drop is lower than before it in every run that had a drop, by 0.8% (Dry Bean ANN 5) up to 28.3% (Concrete ANN 2). On Concrete, ANN 2 and ANN 3 show the effect clearly: their training loss jumps up around epochs 30–40 and 60–65, the learning rate is halved, and the curves become smooth again.
# - **How training ends.** Every run except Sigmoid on Concrete is stopped by early stopping: 15 epochs pass without the validation loss falling by more than 0.0001. Before that, the learning rate was halved 3 to 9 times. Each halving gives the network a new chance to improve with smaller steps. When even the smaller steps bring no further gain, training stops, and the weights of the best epoch are restored.
# - **Same threshold in both callbacks (an unsuccessful first attempt).** In a first version, early stopping used Keras' default `min_delta` of 0 and counted *every* improvement, however tiny, while the scheduler only counts improvements above 0.0001. At the minimum learning rate the validation loss still crept down by tiny amounts, so the scheduler kept seeing a plateau while early stopping kept resetting its counter. Many runs then continued to the limit of 300 epochs without any visible gain. We therefore gave early stopping the same threshold as the scheduler (0.0001). The scheduler itself is unchanged. This shortened the long runs, and the choice of the final models stayed the same.
# - **The exception is Sigmoid on Concrete (ANN 4).** It never triggered a learning-rate drop, and its validation loss was still falling steadily at epoch 300 (0.1375 at epoch 200, 0.1169 at epoch 300). This network really was still learning when the epoch limit stopped it (see 2.6).

# %% [markdown]
# ### 2.5 Depth (ANN 1 vs ANN 2) and width (ANN 1 vs ANN 3)

# %%
def compare(models, problem):
    df = ANN_RESULTS[problem].set_index("Model").loc[models].reset_index()
    if problem == "Dry Bean":
        cols = ["Model", "Configuration", "Params", "Epochs run", "Best epoch", "Time (s)", "Time per epoch (s)",
                "train f1_macro", "val f1_macro", "val accuracy"]
        df["Gap train-val F1"] = df["train f1_macro"] - df["val f1_macro"]
    else:
        cols = ["Model", "Configuration", "Params", "Epochs run", "Best epoch", "Time (s)", "Time per epoch (s)",
                "train RMSE", "val RMSE", "val MAE", "val R2"]
        df["Gap val-train RMSE"] = df["val RMSE"] - df["train RMSE"]
    return df[cols + [df.columns[-1]]]


for problem in PROBLEMS:
    print(problem)
    save_table(compare(["ANN 1", "ANN 2", "ANN 3"], problem),
               f"task1_depth_width_{problem.lower().replace(' ', '_')}")

# %% [markdown]
# **What we see.**
# - **Dry Bean: neither depth nor width helps.** ANN 1 (5,703 parameters), ANN 2 (twice as deep, 14,023) and ANN 3 (twice as wide, 19,591) reach a validation macro-F1 of 0.9475, 0.9462 and 0.9470. The bootstrap check in 2.9 shows that these differences are within chance. Two hidden layers of 64 neurons are already enough for 16 features. Most remaining errors are SIRA and DERMASON beans that look alike (2.8), and more neurons cannot separate them (likely explanation, not tested).
# - **Concrete: a small, uncertain gain.** The bigger networks have a slightly lower validation RMSE (ANN 2: 4.74 MPa, ANN 3: 4.67 MPa, ANN 1: 4.83 MPa), but the 95% bootstrap intervals of these differences contain 0 (2.9). We therefore cannot call them better.
# - **Bigger networks need fewer epochs, but each epoch costs more.** On Dry Bean ANN 2 and ANN 3 reach their best epoch at 23 and 30, against 59 for ANN 1, so they finish sooner in total (Time column in 2.3), even though each of their epochs takes longer. On Concrete they also stop earlier (144 and 110 epochs against 169). Each update changes many more weights, so fewer passes over the data are needed (likely explanation, not tested).
# - **Overfitting.** On Dry Bean the training and validation scores are almost the same for all three (gap in macro-F1 0.0060–0.0069), so there is no overfitting. On Concrete all three fit the training data clearly better than the validation data (training RMSE 2.65–2.73 MPa, validation RMSE 4.67–4.83 MPa). That is moderate overfitting, but the gap does not grow with the size of the network (1.94–2.11 MPa), and early stopping keeps the validation loss from rising.

# %% [markdown]
# ### 2.6 Hidden activation: ReLU (ANN 1), Sigmoid (ANN 4) and Tanh (ANN 5)
#
# Besides the final scores we look at *how fast* each network learns: the validation loss after a few epochs, the best epoch, and the size of the gradients at the very first training step. The gradient tells each weight how much to change, so small gradients mean slow learning.

# %%
for problem in PROBLEMS:
    print(problem)
    save_table(compare(["ANN 1", "ANN 4", "ANN 5"], problem), f"task1_activation_{problem.lower().replace(' ', '_')}")

rows = []
for problem in PROBLEMS:
    for name in ["ANN 1", "ANN 4", "ANN 5"]:
        hist = ANN_RUNS[(problem, name)]["hist"]
        row = {"Problem": problem, "Model": name, "Activation": ACTIVATION_NAME[ANN_CONFIGS[name]["activation"]]}
        for epoch in (1, 5, 10, 25, 50):
            row[f"val loss @ {epoch}"] = hist["val_loss"].get(epoch, np.nan)
        row["Best val loss"] = ANN_RUNS[(problem, name)]["info"]["best_val_loss"]
        row["Best epoch"] = ANN_RUNS[(problem, name)]["info"]["best_epoch"]
        rows.append(row)
save_table(pd.DataFrame(rows), "task1_activation_convergence");

# %%
def initial_gradient_size(problem, cfg, n_rows=1024):
    """Mean absolute gradient of each layer's weight matrix at the first training step (same data, same seed)."""
    keras.utils.set_random_seed(RANDOM_STATE)
    model = build_ann(problem, **cfg)
    X, Y = DATA[problem]
    x = X["train"][:n_rows]
    y = Y["train"][:n_rows] if problem == "Dry Bean" else Y["train"][:n_rows].reshape(-1, 1)
    loss_fn = keras.losses.get(PROBLEMS[problem]["loss"])
    with tf.GradientTape() as tape:
        loss = tf.reduce_mean(loss_fn(y, model(x, training=True)))
    grads = tape.gradient(loss, model.trainable_weights)
    return [float(tf.reduce_mean(tf.abs(g))) for w, g in zip(model.trainable_weights, grads) if len(w.shape) == 2]


rows = []
for problem in PROBLEMS:
    for name in ["ANN 1", "ANN 4", "ANN 5"]:
        g = initial_gradient_size(problem, ANN_CONFIGS[name])
        rows.append({"Problem": problem, "Model": name, "Activation": ACTIVATION_NAME[ANN_CONFIGS[name]["activation"]],
                     "Hidden layer 1": g[0], "Hidden layer 2": g[1], "Output layer": g[2]})
print("Mean absolute gradient of the weights at the first training step (1,024 training rows, same starting seed)")
save_table(pd.DataFrame(rows), "task1_initial_gradients", decimals=6);

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
for ax, problem in zip(axes, PROBLEMS):
    for name, color in [("ANN 1", "tab:blue"), ("ANN 4", "tab:red"), ("ANN 5", "tab:purple")]:
        hist = ANN_RUNS[(problem, name)]["hist"]
        label = ACTIVATION_NAME[ANN_CONFIGS[name]["activation"]]
        ax.plot(hist.index, hist["val_loss"], color=color, label=f"{name} ({label}) validation")
        ax.plot(hist.index, hist["loss"], color=color, alpha=0.35, linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_title(f"{problem}: ReLU vs Sigmoid vs Tanh (dashed = training)")
    ax.set_yscale("log")
axes[0].set_xlim(0, 60)
axes[0].set_title("Dry Bean, first 60 epochs: ReLU vs Sigmoid vs Tanh (dashed = training)")
axes[0].set_ylabel("Loss (log scale)")
axes[0].legend()
fig.tight_layout()
save_figure(fig, "task1_activation_curves")

# %% [markdown]
# **What we see.**
# - **Final quality.** On Dry Bean the three activations end equal: macro-F1 0.9475 (ReLU), 0.9476 (Sigmoid) and 0.9480 (Tanh), a tie in 2.9. On Concrete Sigmoid is clearly worse: RMSE 5.69 MPa against 4.83 MPa for both ReLU and Tanh. Its bootstrap interval in 2.9 lies entirely above 0, from +0.47 to +1.62 MPa.
# - **Speed of learning.** Sigmoid starts slowest on both datasets. After one epoch its validation loss is 0.7276 on Dry Bean (ReLU 0.2384, Tanh 0.2364) and 1.0385 on Concrete, which is no better than predicting the mean (ReLU 0.5959, Tanh 0.4337). After 50 epochs, Sigmoid on Concrete is still at 0.2561, while ReLU is at 0.0982. On Dry Bean Sigmoid catches up, but it needs more epochs (best epoch 101, against 59 for ReLU and 44 for Tanh). Tanh is as fast as ReLU on Dry Bean and slower on Concrete (best epoch 221 against 154), but both end at the same level.
# - **Why: the gradients.** At the first training step, the weights of the first hidden layer get a mean gradient of 0.0019 with Sigmoid, against 0.0143 with ReLU and 0.0234 with Tanh on Dry Bean (Concrete: 0.0038, 0.0275 and 0.0582). With Sigmoid, only the output layer receives a large gradient (0.0375 against 0.0170 for ReLU). The signal shrinks on its way back to the first layer. The slope of the sigmoid is at most 0.25, and its outputs are always positive (around 0.5), so every layer the error signal passes through makes it weaker. This is the **vanishing gradient** problem. Tanh has a slope of up to 1 and outputs centred at 0. ReLU has a slope of exactly 1 for every positive input, so the signal passes through unchanged.
# - **Underfitting, not a lack of capacity.** On Concrete Sigmoid has the same number of parameters as ReLU and Tanh, yet even its training RMSE stays high (5.19 MPa, against 2.71 and 3.50 MPa). The network was simply too slow to learn within 300 epochs. On Dry Bean its training F1 (0.9448) is even slightly below its validation F1 (0.9476), which also points to a network that has not fully fitted the training data.
# - **Suitability.** ReLU is the best default for hidden layers here: it learns fast, it is cheap to compute, and its gradient does not vanish for positive inputs. Tanh also works well in these small, two-layer networks. Sigmoid is better kept for output layers that must produce a probability between 0 and 1, not for hidden layers.

# %% [markdown]
# ### 2.7 Dropout: ANN 1 vs ANN 6
#
# Dropout switches off a random 30% of the hidden neurons in every training step. To measure overfitting fairly we evaluate the training split *after* training, with dropout off, exactly like the validation split.

# %%
for problem in PROBLEMS:
    print(problem)
    save_table(compare(["ANN 1", "ANN 6"], problem), f"task1_dropout_{problem.lower().replace(' ', '_')}")

fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
for ax, problem in zip(axes, PROBLEMS):
    for name, color in [("ANN 1", "tab:blue"), ("ANN 6", "tab:green")]:
        hist = ANN_RUNS[(problem, name)]["hist"]
        ax.plot(hist.index, hist["val_loss"], color=color, label=f"{name} validation")
        ax.plot(hist.index, hist["loss"], color=color, linestyle="--", alpha=0.6, label=f"{name} training")
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_title(f"{problem}: without and with dropout")
    ax.legend()
axes[0].set_ylabel("Loss (log scale)")
fig.tight_layout()
save_figure(fig, "task1_dropout_curves")

# %%
# Why dropout is switched off at inference: the same five validation beans, predicted three times
model6 = ANN_RUNS[("Dry Bean", "ANN 6")]["model"]
x5 = XB["val"][:5]
for mode in (True, False):
    runs = [model6(x5, training=mode).numpy().max(axis=1) for _ in range(3)]
    print(f"training={mode!s:5s} -> highest class probability of 5 beans, three calls:",
          [[round(float(p), 3) for p in r] for r in runs], "| identical:", all(np.array_equal(runs[0], r) for r in runs))

# %% [markdown]
# **What we see.**
# - **Dry Bean: dropout closes the small gap, but the score stays the same.** ANN 6 reaches a validation macro-F1 of 0.9491 against 0.9475 for ANN 1, which is a tie (2.9). Its training F1 (measured with dropout off) falls from 0.9545 to 0.9483, so the gap between training and validation shrinks from 0.0069 to −0.0008. There was very little overfitting to remove.
# - **Concrete: dropout clearly hurts.** The validation RMSE rises from 4.83 to 6.27 MPa and the training RMSE from 2.71 to 5.30 MPa. The network now **underfits**. With only 618 training mixtures and 64 neurons per layer, switching off 30% of the neurons in every step adds so much noise that the network cannot learn the precise curve a regression needs. Its predictions are pulled towards the middle: weak mixtures are over-predicted and strong ones under-predicted (2.8). Training stopped after 106 epochs because the validation loss had stopped improving.
# - **The training curve lies above the validation curve** for ANN 6. During training 30% of the neurons are missing, which makes the network look worse than it is. Validation always uses the full network.
# - **When dropout helps.** Dropout is useful when a network is large compared with the amount of data and starts to memorise it, which shows as a training score far above the validation score. Dropout stops the network from relying on any single neuron, like a team in which every player must be able to cover for a missing teammate. With 64-64 networks and early stopping, neither dataset showed strong overfitting. Dropout therefore had little to fix on Dry Bean and took away capacity that the network needed on Concrete.
# - **Why dropout is switched off at inference.** In the cell above, with `training=True` the same five beans get different probabilities on each call (for example 0.975, 0.997 and 0.999 for the first bean), so a prediction would depend on luck. With `training=False` all neurons are used and the three calls are identical. During training, Keras multiplies the kept neurons by 1 / (1 − 0.3), so at inference the full network gives outputs on the same scale. The full network then acts like the average of the many thinned networks seen in training.

# %% [markdown]
# ### 2.8 Confusion matrices and predictions on the validation split

# %%
fig, axes = plt.subplots(2, 3, figsize=(15, 9.5))
short = [c[:4] for c in BEAN_CLASSES]
val_cms = {}
for ax, name in zip(axes.flat, ANN_CONFIGS):
    run = ANN_RUNS[("Dry Bean", name)]
    f1 = ANN_RESULTS["Dry Bean"].set_index("Model").loc[name, "val f1_macro"]
    val_cms[name] = plot_confusion_matrix(YB["val"], run["val_pred"], short, ax,
                                          title=f"{name} ({describe_config(name)}), F1 {f1:.3f}")
pd.DataFrame([{"Model": name, "True class": BEAN_CLASSES[i], **{BEAN_CLASSES[j]: int(cm[i, j]) for j in range(len(BEAN_CLASSES))}}
              for name, cm in val_cms.items() for i in range(len(BEAN_CLASSES))]
             ).to_csv(TABLES_DIR / "task1_dry_bean_confusion_val.csv", index=False)
fig.suptitle("Dry Bean: validation confusion matrices (BARB = BARBUNYA, BOMB = BOMBAY, DERM = DERMASON)")
fig.tight_layout()
save_figure(fig, "task1_dry_bean_confusion_val")

errors = pd.DataFrame(
    {name: pd.Series(YB["val"][ANN_RUNS[("Dry Bean", name)]["val_pred"] != YB["val"]]).map(dict(enumerate(BEAN_CLASSES))).value_counts()
     for name in ANN_CONFIGS}).fillna(0).astype(int)
errors.index.name = "True class of the misclassified beans"
print("Validation errors per true class")
save_table(errors.reset_index(), "task1_dry_bean_errors_per_class");
train_beans = take(X_bean, bean_rows["train"]).assign(Class=[BEAN_CLASSES[c] for c in YB["train"]])
print("Mean Area (pixels) per class on the training split:",
      {k: int(round(v)) for k, v in train_beans.groupby("Class")["Area"].mean().sort_values().items()})

# %%
fig, axes = plt.subplots(2, 3, figsize=(13, 8.4), sharex=True, sharey=True)
for ax, name in zip(axes.flat, ANN_CONFIGS):
    run = ANN_RUNS[("Concrete", name)]
    rmse = ANN_RESULTS["Concrete"].set_index("Model").loc[name, "val RMSE"]
    ax.scatter(YC["val"], run["val_pred"], s=10, alpha=0.6)
    ax.plot([0, 85], [0, 85], color="grey", linestyle="--", linewidth=1)
    ax.set_title(f"{name} ({describe_config(name)}), RMSE {rmse:.2f}", fontsize=10)
    ax.set_xlabel("True strength (MPa)")
for ax in axes[:, 0]:
    ax.set_ylabel("Predicted strength (MPa)")
fig.suptitle("Concrete: predicted vs true strength on the validation split (dashed = perfect prediction)")
fig.tight_layout()
save_figure(fig, "task1_concrete_pred_vs_true_val")

# %% [markdown]
# **What we see.**
# - **The same mistakes in all six networks.** The largest error is SIRA beans predicted as DERMASON (43–52 per network), followed by DERMASON predicted as SIRA (27–36). The true SIRA beans alone account for 57–70 errors in every network. The next mix-up is BARBUNYA ↔ CALI (10–14 BARBUNYA beans predicted as CALI, 7–12 the other way round). BOMBAY is never confused: all 105 validation BOMBAY beans are correct in every network. BOMBAY beans are by far the largest (mean Area about 173,000 pixels on the training split, against at most about 75,000 for any other variety), so size alone already separates them (likely explanation, not tested).
# - **The confusions come from the data, not from the architecture.** Because six quite different networks make the same mistakes, these beans are probably very similar in all 16 shape measurements. A different network would not separate them; better features might (likely explanation, not tested).
# - **Concrete:** the ReLU and Tanh networks lie close to the diagonal over the whole range. All networks under-predict some of the strongest mixtures (above about 70 MPa), where there are few training examples. ANN 6 (dropout) pulls its predictions towards the middle: low strengths are predicted too high and high strengths too low, which is the typical pattern of underfitting.

# %% [markdown]
# ### 2.9 Final model choice (validation only) and test evaluation
#
# The validation split decides. Because we have no cross-validation, we need another way to tell a real difference from luck. We **bootstrap the validation split**: we draw 2,722 (Dry Bean) or 206 (Concrete) validation rows *with replacement*, 1,000 times, and recompute each model's score on every draw. No model is retrained, so this is not cross-validation; it only shows how much the validation score would move with a slightly different validation set. If the 95% interval of the difference to the best model contains 0, the two models are **tied**. Among tied models we choose the one with the fewest trainable parameters (the simplest), and among equally large models the one with the better validation score.

# %%
def bootstrap_vs_best(problem, n_boot=1000):
    rng = np.random.default_rng(RANDOM_STATE)
    y_true = YB["val"] if problem == "Dry Bean" else YC["val"]
    preds = {name: ANN_RUNS[(problem, name)]["val_pred"] for name in ANN_CONFIGS}
    if problem == "Dry Bean":
        score = lambda y, p: f1_score(y, p, average="macro")  # higher is better
    else:
        score = lambda y, p: -np.sqrt(np.mean((y - p) ** 2))  # minus RMSE, so higher is better
    full = {name: score(y_true, p) for name, p in preds.items()}
    best = max(full, key=full.get)
    draws = rng.integers(0, len(y_true), size=(n_boot, len(y_true)))
    diffs = {name: np.array([score(y_true[d], p[d]) - score(y_true[d], preds[best][d]) for d in draws])
             for name, p in preds.items()}
    rows = []
    for name in ANN_CONFIGS:
        low, high = np.percentile(diffs[name], [2.5, 97.5])
        sign = 1 if problem == "Dry Bean" else -1  # report RMSE differences in MPa (positive = worse)
        rows.append({"Model": name, "Configuration": describe_config(name),
                     "Params": ANN_RUNS[(problem, name)]["info"]["trainable_params"],
                     "val score": sign * full[name], "Difference to best": sign * (full[name] - full[best]),
                     "95% interval low": sign * (low if sign == 1 else high),
                     "95% interval high": sign * (high if sign == 1 else low),
                     "Tied with best": bool(low <= 0 <= high) or name == best})
    table = pd.DataFrame(rows)
    tied = table[table["Tied with best"]]
    better = tied["val score"] if problem == "Dry Bean" else -tied["val score"]
    chosen = tied.assign(_b=better).sort_values(["Params", "_b"], ascending=[True, False]).iloc[0]["Model"]
    return table, best, chosen


FINAL_ANN = {}
for problem in PROBLEMS:
    table, best, chosen = bootstrap_vs_best(problem)
    FINAL_ANN[problem] = chosen
    metric = "macro-F1" if problem == "Dry Bean" else "RMSE (MPa)"
    print(f"{problem}: validation {metric}. Best single score: {best}. Chosen model: {chosen}")
    save_table(table, f"task1_selection_{problem.lower().replace(' ', '_')}")

# %%
# ---- The ONLY use of the Task 1 test splits: the two chosen models ----
rows = []
for problem, name in FINAL_ANN.items():
    model = ANN_RUNS[(problem, name)]["model"]
    for part in ("train", "val", "test"):
        scores, pred = ann_scores(problem, model, part)
        rows.append({"Problem": problem, "Model": f"{name} ({describe_config(name)})", "Split": part, **scores})
        if part == "test":
            ANN_RUNS[(problem, name)]["test_pred"] = pred
final_test = pd.DataFrame(rows)
save_table(final_test[final_test["Problem"] == "Dry Bean"].dropna(axis=1), "task1_final_dry_bean")
save_table(final_test[final_test["Problem"] == "Concrete"].dropna(axis=1), "task1_final_concrete")
print("Test-split baselines: majority class accuracy",
      round(accuracy_score(YB["test"], np.full_like(YB["test"], majority)), 4),
      "| training-mean prediction RMSE", round(regression_metrics(YC["test"], np.full(len(YC["test"]), YC["train"].mean()))["RMSE"], 4), "MPa")

fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
name = FINAL_ANN["Dry Bean"]
test_cm = plot_confusion_matrix(YB["test"], ANN_RUNS[("Dry Bean", name)]["test_pred"], short, axes[0],
                                title=f"Dry Bean, {name}: test confusion matrix")
pd.DataFrame(test_cm, index=pd.Index(BEAN_CLASSES, name="True class"), columns=BEAN_CLASSES
             ).to_csv(TABLES_DIR / "task1_dry_bean_confusion_test.csv")
name = FINAL_ANN["Concrete"]
axes[1].scatter(YC["test"], ANN_RUNS[("Concrete", name)]["test_pred"], s=12, alpha=0.6)
axes[1].plot([0, 85], [0, 85], color="grey", linestyle="--", linewidth=1)
axes[1].set_xlabel("True strength (MPa)")
axes[1].set_ylabel("Predicted strength (MPa)")
axes[1].set_title(f"Concrete, {name}: test predictions")
fig.tight_layout()
save_figure(fig, "task1_final_test")

# %% [markdown]
# **What we see.**
# - **Dry Bean: all six networks are tied.** Every 95% interval contains 0, and the widest reaches about −0.007 macro-F1. Four of the tied networks have the smallest size (5,703 parameters: ANN 1, 4, 5 and 6), and among them ANN 6 has the best validation macro-F1 (0.9491). **We choose ANN 6**, but ANN 5 (0.9480) or ANN 1 (0.9475) would be equally good choices. The validation data cannot separate them.
# - **Concrete: three networks are tied with the best one.** ANN 3 has the lowest validation RMSE (4.67 MPa). ANN 1, 2 and 5 are tied with it, while ANN 4 (Sigmoid) and ANN 6 (dropout) are clearly worse: their intervals lie entirely above 0 (+0.47 to +1.62 and +1.18 to +1.99 MPa). Among the tied networks, ANN 1 and ANN 5 are the smallest (4,801 parameters), and ANN 1 has the lower RMSE (4.8264 against 4.8273). **We choose ANN 1.** We give up 0.16 MPa of validation RMSE in exchange for a network with 3.7 times fewer parameters than ANN 3.
# - **Test results (used once).** Dry Bean, ANN 6: test accuracy 0.9232 and macro-F1 0.9346 (validation 0.9398 and 0.9491). Concrete, ANN 1: test RMSE 5.40 MPa, MAE 3.70 MPa and R² 0.887 (validation 4.83 MPa, 3.23 MPa and 0.924). Both remain far above the simple baselines on the test split (accuracy 0.2604 for the majority class, RMSE 16.05 MPa for the training mean).
# - **Both test scores are somewhat lower than the validation scores.** There are two likely explanations, neither of them tested. First, we chose the model that looked best on validation, so its validation score is a little optimistic ("winner's luck"). Second, chance decides which rows land in the test split: the Dry Bean test split has 59 SIRA beans predicted as DERMASON, against 52 in validation. For Concrete, R² is also lower partly because the test strengths vary less (standard deviation 16.09 against 17.50 MPa, see 1.4), and R² compares the error with that variation. The error pattern on the test split is the same as on validation: SIRA ↔ DERMASON is the main confusion, and the strongest mixtures are under-predicted.

# %% [markdown]
# ### 2.10 Task 1 summary
# - **12 experiments, one set of rules.** Six networks on two datasets, all trained with Adam, the same scheduler, early stopping (both callbacks with the same improvement threshold of 0.0001), batch size 32 and at most 300 epochs. Every network beats the trivial baselines by a wide margin.
# - **Dry Bean: the architecture hardly matters.** All six networks are tied on validation (macro-F1 0.9462–0.9491). The limit is in the data: SIRA and DERMASON beans overlap. Final choice: **ANN 6** (64-64 ReLU, dropout 0.3), with test accuracy 0.9232 and macro-F1 0.9346.
# - **Concrete: ReLU and Tanh networks tie, Sigmoid and dropout are worse.** Final choice: **ANN 1** (64-64 ReLU, the smallest of the tied networks), with test RMSE 5.40 MPa and R² 0.887.
# - **Depth and width** gave no reliable gain. Bigger networks needed fewer epochs on Dry Bean but have 2.5–3.7 times more parameters.
# - **Activation:** Sigmoid suffers from vanishing gradients (the first-layer gradient is about 7.5 times smaller than with ReLU on Dry Bean). It learns slowly and underfits Concrete within 300 epochs. ReLU is the best default, and Tanh is close behind.
# - **Dropout** helps only when a network overfits. Here it was neutral on Dry Bean and caused underfitting on Concrete.
# - **Overfitting and underfitting.** There is no overfitting on Dry Bean (train ≈ validation). On Concrete there is moderate overfitting (training RMSE about 2.7 MPa against 4.7–4.8 MPa on validation), which early stopping keeps under control. Sigmoid and dropout underfit Concrete.
# - **An unsuccessful first attempt:** with Keras' default threshold of 0 for early stopping, several runs continued at the minimum learning rate until epoch 300 without real gain. Giving early stopping the scheduler's threshold (0.0001) fixed this and left the model choice unchanged.
