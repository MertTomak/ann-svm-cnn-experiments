# Section 4: Task 3, convolutional neural networks on the MNIST sample.

# %% [markdown]
# <a id="task3"></a>
# ## 4. Task 3: Convolutional Neural Networks (CNN)
#
# We train three CNNs from scratch (no pretrained weights) on the 10,000-image MNIST sample. Then we take the best one, remove its classification head, freeze it, and train three other classifiers on the feature vectors it produces. That gives **6 experiments**. All networks use the same rules as in Task 1 (Adam 0.001, `ReduceLROnPlateau`, early stopping with the same 0.0001 threshold), with batch size 64 and at most 300 epochs.

# %% [markdown]
# ### 4.1 How a CNN works, and the three architectures
#
# - **Convolution and filters.** A filter (kernel) is a small grid of weights, here 3 × 3, that slides over the image. At every position it multiplies the 9 pixels under it by its 9 weights and adds them up (plus a bias). The result is a new image, a **feature map**, that is bright where the image looks like the filter's pattern, for example a short vertical edge. A layer with 16 filters produces 16 feature maps. In deeper layers each filter looks at all feature maps of the previous layer at once, so it can combine edges into corners, loops and strokes.
# - **Kernel size** is the size of that window. 3 × 3 is small and cheap, and stacking several 3 × 3 layers lets later layers see larger areas.
# - **Activation (ReLU)** sets negative values to 0 after each convolution. This makes the network non-linear, so it can combine patterns instead of only adding them up (see Task 1, 2.6).
# - **Padding "same"** adds a border of zeros around the input so that the output has the same width and height (28 × 28 stays 28 × 28). Without padding, every 3 × 3 convolution would shrink the image by 2 pixels and lose its edges.
# - **Stride 1** moves the filter one pixel at a time, so no position is skipped.
# - **Max pooling (2 × 2, stride 2)** keeps only the largest value in every 2 × 2 square. This halves width and height (28 → 14 → 7 → 3), makes the network cheaper, and makes it less sensitive to small shifts of the digit. Pooling has no weights.
# - **Feature vector.** After the last block, **global average pooling (GAP)** replaces each feature map by its average. One number per filter remains, so the image becomes a vector of 32 (CNN 1) or 64 (CNN 2, CNN 3) numbers. Each number says how strongly one learned pattern appears somewhere in the image.
# - **Classification head.** A dense layer with 64 ReLU neurons combines these numbers, and a dense output layer with **10 neurons and softmax** turns them into 10 probabilities that add up to 1, one per digit. As for Dry Bean, the loss is **(sparse) categorical cross-entropy**, which is small when the true digit gets a high probability and large when the network is confidently wrong. The labels are stored as the numbers 0–9.

# %%
# ---- Task 3 data: pixels scaled to 0-1, shape 28 x 28 x 1 ----
from sklearn.ensemble import RandomForestClassifier

mnist_rows = SPLITS["MNIST"]
XM = {part: (X_mnist[r][..., None] / 255.0).astype("float32") for part, r in mnist_rows.items()}
YM = {part: y_mnist[r] for part, r in mnist_rows.items()}
print({part: XM[part].shape for part in XM}, "| pixel range", float(XM["train"].min()), "-", float(XM["train"].max()))

CNN_CONFIGS = {"CNN 1": (16, 32), "CNN 2": (16, 32, 64), "CNN 3": (32, 64)}
CNN_ROLE = {"CNN 1": "baseline", "CNN 2": "deeper, 3 blocks", "CNN 3": "more filters"}


def build_cnn(filters):
    """Conv blocks (3x3, same padding, stride 1, ReLU, then 2x2 max pooling) -> GAP -> Dense 64 ReLU -> Dense 10 softmax."""
    layers = [keras.Input(shape=(28, 28, 1), name="image")]
    for i, n_filters in enumerate(filters, start=1):
        layers.append(keras.layers.Conv2D(n_filters, kernel_size=3, strides=1, padding="same", activation="relu",
                                          name=f"block{i}_conv"))
        layers.append(keras.layers.MaxPooling2D(pool_size=2, strides=2, name=f"block{i}_pool"))
    layers += [keras.layers.GlobalAveragePooling2D(name="gap"),
               keras.layers.Dense(64, activation="relu", name="head_dense"),
               keras.layers.Dense(10, activation="softmax", name="output")]
    return keras.Sequential(layers)


def layer_table(model, model_name):
    """Output shape, trainable parameters, receptive field and multiply-adds per image for every layer."""
    rows = [{"Model": model_name, "Layer": "image", "Type": "Input", "Output shape": "28 × 28 × 1",
             "Trainable params": 0, "Calculation": "–", "Receptive field (pixels)": 1, "Multiply-adds per image": 0}]
    rf, jump = 1, 1  # receptive field of one output position, and the step between neighbouring positions
    for layer in model.layers:
        out = layer.output.shape[1:]
        shape = " × ".join(str(d) for d in out)
        params = int(sum(np.prod(w.shape) for w in layer.trainable_weights))
        if isinstance(layer, keras.layers.Conv2D):
            n_in, n_out = layer.kernel.shape[2], layer.kernel.shape[3]
            calc = f"3·3·{n_in}·{n_out} + {n_out}"
            rf += 2 * jump
            macs = int(out[0] * out[1] * 9 * n_in * n_out)
        elif isinstance(layer, keras.layers.MaxPooling2D):
            calc, macs = "no weights", 0
            rf += jump
            jump *= 2
        elif isinstance(layer, keras.layers.Dense):
            n_in, n_out = layer.kernel.shape
            calc, macs = f"{n_in}·{n_out} + {n_out}", int(n_in * n_out)
        else:
            calc, macs = "no weights", 0
        rows.append({"Model": model_name, "Layer": layer.name, "Type": type(layer).__name__, "Output shape": shape,
                     "Trainable params": params, "Calculation": calc,
                     "Receptive field (pixels)": rf if not isinstance(layer, (keras.layers.GlobalAveragePooling2D,
                                                                             keras.layers.Dense)) else "whole image",
                     "Multiply-adds per image": macs})
    return pd.DataFrame(rows)


cnn_layers = pd.concat([layer_table(build_cnn(f), name) for name, f in CNN_CONFIGS.items()], ignore_index=True)
save_table(cnn_layers, "task3_layers", show=False)
for name in CNN_CONFIGS:
    part = cnn_layers[cnn_layers["Model"] == name].drop(columns="Model")
    print(f"{name} ({CNN_ROLE[name]}): {part['Trainable params'].sum():,} trainable parameters, "
          f"{part['Multiply-adds per image'].sum():,} multiply-adds per image")
    display(part.reset_index(drop=True))

# %%
def draw_architecture(ax, model_name):
    """A simple block diagram: one box per layer, with the output shape under it."""
    part = cnn_layers[cnn_layers["Model"] == model_name].reset_index(drop=True)
    colors = {"Input": "#e0e0e0", "Conv2D": "#9ecae1", "MaxPooling2D": "#fdd0a2", "GlobalAveragePooling2D": "#c7e9c0",
              "Dense": "#dadaeb"}
    labels = {"Input": "Input", "MaxPooling2D": "Max pool\n2×2, s2", "GlobalAveragePooling2D": "Global avg\npool"}
    for i, row in part.iterrows():
        if row["Type"] == "Conv2D":
            text = f"Conv 3×3\n{row['Output shape'].split(' × ')[-1]} filters\nReLU"
        elif row["Type"] == "Dense":
            text = "Dense 64\nReLU" if row["Layer"] == "head_dense" else "Dense 10\nsoftmax"
        else:
            text = labels[row["Type"]]
        ax.add_patch(plt.Rectangle((i * 1.25, 0), 1.05, 1, facecolor=colors[row["Type"]], edgecolor="black"))
        ax.text(i * 1.25 + 0.525, 0.5, text, ha="center", va="center", fontsize=7.5)
        ax.text(i * 1.25 + 0.525, -0.18, row["Output shape"], ha="center", va="top", fontsize=7)
        if i > 0:
            ax.annotate("", xy=(i * 1.25, 0.5), xytext=(i * 1.25 - 0.2, 0.5), arrowprops={"arrowstyle": "->"})
    ax.set_xlim(-0.1, len(part) * 1.25)
    ax.set_ylim(-0.5, 1.15)
    ax.axis("off")
    total = part["Trainable params"].sum()
    ax.set_title(f"{model_name} ({CNN_ROLE[model_name]}): {total:,} trainable parameters", loc="left", fontsize=10)


fig, axes = plt.subplots(3, 1, figsize=(14, 6.3))
for ax, name in zip(axes, CNN_CONFIGS):
    draw_architecture(ax, name)
fig.suptitle("Architectures of the three CNNs (output shape under each layer)")
fig.tight_layout()
save_figure(fig, "task3_architectures")

# %% [markdown]
# **What we see.**
# - **Where the parameters are.** CNN 1 has 7,562 trainable parameters, CNN 3 23,626 and CNN 2 28,106. A 3 × 3 convolution with *a* input maps and *b* filters has 3·3·*a*·*b* weights plus *b* biases, so the number of parameters grows with the product of the filter counts. The single largest layer is the convolution from 32 to 64 maps (18,496 parameters). It is 66% of CNN 2 and 78% of CNN 3. Pooling and GAP have no parameters.
# - **Parameters are not the same as computation.** A convolution reuses its few weights at every position of the image. CNN 3 needs 3,843,200 multiply-adds per image, about 3.8 times as many as CNN 1 (1,018,752), because its second convolution with 64 filters runs on a 14 × 14 grid. CNN 2 has the most parameters, yet it needs only 1,923,968 multiply-adds, because its extra 64-filter convolution runs on a small 7 × 7 grid.
# - **How much of the digit one feature sees (receptive field).** Each pixel of the last feature map before GAP depends on a 10 × 10 pixel window of the input in CNN 1 and CNN 3, but on a 22 × 22 window in CNN 2, which covers almost the whole digit. Section 4.2 shows that this matters a lot.
# - **Pooling a 7 × 7 map** with 2 × 2 windows and stride 2 gives 3 × 3. The last row and column do not fill a full window and are dropped.
# - **Why softmax and cross-entropy:** the ten digits exclude each other, so the network should output one probability per digit, adding up to 1. Softmax does exactly that, and cross-entropy pushes the probability of the true digit towards 1.

# %% [markdown]
# ### 4.2 Training the three CNNs

# %%
CNN_RUNS = {}
for name, filters in CNN_CONFIGS.items():
    model, hist, info = train_network(lambda: build_cnn(filters), XM["train"], YM["train"], XM["val"], YM["val"],
                                      loss="sparse_categorical_crossentropy", metrics=["accuracy"],
                                      batch_size=CNN_BATCH_SIZE, max_epochs=CNN_MAX_EPOCHS)
    run = {"model": model, "hist": hist, "info": info}
    for part in ("train", "val"):
        run[f"{part}_prob"] = model.predict(XM[part], batch_size=512, verbose=0)
        run[f"{part}_pred"] = run[f"{part}_prob"].argmax(axis=1)
    CNN_RUNS[name] = run
    print(f"{name}: {info['epochs_run']} epochs (best {info['best_epoch']}), {info['lr_drops']} LR drops, "
          f"{info['train_time_s']:.1f} s ({info['time_per_epoch_s']:.2f} s per epoch)")
gap = max(abs(r["info"]["restored_val_loss"] - r["info"]["best_val_loss"]) for r in CNN_RUNS.values())
print(f"Check: restored weights reproduce the best epoch's validation loss (largest difference {gap:.1e}).")
pd.concat([r["hist"].reset_index().assign(model=n) for n, r in CNN_RUNS.items()]).to_csv(
    TABLES_DIR / "task3_history.csv", index=False)


def score_row(name, train_pred, val_pred, extra):
    row = {"Model": name, **extra}
    row.update({f"train {k}": v for k, v in classification_metrics(YM["train"], train_pred).items()})
    row.update({f"val {k}": v for k, v in classification_metrics(YM["val"], val_pred).items()})
    return row


cnn_results = pd.DataFrame([
    score_row(name, run["train_pred"], run["val_pred"],
              {"Role": CNN_ROLE[name], "Filters": "-".join(map(str, CNN_CONFIGS[name])),
               "Params": run["info"]["trainable_params"], "Epochs run": run["info"]["epochs_run"],
               "Best epoch": run["info"]["best_epoch"], "LR drops": run["info"]["lr_drops"],
               "Train time (s)": run["info"]["train_time_s"], "Time per epoch (s)": run["info"]["time_per_epoch_s"],
               "Best val loss": run["info"]["best_val_loss"]})
    for name, run in CNN_RUNS.items()])
save_table(cnn_results, "task3_cnn_results", show=False)
display(cnn_results[["Model", "Role", "Filters", "Params", "Epochs run", "Best epoch", "LR drops", "Train time (s)",
                     "Time per epoch (s)", "train accuracy", "val accuracy", "val precision_macro", "val recall_macro",
                     "val f1_macro", "Best val loss"]].round(4))

# %%
fig, axes = plt.subplots(3, 3, figsize=(13, 9.5))
for row_axes, name in zip(axes, CNN_CONFIGS):
    plot_history(CNN_RUNS[name]["hist"], "", axes=row_axes)
    row_axes[0].set_title(f"{name} ({CNN_ROLE[name]}): loss")
    row_axes[1].set_title(f"{name}: accuracy")
    row_axes[2].set_title(f"{name}: learning rate")
    row_axes[0].set_yscale("log")
fig.suptitle("Training and validation curves of the three CNNs (dashed grey line = best epoch, whose weights are kept)")
fig.tight_layout()
save_figure(fig, "task3_cnn_curves")

# %% [markdown]
# **What we see.**
# - **CNN 2 (three blocks) is clearly the best:** validation accuracy and macro-F1 0.9665 (67 errors of 2,000), against 0.9345 for CNN 1 (131 errors) and 0.9415 for CNN 3 (117 errors).
# - **Depth (CNN 1 vs CNN 2) matters most.** The third block halves the number of errors, and the network also learns much faster. After 10 epochs CNN 2 is already at 0.9315 validation accuracy, while CNN 1 is at 0.5865. CNN 2 reaches its best epoch at 46, CNN 1 only at 277. So although one epoch of CNN 2 takes longer than one of CNN 1, its whole training takes less than a third of CNN 1's time (table above). Our explanation is the receptive field from 4.1. Global average pooling throws away *where* a pattern occurs and keeps only *how strongly* it occurs. With 10 × 10 windows, CNN 1 can only report which small stroke pieces appear in the image, and many digits share the same pieces. The third block combines them into patterns of 22 × 22 pixels, large enough to describe the shape of the whole digit, so the average still carries the information that matters (likely explanation, supported by the receptive-field numbers, but not tested with a separate experiment).
# - **More filters (CNN 1 vs CNN 3) help much less.** Doubling the filters (32 and 64 instead of 16 and 32) lowers the errors from 131 to 117. It costs 3.8 times more computation, about twice the time per epoch and a much longer total training (table above). More detectors of the same small size give a richer bag of small pieces, but still no view of the whole digit.
# - **The learning-rate drops visibly help.** For every CNN the validation loss steps down right after the first halving of the learning rate (epoch 145 for CNN 1, 35 for CNN 2, 66 for CNN 3; the steps in the loss curves). Smaller steps let the network settle into a better minimum. After a few more halvings nothing improves any more, and early stopping ends training (CNN 1 at epoch 292, CNN 2 at 61, CNN 3 at 240). All three runs stop before the limit of 300 epochs, so they have converged.
# - **Overfitting and underfitting.** CNN 2 reaches 0.997 training accuracy, against 0.9665 on validation. After about epoch 35 its training loss keeps falling (towards 0.01), while the validation loss stays flat. The network starts to memorise, and early stopping keeps the weights of epoch 46. CNN 1 and CNN 3 also have a gap (training 0.9695 and 0.9827), but even their training accuracy stays below that of CNN 2. They are limited by what their architecture can see, which is a form of underfitting.

# %% [markdown]
# **An earlier attempt.** In a first run, the CNNs had a maximum of 100 epochs. CNN 1 and CNN 3 were still improving when they hit that limit, so the comparison would have measured learning speed instead of what the networks can reach. We raised the limit to 300 epochs for all networks of this task (the same limit as in Task 1). Every run now ends by early stopping. CNN 2 was not affected (it stops at epoch 61 either way).

# %% [markdown]
# ### 4.3 Best CNN, frozen feature extractor and feature vectors
#
# We choose the CNN with the rule of Task 1, because the validation split is large again (2,000 images): the highest validation macro-F1 wins, unless a smaller network is tied with it in the bootstrap check (1,000 resamples of the validation split, no retraining), in which case the smallest tied network wins.

# %%
def bootstrap_tie_choice(y_true, preds, complexity, n_boot=1000):
    """Task 1 rule: models whose 95% bootstrap interval of the macro-F1 difference to the best contains 0 are tied;
    among tied models the one with the smallest `complexity` wins (then the higher validation macro-F1)."""
    rng = np.random.default_rng(RANDOM_STATE)
    f1 = lambda y, p: f1_score(y, p, average="macro", zero_division=0)
    full = {name: f1(y_true, p) for name, p in preds.items()}
    best = max(full, key=full.get)
    draws = rng.integers(0, len(y_true), size=(n_boot, len(y_true)))
    best_scores = np.array([f1(y_true[d], preds[best][d]) for d in draws])
    rows = []
    for name, p in preds.items():
        diffs = np.array([f1(y_true[d], p[d]) for d in draws]) - best_scores
        low, high = np.percentile(diffs, [2.5, 97.5])
        rows.append({"Model": name, "Complexity": complexity[name], "val macro-F1": full[name],
                     "val errors": int((p != y_true).sum()), "Difference to best": full[name] - full[best],
                     "95% interval low": low, "95% interval high": high,
                     "Tied with best": bool(name == best or low <= 0 <= high)})
    table = pd.DataFrame(rows)
    chosen = (table[table["Tied with best"]].sort_values(["Complexity", "val macro-F1"], ascending=[True, False])
              .iloc[0]["Model"])
    return table, best, chosen


cnn_sel, cnn_best_score, BEST_CNN = bootstrap_tie_choice(
    YM["val"], {n: r["val_pred"] for n, r in CNN_RUNS.items()},
    complexity={n: r["info"]["trainable_params"] for n, r in CNN_RUNS.items()})
print(f"Highest validation macro-F1: {cnn_best_score}. Chosen CNN: {BEST_CNN}")
save_table(cnn_sel.rename(columns={"Complexity": "Params"}), "task3_cnn_selection")

# %%
# ---- Remove the head, freeze the convolutional part, extract the GAP feature vectors ----
best_cnn = CNN_RUNS[BEST_CNN]["model"]
extractor = keras.Model(inputs=best_cnn.inputs[0], outputs=best_cnn.get_layer("gap").output, name="frozen_extractor")
extractor.trainable = False
print(f"Feature extractor = {BEST_CNN} up to and including global average pooling. "
      f"Trainable parameters: {count_trainable_params(extractor)}; frozen parameters: "
      f"{int(sum(np.prod(w.shape) for w in extractor.non_trainable_weights)):,}")

start = time.perf_counter()
FEAT = {part: extractor.predict(XM[part], batch_size=512, verbose=0) for part in ("train", "val", "test")}
extract_time = time.perf_counter() - start
N_FEAT = FEAT["train"].shape[1]
print(f"Feature vectors: { {part: FEAT[part].shape for part in FEAT} }, extracted in {extract_time:.2f} s "
      f"for all 10,000 images")

# Check: the original head applied to the extracted features gives exactly the CNN's own predictions
head_out = best_cnn.get_layer("output")(best_cnn.get_layer("head_dense")(FEAT["val"])).numpy().argmax(axis=1)
print("Original head on the extracted validation features reproduces the CNN's predictions:",
      bool(np.array_equal(head_out, CNN_RUNS[BEST_CNN]["val_pred"])))
feat_stats = pd.DataFrame({"Split": list(FEAT), "Rows": [len(FEAT[p]) for p in FEAT],
                           "Features": [FEAT[p].shape[1] for p in FEAT],
                           "Mean": [FEAT[p].mean() for p in FEAT], "Min": [FEAT[p].min() for p in FEAT],
                           "Max": [FEAT[p].max() for p in FEAT],
                           "Share of exact zeros (%)": [100 * (FEAT[p] == 0).mean() for p in FEAT]})
save_table(feat_stats, "task3_feature_stats");

# %%
# The feature vectors in 2-D (PCA fitted on the training features; for illustration only)
feat_pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(FEAT["train"])
Zf = feat_pca.transform(FEAT["val"])
fig, ax = plt.subplots(figsize=(6.5, 5.2))
scatter = ax.scatter(Zf[:, 0], Zf[:, 1], c=YM["val"], cmap="tab10", s=6, alpha=0.7)
for digit in range(10):
    cx, cy = np.median(Zf[YM["val"] == digit], axis=0)
    ax.text(cx, cy, str(digit), fontsize=14, weight="bold", ha="center", va="center",
            bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none", "pad": 1})
ax.set_xlabel("PC 1")
ax.set_ylabel("PC 2")
ax.set_title(f"Validation feature vectors of {BEST_CNN} in 2-D (PCA keeps "
             f"{100 * feat_pca.explained_variance_ratio_.sum():.1f}% of their variance)", fontsize=10)
save_figure(fig, "task3_features_pca")

# %%
# Sample feature maps: what the filters of the chosen CNN respond to
conv_names = [l.name for l in best_cnn.layers if isinstance(l, keras.layers.Conv2D)]
map_model = keras.Model(inputs=best_cnn.inputs[0], outputs=[best_cnn.get_layer(n).output for n in conv_names])
example_rows = [int(np.flatnonzero(YM["val"] == d)[0]) for d in (4, 8)]
for k, row in enumerate(example_rows):
    maps = map_model(XM["val"][row:row + 1], training=False)
    maps = maps if isinstance(maps, (list, tuple)) else [maps]
    fig, axes = plt.subplots(len(conv_names), 9, figsize=(13, 1.6 * len(conv_names) + 0.4))
    axes = np.atleast_2d(axes)
    for r, (layer_name, fmap) in enumerate(zip(conv_names, maps)):
        fmap = fmap.numpy()[0]
        axes[r, 0].imshow(XM["val"][row, :, :, 0], cmap="gray_r")
        axes[r, 0].set_title("input" if r == 0 else "")
        axes[r, 0].set_ylabel(f"{layer_name}\n{fmap.shape[0]}×{fmap.shape[1]}×{fmap.shape[2]}", fontsize=8)
        for c in range(8):
            axes[r, c + 1].imshow(fmap[:, :, c], cmap="viridis")
            axes[r, c + 1].set_title(f"filter {c + 1}", fontsize=8)
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
    fig.suptitle(f"{BEST_CNN}: first 8 feature maps of each convolution block for a validation image of a "
                 f"{YM['val'][row]} (bright = strong response)", fontsize=10)
    fig.tight_layout()
    save_figure(fig, f"task3_feature_maps_{k + 1}")

# %% [markdown]
# **What we see.**
# - **CNN 2 is chosen.** The bootstrap intervals of CNN 1 and CNN 3 lie entirely below 0, so they are clearly worse. CNN 2 is the largest network, but no smaller one is tied with it.
# - **The frozen extractor** is CNN 2 up to and including GAP. It has 0 trainable and 23,296 frozen parameters (the three convolutions: 160 + 4,640 + 18,496). Feeding the extracted validation features into CNN 2's own head reproduces CNN 2's predictions exactly, which confirms that the features are the ones the CNN uses. Every image becomes a vector of 64 non-negative numbers (ReLU outputs, averaged), with a mean of about 4.3 and a maximum of about 20. Extracting all 10,000 vectors takes well under a second.
# - **The feature space.** In the 2-D PCA view (58.1% of the variance), 1 and 0 form clearly separate groups, while digits with similar parts, such as 3 and 5 or 4 and 9, lie close together. Two dimensions cannot show everything; the full 64 dimensions separate the digits much better, as the classifiers below show.
# - **Feature maps.** The first block responds to simple strokes and edges in certain directions (some filters light up on vertical edges, others on the horizontal bar of the 4). The second block, at half the resolution, responds to larger parts such as long vertical strokes or the crossing point of two strokes. The third block works on a coarse 7 × 7 grid. Each of its maps is bright in only a few places, where a digit-sized combination of parts is present. Each feature in the vector is the average of one such map.

# %% [markdown]
# ### 4.4 Three classifiers on the frozen features
#
# All three are fitted on the training features only, and their settings are chosen on the validation features. The time we report is the training time of the classifier alone. The features are extracted once for all three classifiers (the extraction time is given above), and the CNN itself was already trained in 4.2.
#
# - **CNN + ANN:** Dense 128 (ReLU) → Dense 64 (ReLU) → Dense 10 (softmax) on the raw GAP features, the same input the original head receives. Its architecture is fixed by the project. Validation decides when to stop, with the same optimizer, scheduler, early stopping, batch size (64) and maximum number of epochs (300) as the CNNs.
# - **CNN + SVM:** standardization (training statistics) and an RBF SVM. A small search over C ∈ {0.1, 1, 10, 100} and γ ∈ {scale, 0.01, 0.1} (12 fits), around the values that worked in Task 2.
# - **CNN + Random Forest:** many decision trees, each grown on a random sample of the training rows and features, which then vote. A small search over 100 or 300 trees and a maximum depth of 10, 20 or unlimited (6 fits), with `random_state = 42`. Trees do not need scaled inputs.
#
# Within each search we choose the setting with the highest validation macro-F1 (exact tie: the simpler setting, i.e. fewer support vectors or fewer tree nodes), as in Task 2.

# %%
# ---- CNN + ANN ----
def build_feature_ann():
    return keras.Sequential([keras.Input(shape=(N_FEAT,), name="features"),
                             keras.layers.Dense(128, activation="relu", name="dense_128"),
                             keras.layers.Dense(64, activation="relu", name="dense_64"),
                             keras.layers.Dense(10, activation="softmax", name="output")])


ann_model, ann_hist, ann_info = train_network(build_feature_ann, FEAT["train"], YM["train"], FEAT["val"], YM["val"],
                                              loss="sparse_categorical_crossentropy", metrics=["accuracy"],
                                              batch_size=CNN_BATCH_SIZE, max_epochs=CNN_MAX_EPOCHS)
HEADS = {"CNN + ANN": {"model": ann_model, "hist": ann_hist, "info": ann_info}}
for part in ("train", "val", "test"):
    HEADS["CNN + ANN"][f"{part}_pred"] = ann_model.predict(FEAT[part], batch_size=512, verbose=0).argmax(axis=1)
print(f"CNN + ANN: {ann_info['trainable_params']:,} trainable parameters ({parameter_formula(ann_model)}); "
      f"{ann_info['epochs_run']} epochs (best {ann_info['best_epoch']}), {ann_info['lr_drops']} LR drops, "
      f"{ann_info['train_time_s']:.1f} s")
fig = plot_history(ann_hist, "CNN + ANN on the frozen features")
axes = fig.axes
axes[0].set_yscale("log")
save_figure(fig, "task3_cnn_ann_curves")
ann_hist.reset_index().rename(columns={"index": "epoch"}).to_csv(TABLES_DIR / "task3_cnn_ann_history.csv", index=False)
lr_values = ann_hist["lr"].to_numpy()
drop_epochs = [int(e) for e, prev, cur in zip(ann_hist.index[1:], lr_values[:-1], lr_values[1:]) if cur < prev]
best = ann_info["best_epoch"]
print(f"Learning rate halved before epochs {drop_epochs}. Validation loss: epoch 1 {ann_hist['val_loss'].iloc[0]:.4f}, "
      f"epoch {drop_epochs[0] - 1} {ann_hist['val_loss'].loc[drop_epochs[0] - 1]:.4f}, best (epoch {best}) "
      f"{ann_hist['val_loss'].loc[best]:.4f}, last {ann_hist['val_loss'].iloc[-1]:.4f}. Training loss: epoch {best} "
      f"{ann_hist['loss'].loc[best]:.4f}, last {ann_hist['loss'].iloc[-1]:.4f}. Accuracy at the best epoch: training "
      f"{ann_hist['accuracy'].loc[best]:.4f}, validation {ann_hist['val_accuracy'].loc[best]:.4f}")

# %%
# ---- CNN + SVM: small search on the validation features ----
svm_rows, svm_models = [], {}
for C in (0.1, 1, 10, 100):
    for gamma in ("scale", 0.01, 0.1):
        name = f"C = {C}, γ = {gamma}"
        pipe = Pipeline([("scale", StandardScaler()), ("svm", SVC(kernel="rbf", C=C, gamma=gamma))])
        start = time.perf_counter()
        pipe.fit(FEAT["train"], YM["train"])
        fit_time = time.perf_counter() - start
        svm_models[name] = pipe
        val_pred = pipe.predict(FEAT["val"])
        svm_rows.append({"Setting": name, "C": C, "Gamma": gamma,
                         "Gamma value used": 1.0 / N_FEAT if gamma == "scale" else gamma,
                         "Support vectors": int(pipe.named_steps["svm"].n_support_.sum()), "Train time (s)": fit_time,
                         "train accuracy": accuracy_score(YM["train"], pipe.predict(FEAT["train"])),
                         **{f"val {k}": v for k, v in classification_metrics(YM["val"], val_pred).items()},
                         "_pred": val_pred})
svm_grid = pd.DataFrame(svm_rows)
_, svm_setting = choose_on_validation(YM["val"], dict(zip(svm_grid["Setting"], svm_grid["_pred"])),
                                      complexity=dict(zip(svm_grid["Setting"], svm_grid["Support vectors"])))
print(f"CNN + SVM: chosen setting {svm_setting} (highest validation macro-F1)")
save_table(svm_grid.drop(columns="_pred"), "task3_svm_grid")

# %%
# ---- CNN + Random Forest: small search on the validation features ----
rf_rows, rf_models = [], {}
for n_trees in (100, 300):
    for depth in (None, 10, 20):
        name = f"{n_trees} trees, max depth {depth if depth else 'unlimited'}"
        rf = RandomForestClassifier(n_estimators=n_trees, max_depth=depth, random_state=RANDOM_STATE, n_jobs=-1)
        start = time.perf_counter()
        rf.fit(FEAT["train"], YM["train"])
        fit_time = time.perf_counter() - start
        rf_models[name] = rf
        val_pred = rf.predict(FEAT["val"])
        rf_rows.append({"Setting": name, "Trees": n_trees, "Max depth": depth if depth else "unlimited",
                        "Tree nodes (total)": int(sum(t.tree_.node_count for t in rf.estimators_)),
                        "Train time (s)": fit_time,
                        "train accuracy": accuracy_score(YM["train"], rf.predict(FEAT["train"])),
                        **{f"val {k}": v for k, v in classification_metrics(YM["val"], val_pred).items()},
                        "_pred": val_pred})
rf_grid = pd.DataFrame(rf_rows)
_, rf_setting = choose_on_validation(YM["val"], dict(zip(rf_grid["Setting"], rf_grid["_pred"])),
                                     complexity=dict(zip(rf_grid["Setting"], rf_grid["Tree nodes (total)"])))
print(f"CNN + RF: chosen setting {rf_setting} (highest validation macro-F1). The forest uses all "
      f"{os.cpu_count()} CPU cores (n_jobs = -1).")
save_table(rf_grid.drop(columns="_pred"), "task3_rf_grid")

for label, models, setting, grid in [("CNN + SVM", svm_models, svm_setting, svm_grid),
                                     ("CNN + RF", rf_models, rf_setting, rf_grid)]:
    model = models[setting]
    HEADS[label] = {"model": model, "setting": setting,
                    "train_time_s": float(grid.set_index("Setting").loc[setting, "Train time (s)"])}
    for part in ("train", "val", "test"):
        HEADS[label][f"{part}_pred"] = model.predict(FEAT[part])

# %% [markdown]
# **What we see.**
# - **CNN + ANN** (17,226 parameters) stops after 33 epochs (best epoch 18) and a few seconds of training, with a validation accuracy of 0.9650. That is practically the same as CNN 2 with its own smaller head (0.9665). A bigger dense head on the same features adds nothing: the features already contain what the classifier needs, and one more hidden layer cannot add information that is not there.
# - **The CNN + ANN curves.** The validation loss falls quickly after the first epoch (0.2464) and then hardly improves until epoch 16 (0.1507). The first halving of the learning rate (from epoch 17) brings it to its best value, 0.1213 at epoch 18. After that the training loss keeps falling (0.0154 at epoch 18, 0.0071 at the end) while the validation loss rises slightly (0.1251 at the end): the head starts to memorise the training features. Two more halvings (from epochs 24 and 29) bring no further gain, and early stopping restores the weights of epoch 18 (training accuracy 0.9955, validation 0.9650).
# - **CNN + SVM: the result is stable over a wide range.** All settings with C ≥ 1 and γ ≤ 1/64 ("scale" or 0.01) reach 0.9735–0.9755 validation accuracy. The best is C = 10, γ = 0.01 (0.9755, 1,043 support vectors), but its lead over C = 10, γ = scale (0.9750) is a single image. The same patterns as in Task 2 appear: with C ≥ 1, a large γ (0.1) makes the SVM memorise (training accuracy 1.0, about 3,460 support vectors, validation only 0.9610–0.9620); with γ = scale or 0.01, a small C (0.1) underfits (validation 0.9565–0.9575, more than 2,600 support vectors); and C = 0.1 with γ = 0.1 is the weakest setting (validation 0.9005). Every fit takes less than a second.
# - **CNN + Random Forest** reaches 0.9480–0.9510 in all six settings, and the depth limit hardly matters. 300 trees are slightly better than 100, and "unlimited depth" and "depth 20" give the same validation accuracy (0.9510 with 300 trees). The deep trees fit the training features perfectly (training accuracy 1.0).
# - **The training cost of a new head is tiny** (well under 3 s each) compared with training a CNN (more than 20 s even for the fastest, CNN 2), because the hard part, learning the features, is already done.

# %% [markdown]
# ### 4.5 Comparison with the best original CNN (validation)

# %%
APPROACHES = {f"Best original CNN ({BEST_CNN}, reused)": {
    "train_pred": CNN_RUNS[BEST_CNN]["train_pred"], "val_pred": CNN_RUNS[BEST_CNN]["val_pred"],
    "classifier": "Dense 64 + Dense 10 (trained together with the CNN)",
    "train_time_s": CNN_RUNS[BEST_CNN]["info"]["train_time_s"], "time_note": "whole CNN, end to end"}}
APPROACHES["CNN + ANN"] = {**HEADS["CNN + ANN"], "classifier": "Dense 128 + Dense 64 + Dense 10",
                           "train_time_s": ann_info["train_time_s"], "time_note": "head only"}
APPROACHES["CNN + SVM"] = {**HEADS["CNN + SVM"], "classifier": f"RBF SVM, {svm_setting}", "time_note": "head only"}
APPROACHES["CNN + RF"] = {**HEADS["CNN + RF"], "classifier": f"Random Forest, {rf_setting}", "time_note": "head only"}

comparison3 = pd.DataFrame([score_row(name, a["train_pred"], a["val_pred"],
                                      {"Classifier": a["classifier"], "Train time (s)": a["train_time_s"],
                                       "Time measured for": a["time_note"]})
                            for name, a in APPROACHES.items()])
# Simplicity: the original CNN is one model trained once; the other three add a second stage.
final3_sel, final3_best, FINAL_CNN = bootstrap_tie_choice(
    YM["val"], {n: a["val_pred"] for n, a in APPROACHES.items()},
    complexity={n: (0 if n.startswith("Best original") else 1) for n in APPROACHES})
comparison3 = comparison3.merge(final3_sel[["Model", "val errors", "Difference to best", "95% interval low",
                                            "95% interval high", "Tied with best"]], on="Model")
print(f"Feature extraction for the three new classifiers: {extract_time:.2f} s for all 10,000 images (done once).")
print(f"Highest validation macro-F1: {final3_best}. Final choice: {FINAL_CNN}")
save_table(comparison3[["Model", "Classifier", "Train time (s)", "Time measured for", "train accuracy", "val accuracy",
                        "val precision_macro", "val recall_macro", "val f1_macro", "val errors", "Difference to best",
                        "95% interval low", "95% interval high", "Tied with best"]], "task3_comparison")

# %%
fig, axes = plt.subplots(2, 2, figsize=(12, 11))
for ax, (name, a) in zip(axes.flat, APPROACHES.items()):
    f1 = comparison3.set_index("Model").loc[name, "val f1_macro"]
    plot_confusion_matrix(YM["val"], a["val_pred"], MNIST_CLASSES, ax, title=f"{name}\nvalidation macro-F1 {f1:.4f}")
fig.tight_layout()
save_figure(fig, "task3_confusion_val")

pair_rows = []
for name, a in APPROACHES.items():
    wrong = a["val_pred"] != YM["val"]
    pairs = pd.Series(list(zip(YM["val"][wrong], a["val_pred"][wrong]))).value_counts()
    for (true, pred), count in pairs.head(5).items():
        pair_rows.append({"Model": name, "True digit": int(true), "Predicted as": int(pred), "Count": int(count)})
print("The five most frequent confusions of each approach (validation)")
save_table(pd.DataFrame(pair_rows), "task3_top_confusions_val")
errors_per_digit = pd.DataFrame({name: pd.Series(YM["val"][a["val_pred"] != YM["val"]]).value_counts()
                                 .reindex(range(10), fill_value=0) for name, a in APPROACHES.items()})
errors_per_digit.index.name = "True digit"
print("Validation errors per true digit (200 images per digit)")
save_table(errors_per_digit.reset_index(), "task3_errors_per_digit_val");

# %%
# Misclassified validation images of the best original CNN
cnn_val_prob = CNN_RUNS[BEST_CNN]["val_prob"]
wrong_rows = np.flatnonzero(CNN_RUNS[BEST_CNN]["val_pred"] != YM["val"])
show = wrong_rows[:30]
fig, axes = plt.subplots(3, 10, figsize=(14, 5))
for ax, row in zip(axes.flat, show):
    pred = cnn_val_prob[row].argmax()
    ax.imshow(XM["val"][row, :, :, 0], cmap="gray_r")
    ax.set_title(f"true {YM['val'][row]} → {pred}\n(p = {cnn_val_prob[row, pred]:.2f})", fontsize=8)
    ax.axis("off")
for ax in axes.flat[len(show):]:
    ax.axis("off")
fig.suptitle(f"{BEST_CNN}: the first {len(show)} of its {len(wrong_rows)} misclassified validation images "
             "(p = predicted probability of the wrong digit)", fontsize=10)
fig.tight_layout()
save_figure(fig, "task3_misclassified_val")

# %% [markdown]
# **What we see.**
# - **CNN + SVM is the best and our final choice.** It makes 49 validation errors, against 67 for the original CNN 2, 70 for CNN + ANN and 98 for CNN + RF. All three bootstrap intervals lie entirely below 0, so the SVM's lead is larger than chance, even though the original CNN would have won a tie as the simpler model.
# - **Why the SVM beats the original head on the same features** (likely explanation, not tested). The original head was trained together with the convolutions by small gradient steps and was stopped early at epoch 46, when the validation loss stopped improving. The SVM instead solves its problem exactly for the fixed features and places the boundary with the widest possible margin, and the RBF kernel lets that boundary bend where needed.
# - **Why the forest is weakest** (likely explanation, not tested). Each tree asks yes/no questions about one feature at a time, so its boundaries are made of axis-parallel steps. The CNN features are a distributed code, where a digit is recognised by a combination of many features, which suits the SVM and the dense layers better.
# - **Overfitting.** All three new classifiers reach a training accuracy of 0.996–1.0. Part of this is because the training features come from images the CNN itself was trained on, so they are cleaner than the features of new images. Training accuracy is therefore an optimistic guide here, and the validation split is the honest one.
# - **Common misclassification patterns.** The same few confusions appear for all four approaches: **8 → 5** (4 times for CNN 2, ANN and SVM, 8 times for RF), **9 → 8**, **7 → 1**, **8 → 1**, **4 → 9** and **5 → 8**. Per digit, **8 and 7 cause the most errors** (8: 9–16 of its 200 images wrong, 7: 5–13), while 0 and 2 are among the easiest (0: 1–6, 2: 3–6). These pairs share large parts: an 8 contains the loops of a 5, 9 and 0, a 9 is an 8 with an open lower loop, a slanted 7 without a bar looks like a 1, and an open 4 is a 9 with a gap.
# - **What the misclassified images look like.** Most of them are unusual even for a human: very thick or very thin strokes, broken loops, strong slants, or extra strokes (for example a 1 with a long base line, predicted as 2). The network is often confidently wrong on them: for 9 of the 30 images shown, the wrong digit gets a probability of 0.9 or more. The training data simply contained few such shapes, and with 600 training images per digit there is little to learn from (likely explanation, not tested).

# %% [markdown]
# ### 4.6 Test evaluation of the final model (used once)

# %%
final_test_pred = (CNN_RUNS[BEST_CNN]["model"].predict(XM["test"], batch_size=512, verbose=0).argmax(axis=1)
                   if FINAL_CNN.startswith("Best original") else APPROACHES[FINAL_CNN]["test_pred"])
final_train_pred = APPROACHES[FINAL_CNN]["train_pred"]
rows = [{"Model": FINAL_CNN, "Split": part, **classification_metrics(YM[part], pred)}
        for part, pred in [("train", final_train_pred), ("val", APPROACHES[FINAL_CNN]["val_pred"]),
                           ("test", final_test_pred)]]
save_table(pd.DataFrame(rows), "task3_final_test")

fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1, 1.25]})
test_cm = plot_confusion_matrix(YM["test"], final_test_pred, MNIST_CLASSES, axes[0], title=f"{FINAL_CNN}: test")
pd.DataFrame(test_cm, index=pd.Index(range(10), name="True digit"), columns=range(10)).to_csv(
    TABLES_DIR / "task3_final_confusion_test.csv")
wrong_test = np.flatnonzero(final_test_pred != YM["test"])
axes[1].axis("off")
inner = axes[1].get_subplotspec().subgridspec(3, 6)
for k, row in enumerate(wrong_test[:18]):
    ax = fig.add_subplot(inner[k // 6, k % 6])
    ax.imshow(XM["test"][row, :, :, 0], cmap="gray_r")
    ax.set_title(f"{YM['test'][row]} → {final_test_pred[row]}", fontsize=8)
    ax.axis("off")
axes[1].set_title(f"First {min(18, len(wrong_test))} of {len(wrong_test)} misclassified test images (true → predicted)",
                  fontsize=10, pad=24)
fig.tight_layout()
save_figure(fig, "task3_final_test")
test_pairs = pd.Series(list(zip(YM["test"][wrong_test], final_test_pred[wrong_test]))).value_counts().head(5)
print("Most frequent test confusions (true, predicted): count ->",
      {f"{int(t)}→{int(p)}": int(c) for (t, p), c in test_pairs.items()})

# %% [markdown]
# **What we see.** On the 2,000 test images CNN + SVM reaches accuracy 0.9765 and macro-F1 0.9765 (47 errors), as good as on validation (0.9755). The model generalises as expected. Every digit 1 is correct, and only one 0 is wrong. The most frequent test confusions are 7 → 2 and 9 → 8 (5 each), followed by 3 → 2 and 5 → 8 (3 each). 9 → 8 and 5 → 8 were already common on validation. 7 → 2 is new; the misclassified 7s shown have a curved or hooked lower end, which makes them look like a 2. As on validation, most misclassified test images are badly written or unusual digits.

# %% [markdown]
# ### 4.7 Task 3 summary
# - **6 experiments:** three CNNs trained from scratch, then three classifiers (ANN, SVM, Random Forest) on the frozen 64-number feature vectors of the best CNN, all on the same split.
# - **Depth beats width.** The three-block CNN 2 makes half as many validation errors as the two-block CNN 1 (67 against 131) and needs less than a third of its total training time. Doubling the filters (CNN 3) helps much less (117 errors) and doubles the time per epoch. The reason is likely the receptive field: before global average pooling, only CNN 2's features see digit-sized patterns (22 × 22 pixels against 10 × 10).
# - **A better classifier on the same features helps.** The RBF SVM on CNN 2's frozen features beats CNN 2's own head (49 against 67 validation errors, a difference larger than chance). The bigger dense head gives no gain, and the Random Forest is the weakest.
# - **Final model: CNN 2 features + RBF SVM (C = 10, γ = 0.01)**, with test accuracy and macro-F1 0.9765.
# - **Overfitting and underfitting:** CNN 2 starts to memorise after about 35 epochs (training 0.997 against validation 0.9665), and early stopping controls it. CNN 1 and CNN 3 are limited by their small receptive field. All classifiers on the frozen features fit the training features almost perfectly.
# - **Errors** concentrate on digits that share parts (8 ↔ 5, 9 ↔ 8, 7 ↔ 1, 4 ↔ 9) and on badly written or unusual images.
