# Section 5: conclusions across the three tasks.

# %% [markdown]
# <a id="conclusions"></a>
# ## 5. Conclusions
#
# This section brings the three tasks together. The table below collects the final model of each problem from the tables saved above: its validation score (used for the choice) and its test score (used once).

# %%
# ---- Final model per problem, read back from the tables saved earlier in this run ----
FINALS = [
    ("Task 1 (ANN)", "Dry Bean", "task1_final_dry_bean", [("macro-F1", "f1_macro"), ("accuracy", "accuracy")]),
    ("Task 1 (ANN)", "Concrete", "task1_final_concrete", [("RMSE (MPa)", "RMSE"), ("R²", "R2")]),
    ("Task 2 (SVM)", "Ionosphere", "task2_final_test", [("macro-F1", "f1_macro"), ("accuracy", "accuracy")]),
    ("Task 3 (CNN)", "MNIST sample", "task3_final_test", [("macro-F1", "f1_macro"), ("accuracy", "accuracy")]),
]
rows = []
for task, dataset, file, metrics in FINALS:
    t = pd.read_csv(TABLES_DIR / f"{file}.csv").set_index("Split")
    for k, (label, column) in enumerate(metrics):
        rows.append({"Task": task, "Dataset": dataset, "Final model": t["Model"].iloc[0],
                     "Metric": label + (" (selection)" if k == 0 else ""),
                     "Validation": t.loc["val", column], "Test": t.loc["test", column],
                     "Test minus validation": t.loc["test", column] - t.loc["val", column]})
save_table(pd.DataFrame(rows), "conclusions_final_models");

# %% [markdown]
# **What we see.**
# - **Every final model is far above its trivial baseline.** Dry Bean reaches test macro-F1 0.9346 (majority-class accuracy 0.26), Concrete a test RMSE of 5.40 MPa (predicting the training mean gives 16.05 MPa), Ionosphere test accuracy 0.9577 (majority class 0.64) and the MNIST sample test accuracy 0.9765 (guessing gives 0.10).
# - **Test and validation agree for Ionosphere and MNIST** (differences of +0.0013 and +0.0010 macro-F1). **For Dry Bean and Concrete the test scores are somewhat lower** (−0.0145 macro-F1, +0.57 MPa RMSE). As discussed in 2.9, the likely reasons are "winner's luck" (we picked the model that looked best on validation) and which rows happen to land in each split (likely explanation, not tested). In all four cases the test split was used once, after the choice was made.

# %% [markdown]
# ### 5.1 Main lessons
# - **The simplest adequate model was usually enough.** On Dry Bean all six networks were tied on validation, and on Concrete the smallest tied network (ANN 1) was chosen. On Ionosphere, neither F-test selection (k = 20) nor PCA (n = 20) beat the RBF SVM on all 33 features. Extra capacity paid off only where it removed a real limitation: the third convolution block of CNN 2 enlarged the receptive field from 10 × 10 to 22 × 22 pixels and halved the validation errors (131 → 67).
# - **Settings that control the shape of the model mattered more than its size.** The SVM kernel and its γ made the largest differences in the project: on validation, macro-F1 ranged from 0.576 (polynomial degree 3) to 0.952 (RBF), and γ = 1 made the SVM predict "good" for every row (macro-F1 0.391). For the networks, the activation mattered more than depth or width: Sigmoid's small first-layer gradients (0.0019 against 0.0143 for ReLU on Dry Bean) slowed learning and left it underfitting Concrete (validation RMSE 5.69 against 4.83 MPa).
# - **Regularisation helps only against overfitting.** Dropout was neutral on Dry Bean, where the networks did not overfit much, and hurt Concrete (validation RMSE 6.27 against 4.83 MPa), where switching off 30% of the neurons made the network underfit (training RMSE 5.30 against 2.71 MPa). Early stopping was the regulariser that mattered everywhere: for example, it stopped CNN 2 at epoch 61 and restored the weights of epoch 46, before the network memorised the training images further.
# - **The learning-rate schedule did its job.** Most networks had their learning rate halved several times (3–8 times on Dry Bean, 4–5 times for the CNNs), and the drops let the validation loss settle lower: in Task 1 the best validation loss after the first drop was 0.8–28% lower than before it. The one exception, Sigmoid on Concrete, improved so slowly but steadily that the learning rate never dropped and training ran to the 300-epoch limit.
# - **Learned features can be reused.** The frozen 64-number feature vector of CNN 2 was good enough that an RBF SVM trained on it in well under a second beat CNN 2's own head (49 against 67 validation errors), a difference larger than chance.
# - **A small validation split limits what we can conclude.** With 70 Ionosphere validation rows, one error changes accuracy by 0.014, so most SVM differences are within chance; with 2,722 Dry Bean rows, the six networks still could not be separated. Where differences were small, we reported a tie and chose the simpler model instead of crowning a winner.

# %% [markdown]
# ### 5.2 Limits
# Each dataset was split once (60/20/20, seed 42), as the project requires, so every number depends on that one split; another split could change the order of close models. The validation splits are small for Ionosphere (70 rows) and Concrete (206 rows). The hyperparameter searches were deliberately small, and the best SVM's C and γ were not re-tuned after feature selection or PCA. Duplicate rows were kept as published, which may make the scores slightly optimistic. The MNIST task used a 10,000-image sample without data augmentation, so its accuracy is lower than what is usual for the full dataset. Training times were measured on one fanless laptop (Apple M5, CPU only) and vary a little from run to run, so only large time differences should be read as real.
