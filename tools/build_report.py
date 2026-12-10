"""Build COE305_Project2_Report.pdf with ReportLab.

Every table is read from tables/*.csv and every figure from figures/*.png, both written by the
executed notebook. Numbers in the running text are copied from the notebook output.

Usage: .venv/bin/python tools/build_report.py
"""
import os
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
import pandas as pd
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image as RLImage, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parent.parent
TABLES, FIGURES = ROOT / "tables", ROOT / "figures"
OUT = ROOT / "COE305_Project2_Report.pdf"

# ---------------------------------------------------------------- fonts and styles
FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
for name, file in [("DV", "DejaVuSans.ttf"), ("DV-B", "DejaVuSans-Bold.ttf"),
                   ("DV-I", "DejaVuSans-Oblique.ttf"), ("DV-BI", "DejaVuSans-BoldOblique.ttf")]:
    pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / file)))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-BI")

NAVY = colors.HexColor("#1F3A5F")
HEAD_BG = colors.HexColor("#E8EEF7")
STRIPE = colors.HexColor("#F3F4F6")
BOX_BG = colors.HexColor("#EAF0F8")
BOX_LINE = colors.HexColor("#B8C7DD")
GREY = colors.HexColor("#555555")

BODY = ParagraphStyle("body", fontName="DV", fontSize=9.6, leading=13.6, spaceAfter=5, alignment=TA_LEFT)
TITLE = ParagraphStyle("title", parent=BODY, fontName="DV-B", fontSize=21, leading=26, textColor=NAVY, spaceAfter=4)
SUB = ParagraphStyle("sub", parent=BODY, fontSize=10.5, leading=14, textColor=GREY, spaceAfter=10)
H1 = ParagraphStyle("h1", parent=BODY, fontName="DV-B", fontSize=15, leading=19, textColor=NAVY,
                    spaceBefore=10, spaceAfter=6, keepWithNext=True)
H2 = ParagraphStyle("h2", parent=BODY, fontName="DV-B", fontSize=11.2, leading=15, textColor=NAVY,
                    spaceBefore=6, spaceAfter=4, keepWithNext=True)
CAP = ParagraphStyle("cap", parent=BODY, fontSize=7.8, leading=10, textColor=GREY, spaceBefore=2, spaceAfter=8)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=7.6, leading=9.4, spaceAfter=0)
CELL_B = ParagraphStyle("cellb", parent=CELL, fontName="DV-B")
BOXT = ParagraphStyle("boxt", parent=BODY, fontName="DV-B", fontSize=10, textColor=NAVY, spaceAfter=3)

PAGE_W, PAGE_H = A4
MARGIN = 2.0 * cm
WIDTH = PAGE_W - 2 * MARGIN

story = []
counter = {"table": 0, "figure": 0}


# ---------------------------------------------------------------- helpers
def P(text, style=BODY):
    story.append(Paragraph(text, style))


def H(text, level=1):
    story.append(Paragraph(text, H1 if level == 1 else H2))


def bullet_flow(items, style=BODY):
    return ListFlowable([ListItem(Paragraph(t, style), leftIndent=12, value="•") for t in items],
                        bulletType="bullet", start="•", leftIndent=12, bulletFontSize=8, spaceAfter=1)


def bullets(items):
    # one list per item, so a heading can be kept with the first bullet only
    for t in items:
        story.append(bullet_flow([t]))


def seen(items, title="What we see."):
    P(f"<b>{title}</b>")
    bullets(items)


def in_short(items):
    P("<b>In short.</b>")
    bullets(items)


def table(rows, widths, caption, header_rows=1, bold_first_col=False, size=7.4, header_like=(), src=None):
    """rows: list of lists of strings (first row = header). widths: fractions of the text width."""
    counter["table"] += 1
    cell = ParagraphStyle("c", parent=CELL, fontSize=size, leading=size * 1.25)
    cell_b = ParagraphStyle("cb", parent=cell, fontName="DV-B", fontSize=size - 0.3)
    data = []
    for r, row in enumerate(rows):
        cells = []
        for c, value in enumerate(row):
            style = cell_b if r < header_rows or r in header_like or (bold_first_col and c == 0) else cell
            cells.append(Paragraph(str(value), style))
        data.append(cells)
    t = Table(data, colWidths=[w * WIDTH for w in widths], repeatRows=header_rows)
    style = [("BACKGROUND", (0, 0), (-1, header_rows - 1), HEAD_BG),
             ("LINEBELOW", (0, header_rows - 1), (-1, header_rows - 1), 1.0, NAVY),
             ("LINEBELOW", (0, -1), (-1, -1), 0.5, BOX_LINE),
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
             ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    for r in range(header_rows, len(rows)):
        if (r - header_rows) % 2 == 1:
            style.append(("BACKGROUND", (0, r), (-1, r), STRIPE))
        style.append(("LINEBELOW", (0, r), (-1, r), 0.3, colors.HexColor("#D5DBE5")))
    for r in header_like:
        style.append(("BACKGROUND", (0, r), (-1, r), HEAD_BG))
    t.setStyle(TableStyle(style))
    if src:
        caption += " Source: " + ", ".join(f"tables/{x}.csv" for x in ([src] if isinstance(src, str) else src)) + "."
    story.append(KeepTogether([t, Paragraph(f"Table {counter['table']}: {caption}", CAP)]))


def figure(name, caption, width_frac=1.0):
    counter["figure"] += 1
    path = FIGURES / f"{name}.png"
    w_px, h_px = Image.open(path).size
    w = width_frac * WIDTH
    img = RLImage(str(path), width=w, height=w * h_px / w_px)
    caption += f" Source: figures/{name}.png."
    story.append(KeepTogether([img, Paragraph(f"Figure {counter['figure']}: {caption}", CAP)]))


def csv(name):
    return pd.read_csv(TABLES / f"{name}.csv")


f4 = "{:.4f}".format


def r3(x, d=3):
    """Round half up from the raw value (no double rounding), as text."""
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))


f2 = "{:.2f}".format
f1 = "{:.1f}".format


def n0(x):
    return f"{int(round(x)):,}"


def interval(row):
    if row["Difference to best"] == 0 and row["95% interval low"] == 0 and row["95% interval high"] == 0:
        return "best"
    return f"{row['Difference to best']:+.4f} [{row['95% interval low']:+.4f}, {row['95% interval high']:+.4f}]".replace("-", "−")


def epochs(row, run="Epochs run", best="Best epoch"):
    return f"{int(row[run])} ({int(row[best])})"


# ---------------------------------------------------------------- data used below
env = csv("environment").set_index("Item")["Value"]
overview = csv("data_overview").set_index("Dataset")
splits = csv("data_splits").set_index("Dataset")
r1b, r1c = csv("task1_results_dry_bean"), csv("task1_results_concrete")
s1b, s1c = csv("task1_selection_dry_bean").set_index("Model"), csv("task1_selection_concrete").set_index("Model")
fin1b, fin1c = csv("task1_final_dry_bean").set_index("Split"), csv("task1_final_concrete").set_index("Split")
kern, rbf = csv("task2_kernels"), csv("task2_rbf_c_gamma")
fsel, pca, comp2 = csv("task2_feature_selection"), csv("task2_pca"), csv("task2_final_comparison")
fin2 = csv("task2_final_test").set_index("Split")
layers, cnn = csv("task3_layers"), csv("task3_cnn_results")
comp3 = csv("task3_comparison")
HEAD_T = comp3.set_index("Model")["Train time (s)"]
fin3 = csv("task3_final_test").set_index("Split")
finals = csv("conclusions_final_models")

# ================================================================ PAGE 1
P("COE305 Machine Learning – Practical Project II Report", TITLE)
P("Fall 2026–2027 · Mert Tomak · Neural networks, support vector machines and convolutional networks on four "
  "datasets · all code and outputs are in the notebook COE305_Project2.ipynb", SUB)

box_items = [
    "<b>Task 1 – ANN.</b> On Dry Bean, all six networks tie on validation (macro-F1 0.946 to 0.949). The data, not the "
    "network, sets the limit. On Concrete, Sigmoid and dropout are clearly worse. Final models: ANN 6 for Dry Bean "
    f"(test macro-F1 {r3(fin1b.loc['test', 'f1_macro'])}) and ANN 1 for Concrete (test RMSE {f2(fin1c.loc['test', 'RMSE'])} MPa).",
    "<b>Task 2 – SVM.</b> The RBF kernel is clearly the best on Ionosphere: 3 validation errors out of 70. The other "
    "kernels make 9 to 20. A very large γ makes the SVM memorise the training data. Feature selection and PCA do not beat "
    f"all 33 features. Final model: RBF SVM with C = 1 and γ = scale (test accuracy {r3(fin2.loc['test', 'accuracy'])}).",
    "<b>Task 3 – CNN.</b> Depth beats width. A third convolution block halves the validation errors (131 → 67). Doubling "
    "the filters helps much less (117 errors). Likely reason: only the deeper network sees whole digits.",
    "<b>Frozen CNN features.</b> An RBF SVM on the 64 frozen features of the best CNN beats the CNN's own head (49 "
    f"against 67 errors). Final model: CNN 2 features + SVM, test accuracy {r3(fin3.loc['test', 'accuracy'])}.",
    "<b>Honest comparisons.</b> We use one fixed 60/20/20 split per dataset and choose on validation only. The test split "
    "is used once. When a difference is within chance, we call it a tie and keep the simpler model.",
]
box = Table([[Paragraph("The project in one minute", BOXT)], [bullet_flow(box_items, style=ParagraphStyle(
    "boxbody", parent=BODY, fontSize=9.2, leading=12.8, spaceAfter=1))]], colWidths=[WIDTH])
box.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), BOX_BG), ("BOX", (0, 0), (-1, -1), 0.8, BOX_LINE),
                         ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                         ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
story += [box, Spacer(1, 8)]

H("1. Data and methodology")
rows = [["Dataset", "Task", "Rows", "Features", "Target", "Train / val / test", "Majority-class accuracy"]]
for ds, sp, feat in [("Dry Bean", "Dry Bean", "16 shape measurements"),
                     ("Concrete", "Concrete", "7 ingredients + age"),
                     ("Ionosphere", "Ionosphere", "34 radar values (33 used)"),
                     ("MNIST (sample)", "MNIST", "28 × 28 pixels")]:
    o, s = overview.loc[ds], splits.loc[sp]
    rows.append([ds, o["Task"], n0(o["Rows"]), feat, o["Target"],
                 f"{n0(s['Train'])} / {n0(s['Validation'])} / {n0(s['Test'])}", o["Majority-class accuracy"]])
table(rows, [0.12, 0.14, 0.08, 0.17, 0.17, 0.17, 0.15],
      "The four datasets and their fixed splits. MNIST is a sample of 1,000 training images per digit (seed 42).",
      src=["data_overview", "data_splits"])
P("<b>Data quality.</b> No dataset has missing values. Dry Bean is imbalanced: BOMBAY has 3.8% of the beans and "
  "DERMASON 26.1%. Its features also differ hugely in scale, so we standardize them. In Concrete, 9 mixtures were "
  "measured more than once with different strengths, so the error can never reach zero. Ionosphere's Attribute2 is "
  "always 0, so we drop it (decided on the training split). We keep duplicate rows as published; they may make the "
  "scores slightly optimistic.")
P("<b>Rules we followed.</b>")
bullets([
    "<b>One fixed split.</b> Each dataset is split once: 60% training, 20% validation, 20% test. The seed is 42, and "
    "for classification every split keeps the class shares. We use no cross-validation.",
    "<b>Train, choose, test.</b> Models learn on the training split and are chosen on the validation split. The test "
    "split is used only once, for the final model.",
    "<b>No data leakage.</b> Scaling, feature selection and PCA learn only from the training split. We then apply them "
    "unchanged to the validation and test splits.",
    "<b>Neural networks.</b> All networks use the Adam optimizer with a learning rate of 0.001. ReduceLROnPlateau halves "
    "the learning rate after 5 epochs without progress (minimum 1e-6). Early stopping ends training after 15 epochs "
    "without progress and keeps the best weights. Both count only a fall of more than 0.0001 in validation loss as "
    "progress. The batch size is 32 in Task 1 and 64 in Task 3, with at most 300 epochs.",
    "<b>How we choose a model.</b> In Task 1 and for the best CNN, the best validation score wins. But if a smaller "
    "model is tied with it, the smallest tied model wins. Two models are tied when the 95% bootstrap interval of their "
    "score difference contains 0. A bootstrap draws the validation rows again with replacement, 1,000 times, and "
    "recomputes the scores. It is not cross-validation: no model is trained again. In Task 2 and for the Task 3 "
    "classifiers, the highest validation macro-F1 wins, and only an exact tie goes to the simpler option. Task 2 needs "
    "this rule because its validation split has only 70 rows. There, almost every setting would count as tied.",
    "<b>Reproducible.</b> Every random seed is 42, and TensorFlow runs deterministically on the CPU. "
    f"Hardware: MacBook Air, {env['CPU']}, {env['RAM']} RAM, {env['Operating system']}. "
    f"Software: Python {env['Python']} and TensorFlow {env['TensorFlow']} with Keras {env['Keras']}. "
    f"We also use scikit-learn {env['scikit-learn']}. Results taken from an earlier step are marked “reused”. "
    "Every number in this report is saved in the tables/ folder of the project.",
])
table([["Word", "Plain meaning"],
       ["Validation split", "Data kept aside to compare models and choose settings, like a practice exam."],
       ["Accuracy / macro-F1", "Share of correct answers / the F1-score (balance of precision and recall) averaged over the "
                               "classes, so a small class counts as much as a large one."],
       ["Precision / recall", "Of the items we put in a class, the share that really belong there / of the items that "
                              "really belong to a class, the share we find."],
       ["MAE / RMSE / R²", "Average error in MPa / an average error that punishes large errors more / share of the "
                           "variation in strength that the model explains (1 is perfect)."],
       ["Epoch / learning rate", "One pass over the training data / how big a step the network takes when it learns."],
       ["Overfitting / underfitting", "The model memorises the training data, like a student who learns the answers by "
                                      "heart / the model is too simple or too slow to learn the pattern at all."],
       ["Early stopping", "Stop training when the validation loss stops improving and keep the best weights."],
       ["Dropout", "Switch off a random share of neurons in every training step, so no neuron can be relied on alone."],
       ["Margin / support vectors", "The empty corridor an SVM keeps between the classes / the training points on its "
                                    "edge or inside it, which alone decide where the boundary goes."],
       ["Bootstrap interval", "Redraw the validation rows with replacement 1,000 times (no retraining). If the 95% "
                              "interval of a difference contains 0, the two models are tied."],
       ["Receptive field", "The patch of the input image that one value deep inside a CNN can “see”."]],
      [0.22, 0.78], "Technical words used in this report.", bold_first_col=True)

# ================================================================ TASK 1
H("2. Task 1 – Artificial neural networks (ANN)")
P("<b>What we did.</b> We trained six fully connected networks on two datasets: 12 experiments in total. ANN 1, with "
  "two layers of 64 ReLU neurons, is the baseline. Each other network changes one thing: depth, width, activation or "
  "dropout. Inputs are standardized with training statistics. For Concrete we also standardize the target and convert "
  "every prediction back to MPa.")
bullets([
    "<b>Dry Bean</b> has 16 input neurons, one per feature, and 7 output neurons, one per variety. The output uses "
    "<b>softmax</b>, which turns the outputs into probabilities that add up to 1. The loss is <b>cross-entropy</b>. It "
    "is small when the true class gets a high probability and large when the network is confidently wrong.",
    "<b>Concrete</b> has 8 input neurons and one output neuron with no activation (linear). Strength can take any "
    "value, so the output must not be squeezed into a range. The loss is the <b>mean squared error</b>, which punishes "
    "large errors much more than small ones.",
])
a = csv("task1_architectures")
table([["Model", "Changes", "Hidden layers", "Activation", "Dropout", "Parameters (Dry Bean)", "Parameters (Concrete)"]] +
      [[r["Model"], r["Role"], r["Hidden layers"], r["Activation"], r["Dropout"], n0(r["Params Dry Bean"]),
        n0(r["Params Concrete"])] for _, r in a.iterrows()],
      [0.09, 0.14, 0.17, 0.12, 0.1, 0.19, 0.19],
      "The six configurations. A dense layer with n inputs and m neurons has n × m weights plus m biases; dropout "
      "has no parameters.", src="task1_architectures")
T_CONFIG = counter["table"]

H("2.1 Results of the 12 networks", 2)
rows = [["Model", "Params", "Epochs<br/>(best)", "LR<br/>drops", "Time<br/>(s)", "Val<br/>acc.", "Val<br/>prec.",
         "Val<br/>recall", "Val<br/>F1", "Train<br/>F1", "Difference to best val F1<br/>[95% interval]"]]
for _, r in r1b.iterrows():
    rows.append([r["Model"], n0(r["Params"]), epochs(r), int(r["LR drops"]),
                 f1(r["Time (s)"]), f4(r["val accuracy"]), f4(r["val precision_macro"]), f4(r["val recall_macro"]),
                 f4(r["val f1_macro"]), f4(r["train f1_macro"]), interval(s1b.loc[r["Model"]])])
table(rows, [0.07, 0.075, 0.095, 0.065, 0.055, 0.07, 0.07, 0.07, 0.07, 0.07, 0.29], size=7.2, caption=
      (f"Dry Bean, validation split (2,722 beans; configurations in Table {T_CONFIG}; precision, recall and F1 are "
       "macro-averaged). Majority-class accuracy 0.2605. The last column compares each model's "
       "macro-F1 with the best one; every interval contains 0, so all six are tied."),
      src=["task1_results_dry_bean", "task1_selection_dry_bean"])
T_DRY_BEAN = counter["table"]
rows = [["Model", "Params", "Epochs<br/>(best)", "LR<br/>drops", "Time<br/>(s)", "Val<br/>MAE", "Val<br/>RMSE", "Val R²",
         "Train<br/>RMSE", "Difference to best RMSE<br/>[95% interval]"]]
for _, r in r1c.iterrows():
    rows.append([r["Model"], n0(r["Params"]), epochs(r), int(r["LR drops"]),
                 f1(r["Time (s)"]), f2(r["val MAE"]), f2(r["val RMSE"]), f4(r["val R2"]), f2(r["train RMSE"]),
                 interval(s1c.loc[r["Model"]])])
table(rows, [0.08, 0.08, 0.1, 0.07, 0.07, 0.08, 0.08, 0.08, 0.08, 0.28],
      "Concrete, validation split (206 mixtures; errors in MPa). Predicting the training mean gives RMSE 17.46 MPa. "
      "Sigmoid (ANN 4) and dropout (ANN 6) are the only models whose intervals lie entirely above 0.",
      src=["task1_results_concrete", "task1_selection_concrete"])
seen([
    "<b>Every network beats the simple baselines by far.</b> On Dry Bean, all reach a validation macro-F1 of 0.946 to "
    "0.949. Always guessing the largest class gives only 0.261 accuracy. On Concrete, the ReLU and Tanh networks reach "
    "an RMSE of 4.67 to 4.83 MPa. Always predicting the mean gives 17.46 MPa.",
    "<b>Training length differs a lot.</b> On Dry Bean, the deeper and the wider network stop first (38 and 45 "
    "epochs). Sigmoid needs the longest (116 epochs). On Concrete, only Sigmoid reaches the 300-epoch limit, and it is "
    "still improving.",
])
figure("task1_dry_bean_loss_curves", "Dry Bean: training (solid) and validation (dashed) loss of the six networks. "
       "Grey line: best epoch (weights kept); dotted green lines: learning-rate halvings.", width_frac=0.66)
figure("task1_dry_bean_accuracy_curves", "Dry Bean: training and validation accuracy per epoch.", width_frac=0.66)
figure("task1_concrete_loss_curves", "Concrete: training and validation loss (MSE on the standardized target).", width_frac=0.66)
figure("task1_learning_rate_curves", "Learning rate per epoch for the 12 runs (log scale).", width_frac=0.75)
seen([
    "<b>The learning-rate drops help the networks settle.</b> When the validation loss stops improving for 5 epochs, "
    "the step size is halved. Smaller steps let the network settle into a narrow valley of the loss, like slowing down "
    "to park a car. In every run with a drop, the best validation loss after the first drop is lower than before it. "
    "The gain ranges from 0.8% (Dry Bean ANN 5) to 28.3% (Concrete ANN 2).",
    "<b>Early stopping ends almost every run.</b> The only exception is Sigmoid on Concrete. Before stopping, the "
    "learning rate is halved 3 to 9 times. The weights of the best epoch are then restored.",
])

H("2.2 Depth (ANN 1 vs ANN 2) and width (ANN 1 vs ANN 3)", 2)
seen([
    "<b>Neither depth nor width helps on Dry Bean.</b> ANN 1, ANN 2 (twice as deep) and ANN 3 (twice as wide) reach "
    "0.948, 0.946 and 0.947. These differences are within chance. Two layers of 64 neurons are already enough for 16 "
    "features.",
    "<b>On Concrete, the bigger networks are slightly better, but not reliably.</b> ANN 2 and ANN 3 reach 4.74 and "
    "4.67 MPa, against 4.83 MPa for ANN 1. Their bootstrap intervals contain 0, so we cannot call them better.",
    "<b>Bigger networks need fewer epochs.</b> On Dry Bean, ANN 2 and ANN 3 reach their best epoch at 23 and 30, "
    "against 59 for ANN 1. So they finish sooner, even though each epoch costs more.",
    "<b>This is the triple trade-off from the lecture.</b> Model complexity, the amount of training data and the error "
    "on new data are linked. More capacity helps only if the data hold more pattern to learn. On Dry Bean there is no "
    "overfitting: training and validation macro-F1 differ by at most 0.007. On Concrete, the training RMSE is about 2.7 "
    "MPa against 4.7 to 4.8 MPa on validation. This gap does not grow with size, and early stopping keeps it in check.",
])

H("2.3 Activation: ReLU (ANN 1), Sigmoid (ANN 4) and Tanh (ANN 5)", 2)
g = csv("task1_initial_gradients")
conv = csv("task1_activation_convergence")
rows = [["Problem", "Activation", "Val loss<br/>epoch 1", "Val loss<br/>epoch 10", "Val loss<br/>epoch 50", "Best val loss<br/>(epoch)",
         "Mean gradient,<br/>hidden layer 1", "Mean gradient,<br/>output layer"]]
for (_, r), (_, q) in zip(conv.iterrows(), g.iterrows()):
    rows.append([r["Problem"], r["Activation"], f4(r["val loss @ 1"]), f4(r["val loss @ 10"]), f4(r["val loss @ 50"]),
                 f"{f4(r['Best val loss'])} ({int(r['Best epoch'])})", f4(q["Hidden layer 1"]), f4(q["Output layer"])])
table(rows, [0.1, 0.11, 0.12, 0.09, 0.09, 0.13, 0.18, 0.18],
      "Speed of learning: validation loss after a few epochs, and the mean absolute gradient at the very first "
      "training step (small gradients mean slow learning).",
      src=["task1_activation_convergence", "task1_initial_gradients"])
figure("task1_activation_curves", "Validation (solid) and training (dashed) loss of ReLU, Sigmoid and Tanh. Left: "
       "the first 60 epochs on Dry Bean. Right: Concrete.", width_frac=0.74)
seen([
    "<b>Sigmoid learns slowest; ReLU and Tanh do well.</b> On Dry Bean, all three end at the same macro-F1 (0.948). On "
    "Concrete, Sigmoid is clearly worse: 5.69 MPa against 4.83 MPa for ReLU and Tanh.",
    "<b>Sigmoid is slow from the first epoch.</b> On Concrete, its validation loss after one epoch is 1.039. That is no "
    "better than always predicting the mean (a loss of 1). After 50 epochs it is still 0.256, against 0.098 for ReLU.",
    "<b>The reason is the vanishing gradient.</b> A gradient tells each weight how much to change. At the first step, "
    "the first layer's gradient is about 7.5 times smaller with Sigmoid than with ReLU on Dry Bean. The slope of the "
    "sigmoid is at most 0.25, so the error signal shrinks at every layer it passes back through. ReLU has a slope of 1 "
    "for positive inputs, so the signal passes unchanged.",
    "<b>So Sigmoid underfits Concrete.</b> It has as many parameters as ReLU, but its training RMSE stays at 5.19 MPa "
    "(ReLU: 2.71 MPa). It is too slow to learn within 300 epochs, not too small.",
    "<b>Which activation to use.</b> ReLU is the best default for hidden layers: fast, cheap and without vanishing "
    "gradients. Tanh also works in these small networks. Sigmoid fits best in an output layer that must give a "
    "probability.",
])

H("2.4 Dropout: ANN 1 vs ANN 6", 2)
figure("task1_dropout_curves", "Without (ANN 1) and with dropout 0.3 (ANN 6). With dropout the training curve lies "
       "above the validation curve, because 30% of the neurons are missing during training.", width_frac=0.74)
seen([
    "<b>Dropout gives no gain on Dry Bean and hurts on Concrete.</b> On Dry Bean, macro-F1 is 0.949 with dropout and "
    "0.948 without: a tie. Dropout closes the small gap between training and validation, but there was little "
    "overfitting to remove.",
    "<b>On Concrete, dropout makes the network underfit.</b> The validation RMSE rises from 4.83 to 6.27 MPa. Even the "
    "training RMSE rises, to 5.30 MPa. With only 618 training rows, switching off 30% of the neurons adds too much noise.",
    "<b>When dropout helps.</b> It helps a network that memorises its data, with a training score far above the "
    "validation score. Every neuron must then work without its neighbours, like players who cover for a missing "
    "teammate. Our 64-64 networks with early stopping did not overfit much, so dropout had little to fix.",
    "<b>Why dropout is off at inference.</b> With dropout on, the same bean gets a different probability on each call: "
    "for example 0.975, 0.997 and 0.999. A prediction would then depend on luck. At inference all neurons work, and "
    "Keras has already scaled the kept neurons during training. The full network then acts like the average of many "
    "thinned networks.",
])

H("2.5 Errors, final choice and test evaluation", 2)
P(f"<b>Final choice (validation only).</b> On Dry Bean all six networks are tied (Table {T_DRY_BEAN}). So we take the "
  "best of the four smallest networks: <b>ANN 6</b>. ANN 5 or ANN 1 would be equally good. On Concrete, ANN 3 has the lowest RMSE, "
  f"and ANN 1, 2 and 5 are tied with it (Table {T_DRY_BEAN + 1}). Of these, ANN 1 and ANN 5 are the smallest, and ANN 1 has the slightly lower "
  "RMSE (4.826 against 4.827 MPa). So we take <b>ANN 1</b>. It gives up 0.16 MPa against ANN 3, but has 3.7 times fewer "
  "parameters.")
figure("task1_dry_bean_confusion_val", "Dry Bean: validation confusion matrices of the six networks (rows = true "
       "class).", width_frac=0.58)
seen([
    "<b>All six networks make the same mistakes.</b> The largest error is SIRA beans predicted as DERMASON (43 to 52 "
    "per network). The reverse comes next (27 to 36), then BARBUNYA ↔ CALI. BOMBAY, by far the largest bean, is never "
    "confused. So the limit lies in the 16 shape measurements, not in the network (likely explanation, not tested).",
])
rows = [["Problem", "Final model", "Split", "Accuracy", "Macro precision", "Macro recall", "Macro-F1"]]
for sp in ["train", "val", "test"]:
    r = fin1b.loc[sp]
    rows.append(["Dry Bean", r["Model"], sp, f4(r["accuracy"]), f4(r["precision_macro"]), f4(r["recall_macro"]),
                 f4(r["f1_macro"])])
rows.append(["Problem", "Final model", "Split", "MAE (MPa)", "RMSE (MPa)", "R²", ""])
for sp in ["train", "val", "test"]:
    r = fin1c.loc[sp]
    rows.append(["Concrete", r["Model"], sp, f2(r["MAE"]), f2(r["RMSE"]), f4(r["R2"]), ""])
table(rows, [0.11, 0.27, 0.07, 0.13, 0.15, 0.13, 0.14],
      "The two final Task 1 models on all three splits. The test split was used only here.", header_like=(4,),
      src=["task1_final_dry_bean", "task1_final_concrete"])
figure("task1_final_test", "Final models on the test split: Dry Bean confusion matrix (left) and Concrete predicted "
       "vs true strength (right).", width_frac=0.64)
seen([
    "<b>Test scores are a little lower than validation scores.</b> On Dry Bean, the test macro-F1 is "
    f"{r3(fin1b.loc['test', 'f1_macro'])}, against {r3(fin1b.loc['val', 'f1_macro'])} on validation. On Concrete, the "
    f"test RMSE is {f2(fin1c.loc['test', 'RMSE'])} MPa, against {f2(fin1c.loc['val', 'RMSE'])} MPa. Both stay far above "
    "the simple baselines.",
    "<b>Two likely reasons, not tested.</b> We picked the model that looked best on validation, so its validation score "
    "is a little lucky. Chance also decides which rows land in each split: 59 test SIRA beans are predicted as "
    "DERMASON, against 52 in validation.",
    "<b>On Concrete, all networks under-predict some of the strongest mixtures.</b> Above about 70 MPa there are few "
    "training examples.",
])
in_short([
    "On Dry Bean the network design hardly matters. On Concrete, Sigmoid (vanishing gradients) and dropout "
    "(underfitting) are worse.",
    f"Final models: ANN 6 for Dry Bean (test macro-F1 {r3(fin1b.loc['test', 'f1_macro'])}) and ANN 1 for Concrete "
    f"(test RMSE {f2(fin1c.loc['test', 'RMSE'])} MPa).",
])

# ================================================================ TASK 2
H("3. Task 2 – Support vector machines (SVM)")
P("<b>What we did.</b> An SVM separates two classes with the widest possible empty corridor, the <b>margin</b>. A "
  "<b>kernel</b> lets this boundary bend by measuring how similar two points are. <b>C</b> sets the price of points "
  "inside the margin, and <b>γ</b> sets how far one point's influence reaches. Each model is one pipeline fitted on the "
  "210 training rows: drop the constant feature, standardize, then fit the SVM. We ran 11 experiments and chose by the "
  "highest validation macro-F1.")
rows = [["Model", "Kernel", "C", "γ", "Support<br/>vectors", "Train<br/>time (ms)", "Train<br/>accuracy", "Val<br/>accuracy",
         "Val<br/>macro-P", "Val<br/>macro-R", "Val<br/>macro-F1"]]
for df in (kern, rbf):
    for _, r in df.iterrows():
        if df is rbf and r["Model"] == "SVM 4":
            continue
        gam = "–" if r["Gamma"] == "–" else ("scale" if r["Gamma"] == "scale" else str(r["Gamma"]))
        rows.append([r["Model"], r["Kernel"], f"{r['C']:g}", gam, int(r["Support vectors"]), f2(r["Train time (ms)"]),
                     f4(r["train accuracy"]), f4(r["val accuracy"]), f4(r["val precision_macro"]),
                     f4(r["val recall_macro"]), f4(r["val f1_macro"])])
table(rows, [0.07, 0.16, 0.05, 0.06, 0.09, 0.09, 0.1, 0.1, 0.09, 0.09, 0.1],
      "The nine SVM configurations on Ionosphere (33 standardized features; validation = 70 rows, one error = 0.014 "
      "accuracy). SVM 1–5 compare kernels with C = 1; SVM 6–9 change C or γ of the RBF baseline SVM 4 "
      "(reused). γ = scale means 1/(33 × 1) ≈ 0.0303.", src=["task2_kernels", "task2_rbf_c_gamma"])
figure("task2_boundaries_2d", "Illustration in 2-D (first two principal components of the training split) of how "
       "the kernel, C and γ change the boundary. Fitted on two components only, so the pictures show the direction of "
       "each effect, not the 33-D models.", width_frac=0.7)
seen([
    "<b>RBF is clearly the best kernel.</b> SVM 4 makes 3 validation errors; the other kernels make 9 to 20. Their "
    "bootstrap intervals lie fully below 0, so they are really worse, not just unlucky.",
    "<b>The linear kernel overfits; polynomial and sigmoid underfit.</b> The linear SVM reaches 0.962 on training but "
    "only 0.829 on validation. Polynomial and sigmoid reach at most 0.895, even on training. With the default coef0 = 0, "
    "the polynomial kernel lacks lower-order terms (likely explanation, not tested).",
    "<b>Errors go mostly one way.</b> Good returns are rarely called bad (at most 2 of 45). Bad returns are often "
    "missed (3 to 20 of 25), probably because they are more varied (likely explanation, not tested). Training time "
    "does not matter here: every fit takes less than 2 ms.",
])
H("3.1 The effect of C and γ (RBF)", 2)
seen([
    "<b>C and γ control how closely the boundary follows the training points.</b> Larger values make it follow them "
    "more closely; smaller values make it smoother. SVM 4 (C = 1, γ = scale) is the balance point and our choice.",
    "<b>Small C (SVM 6) gives a wide margin and underfits.</b> 154 of the 210 training rows become support vectors. "
    "Training and validation accuracy both drop, to 0.886 and 0.871.",
    "<b>Large C (SVM 7) gives a narrow margin.</b> Only 57 support vectors remain, and training accuracy rises to 0.990. "
    "Validation is one error behind the baseline: the start of overfitting.",
    "<b>Small γ (SVM 8) gives a smoother boundary</b> that is slightly too simple (5 validation errors).",
    "<b>Large γ (SVM 9) memorises the training data.</b> Each point only influences its close surroundings, so the "
    "boundary breaks into islands. Training accuracy is 1.000, with 186 support vectors. A new point is far from all "
    "islands, so the SVM calls every validation row “good” (accuracy 0.643).",
    "<b>Support vectors do not measure complexity directly.</b> Their number is high both for a very soft margin "
    "(SVM 6) and for very local similarity (SVM 9).",
])
figure("task2_svm_confusion_val", "Validation confusion matrices of the nine SVM configurations (rows = true class).", width_frac=0.66)

H("3.2 All features vs feature selection vs PCA", 2)
P("<b>What we did.</b> We kept SVM 4 and changed only its input. <b>Feature selection</b> keeps some original "
  "features: the ANOVA F-test scores how well each feature separates the classes on its own. <b>Feature extraction</b> "
  "builds new features instead: PCA mixes all 33 features into components, ordered by the variance they keep. As the "
  "lecture puts it, selection selects and extraction transforms. Both are fitted on the training split, and k and n "
  "are chosen on validation.")
rows = [["Configuration (PCA: variance kept)", "Inputs", "γ used", "Support<br/>vectors", "Train<br/>time (ms)", "Train<br/>acc.",
         "Val<br/>acc.", "Val<br/>prec.", "Val<br/>recall", "Val<br/>errors", "Val<br/>macro-F1"]]
base = comp2.iloc[0]
rows.append(["All 33 features (SVM 4, reused)", 33, "0.0303", int(base["Support vectors"]),
             f2(base["Train time (ms)"]), f4(base["train accuracy"]), f4(base["val accuracy"]),
             f4(base["val precision_macro"]), f4(base["val recall_macro"]), int(base["val errors"]), f4(base["val f1_macro"])])
for _, r in fsel.iterrows():
    rows.append([f"F-test, {r['Model']}", int(r["Features"]), f"{r['Gamma value used']:.4f}",
                 int(r["Support vectors"]), f2(r["Train time (ms)"]), f4(r["train accuracy"]), f4(r["val accuracy"]),
                 f4(r["val precision_macro"]), f4(r["val recall_macro"]), int(r["val errors"]), f4(r["val f1_macro"])])
for _, r in pca.iterrows():
    rows.append([f"PCA, {r['Model']} ({r['Variance kept (%)']:.1f}%)", int(r["Features"]),
                 f"{r['Gamma value used']:.4f}", int(r["Support vectors"]), f2(r["Train time (ms)"]),
                 f4(r["train accuracy"]), f4(r["val accuracy"]), f4(r["val precision_macro"]), f4(r["val recall_macro"]),
                 int(r["val errors"]), f4(r["val f1_macro"])])
table(rows, [0.22, 0.07, 0.08, 0.09, 0.09, 0.07, 0.07, 0.07, 0.07, 0.07, 0.1],
      "SVM 4 with all features, with the k best F-test features and with n PCA components (validation split; precision "
      "and recall are macro-averaged).", size=7.2,
      src=["task2_final_comparison", "task2_feature_selection", "task2_pca"])
figure("task2_selection_and_pca", "F-scores of the 33 features (left), and validation macro-F1 against k and n, "
       "with the 90% and 95% variance points of PCA.", width_frac=0.84)
seen([
    "<b>No reduction beats all 33 features.</b> PCA with 20 components ties with them exactly (3 errors each). The "
    "F-test with 20 features makes one error more.",
    "<b>F-test: k = 20 is best.</b> With 15 or fewer features, the SVM makes 9 to 11 errors, so useful information is "
    "lost. Adding 5 more weak features (k = 25) gives 5 errors.",
    "<b>PCA: n = 20 is best.</b> PCA treats variance as information. 16 components keep 90% of the variance. 21 "
    "components keep 95%. With 20 or 25 components, the SVM makes 3 errors. The rule takes the smaller one, n = 20, which keeps "
    "94.4% of the variance.",
    "<b>Final choice: SVM 4 with all 33 features.</b> PCA ties with it, but each component mixes all 33 features. So "
    "PCA saves no measurement and adds a step. The F-test would save 13 measurements for one more error.",
    "<b>Why reduction does not help.</b> The 33 features are mostly informative, and the RBF SVM does not overfit them. "
    "So removing features mostly removes signal, not noise.",
])
sel = csv("task2_selected_features")
table([["Group", "Count", "F score range", "p-value range", "Features (F score), highest first; A5 = Attribute5"]] +
      [[r["Group"], int(r["Count"]), r["F score range"], r["p-value range"], r["Features (F score), highest first"]]
       for _, r in sel.iterrows()],
      [0.13, 0.07, 0.11, 0.13, 0.56], "The 20 features kept and the 13 features dropped by the F-test (k = 20), with "
      "their F scores on the training split.", size=7.2, src=["task2_selected_features", "task2_f_scores"])
seen([
    "<b>The F-test keeps the 20 highest-scoring features.</b> Every kept feature has F ≥ 3.34; every dropped one has "
    "F ≤ 2.88. The cut comes from k = 20, chosen on validation, not from a significance test.",
    "<b>Four kept features are very strong:</b> Attribute1, 5, 3 and 7. Their F scores range from 54.8 to 73.1. The "
    "dropped set includes three features that are useless on their own: Attribute4, 20 and 32. Their F scores are only "
    "0.02 to 0.03.",
])
figure("task2_final_confusion_val", "Validation confusion matrices of SVM 4 with all 33 features (reused), with the 20 "
       "F-test features and with 20 PCA components (rows = true class).", width_frac=0.7)
seen([
    "<b>All three configurations miss the same number of bad returns.</b> Each calls 3 of the 25 bad validation returns "
    "good. The F-test version also calls 1 good return bad. That extra error is a false alarm.",
])
rows = [["Final model", "Split", "Accuracy", "Macro precision", "Macro recall", "Macro-F1"]]
for sp in ["train", "val", "test"]:
    r = fin2.loc[sp]
    rows.append(["SVM 4 (RBF, C = 1, γ = scale), all 33 features", sp, f4(r["accuracy"]), f4(r["precision_macro"]),
                 f4(r["recall_macro"]), f4(r["f1_macro"])])
table(rows, [0.4, 0.08, 0.13, 0.13, 0.13, 0.13], "The final SVM on all three splits (test used only here).",
      src="task2_final_test")
P("<b>Test evaluation.</b> The final SVM makes 3 errors on the 71 test rows. Training, validation and test accuracy are "
  f"close ({r3(fin2.loc['train', 'accuracy'])}, {r3(fin2.loc['val', 'accuracy'])} and "
  f"{r3(fin2.loc['test', 'accuracy'])}). So the model neither overfits nor underfits noticeably. With 71 rows, one "
  "error is worth 1.4 points, so one or two errors of difference mean little.")
in_short([
    "RBF is the right kernel. C and γ move the SVM between underfitting (small values) and memorising (large values).",
    "Final model: SVM 4 (RBF, C = 1, γ = scale) with all 33 features, test accuracy "
    f"{r3(fin2.loc['test', 'accuracy'])}.",
])

# ================================================================ TASK 3
H("4. Task 3 – Convolutional neural networks (CNN)")
P("<b>What we did.</b> We trained three CNNs from scratch on 10,000 MNIST images, with no pretrained weights. Then we "
  "froze the best one and removed its head, the final dense layers. On its feature vectors we trained an ANN, an SVM "
  "and a Random Forest. All six experiments use the same split.")
bullets([
    "<b>Convolution and filters.</b> A filter is a small 3 × 3 grid of weights that slides over the image. At each "
    "position it multiplies the 9 pixels by its weights and adds them up. The result, a <b>feature map</b>, is bright "
    "where the image matches the filter's pattern, such as an edge.",
    "<b>Activation, padding and stride.</b> ReLU sets negative values to 0. Padding “same” adds a border of zeros, so "
    "the image keeps its size. Stride 1 moves the filter one pixel at a time.",
    "<b>Max pooling.</b> 2 × 2 max pooling keeps the largest value of each small square. It halves the width and height "
    "of the maps in every block. It also makes the network less sensitive to small shifts.",
    "<b>Feature vector and head.</b> Global average pooling (GAP) replaces each final map by its average. So each image "
    "becomes one number per filter: 32 or 64 numbers. A Dense 64 layer (ReLU) combines them. A Dense 10 layer with "
    "softmax then gives one probability per digit, because each image shows exactly one digit. The loss is "
    "cross-entropy, as for Dry Bean.",
])
figure("task3_architectures", "The three CNN architectures with the output shape under each layer.", width_frac=0.7)
rows = [["Layer", "CNN 1<br/>output", "Params", "CNN 2<br/>output", "Params", "CNN 3<br/>output", "Params",
         "Receptive field<br/>CNN 1 / 2 / 3"]]
order = ["image", "block1_conv", "block1_pool", "block2_conv", "block2_pool", "block3_conv", "block3_pool", "gap",
         "head_dense", "output"]
L = layers.set_index(["Model", "Layer"])
for lay in order:
    row = [lay]
    rf = []
    for m in ["CNN 1", "CNN 2", "CNN 3"]:
        if (m, lay) in L.index:
            x = L.loc[(m, lay)]
            row += [x["Output shape"], n0(x["Trainable params"])]
            rf.append(str(x["Receptive field (pixels)"]).replace("whole image", "all"))
        else:
            row += ["–", "–"]
            rf.append("–")
    rows.append(row + [" / ".join(rf)])
tot = layers.groupby("Model")["Trainable params"].sum()
rows.append(["<b>Total</b>", "", f"<b>{n0(tot['CNN 1'])}</b>", "", f"<b>{n0(tot['CNN 2'])}</b>", "",
             f"<b>{n0(tot['CNN 3'])}</b>", ""])
table(rows, [0.12, 0.13, 0.08, 0.13, 0.08, 0.13, 0.08, 0.25],
      "Output size and trainable parameters of every layer. A 3 × 3 convolution with a input maps and b filters has "
      "3·3·a·b weights + b biases; pooling and GAP have none. Receptive field = input pixels (per side) that one value "
      "of the layer depends on.", src="task3_layers")
P("<b>What we see.</b> Parameters are not the same as computation. The largest layer, the convolution from 32 to 64 "
  "maps, has 18,496 parameters. Yet CNN 3 needs 3.8 times the computation of CNN 1, because its 64 filters run on a "
  "larger grid. The <b>receptive field</b> is the patch of the image that one value can see. Before GAP, it is 22 × 22 "
  "pixels in CNN 2 but only 10 × 10 in CNN 1 and CNN 3.")

H("4.1 Training the three CNNs", 2)
rows = [["Model", "Filters", "Params", "Epochs<br/>(best)", "LR<br/>drops", "Time<br/>(s)", "s per<br/>epoch", "Train<br/>acc.",
         "Val<br/>acc.", "Val<br/>prec.", "Val<br/>recall", "Val<br/>F1", "Val<br/>errors"]]
for _, r in cnn.iterrows():
    rows.append([r["Model"], r["Filters"], n0(r["Params"]), epochs(r), int(r["LR drops"]),
                 f1(r["Train time (s)"]), f2(r["Time per epoch (s)"]), f4(r["train accuracy"]), f4(r["val accuracy"]),
                 f4(r["val precision_macro"]), f4(r["val recall_macro"]), f4(r["val f1_macro"]),
                 int(round((1 - r["val accuracy"]) * 2000))])
table(rows, [0.07, 0.09, 0.08, 0.09, 0.06, 0.06, 0.065, 0.075, 0.07, 0.085, 0.085, 0.085, 0.065],
      "The three CNNs on the validation split (2,000 images, 200 per digit). Precision, recall and F1 are "
      "macro-averaged.", size=7.2, src="task3_cnn_results")
figure("task3_cnn_curves", "Loss, accuracy and learning rate per epoch of the three CNNs (solid = training, dashed = "
       "validation; grey line = best epoch, whose weights are kept).", width_frac=0.62)
C1, C2, C3 = (cnn.set_index("Model").loc[m] for m in ("CNN 1", "CNN 2", "CNN 3"))
seen([
    "<b>Depth matters most.</b> The third block halves the validation errors, from 131 to 67. CNN 2 also learns "
    "faster: after 10 epochs it reaches 0.932, against 0.586 for CNN 1.",
    "<b>CNN 2 also trains faster in total.</b> One epoch costs more "
    f"({f2(C2['Time per epoch (s)'])} s against {f2(C1['Time per epoch (s)'])} s). But CNN 2 needs far fewer epochs, so "
    f"its whole training takes {f1(C2['Train time (s)'])} s against {f1(C1['Train time (s)'])} s.",
    "<b>Likely reason: the receptive field</b> (supported by the numbers above, not tested separately). GAP keeps only "
    "how strongly a pattern occurs, not where. CNN 1 can only report small stroke pieces, which many digits share. "
    "CNN 2's larger patterns describe the whole digit.",
    "<b>More filters help much less.</b> CNN 3 makes 117 errors instead of 131. Each epoch takes about twice as long "
    f"({f2(C3['Time per epoch (s)'])} s), and the whole training takes {f1(C3['Train time (s)'])} s.",
    "<b>The learning-rate drops help here too.</b> The validation loss steps down right after the first halving. This "
    "happens at epoch 145 for CNN 1, 35 for CNN 2 and 66 for CNN 3. All three runs then end by early stopping, before "
    "the 300-epoch limit.",
    "<b>CNN 2 starts to overfit; CNN 1 and CNN 3 underfit.</b> CNN 2 reaches 0.997 on training against 0.967 on "
    "validation. After about epoch 35, its training loss keeps falling while the validation loss stays flat. Early "
    "stopping keeps the weights of epoch 46. CNN 1 and CNN 3 stay lower even on training (0.970 and 0.983), because "
    "they cannot see whole digits.",
])

H("4.2 Frozen feature extractor and three new classifiers", 2)
P("<b>Choice of the best CNN.</b> We use the Task 1 rule, because the validation split is large again (2,000 images). "
  "CNN 2 is the best, and the intervals of CNN 1 and CNN 3 lie fully below 0. We cut CNN 2 after GAP and froze it: 0 "
  "trainable and 23,296 frozen parameters. Each image now becomes 64 numbers. We extract them once for the training, "
  "validation and test images and use them for all three classifiers. Fed into CNN 2's own head, they give exactly "
  "CNN 2's predictions.")
figure("task3_feature_maps_1", "First 8 feature maps of each convolution block of CNN 2 for one validation image.", width_frac=0.6)
P("<b>What we see.</b> The feature maps grow more abstract block by block. Block 1 reacts to simple strokes and edges. "
  "Block 2 reacts to larger parts, such as long strokes or crossings. Block 3 works on a coarse 7 × 7 grid and lights "
  "up only where a digit-sized shape appears.")
P("<b>The three classifiers</b> learn only from the training features and are tuned on the validation features. "
  "<b>CNN + ANN</b> uses Dense 128 (ReLU), Dense 64 (ReLU) and Dense 10 (softmax), with the same training rules as the "
  "CNNs. <b>CNN + SVM</b> standardizes the features and tries 12 RBF settings: four C values and three γ values. "
  "<b>CNN + Random Forest</b> lets many decision trees vote; we try 100 or 300 trees and three depth limits.")
figure("task3_cnn_ann_curves", "CNN + ANN on the frozen features: loss (log scale), accuracy and learning rate per "
       "epoch.", width_frac=0.64)
seen([
    "<b>The CNN + ANN head starts to memorise after epoch 18.</b> Its validation loss falls fast at first and then "
    "stalls (0.151 at epoch 16). The first learning-rate halving brings it to its best value, 0.121 at epoch 18. After "
    "that, the training loss keeps falling while the validation loss rises slightly. Early stopping restores epoch 18 "
    "(validation accuracy 0.965).",
])
rows = [["Approach", "Classifier", "Train<br/>time (s)", "Train<br/>acc.", "Val<br/>acc.", "Val<br/>prec.",
         "Val<br/>recall", "Val<br/>F1", "Val<br/>errors", "Difference to best F1<br/>[95% interval]"]]
for _, r in comp3.iterrows():
    rows.append([r["Model"].replace("Best original CNN (CNN 2, reused)", "Original CNN 2 (reused)"),
                 r["Classifier"].replace(" (trained together with the CNN)", ""), f"{r['Train time (s)']:.2f}", f4(r["train accuracy"]),
                 f4(r["val accuracy"]), f4(r["val precision_macro"]), f4(r["val recall_macro"]), f4(r["val f1_macro"]),
                 int(r["val errors"]), interval(r)])
table(rows, [0.13, 0.16, 0.07, 0.07, 0.07, 0.085, 0.085, 0.085, 0.07, 0.175],
      "Best original CNN (reused from 4.1) against the three classifiers on its frozen features (precision, recall and F1 "
      "macro-averaged). The time of the CNN is its whole training; the other times are for the new head only (the "
      "features are extracted once, in under a second).", size=7.2,
      src=["task3_comparison", "task3_svm_grid", "task3_rf_grid"])
seen([
    "<b>CNN + SVM is the best and our final choice.</b> It makes 49 validation errors, against 67 for the original CNN 2. "
    "CNN + ANN makes 70 errors and CNN + RF makes 98. All three intervals lie fully below 0, so the lead is larger than "
    "chance.",
    "<b>The SVM result is stable.</b> Every setting with C ≥ 1 and a small γ (scale or 0.01) does well. These settings "
    "reach 0.974 to 0.976. As in Task 2, γ = 0.1 memorises when C ≥ 1, and C = 0.1 underfits.",
    "<b>A bigger dense head adds nothing.</b> CNN + ANN reaches 0.965, the same level as the original head (0.967). The "
    "features already hold the information. The Random Forest reaches 0.948 to 0.951 in all six settings.",
    "<b>Why the SVM wins and the forest loses</b> (likely explanation, not tested). The original head learned by small "
    "steps and stopped early. The SVM finds the widest margin exactly for the fixed features. A tree asks about one "
    "feature at a time, but a digit is recognised by many features together.",
    "<b>A new head is cheap to train</b> (at most "
    f"{f2(max(HEAD_T[k] for k in ('CNN + ANN', 'CNN + SVM', 'CNN + RF')))} s), because the features already exist. All "
    "new heads fit the training features almost perfectly (0.996 to 1.000). These images also trained the CNN, so the "
    "validation split is the honest guide.",
])
figure("task3_confusion_val", "Validation confusion matrices of the original CNN 2 and the three classifiers on its "
       "frozen features (rows = true digit).", width_frac=0.42)
figure("task3_misclassified_val", "Misclassified validation images of CNN 2 (true → predicted, p = probability of the "
       "wrong digit).", width_frac=0.64)
seen([
    "<b>All four approaches confuse the same digit pairs.</b> The most common are 8 → 5, 9 → 8, 7 → 1 and 4 → 9. These "
    "digits share large parts: an 8 contains the loops of a 5, and a 9 is an 8 with an open loop. A slanted 7 without "
    "a bar looks like a 1.",
    "<b>Digits 8 and 7 cause the most errors; 0 and 2 the fewest</b> (summed over the four approaches). For digit 8, "
    "9 to 16 of its 200 images are wrong.",
    "<b>Most misclassified images are unusual even for a human.</b> They have very thick or thin strokes, broken loops "
    "or strong slants. Still, the network is often confidently wrong: 9 of the 30 images shown get 0.9 or more for the "
    "wrong digit. With 600 training images per digit, such shapes are rare (likely explanation, not tested).",
])
rows = [["Final model", "Split", "Accuracy", "Macro precision", "Macro recall", "Macro-F1"]]
for sp in ["train", "val", "test"]:
    r = fin3.loc[sp]
    rows.append(["CNN 2 features + RBF SVM (C = 10, γ = 0.01)", sp, f4(r["accuracy"]), f4(r["precision_macro"]),
                 f4(r["recall_macro"]), f4(r["f1_macro"])])
table(rows, [0.4, 0.08, 0.13, 0.13, 0.13, 0.13], "The final Task 3 model on all three splits (test used only here).",
      src="task3_final_test")
figure("task3_final_test", "Final model on the 2,000 test images: confusion matrix (left) and misclassified test "
       "images (right).", width_frac=0.62)
P(f"<b>Test evaluation.</b> CNN + SVM reaches a test accuracy of {r3(fin3.loc['test', 'accuracy'])}, with 47 errors in "
  f"2,000 images. This matches the validation result ({r3(fin3.loc['val', 'accuracy'])}), so the model generalises well. "
  "Every 1 is correct and only one 0 is wrong. The most common test errors are 7 → 2 and 9 → 8 (5 each). The "
  "misclassified 7s have a hooked lower end, so they look like a 2.")
in_short([
    "Depth beats width: the third block lets the features see whole digits and halves the errors.",
    "Final model: CNN 2 features + RBF SVM (C = 10, γ = 0.01), test accuracy "
    f"{r3(fin3.loc['test', 'accuracy'])}.",
])

# ================================================================ CHALLENGES, CONCLUSIONS, LIMITS
H("5. Challenges and unsuccessful attempts")
bullets([
    "<b>Early stopping ran too long at first.</b> With its default threshold of 0, it counted tiny gains that the "
    "scheduler ignored, so runs went on until epoch 300. We gave it the scheduler's threshold (0.0001); the model "
    "choices did not change.",
    "<b>100 epochs were too few for the CNNs.</b> CNN 1 and CNN 3 were still improving at that limit, so we raised it "
    "to 300 for all of Task 3.",
    "<b>The bootstrap tie rule failed with 70 validation rows.</b> For example, it would have chosen k = 10 over "
    "k = 20, although k = 10 makes 9 errors and k = 20 only 4. So Task 2 uses the highest macro-F1 instead.",
    "<b>Settings that performed worse:</b> dropout on Concrete, the degree-3 polynomial kernel, γ = 1, small k or n, "
    "the two-block CNNs and the Random Forest head.",
    "<b>Timing noise.</b> Training times change by a few percent between runs, so we only read large time differences. "
    "All other numbers are identical on every run.",
])
H("6. Conclusions")
bullets([
    "<b>Test agrees with validation for Ionosphere and MNIST.</b> For Dry Bean and Concrete, the test scores are a "
    "little lower (likely “winner's luck” and the random split, not tested).",
    "<b>The simplest adequate model was usually enough.</b> All Dry Bean networks tied, and all 33 features beat or "
    "tied feature selection and PCA.",
    "<b>Extra capacity pays off only when it removes a real limit.</b> CNN 2's third block let the features see whole "
    "digits; doubling the filters did not. Its frozen features even let an SVM beat the CNN's own head.",
    "<b>Settings that shape the model matter more than its size.</b> Kernel, γ and activation made the largest "
    "differences. Among the SVMs, validation macro-F1 ranged from 0.391 to 0.952.",
    "<b>Regularisation helps only against overfitting.</b> SVM 9, the linear SVM and CNN 2 after about epoch 35 "
    "overfit; early stopping caught CNN 2. Sigmoid, dropout on Concrete, SVM 6, the polynomial and sigmoid kernels and "
    "the two-block CNNs underfit.",
])
P("<b>Limits.</b> Each dataset was split once, as required, so close rankings could change with another split. The "
  "Ionosphere and Concrete validation splits are small (70 and 206 rows). The searches were small, and C and γ were not "
  "re-tuned after feature selection or PCA. Duplicate rows were kept, and MNIST used a 10,000-image sample without "
  "augmentation.")


# ---------------------------------------------------------------- build
def is_lead(f):
    return isinstance(f, Paragraph) and (f.style.name in ("h1", "h2") or
                                         f.getPlainText().strip() in ("What we see.", "Rules we followed.", "In short."))


def glue(flowables):
    """Keep every heading (and a 'What we see.' line) on the same page as the flowable after it."""
    out, i = [], 0
    while i < len(flowables):
        if is_lead(flowables[i]):
            group = []
            while i < len(flowables) and is_lead(flowables[i]):
                group.append(flowables[i])
                i += 1
            if i < len(flowables):
                nxt = flowables[i]
                # a nested KeepTogether reports an "infinite" height, so flatten it into the group
                group += list(nxt._content) if isinstance(nxt, KeepTogether) else [nxt]
                i += 1
            out.append(KeepTogether(group))
        else:
            out.append(flowables[i])
            i += 1
    return out


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("DV", 7.8)
    canvas.setFillColor(GREY)
    canvas.drawString(MARGIN, 1.2 * cm, "COE305 Machine Learning – Practical Project II Report")
    canvas.drawRightString(PAGE_W - MARGIN, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN, topMargin=1.8 * cm,
                        bottomMargin=2.0 * cm, title="COE305 Machine Learning – Practical Project II Report",
                        author="Mert Tomak")
def dump_prose(path):
    """Write the running text (paragraphs and bullets, not tables or captions) to a file, one block per line."""
    blocks = []
    for f in story:
        if isinstance(f, Paragraph) and f.style.name in ("body", "boxbody"):
            blocks.append(f.getPlainText())
        elif isinstance(f, ListFlowable):
            blocks += [item._flowables[0].getPlainText() for item in f._flowables]
        elif isinstance(f, Table) and f is box:
            blocks += [i._flowables[0].getPlainText() for i in f._cellvalues[1][0]._flowables]
    Path(path).write_text("\n".join(blocks), encoding="utf-8")


if os.environ.get("REPORT_PROSE_DUMP"):
    dump_prose(os.environ["REPORT_PROSE_DUMP"])
doc.build(glue(story), onFirstPage=footer, onLaterPages=footer)
print(f"wrote {OUT.name}: {OUT.stat().st_size / 1e6:.2f} MB, {counter['table']} tables, {counter['figure']} figures")
