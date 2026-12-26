
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support
)

results = Path("results")
graphs = Path("graphs")
graphs.mkdir(exist_ok=True)

summary = pd.read_csv(
    results / "fish_classification_results.csv"
)

folds = pd.read_csv(
    results / "fish_cv_folds.csv"
)

images = pd.read_csv(
    results / "fish_cv_image_predictions.csv"
)

specimens = pd.read_csv(
    results / "fish_cv_specimen_predictions.csv"
)

models = [
    "Dummy Classifier",
    "SVM",
    "Random Forest"
]

labels = sorted(images["Actual"].unique())

short_labels = [
    "Gill Disease",
    "Red Disease",
    "EUS",
    "Healthy"
]

sns.set_theme(style="whitegrid")

# 1. Model performance comparison

fig, axes = plt.subplots(
    1, 2, figsize=(13, 5), constrained_layout=True
)

metrics = [
    "Accuracy",
    "Balanced_Accuracy",
    "F1_Score"
]

colors = ["#2563eb", "#0d9488", "#d97706"]
x = np.arange(len(models))
width = 0.24

for ax, level in zip(axes, ["Image", "Specimen"]):

    part = summary[
        summary["Level"] == level
    ].set_index("Model").loc[models]

    for i, metric in enumerate(metrics):

        bars = ax.bar(
            x + (i - 1) * width,
            part[metric] * 100,
            width,
            color=colors[i],
            label=metric.replace("_", " ")
        )

        ax.bar_label(
            bars, fmt="%.1f", fontsize=8, padding=2
        )

    ax.set_title(level + "-level classification")
    ax.set_ylabel("Performance (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(["Dummy", "SVM", "Random Forest"])
    ax.set_ylim(0, 110)
    ax.legend(loc="upper left", fontsize=8)

fig.savefig(
    graphs / "fish_model_performance.png",
    dpi=300, bbox_inches="tight"
)
plt.close(fig)

# 2. Confusion matrices and per-class measurements

class_results = []
matrix_results = []

for level, data in [
    ("Image", images),
    ("Specimen", specimens)
]:

    fig, axes = plt.subplots(
        1, 3, figsize=(15, 5),
        constrained_layout=True
    )

    for ax, model in zip(axes, models):

        part = data[data["Model"] == model]

        cm = confusion_matrix(
            part["Actual"],
            part["Predicted"],
            labels=labels
        )

        row_sum = cm.sum(axis=1, keepdims=True)

        normalized = np.divide(
            cm, row_sum,
            out=np.zeros_like(cm, dtype=float),
            where=row_sum != 0
        )

        annotations = np.empty(cm.shape, dtype=object)

        for i in range(len(labels)):
            for j in range(len(labels)):
                annotations[i, j] = (
                    f"{cm[i, j]}\n"
                    f"{normalized[i, j]:.1%}"
                )

                matrix_results.append({
                    "Level": level,
                    "Model": model,
                    "Actual": labels[i],
                    "Predicted": labels[j],
                    "Count": cm[i, j]
                })

        sns.heatmap(
            normalized,
            annot=annotations,
            fmt="",
            cmap="Blues",
            vmin=0,
            vmax=1,
            square=True,
            xticklabels=short_labels,
            yticklabels=short_labels,
            cbar=False,
            ax=ax
        )

        ax.set_title(model)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Actual class")

        ax.tick_params(axis="x", rotation=25)
        ax.tick_params(axis="y", rotation=0)

        precision, recall, f1, support = (
            precision_recall_fscore_support(
                part["Actual"],
                part["Predicted"],
                labels=labels,
                zero_division=0
            )
        )

        for i, label in enumerate(labels):

            class_results.append({
                "Level": level,
                "Model": model,
                "Class": label,
                "Precision": precision[i],
                "Recall": recall[i],
                "F1_Score": f1[i],
                "Support": support[i]
            })

    fig.suptitle(
        level + "-level confusion matrices",
        fontsize=15
    )

    fig.savefig(
        graphs / f"fish_confusion_{level.lower()}.png",
        dpi=300, bbox_inches="tight"
    )

    plt.close(fig)

# 3. Save detailed research results

class_df = pd.DataFrame(class_results)

class_df.to_csv(
    results / "fish_per_class_results.csv",
    index=False
)

pd.DataFrame(matrix_results).to_csv(
    results / "fish_confusion_matrix_values.csv",
    index=False
)

statistics = folds.groupby(
    ["Model", "Level"]
)[[
    "Accuracy",
    "Balanced_Accuracy",
    "Precision",
    "Recall",
    "F1_Score",
    "Training_Time"
]].agg(["mean", "std"])

statistics.columns = [
    "_".join(col) for col in statistics.columns
]

statistics.to_csv(
    results / "fish_cv_statistics.csv"
)

print("\nSVM SPECIMEN-LEVEL PER-CLASS RESULTS:")

print(
    class_df[
        (class_df["Model"] == "SVM") &
        (class_df["Level"] == "Specimen")
    ].round(4).to_string(index=False)
)

print("\nCROSS-VALIDATION STATISTICS:")

print(
    statistics[[
        "Accuracy_mean",
        "Accuracy_std",
        "F1_Score_mean",
        "F1_Score_std"
    ]].round(4).to_string()
)

print("\nANALYSIS COMPLETED SUCCESSFULLY")
print("Graphs saved at 300 DPI.")
print("All detailed results saved.")
