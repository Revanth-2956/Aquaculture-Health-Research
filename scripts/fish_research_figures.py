
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

results = Path("results")
graphs = Path("graphs")

df = pd.read_csv(
    results / "fish_image_manifest.csv"
)

labels = [
    "Bacterial Gill Diseases",
    "Bacterial Red Diseases",
    "Epizootic Ulcerative Syndrome (EUS)",
    "Healthy Fish"
]

# 1. Original dataset photographs

rng = np.random.default_rng(42)

fig, axes = plt.subplots(
    2, 2, figsize=(10, 8),
    constrained_layout=True
)

selected = []

for ax, label in zip(axes.flat, labels):

    part = df[
        df["health_condition"] == label
    ].sort_values("image_path")

    group = rng.choice(
        sorted(part["specimen_group"].unique())
    )

    options = part[part["specimen_group"] == group]

    row = options.iloc[
        rng.integers(len(options))
    ]

    with Image.open(row["local_path"]) as img:

        photo = ImageOps.exif_transpose(img)
        photo.thumbnail((1200, 900))

        ax.imshow(photo.convert("RGB"))

    species = str(row["fish_category"])
    species = species.split("_(")[0].replace("_", " ")

    ax.set_title(
        label + "\n" + species,
        fontsize=11
    )

    ax.axis("off")
    selected.append(row.to_dict())

fig.suptitle(
    "Original MatsyaDx-BD Dataset Samples",
    fontsize=15
)

fig.savefig(
    graphs / "fish_original_dataset_samples.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

pd.DataFrame(selected).to_csv(
    results / "fish_photo_sources.csv",
    index=False
)

# 2. Dataset distribution

image_counts = (
    df["health_condition"]
    .value_counts()
    .reindex(labels)
)

specimen_counts = (
    df.groupby("health_condition")["specimen_group"]
    .nunique()
    .reindex(labels)
)

names = ["Gill Disease", "Red Disease", "EUS", "Healthy"]
colors = ["#2563eb", "#dc2626", "#d97706", "#16a34a"]

fig, axes = plt.subplots(
    1, 2, figsize=(12, 5),
    constrained_layout=True
)

for ax, values, title in [
    (axes[0], image_counts, "Image distribution"),
    (axes[1], specimen_counts, "Specimen distribution")
]:

    bars = ax.bar(names, values, color=colors)
    ax.bar_label(bars, padding=3)
    ax.set_title(title)
    ax.set_ylabel("Count")
    ax.set_ylim(0, max(values) * 1.15)

fig.savefig(
    graphs / "fish_dataset_distribution.png",
    dpi=300, bbox_inches="tight"
)

plt.close(fig)

# 3. Exploratory binary disease screening

predictions = pd.read_csv(
    results / "fish_cv_specimen_predictions.csv"
)

screening = []

for model, part in predictions.groupby("Model"):

    actual = part["Actual"] != "Healthy Fish"
    predicted = part["Predicted"] != "Healthy Fish"

    tp = int((actual & predicted).sum())
    tn = int((~actual & ~predicted).sum())
    fp = int((~actual & predicted).sum())
    fn = int((actual & ~predicted).sum())

    screening.append({
        "Model": model,
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "Sensitivity": tp / (tp + fn),
        "Specificity": tn / (tn + fp),
        "False_Negative_Rate": fn / (tp + fn),
        "Binary_Accuracy": (tp + tn) / len(part),
        "Negative_Predictive_Value":
            tn / (tn + fn) if (tn + fn) else np.nan
    })

screening_df = pd.DataFrame(screening)

screening_df.to_csv(
    results / "fish_binary_screening_results.csv",
    index=False
)

print("\nBINARY DISEASE SCREENING RESULTS:")
print(screening_df.round(4).to_string(index=False))

print("\nORIGINAL DATASET PHOTOGRAPHS SAVED")
print("DATASET DISTRIBUTION GRAPH SAVED")
print("SCREENING ANALYSIS COMPLETED")
