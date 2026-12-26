
from pathlib import Path
import time
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.dummy import DummyClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

results = Path("results")

with np.load(results / "fish_features.npz") as data:
    X = data["X"]
    y = data["y"]
    groups = data["groups"]
    paths = data["paths"]

labels = np.unique(y)

specimens = pd.DataFrame({
    "group": groups,
    "label": y
}).drop_duplicates()

assert not specimens["group"].duplicated().any()
assert np.isfinite(X).all()

specimens = specimens.sort_values("group").reset_index(drop=True)

print("TOTAL IMAGES:", len(X))
print("FEATURES:", X.shape[1])
print("SPECIMEN GROUPS:", len(specimens))
print("CLASSES:", len(labels))

print("\nSPECIMENS PER CLASS:")
print(specimens["label"].value_counts())

models = {
    "Dummy Classifier": DummyClassifier(
        strategy="most_frequent"
    ),

    "SVM": Pipeline([
        ("scale", StandardScaler()),
        ("svc", SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale"
        ))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=4
    )
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

def metrics(actual, predicted):
    return {
        "Accuracy": accuracy_score(actual, predicted),
        "Balanced_Accuracy": balanced_accuracy_score(
            actual, predicted
        ),
        "Precision": precision_score(
            actual, predicted, labels=labels,
            average="macro", zero_division=0
        ),
        "Recall": recall_score(
            actual, predicted, labels=labels,
            average="macro", zero_division=0
        ),
        "F1_Score": f1_score(
            actual, predicted, labels=labels,
            average="macro", zero_division=0
        )
    }

def majority_vote(values):
    names, counts = np.unique(
        values.to_numpy(), return_counts=True
    )
    return names[np.argmax(counts)]

fold_results = []
image_predictions = []
specimen_predictions = []

start = time.perf_counter()

for fold, (tr, te) in enumerate(
    cv.split(specimens["group"], specimens["label"]),
    start=1
):

    train_groups = specimens.iloc[tr]["group"]
    test_groups = specimens.iloc[te]["group"]

    train = np.isin(groups, train_groups)
    test = np.isin(groups, test_groups)

    overlap = set(groups[train]) & set(groups[test])
    assert len(overlap) == 0

    _, inverse, counts = np.unique(
        groups[train],
        return_inverse=True,
        return_counts=True
    )

    weights = 1.0 / counts[inverse]
    weights = weights / weights.mean()

    print("\n========== FOLD", fold, "==========")
    print("Training images:", train.sum())
    print("Testing images:", test.sum())
    print("Training specimens:", len(train_groups))
    print("Testing specimens:", len(test_groups))
    print("Overlapping specimens:", len(overlap))

    for name, template in models.items():

        model = clone(template)
        t0 = time.perf_counter()

        if name == "SVM":
            model.fit(
                X[train], y[train],
                scale__sample_weight=weights,
                svc__sample_weight=weights
            )
        else:
            model.fit(
                X[train], y[train],
                sample_weight=weights
            )

        training_time = time.perf_counter() - t0
        predicted = model.predict(X[test])

        image_df = pd.DataFrame({
            "Model": name,
            "Fold": fold,
            "Path": paths[test],
            "Specimen": groups[test],
            "Actual": y[test],
            "Predicted": predicted
        })

        specimen_df = (
            image_df.groupby("Specimen")
            .agg(
                Actual=("Actual", "first"),
                Predicted=("Predicted", majority_vote)
            )
            .reset_index()
        )

        specimen_df["Model"] = name
        specimen_df["Fold"] = fold

        image_predictions.append(image_df)
        specimen_predictions.append(specimen_df)

        for level, frame in [
            ("Image", image_df),
            ("Specimen", specimen_df)
        ]:

            scores = metrics(
                frame["Actual"], frame["Predicted"]
            )

            fold_results.append({
                "Model": name,
                "Fold": fold,
                "Level": level,
                **scores,
                "Training_Time": training_time
            })

            print(
                name, "|", level,
                "| Accuracy:", round(scores["Accuracy"], 4),
                "| F1:", round(scores["F1_Score"], 4),
                flush=True
            )

fold_df = pd.DataFrame(fold_results)
images = pd.concat(image_predictions, ignore_index=True)
fish = pd.concat(specimen_predictions, ignore_index=True)

assert not images.duplicated(["Model", "Path"]).any()
assert not fish.duplicated(["Model", "Specimen"]).any()
assert len(images) == len(X) * len(models)
assert len(fish) == len(specimens) * len(models)

summary = []

for name in models:

    for level, frame in [
        ("Image", images),
        ("Specimen", fish)
    ]:

        part = frame[frame["Model"] == name]

        summary.append({
            "Model": name,
            "Level": level,
            **metrics(part["Actual"], part["Predicted"])
        })

summary_df = pd.DataFrame(summary)

fold_df.to_csv(
    results / "fish_cv_folds.csv", index=False
)

images.to_csv(
    results / "fish_cv_image_predictions.csv", index=False
)

fish.to_csv(
    results / "fish_cv_specimen_predictions.csv", index=False
)

summary_df.to_csv(
    results / "fish_classification_results.csv", index=False
)

print("\nFINAL CLASSIFICATION RESULTS")
print(summary_df.round(4).to_string(index=False))

print("\nTOTAL EXECUTION TIME:",
      round(time.perf_counter() - start, 4),
      "seconds")

print("\nCLASSIFICATION COMPLETED SUCCESSFULLY")
print("All results saved.")
