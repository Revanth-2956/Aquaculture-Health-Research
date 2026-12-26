"""Check saved experimental evidence without accessing the raw datasets."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, mean_absolute_error, mean_squared_error, r2_score

root = Path("results")
m = pd.read_csv(root / "fish_image_manifest.csv")
assert len(m) == 2137 and m.specimen_group.nunique() == 86
assert m.sha256.nunique() == 2137
with np.load(root / "fish_features.npz", allow_pickle=False) as f:
    assert f["X"].shape == (2137,1812) and np.isfinite(f["X"]).all()
    assert len(np.unique(f["groups"])) == 86

summary = pd.read_csv(root / "fish_classification_results.csv")
all_preds = {}
for level, file, key, count in [
    ("Image", "fish_cv_image_predictions.csv", "Path", 2137),
    ("Specimen", "fish_cv_specimen_predictions.csv", "Specimen", 86)
]:
    data = pd.read_csv(root / file)
    all_preds[level] = data
    for model, rows in data.groupby("Model"):
        assert len(rows) == count and rows[key].nunique() == count
        assert rows.groupby("Specimen").Fold.nunique().eq(1).all()
        assert rows.Fold.nunique() == 5
        a,b = rows.Actual,rows.Predicted
        actual = np.array([accuracy_score(a,b), balanced_accuracy_score(a,b),
            precision_score(a,b,average="macro",zero_division=0),
            recall_score(a,b,average="macro",zero_division=0),
            f1_score(a,b,average="macro",zero_division=0)])
        expected = summary.loc[(summary.Model==model)&(summary.Level==level),
            ["Accuracy","Balanced_Accuracy","Precision","Recall","F1_Score"]].to_numpy()[0]
        np.testing.assert_allclose(actual,expected,rtol=1e-10,atol=1e-10)
        print(f"{model:17s} {level:8s} Accuracy={actual[0]:.4f} Macro F1={actual[-1]:.4f}")

# Confirm the same held-out specimen fold assignments across all models.
assert all_preds["Specimen"].groupby("Specimen").Fold.nunique().eq(1).all()
assert all_preds["Image"].groupby("Specimen").Fold.nunique().eq(1).all()
binary = pd.read_csv(root / "fish_binary_screening_results.csv").set_index("Model")
for model, rows in all_preds["Specimen"].groupby("Model"):
    a,b = rows.Actual.ne("Healthy Fish"),rows.Predicted.ne("Healthy Fish")
    counts = [int((a&b).sum()),int((~a&~b).sum()),int((~a&b).sum()),int((a&~b).sum())]
    assert counts == binary.loc[model,["TP","TN","FP","FN"]].tolist()

water = pd.read_csv(root / "water_quality_predictions.csv")
expected = pd.read_csv(root / "water_quality_results.csv").set_index("Model")
assert len(water)==7458 and water.id.nunique()==1243
for model,row in expected.iterrows():
    a,b=water["Actual"],water[model]
    actual=[mean_absolute_error(a,b),np.sqrt(mean_squared_error(a,b)),r2_score(a,b)]
    np.testing.assert_allclose(actual,row[["MAE","RMSE","R2"]].to_numpy(dtype=float),rtol=1e-9,atol=1e-10)
    print(f"{model:17s} RMSE={actual[1]:.6f} R2={actual[2]:.6f}")
print("SAVED EVIDENCE VERIFICATION PASSED")
