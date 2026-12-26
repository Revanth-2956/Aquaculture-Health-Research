
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

# Load dataset
path = next(Path("datasets").rglob("Data IoTMLCQ.xlsx"))
df = pd.read_excel(path)

X = df[["temperatura_scaled", "ph", "turbidez", "hour"]]
y = df["oxigeno_scaled"]

groups = df["id"]

# Five-fold grouped cross-validation
cv = GroupKFold(n_splits=5)

models = {
    "Dummy Regressor": DummyRegressor(strategy="mean"),
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=4
    )
}

results = []
fold_results = []

for name, model in models.items():

    print("\nEvaluating:", name, flush=True)

    scores = cross_validate(
        model,
        X,
        y,
        groups=groups,
        cv=cv,
        scoring={
            "mae": "neg_mean_absolute_error",
            "rmse": "neg_root_mean_squared_error",
            "r2": "r2"
        },
        error_score="raise"
    )

    mae = -scores["test_mae"]
    rmse = -scores["test_rmse"]
    r2 = scores["test_r2"]

    results.append({
        "Model": name,
        "Mean_MAE": mae.mean(),
        "MAE_STD": mae.std(),
        "Mean_RMSE": rmse.mean(),
        "RMSE_STD": rmse.std(),
        "Mean_R2": r2.mean(),
        "R2_STD": r2.std()
    })

    for i in range(5):
        fold_results.append({
            "Model": name,
            "Fold": i + 1,
            "MAE": mae[i],
            "RMSE": rmse[i],
            "R2": r2[i]
        })

results_df = pd.DataFrame(results)

print("\nCROSS-VALIDATION RESULTS")
print(results_df.round(6).to_string(index=False))

results_df.to_csv(
    "results/water_quality_cv_results.csv", index=False
)

pd.DataFrame(fold_results).to_csv(
    "results/water_quality_cv_folds.csv", index=False
)

plt.figure(figsize=(10, 6))

plt.bar(
    results_df["Model"],
    results_df["Mean_RMSE"],
    yerr=results_df["RMSE_STD"],
    capsize=6,
    color=["#7F8C8D", "#2980B9", "#16A085"]
)

plt.title("Five-Fold Grouped Cross-Validation")
plt.ylabel("Mean RMSE")
plt.tight_layout()

plt.savefig("graphs/water_quality_cv.png", dpi=300)
plt.close()

print("\nCROSS-VALIDATION COMPLETED SUCCESSFULLY")

