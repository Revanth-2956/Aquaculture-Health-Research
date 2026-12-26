
from pathlib import Path
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load original dataset
path = next(Path("datasets").rglob("Data IoTMLCQ.xlsx"))
df = pd.read_excel(path)

# Input features and target
features = ["temperatura_scaled", "ph", "turbidez", "hour"]
X = df[features]
y = df["oxigeno_scaled"]

# Split data by ID to prevent data leakage
splitter = GroupShuffleSplit(
    n_splits=1, test_size=0.2, random_state=42
)

train, test = next(splitter.split(X, y, groups=df["id"]))

assert not set(df.iloc[train]["id"]).intersection(
    df.iloc[test]["id"]
)

X_train, X_test = X.iloc[train], X.iloc[test]
y_train, y_test = y.iloc[train], y.iloc[test]

print("Total records:", len(df))
print("Training records:", len(train))
print("Testing records:", len(test))
print("Overlapping IDs: 0")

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

predictions = df.iloc[test][
    ["id", "month", "day", "hour"]
].reset_index(drop=True).copy()

predictions["Actual"] = y_test.values

for name, model in models.items():

    start = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start

    predicted = model.predict(X_test)

    mae = mean_absolute_error(y_test, predicted)
    rmse = np.sqrt(mean_squared_error(y_test, predicted))
    r2 = r2_score(y_test, predicted)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Training_Time_seconds": training_time
    })

    predictions[name] = predicted

    print("\nModel:", name)
    print("MAE:", round(mae, 6))
    print("RMSE:", round(rmse, 6))
    print("R2 Score:", round(r2, 6))
    print("Training Time:", round(training_time, 4))

# Save experimental results
results_df = pd.DataFrame(results)

results_df.to_csv(
    "results/water_quality_results.csv", index=False
)

predictions.to_csv(
    "results/water_quality_predictions.csv", index=False
)

# Generate comparison graph
results_df.set_index("Model")[["MAE", "RMSE"]].plot(
    kind="bar",
    figsize=(10, 6),
    color=["#2980B9", "#16A085"]
)

plt.title("Water Quality Model Performance Comparison")
plt.ylabel("Prediction Error")
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    "graphs/water_quality_comparison.png", dpi=300
)

plt.close()

print("\nEXPERIMENT COMPLETED SUCCESSFULLY")
print("Results and graph saved.")
