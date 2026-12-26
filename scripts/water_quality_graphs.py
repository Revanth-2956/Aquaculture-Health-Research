
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results/water_quality_predictions.csv")

models = [
    "Dummy Regressor",
    "Linear Regression",
    "Random Forest"
]

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

low = df[["Actual"] + models].min().min()
high = df[["Actual"] + models].max().max()

for ax, model in zip(axes, models):

    ax.scatter(
        df["Actual"],
        df[model],
        alpha=0.25,
        s=8,
        color="#2980B9"
    )

    ax.plot(
        [low, high],
        [low, high],
        "r--",
        label="Ideal prediction"
    )

    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_title(model)
    ax.set_xlabel("Actual oxygen value")
    ax.set_ylabel("Predicted oxygen value")
    ax.legend()
    ax.grid(alpha=0.2)

plt.suptitle("Actual vs Predicted Dissolved Oxygen")
plt.tight_layout()

plt.savefig(
    "graphs/water_quality_actual_vs_predicted.png",
    dpi=300
)

plt.close()

print("Actual vs predicted graph generated successfully.")
