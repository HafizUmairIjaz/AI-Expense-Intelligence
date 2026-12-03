
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "monthly_expenses.csv"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)

# ==========================================
# 2. LOAD MONTHLY DATA
# ==========================================

df = pd.read_csv(DATA_PATH)

X = df[["month_number"]]
y = df["amount"]

print("Monthly Dataset Shape:", df.shape)

# ==========================================
# 3. REPRODUCE ORIGINAL TRAIN-TEST SPLIT
# ==========================================

X_train = X.iloc[:7]
y_train = y.iloc[:7]

X_test = X.iloc[7:]
y_test = y.iloc[7:]

test_months = df["month"].iloc[7:]

print("\nTraining Months:", len(X_train))
print("Testing Months:", len(X_test))

# ==========================================
# 4. TRAIN TEMPORARY EVALUATION MODEL
# ==========================================

model = LinearRegression()

model.fit(X_train, y_train)

predictions = model.predict(X_test)

# ==========================================
# 5. CALCULATE EVALUATION METRICS
# ==========================================

mae = mean_absolute_error(y_test, predictions)

mse = mean_squared_error(y_test, predictions)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, predictions)

mape = np.mean(
    np.abs((y_test.to_numpy() - predictions) /
           y_test.to_numpy())
) * 100

# ==========================================
# 6. BASELINE COMPARISON
# ==========================================

baseline_predictions = np.full(
    len(y_test),
    y_train.mean()
)

baseline_mae = mean_absolute_error(
    y_test,
    baseline_predictions
)

# ==========================================
# 7. DISPLAY RESULTS
# ==========================================

print("\n--- REGRESSION EVALUATION ---")

for month, actual, predicted in zip(
    test_months,
    y_test,
    predictions
):
    print(
        f"{month} | Actual: {actual:.2f} | "
        f"Predicted: {predicted:.2f}"
    )

print("\nMAE:", round(mae, 2))
print("MSE:", round(mse, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 4))
print("MAPE:", round(mape, 2), "%")
print("Baseline MAE:", round(baseline_mae, 2))

# ==========================================
# 8. SAVE PREDICTIONS
# ==========================================

results = pd.DataFrame({
    "month": test_months.to_numpy(),
    "actual_expense": y_test.to_numpy(),
    "predicted_expense": predictions,
    "prediction_error": y_test.to_numpy() - predictions,
    "absolute_error": np.abs(y_test.to_numpy() - predictions)
})

results.to_csv(
    REPORT_DIR / "regression_predictions.csv",
    index=False
)

# ==========================================
# 9. SAVE METRICS REPORT
# ==========================================

summary = f"""
LINEAR REGRESSION MODEL EVALUATION
==================================

Dataset Records: {len(df)}

Model: Linear Regression

Training Months: {len(X_train)}
Testing Months: {len(X_test)}

Training Period: {df['month'].iloc[0]} to {df['month'].iloc[6]}
Testing Period: {test_months.iloc[0]} to {test_months.iloc[-1]}

MAE: {mae:.2f}
MSE: {mse:.2f}
RMSE: {rmse:.2f}
R2 Score: {r2:.4f}
MAPE: {mape:.2f}%

Baseline MAE: {baseline_mae:.2f}

NOTE:
Only two test observations are available.
Therefore, evaluation metrics, especially R2,
are highly sensitive and should be interpreted
with caution.

The evaluation model was trained on the first
seven months. The saved final model was not changed.
"""

with open(
    REPORT_DIR / "regression_evaluation_summary.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(summary)

# ==========================================
# 10. ACTUAL VS PREDICTED GRAPH
# ==========================================

plt.figure(figsize=(9, 6))

plt.plot(
    test_months,
    y_test,
    marker="o",
    label="Actual Expenses"
)

plt.plot(
    test_months,
    predictions,
    marker="o",
    linestyle="--",
    label="Predicted Expenses"
)

plt.title("Actual vs Predicted Monthly Expenses")
plt.xlabel("Month")
plt.ylabel("Expense Amount")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "actual_vs_predicted.png",
    dpi=300
)

plt.close()

# ==========================================
# 11. RESIDUAL GRAPH
# ==========================================

residuals = y_test.to_numpy() - predictions

plt.figure(figsize=(9, 6))

plt.axhline(y=0, linestyle="--")

plt.scatter(
    predictions,
    residuals
)

plt.title("Regression Residual Plot")
plt.xlabel("Predicted Expenses")
plt.ylabel("Residual Error")
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "regression_residuals.png",
    dpi=300
)

plt.close()

# ==========================================
# 12. FINAL OUTPUT
# ==========================================

print("\nEvaluation Completed!")

print("\nGenerated Files:")
print("1. regression_evaluation_summary.txt")
print("2. regression_predictions.csv")
print("3. actual_vs_predicted.png")
print("4. regression_residuals.png")

print("\nReports Folder:", REPORT_DIR)
 