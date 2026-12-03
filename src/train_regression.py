
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load dataset
df = pd.read_csv(BASE_DIR / "dataset" / "cleaned_expenses.csv")
df["date"] = pd.to_datetime(df["date"])

# Prepare monthly expenses
df["month"] = df["date"].dt.to_period("M")

monthly = (
    df.groupby("month")["amount"]
    .sum()
    .reset_index()
    .sort_values("month")
)

# Exclude incomplete October 2024
monthly = monthly[monthly["month"] != pd.Period("2024-10")].copy()

if len(monthly) < 3:
    raise ValueError("Not enough monthly data to train regression model.")

# Create sequential month numbers
first_month = monthly["month"].min()

monthly["month_number"] = (
    (monthly["month"].dt.year - first_month.year) * 12
    + monthly["month"].dt.month - first_month.month
    + 1
)

X = monthly[["month_number"]]
y = monthly["amount"]

# Model evaluation using chronological split
split_index = max(1, int(len(monthly) * 0.75))

X_train = X.iloc[:split_index]
y_train = y.iloc[:split_index]

X_test = X.iloc[split_index:]
y_test = y.iloc[split_index:]

print("MODEL EVALUATION")
print("-------------------------")

if len(X_test) > 0:
    evaluation_model = LinearRegression()
    evaluation_model.fit(X_train, y_train)

    predictions = evaluation_model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions) if len(y_test) > 1 else float("nan")

    baseline_predictions = np.full(len(y_test), y_train.mean())
    baseline_mae = mean_absolute_error(y_test, baseline_predictions)

    for actual, predicted in zip(y_test, predictions):
        print(
            f"Actual: {actual:.2f} | "
            f"Predicted: {predicted:.2f}"
        )

    print("\nLinear Regression MAE:", round(mae, 2))
    print("Baseline MAE:", round(baseline_mae, 2))
    print("R2 Score:", round(r2, 4))

# Train final model on all available months
final_model = LinearRegression()
final_model.fit(X, y)

# Generate January to December 2027 predictions
future_months = pd.period_range(
    start="2027-01",
    end="2027-12",
    freq="M"
)

future_month_numbers = (
    (future_months.year - first_month.year) * 12
    + future_months.month - first_month.month
    + 1
)

future_X = pd.DataFrame({
    "month_number": future_month_numbers
})

future_predictions = final_model.predict(future_X)

# Expenses cannot be negative
future_predictions = np.maximum(future_predictions, 0)

forecast_df = pd.DataFrame({
    "month": future_months.astype(str),
    "month_number": future_month_numbers,
    "predicted_amount": np.round(future_predictions, 2)
})

# Save model
model_file = BASE_DIR / "models" / "expense_regression.pkl"
joblib.dump(final_model, model_file)

# Save historical monthly data
monthly["month"] = monthly["month"].astype(str)

monthly.to_csv(
    BASE_DIR / "dataset" / "monthly_expenses.csv",
    index=False
)

# Save 2027 forecast
forecast_file = BASE_DIR / "dataset" / "forecast_2027.csv"

forecast_df.to_csv(
    forecast_file,
    index=False
)

print("\n2027 MONTHLY EXPENSE FORECAST")
print("-------------------------")
print(forecast_df.to_string(index=False))

print(
    "\nTotal Predicted Expenses for 2027:",
    round(forecast_df["predicted_amount"].sum(), 2)
)

print("\nModel saved:", model_file)
print("Historical data saved:", BASE_DIR / "dataset" / "monthly_expenses.csv")
print("2027 forecast saved:", forecast_file)

print("\nNOTE: These are experimental estimates based on limited historical data.")
