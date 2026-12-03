
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

df = pd.read_csv(BASE_DIR / "dataset" / "cleaned_expenses.csv")
df["date"] = pd.to_datetime(df["date"])

df["month"] = df["date"].dt.to_period("M")

monthly_summary = df.groupby("month").agg(
    total_expense=("amount", "sum"),
    transaction_count=("amount", "count"),
    first_transaction=("date", "min"),
    last_transaction=("date", "max")
).reset_index()

print("Monthly Data Verification:\n")
print(monthly_summary.to_string(index=False))
