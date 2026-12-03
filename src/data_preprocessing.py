
import pandas as pd
from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load original dataset
input_file = BASE_DIR / "dataset" / "expenses.csv"

df = pd.read_csv(input_file)

print("Original Dataset Shape:", df.shape)

# 1. Clean column names
df.columns = df.columns.str.strip().str.lower()

# 2. Convert date into datetime format
df["date"] = pd.to_datetime(df["date"], errors="coerce")

# 3. Clean descriptions
df["description"] = (
    df["description"]
    .astype("string")
    .str.strip()
    .str.lower()
)

# 4. Clean category and subcategory
df["category"] = df["category"].astype("string").str.strip()
df["subcategory"] = df["subcategory"].astype("string").str.strip()

# 5. Convert amount and income into numeric values
df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
df["income"] = pd.to_numeric(df["income"], errors="coerce")

# 6. Check invalid values
print("\nInvalid values:")
print(df.isnull().sum())

# 7. Remove rows with invalid essential fields
df = df.dropna(
    subset=["date", "description", "category", "amount"]
)

# 8. Save all cleaned transactions
all_file = BASE_DIR / "dataset" / "cleaned_all_transactions.csv"
df.to_csv(all_file, index=False)

# 9. Keep expense records only for classification
expense_df = df[
    df["category"].str.lower() != "income"
].copy()

# 10. Save expense-only dataset
expense_file = BASE_DIR / "dataset" / "cleaned_expenses.csv"
expense_df.to_csv(expense_file, index=False)

# 11. Display results
print("\n--- PREPROCESSING COMPLETED ---")

print("All Transactions:", df.shape)
print("Expense Records:", expense_df.shape)

print("\nExpense Categories:")
print(expense_df["category"].value_counts())

print("\nMissing Values:")
print(expense_df.isnull().sum())

print("\nSaved Files:")
print(all_file)
print(expense_file)
