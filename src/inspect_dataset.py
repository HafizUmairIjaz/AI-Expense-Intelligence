
import pandas as pd

# Load dataset
df = pd.read_csv("dataset/expenses.csv")

# Clean column names
df.columns = df.columns.str.strip().str.lower()

print("\n--- FIRST 5 ROWS ---")
print(df.head())

print("\n--- DATASET INFORMATION ---")
print(df.info())

print("\n--- DATASET SHAPE ---")
print(df.shape)

print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

print("\n--- DUPLICATE ROWS ---")
print(df.duplicated().sum())

print("\n--- CATEGORY DISTRIBUTION ---")
print(df["category"].value_counts())

print("\n--- AMOUNT STATISTICS ---")
print(df["amount"].describe())

print("\n--- COLUMN NAMES ---")
print(df.columns.tolist())

print("\n--- DATASET SHAPE ---")
print(df.shape)

print("\n--- CATEGORY COUNTS ---")
print(df["category"].value_counts())

print("\n--- SAMPLE DESCRIPTIONS ---")
print(df[["description", "category"]].head(10))