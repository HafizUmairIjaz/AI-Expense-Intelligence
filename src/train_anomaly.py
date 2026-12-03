
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load expense dataset
df = pd.read_csv(
    BASE_DIR / "dataset" / "cleaned_expenses.csv"
)

print("Dataset Shape:", df.shape)

# Prepare features
df = df.copy()
df["log_amount"] = np.log1p(df["amount"])

X = df[["log_amount", "category"]]

# Preprocessing
preprocessor = ColumnTransformer([
    (
        "amount",
        StandardScaler(),
        ["log_amount"]
    ),
    (
        "category",
        OneHotEncoder(handle_unknown="ignore"),
        ["category"]
    )
])

# Create Isolation Forest pipeline
model = Pipeline([
    ("preprocessing", preprocessor),
    (
        "isolation_forest",
        IsolationForest(
            n_estimators=100,
            contamination=0.05,
            random_state=42
        )
    )
])

# Train model
print("\nTraining Isolation Forest...")

model.fit(X)

print("Model Training Completed!")

# Detect anomalies
predictions = model.predict(X)

# -1 means anomaly, 1 means normal
df["anomaly"] = predictions

df["anomaly_status"] = df["anomaly"].map({
    1: "Normal",
    -1: "Anomaly"
})

# Display results
print("\n--- ANOMALY DETECTION RESULTS ---")

print(df["anomaly_status"].value_counts())

print("\n--- DETECTED ANOMALIES ---")

print(
    df[df["anomaly"] == -1][
        ["description", "category", "amount", "anomaly_status"]
    ].to_string(index=False)
)

# Save results
results_file = BASE_DIR / "dataset" / "anomaly_results.csv"

df.to_csv(results_file, index=False)

# Save trained model
model_file = BASE_DIR / "models" / "expense_anomaly.pkl"

joblib.dump(model, model_file)

print("\nAnomaly Model Saved Successfully!")
print("Model Location:", model_file)
print("Results Location:", results_file)
