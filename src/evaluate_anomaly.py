
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    silhouette_score,
    confusion_matrix
)

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "cleaned_expenses.csv"
MODEL_PATH = BASE_DIR / "models" / "expense_anomaly.pkl"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)

# ==========================================
# 2. LOAD DATA AND TRAINED MODEL
# ==========================================

df = pd.read_csv(DATA_PATH)

model = joblib.load(MODEL_PATH)

print("Dataset Shape:", df.shape)
print("Model Loaded Successfully!")

# ==========================================
# 3. PREPARE FEATURES
# ==========================================

df = df.copy()

df["log_amount"] = np.log1p(df["amount"])

X = df[["log_amount", "category"]]

# ==========================================
# 4. PREDICT ANOMALIES
# ==========================================

predictions = model.predict(X)

df["prediction"] = predictions

df["anomaly_status"] = df["prediction"].map({
    1: "Normal",
    -1: "Anomaly"
})

# Anomaly decision scores
df["anomaly_score"] = -model.decision_function(X)

# ==========================================
# 5. DISTRIBUTION SUMMARY
# ==========================================

counts = df["anomaly_status"].value_counts()

total = len(df)
normal = int(counts.get("Normal", 0))
anomalies = int(counts.get("Anomaly", 0))

anomaly_percentage = (anomalies / total) * 100
normal_percentage = (normal / total) * 100

print("\n--- ANOMALY EVALUATION ---")
print("Total Records:", total)
print("Normal Records:", normal)
print("Anomalies:", anomalies)
print("Normal Percentage:", round(normal_percentage, 2))
print("Anomaly Percentage:", round(anomaly_percentage, 2))

# ==========================================
# 6. SILHOUETTE SCORE
# ==========================================

# Diagnostic score only, not anomaly accuracy.
transformed_X = model.named_steps["preprocessing"].transform(X)

if len(np.unique(predictions)) == 2:
    score = silhouette_score(
        transformed_X,
        predictions,
        sample_size=min(500, len(df)),
        random_state=42
    )
else:
    score = None

print("\nSilhouette Score:", score)

# ==========================================
# 7. SAVE SUMMARY REPORT
# ==========================================

summary = f"""
ISOLATION FOREST ANOMALY EVALUATION
===================================

Dataset Records: {total}

Model: Isolation Forest
Estimators: 100
Contamination: 0.05
Random State: 42

Normal Records: {normal}
Anomaly Records: {anomalies}

Normal Percentage: {normal_percentage:.2f}%
Anomaly Percentage: {anomaly_percentage:.2f}%

Silhouette Score: {score}

NOTE:
No verified anomaly ground-truth labels are available.
Therefore, Accuracy, Precision, Recall and F1-score
cannot be reliably calculated.

Silhouette Score is a diagnostic cluster-separation
measure, not anomaly detection accuracy.
"""

with open(
    REPORT_DIR / "anomaly_evaluation_summary.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(summary)

# ==========================================
# 8. SAVE ANOMALY DETAILS
# ==========================================

anomaly_details = df[
    df["anomaly_status"] == "Anomaly"
][
    ["date", "description", "category", "amount", "anomaly_score"]
]

anomaly_details.to_csv(
    REPORT_DIR / "detected_anomalies.csv",
    index=False
)

# ==========================================
# 9. SAVE DISTRIBUTION CSV
# ==========================================

distribution = pd.DataFrame({
    "Status": ["Normal", "Anomaly"],
    "Count": [normal, anomalies],
    "Percentage": [normal_percentage, anomaly_percentage]
})

distribution.to_csv(
    REPORT_DIR / "anomaly_distribution.csv",
    index=False
)

# ==========================================
# 10. ANOMALY DISTRIBUTION GRAPH
# ==========================================

plt.figure(figsize=(8, 6))

plt.bar(
    ["Normal", "Anomaly"],
    [normal, anomalies]
)

plt.title("Isolation Forest - Anomaly Distribution")
plt.xlabel("Transaction Status")
plt.ylabel("Number of Transactions")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "anomaly_distribution.png",
    dpi=300
)

plt.close()

# ==========================================
# 11. ANOMALY SCORE GRAPH
# ==========================================

plt.figure(figsize=(9, 6))

plt.hist(
    df[df["anomaly_status"] == "Normal"]["anomaly_score"],
    bins=25,
    alpha=0.7,
    label="Normal"
)

plt.hist(
    df[df["anomaly_status"] == "Anomaly"]["anomaly_score"],
    bins=25,
    alpha=0.7,
    label="Anomaly"
)

plt.title("Anomaly Score Distribution")
plt.xlabel("Anomaly Score (Higher = More Unusual)")
plt.ylabel("Frequency")
plt.legend()

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "anomaly_score_distribution.png",
    dpi=300
)

plt.close()

# ==========================================
# 12. FINAL RESULT
# ==========================================

print("\nEvaluation Completed!")

print("\nGenerated Files:")
print("1. anomaly_evaluation_summary.txt")
print("2. detected_anomalies.csv")
print("3. anomaly_distribution.csv")
print("4. anomaly_distribution.png")
print("5. anomaly_score_distribution.png")

print("\nReports Folder:", REPORT_DIR)
